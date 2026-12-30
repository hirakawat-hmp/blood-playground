//! 文章を、モデルの語彙の番号の列にする。Hugging Face の tokenizers の Unigram と同じ結果になる。

use std::collections::HashMap;

use crate::Error;
use crate::gguf::Gguf;

/// 語彙にない文字の点数は、一番低い点数からさらにこれだけ引く。
const UNKNOWN_PENALTY: f64 = 10.0;

pub struct Tokenizer {
    tokens: Vec<String>,
    ids: HashMap<String, usize>,
    scores: Vec<f64>,
    /// `<whisper>` のように、ほかより先に探すもの。長い順。
    added: Vec<usize>,
    longest: usize,
    bytes: Vec<usize>,
    unknown: usize,
    unknown_score: f64,
    start: usize,
}

/// 文章のある位置までを、一番点数が高くなるように分けたときの、最後の語。
#[derive(Clone, Copy)]
struct Best {
    id: usize,
    score: f64,
    from: usize,
}

impl Tokenizer {
    pub fn load(file: &Gguf) -> Result<Self, Error> {
        file.require("irodori-tts.tokenizer.model", "unigram")?;
        let tokens = file.texts("irodori-tts.tokenizer.tokens")?.to_vec();
        let scores = file.numbers("irodori-tts.tokenizer.scores")?.to_vec();
        let ids: HashMap<String, usize> =
            tokens.iter().enumerate().rev().map(|(i, t)| (t.clone(), i)).collect();
        let bad = |why: &str| Error::Model(format!("語彙が正しくありません({why})"));
        let bytes = (0..256)
            .map(|b| ids.get(&format!("<0x{b:02X}>")).copied().ok_or_else(|| bad("バイトの語がない")))
            .collect::<Result<_, _>>()?;
        let mut added: Vec<usize> =
            file.numbers("irodori-tts.tokenizer.added_ids")?.iter().map(|x| *x as usize).collect();
        if added.iter().any(|i| tokens.get(*i).is_none_or(String::is_empty)) || scores.len() > tokens.len() {
            return Err(bad("番号が範囲の外にある"));
        }
        added.sort_by_key(|i| std::cmp::Reverse(tokens[*i].len()));
        let number = |key: &str| Ok(file.number(&format!("irodori-tts.tokenizer.{key}"))? as usize);
        Ok(Tokenizer {
            longest: tokens.iter().map(String::len).max().unwrap_or(0),
            unknown_score: scores.iter().fold(0.0, |a: f64, b| a.min(*b)) - UNKNOWN_PENALTY,
            unknown: number("unknown_id")?,
            start: number("bos_id")?,
            tokens,
            ids,
            scores,
            added,
            bytes,
        })
    }

    pub fn token(&self, id: usize) -> &str {
        &self.tokens[id]
    }

    /// 先頭に、文の始まりの記号が付く。
    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut out = vec![self.start];
        let (mut plain, mut at) = (String::new(), 0);
        while let Some(c) = text[at..].chars().next() {
            if let Some(id) = self.added.iter().find(|i| text[at..].starts_with(&self.tokens[**i])) {
                self.encode_plain(&std::mem::take(&mut plain), &mut out);
                out.push(*id);
                at += self.tokens[*id].len();
            } else {
                plain.push(if c == ' ' { '▁' } else { c });
                at += c.len_utf8();
            }
        }
        self.encode_plain(&plain, &mut out);
        out
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<usize>) {
        let mut best: Vec<Option<Best>> = vec![None; text.len() + 1];
        let offer = |best: &mut Vec<Option<Best>>, end: usize, new: Best| {
            if best[end].is_none_or(|old| new.score > old.score) {
                best[end] = Some(new);
            }
        };
        for (from, c) in text.char_indices() {
            let here = best[from].map_or(0.0, |b| b.score);
            let mut covered = false;
            for (i, c) in text[from..].char_indices().take_while(|(i, _)| *i < self.longest) {
                let end = from + i + c.len_utf8();
                if let Some(id) = self.ids.get(&text[from..end]).filter(|id| **id < self.scores.len()) {
                    offer(&mut best, end, Best { id: *id, score: here + self.scores[*id], from });
                    covered |= i == 0;
                }
            }
            if !covered {
                let new = Best { id: self.unknown, score: here + self.unknown_score, from };
                offer(&mut best, from + c.len_utf8(), new);
            }
        }
        // 後ろからたどる。続く知らない文字は 1 つにまとめる
        let mut pieces: Vec<(std::ops::Range<usize>, usize)> = Vec::new();
        let mut end = text.len();
        while let Some(b) = best[end].filter(|_| end > 0) {
            match pieces.last_mut() {
                Some((range, id)) if *id == self.unknown && b.id == self.unknown => range.start = b.from,
                _ => pieces.push((b.from..end, b.id)),
            }
            end = b.from;
        }
        for (range, id) in pieces.into_iter().rev() {
            if id != self.unknown {
                out.push(id);
            } else if let Some(id) = self.ids.get(&text[range.clone()]) {
                out.push(*id);
            } else {
                out.extend(text[range].bytes().map(|b| self.bytes[usize::from(b)]));
            }
        }
    }
}
