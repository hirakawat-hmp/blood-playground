//! 読みのモデル chibi-yomi。文の文字から、カナの読みとアクセントを決める。

use std::collections::HashMap;

use unicode_normalization::UnicodeNormalization;

use crate::kana::{Accent, Reading, split_moras};
use crate::load::Loader;
use crate::matrix::{Packed, Precision};
use crate::nn::{Layer, LayerNorm, Linear, add};
use crate::text::SP;
use crate::words::{Words, take_accents, take_kana};
use crate::{Error, gguf::Gguf};

impl Loader<'_> {
    /// `decoder` なら、文字を見る attention もある層。
    fn layers(
        &self,
        name: &str,
        count: &str,
        ff: &str,
        d: usize,
        decoder: bool,
    ) -> Result<Vec<Layer>, Error> {
        let int = |name: &str| self.file.u32(&format!("chibi-yomi.{name}")).map(|v| v as usize);
        let (count, ff, heads) = (int(count)?, int(ff)?, int("heads")?);
        if ff == 0 || heads == 0 || !d.is_multiple_of(heads) {
            return Err(Error::Model("設定の値が正しくありません".into()));
        }
        let layer = |k| {
            let at = format!("{name}.layers.{k}");
            let attention = |name: &str| {
                let parts = ["in_proj_weight", "in_proj_bias", "out_proj"];
                self.attention(parts.map(|part| format!("{at}.{name}.{part}")), d, heads)
            };
            let cross =
                decoder.then(|| Ok((self.norm(&format!("{at}.norm2"), d)?, attention("multihead_attn")?)));
            Ok(Layer {
                norm1: self.norm(&format!("{at}.norm1"), d)?,
                attention: attention("self_attn")?,
                cross: cross.transpose()?,
                norm2: self.norm(&format!("{at}.{}", if decoder { "norm3" } else { "norm2" }), d)?,
                expand: self.linear(&format!("{at}.linear1"), d, ff)?,
                project: self.linear(&format!("{at}.linear2"), ff, d)?,
            })
        };
        (0..count).map(layer).collect()
    }
}

pub struct Reader {
    /// 読みを登録した単語。はじめは空で、英単語の辞書は [`Words::parse`] で読む。
    pub words: Words,
    /// 特徴の幅。
    d: usize,
    /// 文字の番号。
    chars: HashMap<String, usize>,
    /// 文字の特徴は `emb` 個の細い形で入っている。使う文字の分だけ、`widen` で `d` 個に広げる。
    emb: usize,
    char_embed: Vec<f32>,
    widen: Packed,
    char_positions: Vec<f32>,
    encoder: Vec<Layer>,
    expand: Linear,
    /// 1 文字に割り当てる、カナの枠ごとの特徴。
    slots: Vec<f32>,
    slot_encoder: Vec<Layer>,
    norm: LayerNorm,
    out: Linear,
    /// 出力の番号ごとのカナ。0 番は「なし」。
    kana: Vec<String>,
    /// 拍の番号。
    moras: HashMap<String, usize>,
    mora_embed: Vec<f32>,
    mora_positions: Vec<f32>,
    decoder: Vec<Layer>,
    accent_norm: LayerNorm,
    fall: Linear,
    boundary: Linear,
    boundaries: Vec<Option<&'static str>>,
    long: Linear,
}

impl Reader {
    /// chibi-runtime 用に公開されている chibi-yomi の GGUF ファイル(レイアウト 2)の中身から作る。
    pub fn new(file: &[u8], precision: Precision) -> Result<Self, Error> {
        let g = Gguf::read(file)?;
        g.require_model("chibi-yomi")?;
        g.require("chibi-yomi.layout", "ja-l1-1")?;
        g.require("chibi-yomi.activation", "relu")?;
        let wrong = || Error::Model("設定の値が正しくありません".into());
        let int = |name: &str| g.u32(&format!("chibi-yomi.{name}")).map(|v| v as usize);
        let strings = |name: &str| g.strings(&format!("chibi-yomi.{name}"));
        let (d, emb, slots) = (int("d")?, int("emb")?, int("k")?);
        let (chars, kana, moras) = (strings("chars")?, strings("tokens")?, strings("moras")?);
        let boundary = |mark: &String| match mark.as_str() {
            "" => Ok(None),
            "/" => Ok(Some(SP)),
            "_" => Ok(Some("_")),
            _ => Err(wrong()),
        };
        let boundaries = strings("boundaries")?.iter().map(boundary).collect::<Result<Vec<_>, _>>()?;
        let known = |list: &[String]| list.iter().any(|s| s == UNKNOWN);
        if [d, emb, slots, kana.len(), boundaries.len()].contains(&0) || !known(&chars) || !known(&moras) {
            return Err(wrong());
        }

        let load = Loader { file: &g, precision };
        let widen = load.table("embed.1", d, emb)?;
        let widen = Packed::new(emb, d, Precision::Exact, |o, column| {
            column.copy_from_slice(&widen[o * emb..][..emb]);
        });
        let numbered = |list: Vec<String>| list.into_iter().enumerate().map(|(i, s)| (s, i)).collect();
        Ok(Reader {
            d,
            emb,
            words: Words::default(),
            char_embed: load.table("embed.0", chars.len(), emb)?,
            widen,
            char_positions: load.table("pos", int("max_chars")?, d)?,
            encoder: load.layers("encoder", "layers", "ff", d, false)?,
            expand: load.linear("expand", d, slots * d)?,
            slots: load.table("slot", slots, d)?,
            slot_encoder: load.layers("slot_encoder", "slot_layers", "ff", d, false)?,
            norm: load.norm("norm", d)?,
            out: load.linear("out", d, kana.len())?,
            kana,
            mora_embed: load.table("accent.embed", moras.len(), d)?,
            mora_positions: load.table("accent.pos", int("accent_max_moras")?, d)?,
            decoder: load.layers("accent.decoder", "accent_layers", "accent_ff", d, true)?,
            accent_norm: load.norm("accent.norm", d)?,
            fall: load.linear("accent.fall", d, 2)?,
            boundary: load.linear("accent.boundary", d, boundaries.len())?,
            boundaries,
            long: load.linear("accent.long", d, 2)?,
            chars: numbered(chars),
            moras: numbered(moras),
        })
    }

    /// 1 文を読む。読める音がなければ `None` を返す。`given` は、この文だけで先に使う単語。
    pub fn read(&self, sentence: &str, given: &Words) -> Result<Option<Reading>, Error> {
        let text: String = sentence.nfkc().collect();
        let (text, spans) = self.words.find(text.trim(), given);
        let chars: Vec<&str> = text.split("").filter(|c| !c.is_empty()).collect();
        if chars.is_empty() {
            return Ok(None);
        }
        if chars.len() * self.d > self.char_positions.len() {
            return Err(Error::TooLong);
        }
        let mut x = vec![0f32; chars.len() * self.d];
        self.widen.multiply(&features(&chars, &self.chars, &self.char_embed, self.emb), &mut x);
        add(&mut x, &self.char_positions);
        for layer in &self.encoder {
            layer.apply(&mut x, &[]);
        }
        let (kana, places) = take_kana(&self.kana(&x, chars.len()), &spans);
        let moras = split_moras(&kana);
        if moras.is_empty() {
            return Ok(None);
        }
        let mut accents = self.accents(&moras, &x)?;
        take_accents(&moras, &spans, &places, &mut accents);
        Ok(Reading::new(text, &moras, &accents))
    }

    /// 文字ごとの枠に入るカナと、その文字の位置。続けて同じものは 1 つにまとめる(CTC)。
    fn kana(&self, chars: &[f32], count: usize) -> Vec<(&str, usize)> {
        let rows = count * self.slots.len() / self.d;
        let mut x = self.expand.apply(chars, count);
        for slots in x.chunks_exact_mut(self.slots.len()) {
            add(slots, &self.slots);
        }
        for layer in &self.slot_encoder {
            layer.apply(&mut x, &[]);
        }
        self.norm.apply(&mut x);
        let mut best: Vec<_> = choose(&self.out, &x, rows).into_iter().zip(0..).collect();
        best.dedup_by_key(|(kana, _)| *kana);
        let slots = self.slots.len() / self.d;
        let kana = best
            .iter()
            .filter(|(kana, _)| *kana != 0)
            .map(|(kana, at)| (self.kana[*kana].as_str(), at / slots));
        // 出力には印もあるが、印は accents が決める
        kana.filter(|(kana, _)| !kana.contains(['\'', '/', '_', '？'])).collect()
    }

    fn accents(&self, moras: &[&str], chars: &[f32]) -> Result<Vec<Accent>, Error> {
        if moras.len() * self.d > self.mora_positions.len() {
            return Err(Error::TooLong);
        }
        let mut x = features(moras, &self.moras, &self.mora_embed, self.d);
        add(&mut x, &self.mora_positions);
        for layer in &self.decoder {
            layer.apply(&mut x, chars);
        }
        self.accent_norm.apply(&mut x);
        let choose = |head| choose(head, &x, moras.len()).into_iter();
        let answers = choose(&self.fall).zip(choose(&self.boundary)).zip(choose(&self.long));
        Ok(answers
            .map(|((fall, boundary), long)| Accent {
                fall: fall == 1,
                boundary: self.boundaries[boundary],
                long: long == 1,
            })
            .collect())
    }
}

/// 表にない文字や拍の代わり。
const UNKNOWN: &str = "<unk>";

/// 文字や拍ごとの、`table` の行を並べたもの。
fn features(items: &[&str], numbers: &HashMap<String, usize>, table: &[f32], width: usize) -> Vec<f32> {
    let row = |item: &&str| &table[numbers.get(*item).unwrap_or(&numbers[UNKNOWN]) * width..][..width];
    items.iter().flat_map(row).copied().collect()
}

/// 行ごとに、一番大きい出力の番号。
fn choose(head: &Linear, x: &[f32], rows: usize) -> Vec<usize> {
    let outputs = head.bias.len();
    let scores = head.apply(x, rows);
    let best = |row: &[f32]| (1..outputs).fold(0, |best, i| if row[i] > row[best] { i } else { best });
    scores.chunks_exact(outputs).map(best).collect()
}
