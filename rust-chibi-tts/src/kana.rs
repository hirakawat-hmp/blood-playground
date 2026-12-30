//! カナの読みを、声のモデルに渡す読み(レイヤー 1)にする。

use std::collections::HashMap;
use std::sync::LazyLock;

use unicode_normalization::UnicodeNormalization;

use crate::text::{BOS, EOS, SP, VOWELS};
use crate::{Error, Utterance};

const KANA: &str = "\
    ア:a イ:i ウ:u エ:e オ:o カ:k,a キ:k,i ク:k,u ケ:k,e コ:k,o ガ:g,a ギ:g,i グ:g,u ゲ:g,e ゴ:g,o \
    サ:s,a シ:sh,i ス:s,u セ:s,e ソ:s,o ザ:z,a ジ:j,i ズ:z,u ゼ:z,e ゾ:z,o \
    タ:t,a チ:ch,i ツ:ts,u テ:t,e ト:t,o ダ:d,a ヂ:j,i ヅ:z,u デ:d,e ド:d,o \
    ナ:n,a ニ:n,i ヌ:n,u ネ:n,e ノ:n,o ハ:h,a ヒ:h,i フ:f,u ヘ:h,e ホ:h,o \
    バ:b,a ビ:b,i ブ:b,u ベ:b,e ボ:b,o パ:p,a ピ:p,i プ:p,u ペ:p,e ポ:p,o \
    マ:m,a ミ:m,i ム:m,u メ:m,e モ:m,o ヤ:y,a ユ:y,u ヨ:y,o ラ:r,a リ:r,i ル:r,u レ:r,e ロ:r,o \
    ワ:w,a ヰ:i ヱ:e ヲ:o ン:N ッ:cl ヴ:v,u ヷ:v,a ヸ:v,i ヹ:v,e ヺ:v,o \
    ァ:a ィ:i ゥ:u ェ:e ォ:o ャ:y,a ュ:y,u ョ:y,o ヮ:w,a \
    キャ:ky,a キュ:ky,u キョ:ky,o キェ:ky,e ギャ:gy,a ギュ:gy,u ギョ:gy,o ギェ:gy,e \
    シャ:sh,a シュ:sh,u ショ:sh,o シェ:sh,e ジャ:j,a ジュ:j,u ジョ:j,o ジェ:j,e \
    チャ:ch,a チュ:ch,u チョ:ch,o チェ:ch,e ヂャ:j,a ヂュ:j,u ヂョ:j,o ヂェ:j,e \
    ニャ:ny,a ニュ:ny,u ニョ:ny,o ニェ:ny,e ヒャ:hy,a ヒュ:hy,u ヒョ:hy,o ヒェ:hy,e \
    ビャ:by,a ビュ:by,u ビョ:by,o ビェ:by,e ピャ:py,a ピュ:py,u ピョ:py,o ピェ:py,e \
    ミャ:my,a ミュ:my,u ミョ:my,o ミェ:my,e リャ:ry,a リュ:ry,u リョ:ry,o リェ:ry,e \
    ファ:f,a フィ:f,i フェ:f,e フォ:f,o フュ:fy,u フャ:fy,a フョ:fy,o \
    ティ:t,i ディ:d,i トゥ:t,u ドゥ:d,u テュ:ty,u デュ:dy,u テャ:ty,a テョ:ty,o デャ:dy,a デョ:dy,o \
    ウィ:w,i ウェ:w,e ウォ:w,o ヴァ:v,a ヴィ:v,i ヴェ:v,e ヴォ:v,o ツァ:ts,a ツィ:ts,i ツェ:ts,e ツォ:ts,o \
    スィ:s,i ズィ:z,i イェ:y,e クァ:kw,a クィ:kw,i クェ:kw,e クォ:kw,o クヮ:kw,a \
    グァ:gw,a グィ:gw,i グェ:gw,e グォ:gw,o グヮ:gw,a";

/// カナ 1 拍の音素。ー は前の拍で決まるので、ここにはない。
fn phones(mora: &str) -> Option<Vec<&'static str>> {
    static TABLE: LazyLock<HashMap<&str, &str>> =
        LazyLock::new(|| KANA.split_whitespace().filter_map(|entry| entry.split_once(':')).collect());
    TABLE.get(mora).map(|phones| phones.split(',').collect())
}

/// カナを拍に分ける。ー、ッ、ンも 1 拍になる。
pub fn split_moras(kana: &str) -> Vec<&str> {
    let mut moras = Vec::new();
    let mut rest = kana;
    while let Some(first) = rest.chars().next() {
        let one = first.len_utf8();
        let two = rest[one..].chars().next().map_or(one, |second| one + second.len_utf8());
        let end = if two > one && phones(&rest[..two]).is_some() { two } else { one };
        moras.push(&rest[..end]);
        rest = &rest[end..];
    }
    moras
}

/// アクセント句 1 つ分の音素。ー は前の母音(ンー はン)を繰り返す。
pub fn spoken_moras(moras: &[&str]) -> Option<Vec<Vec<&'static str>>> {
    let mut spoken: Vec<Vec<&'static str>> = Vec::new();
    for mora in moras {
        let mora = if *mora != "ー" {
            phones(mora)?
        } else if spoken.last().is_some_and(|last| last == &["N"]) {
            vec!["N"]
        } else {
            vec![*spoken.iter().rev().flat_map(|m| m.iter().rev()).find(|p| VOWELS.contains(p))?]
        };
        spoken.push(mora);
    }
    Some(spoken)
}

/// 読みのモデルが拍ごとに出す答え。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Accent {
    /// このあとで声が下がるか。
    pub fall: bool,
    /// このあとに入れる境目の記号。
    pub boundary: Option<&'static str>,
    /// 前の母音を伸ばした音として読むか(コウ を コー と読むなど)。
    pub long: bool,
}

/// 拍とその答えを、声のモデルの記号と高さにする。読める音がなければ `None`。
///
/// `text` は読んだ文で、最後の記号から文末の種類を決める。
pub fn layer1(text: &str, moras: &[&str], accents: &[Accent]) -> Option<(Vec<&'static str>, Vec<usize>)> {
    assert_eq!(moras.len(), accents.len());
    let (mut symbols, mut pitches) = (vec![BOS], vec![0]);
    let mut previous_vowel = None;
    let mut first = 0;
    while first < moras.len() {
        let phrase = accents[first..].iter().position(|a| a.boundary.is_some());
        let end = phrase.map_or(moras.len(), |at| first + at + 1);
        let accents = &accents[first..end];
        let spoken = spoken_moras(&moras[first..end])?;
        let nucleus = accents.iter().position(|a| a.fall);
        for (j, (mut mora, accent)) in spoken.into_iter().zip(accents).enumerate() {
            let lengthened = match (previous_vowel, mora.as_slice()) {
                (Some("o"), ["u"]) => Some("o"),
                (Some("e"), ["i"]) => Some("e"),
                _ => None,
            };
            if let Some(vowel) = lengthened.filter(|_| accent.long) {
                mora = vec![vowel];
            }
            previous_vowel = mora.last().copied().filter(|p| VOWELS.contains(p));
            // 東京式のアクセント。最初の拍は低く、2 拍目から下がるところまで高い。最初の拍で下がるときだけ、最初が高い
            let pitch = match nucleus {
                // 句の最後の拍で下がるときは、その前に下がっていても 3 になる
                _ if j + 1 == accents.len() && accent.fall => 3,
                Some(at) if at == j => 3,
                Some(at) if j > at => 1,
                _ if j == 0 => 1,
                _ => 2,
            };
            pitches.extend(std::iter::repeat_n(pitch, mora.len()));
            symbols.extend(mora);
        }
        // 文の最後の境目は、文末の記号に任せる
        symbols.extend(accents[accents.len() - 1].boundary.filter(|_| end < moras.len()));
        pitches.resize(symbols.len(), 0);
        first = end;
    }
    if symbols.len() == 1 {
        return None;
    }
    let ending = text.trim_end().rsplit(|c: char| c.is_alphanumeric() || c == '_').next().unwrap_or_default();
    let mark = ["?", "!"].into_iter().find(|mark| ending.contains(mark));
    let mark = mark.or((!ending.trim().is_empty()).then_some("_"));
    symbols.extend(mark);
    symbols.push(EOS);
    pitches.resize(symbols.len(), 0);
    Some((symbols, pitches))
}

/// 1 文の読み。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Reading {
    /// 読んだ文。英単語と単位はカナになっている。
    pub text: String,
    /// 印の付いた読み。`'` の前の拍のあとで声が下がり、`/` はアクセント句の境目、`_` は間。
    pub tokens: String,
    /// 印のない読み。
    pub kana: String,
    /// 拍ごとに、前の母音を伸ばした音として読むか。
    pub long: Vec<bool>,
    /// 声のモデルに渡す記号。無声化する前のもの。
    pub symbols: Vec<&'static str>,
    /// 記号ごとの声の高さ。
    pub pitches: Vec<usize>,
}

impl Reading {
    /// 読める音がなければ `None`。
    pub(crate) fn new(text: String, moras: &[&str], accents: &[Accent]) -> Option<Self> {
        let (symbols, pitches) = layer1(&text, moras, accents)?;
        let mut tokens = String::new();
        for (j, (mora, accent)) in moras.iter().zip(accents).enumerate() {
            tokens.push_str(mora);
            tokens.push_str(if accent.fall { "'" } else { "" });
            if let Some(boundary) = accent.boundary.filter(|_| j + 1 < moras.len()) {
                tokens.push_str(if boundary == SP { "/" } else { boundary });
            }
        }
        let long = accents.iter().map(|a| a.long).collect();
        Some(Reading { text, tokens, kana: moras.concat(), long, symbols, pitches })
    }

    /// `ハ'シヲ/モ'ッテ_ハシ'ヲ/ワタル` のように、カナと印で書いた読みから作る。ひらがなでもよい。
    ///
    /// `'` がない句は平板になる。`long` は拍ごとに伸ばすかどうかで、空ならどれも伸ばさない。
    /// 文末の種類(。？！)は `text` の最後の記号で決める。
    ///
    /// ```
    /// use rust_chibi_tts::{Reading, Utterance};
    ///
    /// let reading = Reading::from_kana("コンニチワ", &[], "こんにちは。")?;
    /// assert_eq!(reading.utterance(), Utterance::parse("ko1 N2 ni2 chi2 wa2 _")?);
    /// # Ok::<(), rust_chibi_tts::Error>(())
    /// ```
    pub fn from_kana(reading: &str, long: &[bool], text: &str) -> Result<Self, Error> {
        let katakana = |c| match c {
            'ぁ'..='ゖ' => char::from_u32(c as u32 + 0x60).expect("カタカナの範囲"),
            _ => c,
        };
        let reading: String = reading.chars().map(katakana).collect();
        let (mut kana, mut accents) = (String::new(), Vec::<Accent>::new());
        for phrase in reading.split_inclusive(['/', '_']) {
            let body = phrase.trim_end_matches(['/', '_']);
            let plain = body.replace('\'', "");
            if plain.is_empty() {
                continue;
            }
            let first = accents.len();
            let none = Accent { fall: false, boundary: None, long: false };
            accents.resize(first + split_moras(&plain).len(), none);
            for (at, _) in body.match_indices('\'') {
                let before = split_moras(&body[..at].replace('\'', "")).len();
                // 先頭の ' は、下がらない印
                if before > 0 {
                    accents[first + before - 1].fall = true;
                }
            }
            let boundary =
                if phrase.ends_with('/') { Some(SP) } else { phrase.ends_with('_').then_some("_") };
            accents.last_mut().expect("1 拍はある").boundary = boundary;
            kana.push_str(&plain);
        }
        let moras = split_moras(&kana);
        if moras.len() != accents.len() || !(long.is_empty() || long.len() == moras.len()) {
            return Err(Error::Input(format!("{reading} の拍の数が合いません")));
        }
        for (accent, long) in accents.iter_mut().zip(long) {
            accent.long = *long;
        }
        Reading::new(text.trim().nfkc().collect(), &moras, &accents)
            .ok_or_else(|| Error::Input(format!("{reading} はカナの読みとして読めません")))
    }

    /// 声のモデルに渡す形にする。
    pub fn utterance(&self) -> Utterance {
        Utterance::new(&self.symbols, &self.pitches).expect("カナの表には、読みに使える記号だけがある")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `:` の付いた拍は伸ばす。
    fn assert_reads(text: &str, marked: &str, want: &str) {
        let plain = marked.replace(':', "");
        let moras = marked.replace(['\'', '/', '_'], "");
        let long: Vec<bool> = split_moras(&moras)
            .iter()
            .enumerate()
            .filter(|(_, mora)| **mora != ":")
            .map(|(j, _)| split_moras(&moras).get(j + 1) == Some(&":"))
            .collect();
        let reading = Reading::from_kana(&plain, &long, text).unwrap();
        assert_eq!(reading.utterance(), Utterance::parse(want).unwrap(), "{marked}");
        assert_eq!(reading.tokens, plain);
    }

    #[test]
    fn every_entry_of_the_table_is_one_mora() {
        for entry in KANA.split_whitespace() {
            let (kana, _) = entry.split_once(':').unwrap();
            assert_eq!(split_moras(kana), [kana]);
        }
        assert_eq!(split_moras("キョーッァン"), ["キョ", "ー", "ッ", "ァ", "ン"]);
    }

    #[test]
    fn pitch_follows_the_accent() {
        assert_reads("今日は", "キョ'ウワ", "kyo3 u1 wa1");
        assert_reads("心が", "ココ'ロガ", "ko1 ko3 ro1 ga1");
        assert_reads("桜が。", "サクラガ", "sa1 ku2 ra2 ga2 _");
        // 句の最後で下がるときと、次の句
        assert_reads("花/が", "ハナ'/ガ'", "ha1 na3 <sp> ga3");
        assert_reads("晴れのち", "ハ'レノチ'", "ha3 re1 no1 chi3");
        assert_reads("はい、え?」", "ハ'イ_エ", "ha3 i1 _ e1 ?");
    }

    #[test]
    fn long_vowels() {
        assert_reads("高校!", "コウ:コウ", "ko1 o2 ko2 u2 !");
        assert_reads("時計", "トケイ:", "to1 ke2 e2");
        assert_reads("ンー", "アンーー", "a1 N2 N2 N2");
        assert_reads("カー", "カッー", "ka1 cl2 a2");
        // o の後の i などは伸ばさない
        assert_reads("甥", "オイ:", "o1 i2");
    }

    #[test]
    fn marks_and_hiragana() {
        let read = |kana| Reading::from_kana(kana, &[], "").unwrap().utterance();
        assert_eq!(read("は'しを/わたる_"), read("ハ'シヲ/ワタル"));
        assert_eq!(read("'サクラ"), read("サクラ"));
        for wrong in ["", "'", "ー", "漢字", "ア/ー"] {
            assert!(Reading::from_kana(wrong, &[], "").is_err(), "{wrong}");
        }
        assert!(Reading::from_kana("アイ", &[true], "").is_err());
    }
}
