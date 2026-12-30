//! モデルに渡す読み(レイヤー 1)。音素などの記号と、音素ごとの声の高さを並べたもの。

use crate::{Error, Utterance};

pub(crate) const BOS: &str = "<bos>";
pub(crate) const EOS: &str = "<eos>";
pub(crate) const SP: &str = "<sp>";
/// アクセントの山。この音のあとで声が下がる。
const FALL: usize = 3;

pub(crate) const VOWELS: [&str; 5] = ["a", "i", "u", "e", "o"];
const DEVOICED: [&str; 5] = ["A", "I", "U", "E", "O"];
const VOICELESS: [&str; 15] =
    ["k", "s", "t", "h", "p", "f", "sh", "ch", "ts", "ky", "hy", "py", "fy", "ty", "kw"];
const FRICATIVES: [&str; 6] = ["s", "sh", "h", "f", "hy", "fy"];

/// 記号の一覧。並び順がモデルに渡す番号になる。
pub(crate) const SYMBOLS: [&str; 53] = [
    "<pad>", BOS, EOS, SP, "<unk>", "_", "?", "!", "a", "i", "u", "e", "o", "A", "I", "U", "E", "O", "k",
    "g", "s", "z", "t", "d", "n", "h", "b", "p", "m", "y", "r", "w", "f", "j", "v", "N", "cl", "sh", "ch",
    "ts", "ky", "gy", "hy", "by", "py", "my", "ny", "ry", "fy", "ty", "dy", "kw", "gw",
];

pub(crate) fn id(symbol: &str) -> Option<usize> {
    SYMBOLS.iter().position(|s| *s == symbol)
}

/// 音素か。本家と同じく `<unk>` も含める。
pub(crate) fn is_phone(symbol: &str) -> bool {
    !["<pad>", BOS, EOS, SP, "_", "?", "!"].contains(&symbol)
}

impl Utterance {
    /// 記号と、記号ごとの声の高さ(1 低、2 高、3 高くてこのあと下がる、音素以外は 0)から作る。
    ///
    /// 「です」の「す」のような母音の無声化は、ここで付ける。
    pub fn new(symbols: &[&str], pitches: &[usize]) -> Result<Self, Error> {
        let wrong = |why: String| Err(Error::Input(why));
        if symbols.len() != pitches.len() {
            return wrong(format!("記号が {} 個、高さが {} 個あります", symbols.len(), pitches.len()));
        }
        if symbols.first() != Some(&BOS) || symbols.last() != Some(&EOS) {
            return wrong(format!("読みは {BOS} で始まり {EOS} で終わる必要があります"));
        }
        for (symbol, pitch) in symbols.iter().zip(pitches) {
            if id(symbol).is_none() || DEVOICED.contains(symbol) || ["<pad>", "<unk>"].contains(symbol) {
                return wrong(format!("{symbol} は読みに使えません"));
            }
            if *pitch > FALL || (*pitch > 0) != is_phone(symbol) {
                return wrong(format!("{symbol} の高さ {pitch} が正しくありません"));
            }
        }
        if !symbols.iter().any(|s| is_phone(s)) {
            return wrong("読む音がありません".into());
        }
        Ok(Utterance::from_symbols(&devoice(symbols, pitches), pitches.to_vec()))
    }

    /// `ko1 N2 ni2 chi2 wa2 _` のように、1 拍ごとに高さを付けて書いた読みから作る。
    ///
    /// 音素でない記号には高さを付けない。`<bos>` と `<eos>` は省ける。
    ///
    /// ```
    /// use rust_chibi_tts::Utterance;
    ///
    /// let short = Utterance::parse("ko1 N2 ni2 chi2 wa2 _")?;
    /// assert_eq!(short, Utterance::parse("<bos> ko1 N2 ni2 chi2 wa2 _ <eos>")?);
    /// # Ok::<(), rust_chibi_tts::Error>(())
    /// ```
    pub fn parse(text: &str) -> Result<Self, Error> {
        let mut words: Vec<&str> = text.split_whitespace().collect();
        if words.first() != Some(&BOS) {
            words.insert(0, BOS);
        }
        if words.last() != Some(&EOS) {
            words.push(EOS);
        }
        let (mut symbols, mut pitches) = (Vec::new(), Vec::new());
        for word in words {
            let mut mora = word.trim_end_matches(|c: char| c.is_ascii_digit());
            if mora.len() == word.len() {
                symbols.push(word);
                pitches.push(0);
                continue;
            }
            let unknown = || Error::Input(format!("{word} を読めません"));
            let pitch = word[mora.len()..].parse().map_err(|_| unknown())?;
            if mora.is_empty() {
                return Err(unknown());
            }
            while !mora.is_empty() {
                // ky のような 2 文字の音素を、k より先に探す
                let phones = SYMBOLS.iter().filter(|s| is_phone(s) && mora.starts_with(**s));
                let phone = phones.max_by_key(|s| s.len()).ok_or_else(unknown)?;
                symbols.push(phone);
                pitches.push(pitch);
                mora = &mora[phone.len()..];
            }
        }
        Utterance::new(&symbols, &pitches)
    }
}

/// 1 拍。
struct Mora<'a> {
    onset: Vec<&'a str>,
    /// 最後の音素の位置。
    end: usize,
    pitch: usize,
    /// 文や息の切れ目の直前か。
    last: bool,
}

fn moras<'a>(symbols: &[&'a str], pitches: &[usize]) -> Vec<Mora<'a>> {
    let mut moras: Vec<Mora> = Vec::new();
    let mut onset = Vec::new();
    for (i, &symbol) in symbols.iter().enumerate() {
        if ["_", "?", "!", EOS].contains(&symbol) {
            if let Some(mora) = moras.last_mut() {
                mora.last = true;
            }
        } else if VOWELS.contains(&symbol) || ["N", "cl"].contains(&symbol) {
            moras.push(Mora { onset: std::mem::take(&mut onset), end: i, pitch: pitches[i], last: false });
        } else if is_phone(symbol) {
            onset.push(symbol);
        }
    }
    moras
}

/// 無声子音にはさまれた「い」「う」などを無声化する。本家の規則 `devoice-v2`。
fn devoice<'a>(symbols: &[&'a str], pitches: &[usize]) -> Vec<&'a str> {
    let moras = moras(symbols, pitches);
    let voiceless = |mora: &Mora, at: usize| {
        let consonant = if at == 0 { mora.onset.first() } else { mora.onset.last() };
        consonant.is_some_and(|c| VOICELESS.contains(c))
    };
    let can_devoice = |k: usize| {
        let mora = &moras[k];
        if !["i", "u"].contains(&symbols[mora.end]) || !voiceless(mora, 1) {
            return false;
        }
        match moras.get(k + 1).filter(|_| !mora.last) {
            // 切れ目の前では「す」だけ
            None => mora.onset.last() == Some(&"s") && symbols[mora.end] == "u",
            Some(next) => mora.pitch != FALL && symbols[next.end] != "cl" && voiceless(next, 0),
        }
    };
    let mut out = symbols.to_vec();
    let mut k = 0;
    while k < moras.len() {
        if !can_devoice(k) {
            k += 1;
            continue;
        }
        // 2 拍続けて無声化できて、次が摩擦音なら、次のほうを無声化する
        let next = moras.get(k + 1).filter(|_| !moras[k].last);
        if next.is_some_and(|next| FRICATIVES.contains(&next.onset[0])) && can_devoice(k + 1) {
            k += 1;
        }
        let end = moras[k].end;
        out[end] = if symbols[end] == "i" { "I" } else { "U" };
        // 続けては無声化しないので、次の拍は飛ばす
        k += 2;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spoken(text: &str) -> String {
        let ids = Utterance::parse(text).unwrap().ids;
        ids[1..ids.len() - 1].iter().map(|id| SYMBOLS[*id]).collect::<Vec<_>>().join(" ")
    }

    #[test]
    fn splits_moras_into_phones() {
        let got = Utterance::parse("kyo3 cl1 to1 <sp> N1 ?").unwrap();
        let symbols: Vec<&str> = got.ids.iter().map(|id| SYMBOLS[*id]).collect();
        assert_eq!(symbols, ["<bos>", "ky", "o", "cl", "t", "o", "<sp>", "N", "?", "<eos>"]);
        assert_eq!(got.pitches, [0, 3, 3, 1, 1, 1, 0, 1, 0, 0]);
    }

    #[test]
    fn devoices_between_voiceless_consonants() {
        // あした、がくせい
        assert_eq!(spoken("a1 shi2 ta3"), "a sh I t a");
        assert_eq!(spoken("ga1 ku2 se2 i2"), "g a k U s e i");
        // アクセントの山、有声子音の前、促音の前は残す
        assert_eq!(spoken("shi3 ta1"), "sh i t a");
        assert_eq!(spoken("ku1 da2"), "k u d a");
        assert_eq!(spoken("shi1 cl2 ta2"), "sh i cl t a");
        // 切れ目の前では「す」だけ
        assert_eq!(spoken("de3 su1 _"), "d e s U _");
        assert_eq!(spoken("ma2 chi2 _ ka1"), "m a ch i _ k a");
        // 句の境目はまたぐ
        assert_eq!(spoken("shi2 <sp> ka1"), "sh I <sp> k a");
    }

    #[test]
    fn does_not_devoice_twice_in_a_row() {
        // 摩擦音の前では、2 つ目を無声化する
        assert_eq!(spoken("ki1 shi2 ka2"), "k i sh I k a");
        assert_eq!(spoken("shi1 ki2 ka2"), "sh I k i k a");
    }

    #[test]
    fn refuses_what_the_model_cannot_read() {
        for text in
            ["", "_", "ko", "ko0", "ko4", "xa1", "1", "<pad> a1", "A1", "_1 a1", "a99999999999999999999"]
        {
            assert!(matches!(Utterance::parse(text), Err(Error::Input(_))), "{text}");
        }
        assert!(Utterance::new(&["a"], &[1]).is_err());
        assert!(Utterance::new(&[BOS, "a", EOS], &[0, 1]).is_err());
    }
}
