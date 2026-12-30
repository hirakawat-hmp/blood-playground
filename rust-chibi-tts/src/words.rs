//! 英単語と単位を、読みのモデルに渡す前にカナに置き換える。

use std::collections::HashMap;

use crate::Error;
use crate::kana::is_readable;

/// 辞書ファイルの 1 行目。英単語だけの形式。
const HEADER: &str = "chibi-yomi-words 2";

/// 数字の直後にあるときだけ読み替える単位。
const UNITS: &str = "\
    ft:フィート yd:ヤード oz:オンス lb:ポンド lbs:ポンド kL:キロリットル ms:ミリ秒 sec:秒 min:分 mph:マイル毎時 \
    kV:キロボルト mA:ミリアンペア Wh:ワットアワー mAh:ミリアンペアアワー mH:ミリヘンリー kPa:キロパスカル \
    MPa:メガパスカル GPa:ギガパスカル atm:気圧 bar:バール kB:キロバイト bps:ビーピーエス kbps:キロビーピーエス \
    Mbps:メガビーピーエス Gbps:ギガビーピーエス kJ:キロジュール MJ:メガジュール cal:カロリー \
    eV:エレクトロンボルト keV:キロエレクトロンボルト MeV:メガエレクトロンボルト GeV:ギガエレクトロンボルト \
    TeV:テラエレクトロンボルト Da:ダルトン kDa:キロダルトン lx:ルクス lm:ルーメン px:ピクセル pt:ポイント \
    Gy:グレイ mGy:ミリグレイ Sv:シーベルト mSv:ミリシーベルト Bq:ベクレル kBq:キロベクレル kN:キロニュートン";

/// 英単語と熟語の読み。
#[derive(Default)]
pub struct Words {
    /// 小文字にした単語。熟語は空白 1 つで区切る。
    readings: HashMap<String, String>,
    /// 一番長い熟語の単語数。
    longest: usize,
}

impl Words {
    /// chibi-yomi の辞書ファイル(`words.tsv`)の中身から作る。
    pub fn parse(tsv: &str) -> Result<Self, Error> {
        let mut lines = tsv.lines();
        if lines.next() != Some(HEADER) {
            return Err(Error::Model(format!("辞書の 1 行目が {HEADER} ではありません")));
        }
        let mut words = Words::default();
        for (number, line) in (2..).zip(lines) {
            let entry = line.split_once('\t').filter(|(word, kana)| is_english(word) && is_readable(kana));
            let (word, kana) = entry.ok_or_else(|| {
                Error::Model(format!("辞書の {number} 行目が、英単語とカナの読みではありません"))
            })?;
            words.longest = words.longest.max(word.split(' ').count());
            words.readings.insert(word.to_ascii_lowercase(), kana.to_owned());
        }
        Ok(words)
    }

    /// NFKC の文に含まれる単位と英単語をカナにする。一番長い熟語を優先する。
    pub fn replace(&self, text: &str) -> String {
        let runs = ascii_runs(text);
        let mut out = String::with_capacity(text.len());
        let (mut done, mut next) = (0, 0);
        while next < runs.len() {
            let (start, end) = runs[next];
            if let Some((from, reading)) = unit(text, start, end) {
                out.push_str(&text[done..from.max(done)]);
                out.push_str(reading);
                (done, next) = (end, next + 1);
            } else if let Some((count, reading)) = self.phrase(text, &runs[next..]) {
                out.push_str(&text[done..start]);
                out.push_str(reading);
                (done, next) = (runs[next + count - 1].1, next + count);
            } else {
                next += 1;
            }
        }
        out.push_str(&text[done..]);
        out
    }

    /// `runs` の先頭から始まる一番長い熟語か単語の、単語数と読み。
    fn phrase(&self, text: &str, runs: &[(usize, usize)]) -> Option<(usize, &str)> {
        let joined =
            |pair: &[(usize, usize)]| text[pair[0].1..pair[1].0].bytes().all(|between| between == b' ');
        let joined = 1 + runs.windows(2).take_while(|pair| joined(pair)).count();
        (1..=joined.min(self.longest)).rev().find_map(|count| {
            let words: Vec<&str> = runs[..count].iter().map(|(start, end)| &text[*start..*end]).collect();
            self.readings.get(&words.join(" ").to_ascii_lowercase()).map(|kana| (count, kana.as_str()))
        })
    }
}

/// 4 文字以上の単語か、熟語。短い単語は、大文字と小文字で読みが変わることがあるので辞書に入れない。
fn is_english(word: &str) -> bool {
    let letters = |w: &str| !w.is_empty() && w.bytes().all(|b| b.is_ascii_alphabetic());
    word.split(' ').all(letters) && (word.contains(' ') || word.len() >= 4)
}

/// ASCII の文字だけでできた英単語の範囲。Zürich のような語は、まるごと除く。
fn ascii_runs(text: &str) -> Vec<(usize, usize)> {
    let latin = |c: char| {
        c.is_ascii_alphabetic()
            || matches!(c, 'À'..='Ö' | 'Ø'..='ö' | 'ø'..='ɏ' | 'Ḁ'..='ỿ' | '\u{300}'..='\u{36f}')
    };
    let mut runs = Vec::new();
    let mut at = 0;
    for run in text.split(|c| !latin(c)) {
        if !run.is_empty() && run.is_ascii() {
            runs.push((at, at + run.len()));
        }
        at += run.len();
        at += text[at..].chars().next().map_or(0, char::len_utf8);
    }
    runs
}

/// `text[start..end]` が数字の直後の単位なら、置き換えを始める位置(間の空白も除く)と読み。
fn unit(text: &str, start: usize, end: usize) -> Option<(usize, &'static str)> {
    let mut units = UNITS.split_whitespace().filter_map(|entry| entry.split_once(':'));
    let (_, reading) = units.find(|(unit, _)| *unit == &text[start..end])?;
    let digit = |at: usize| text.as_bytes().get(at).is_some_and(u8::is_ascii_digit);
    if digit(end) {
        None
    } else if start >= 1 && digit(start - 1) {
        Some((start, reading))
    } else if start >= 2 && text.as_bytes()[start - 1] == b' ' && digit(start - 2) {
        Some((start - 1, reading))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words() -> Words {
        let lines = "word\tワード\nrich\tリッチ\nthank\tサンク\nthank you\tサンキュー\nyou too\tユートゥー";
        Words::parse(&format!("{HEADER}\n{lines}\n")).unwrap()
    }

    #[test]
    fn replaces_whole_words_in_any_case() {
        assert_eq!(words().replace("Wordとkeyword、word2、WORD"), "ワードとkeyword、ワード2、ワード");
        assert_eq!(words().replace("Zürichのrich"), "Zürichのリッチ");
        assert_eq!(words().replace("rich\u{301} é"), "rich\u{301} é");
    }

    #[test]
    fn prefers_the_longest_phrase() {
        assert_eq!(words().replace("Thank  YOU tooと言う"), "サンキュー tooと言う");
        assert_eq!(words().replace("Thank, you too"), "サンク, ユートゥー");
    }

    #[test]
    fn units_need_a_number_before_them() {
        assert_eq!(words().replace("12kVと30 mphと3min"), "12キロボルトと30マイル毎時と3分");
        assert_eq!(words().replace("kV、12KV、5kV2、5  kV"), "kV、12KV、5kV2、5  kV");
    }

    #[test]
    fn broken_dictionaries_are_errors() {
        for tsv in ["", "word\tワード", "x\nword\tワード"] {
            assert!(Words::parse(tsv).is_err(), "{tsv}");
        }
        for line in ["word", "it\tイット", "word\tわーど", "word\tワード\tx", "a  b\tエー", "word\tーワ"]
        {
            assert!(Words::parse(&format!("{HEADER}\n{line}")).is_err(), "{line}");
        }
    }
}
