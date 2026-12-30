//! 読みを登録した単語。英単語と単位は、読みのモデルに渡す前にカナに置き換える。
//! ほかの単語は書いてあるとおりに渡し、モデルが出したカナを登録した読みに差し替える。

use std::collections::HashMap;

use unicode_normalization::UnicodeNormalization;

use crate::Error;
use crate::kana::{Accent, split_moras, spoken_moras};
use crate::text::SP;

/// 辞書ファイルの 1 行目。英単語だけでアクセントのない形式と、どんな単語でも書ける形式。
const ENGLISH: &str = "chibi-yomi-words 2";
const DICTIONARY: &str = "chibi-yomi-words 3";
/// 前のカナと合わせて 1 拍になる文字。
const SMALL: &str = "ァィゥェォャュョヮ";

/// 数字の直後にあるときだけ読み替える単位。
const UNITS: &str = "\
    ft:フィート yd:ヤード oz:オンス lb:ポンド lbs:ポンド kL:キロリットル ms:ミリ秒 sec:秒 min:分 mph:マイル毎時 \
    kV:キロボルト mA:ミリアンペア Wh:ワットアワー mAh:ミリアンペアアワー mH:ミリヘンリー kPa:キロパスカル \
    MPa:メガパスカル GPa:ギガパスカル atm:気圧 bar:バール kB:キロバイト bps:ビーピーエス kbps:キロビーピーエス \
    Mbps:メガビーピーエス Gbps:ギガビーピーエス kJ:キロジュール MJ:メガジュール cal:カロリー \
    eV:エレクトロンボルト keV:キロエレクトロンボルト MeV:メガエレクトロンボルト GeV:ギガエレクトロンボルト \
    TeV:テラエレクトロンボルト Da:ダルトン kDa:キロダルトン lx:ルクス lm:ルーメン px:ピクセル pt:ポイント \
    Gy:グレイ mGy:ミリグレイ Sv:シーベルト mSv:ミリシーベルト Bq:ベクレル kBq:キロベクレル kN:キロニュートン";

/// 単語と読みの辞書。
///
/// 読みはカタカナで、長い音は ー で書く。`'` は声が下がる拍の後に付ける(`フカ'ツ`)。単語の後で下がるなら `サクラ'`、
/// 下がらないなら `'サクラ` と書く。`'` がなければ、アクセントはモデルが決める。
///
/// 文のどこにあっても、一番長い単語を使う。4 文字以上の英単語と熟語は、大文字と小文字を区別しない。
#[derive(Clone, Debug, Default)]
pub struct Words {
    /// 小文字にした英単語と熟語。熟語は空白 1 つで区切る。
    english: HashMap<String, String>,
    /// ほかの単語。
    others: HashMap<String, String>,
    /// 一番長い熟語の単語数。
    longest_phrase: usize,
    /// `others` で一番長い単語の文字数。
    longest: usize,
}

/// 読みのモデルが読む文の `start..end` 文字目にある単語。
#[derive(Clone, Debug, PartialEq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
    pub kana: String,
    /// 声が下がるまでの拍数。0 なら下がらない。`None` ならモデルが決める。
    pub accent: Option<usize>,
}

impl Words {
    /// chibi-yomi の辞書ファイルの中身から作る。1 行目は `chibi-yomi-words 3` で、2 行目からは単語、タブ、読み。
    /// 1 行目が `chibi-yomi-words 2` なら、アクセントのない英単語だけが書ける。
    pub fn parse(tsv: &str) -> Result<Self, Error> {
        let mut lines = tsv.lines();
        let header = lines.next().unwrap_or_default();
        if ![ENGLISH, DICTIONARY].contains(&header) {
            return Err(Error::Words(format!("1 行目が {ENGLISH} か {DICTIONARY} ではありません")));
        }
        let mut words = Words::default();
        for (number, line) in (2..).zip(lines) {
            let wrong = |why: String| Error::Words(format!("{number} 行目: {why}"));
            let (word, reading) =
                line.split_once('\t').ok_or_else(|| wrong("単語、タブ、読みの形ではありません".into()))?;
            if header == ENGLISH && (!is_english(word) || reading.contains('\'')) {
                return Err(wrong(format!("{ENGLISH} に書けるのは、アクセントのない英単語だけです")));
            }
            words.add(word, reading).map_err(|e| wrong(e.to_string()))?;
        }
        Ok(words)
    }

    /// 単語を 1 つ加える。同じ単語があれば、読みを置き換える。
    pub fn add(&mut self, word: &str, reading: &str) -> Result<(), Error> {
        let (word, reading): (String, String) = (word.nfkc().collect(), reading.nfkc().collect());
        if word.is_empty() || word != word.trim() || word.contains(['\t', '\r', '\n']) {
            return Err(Error::Words(format!("{word:?} は単語として登録できません")));
        }
        // 小さいカナで始まると、単語の前の拍とくっつく
        if kana_and_accent(&reading).is_none() || reading.starts_with(|c| SMALL.contains(c)) {
            return Err(Error::Words(format!(
                "{word} の読み {reading} が、カタカナと 1 つまでの ' ではありません"
            )));
        }
        if is_english(&word) {
            self.longest_phrase = self.longest_phrase.max(word.split(' ').count());
            self.english.insert(word.to_ascii_lowercase(), reading);
        } else {
            self.longest = self.longest.max(word.chars().count());
            self.others.insert(word, reading);
        }
        Ok(())
    }

    /// ほかの辞書の単語を加える。同じ単語は `other` の読みになる。
    pub fn extend(&mut self, other: Words) {
        self.longest_phrase = self.longest_phrase.max(other.longest_phrase);
        self.longest = self.longest.max(other.longest);
        self.english.extend(other.english);
        self.others.extend(other.others);
    }

    /// NFKC の文を、読みのモデルが読む文と、そこにある単語にする。同じ単語は `given` の読みを先に使う。
    pub fn find(&self, text: &str, given: &Words) -> (String, Vec<Span>) {
        let layers = [given, self];
        let runs = ascii_runs(text);
        let (mut out, mut spans) = (String::with_capacity(text.len()), Vec::new());
        let mut done = 0;
        for (at, _) in text.char_indices() {
            if at < done {
                continue;
            }
            // 単位と英単語は、英字の並びの先頭だけで探す
            let run = runs.binary_search_by_key(&at, |run| run.0).ok();
            let unit = run.and_then(|run| unit(text, at, runs[run].1).map(|found| (runs[run].1, found)));
            let english =
                run.filter(|_| unit.is_none()).and_then(|run| english_at(&layers, text, &runs[run..]));
            let replaced = unit.map(|(end, _)| end).or(english.map(|(end, _)| end));
            let other = other_at(&layers, text, at).filter(|(end, _)| replaced.is_none_or(|r| *end >= r));

            let checked = |reading| kana_and_accent(reading).expect("登録するときに確かめてある");
            let (start, end, (kana, accent)) = match (other, unit, english) {
                (Some((end, reading)), ..) => (at, end, checked(reading)),
                (_, Some((end, (start, reading))), _) => (start, end, (reading.to_owned(), None)),
                (.., Some((end, reading))) => (at, end, checked(reading)),
                _ => continue,
            };
            out.push_str(&text[done..start]);
            let first = out.chars().count();
            out.push_str(if other.is_some() { &text[start..end] } else { &kana });
            if other.is_some() || accent.is_some() {
                spans.push(Span { start: first, end: out.chars().count(), kana, accent });
            }
            done = end;
        }
        out.push_str(&text[done..]);
        (out, spans)
    }
}

/// 読みを、カナと、声が下がるまでの拍数に分ける。書き方が正しくなければ `None`。
fn kana_and_accent(reading: &str) -> Option<(String, Option<usize>)> {
    let (before, after) = reading.split_once('\'').unwrap_or((reading, ""));
    let kana = format!("{before}{after}");
    let moras = split_moras(&kana);
    if moras.is_empty() || spoken_moras(&moras).is_none() {
        return None;
    }
    let accent = split_moras(before).len();
    // 1 拍の途中に ' がある(キ'ャ)
    if accent + split_moras(after).len() != moras.len() {
        return None;
    }
    Some((kana, reading.contains('\'').then_some(accent)))
}

/// `runs` の先頭から始まる一番長い熟語か英単語の、終わりの位置と読み。
fn english_at<'a>(layers: &[&'a Words], text: &str, runs: &[(usize, usize)]) -> Option<(usize, &'a str)> {
    let joined = |pair: &[(usize, usize)]| text[pair[0].1..pair[1].0].bytes().all(|between| between == b' ');
    let joined = 1 + runs.windows(2).take_while(|pair| joined(pair)).count();
    let longest = layers.iter().map(|words| words.longest_phrase).max().unwrap_or(0);
    (1..=joined.min(longest)).rev().find_map(|count| {
        let words: Vec<&str> = runs[..count].iter().map(|(start, end)| &text[*start..*end]).collect();
        let key = words.join(" ").to_ascii_lowercase();
        layers.iter().find_map(|words| words.english.get(&key)).map(|reading| (runs[count - 1].1, &**reading))
    })
}

/// `text[start..]` の先頭にある、英単語ではない一番長い単語の、終わりの位置と読み。
/// 英字か数字で始まる、または終わる単語は、ほかの英数字の隣では使わない(GPTs の GPT、13月 の 3月)。
fn other_at<'a>(layers: &[&'a Words], text: &str, start: usize) -> Option<(usize, &'a str)> {
    let inside = |at: usize| {
        let (before, after) = (text[..at].chars().next_back(), text[at..].chars().next());
        [before, after].iter().all(|c| c.is_some_and(|c| is_latin(c) || c.is_ascii_digit()))
    };
    let longest = layers.iter().map(|words| words.longest).max().unwrap_or(0);
    if longest == 0 || inside(start) {
        return None;
    }
    let ends: Vec<usize> =
        text[start..].char_indices().take(longest).map(|(i, c)| start + i + c.len_utf8()).collect();
    ends.into_iter().rev().filter(|end| !inside(*end)).find_map(|end| {
        let reading = layers.iter().find_map(|words| words.others.get(&text[start..end]))?;
        Some((end, reading.as_str()))
    })
}

/// モデルが出したカナ(と、もとの文字の位置)のうち、単語のところを登録した読みに差し替える。
/// 全体のカナと、その中で単語ごとの読みが占めるバイトの範囲を返す。
pub fn take_kana(kana: &[(&str, usize)], spans: &[Span]) -> (String, Vec<(usize, usize)>) {
    let (mut out, mut places) = (String::new(), Vec::new());
    let mut rest = kana.iter().peekable();
    for span in spans {
        while let Some((kana, _)) = rest.next_if(|(_, at)| *at < span.start) {
            out.push_str(kana);
        }
        while rest.next_if(|(_, at)| *at < span.end).is_some() {}
        places.push((out.len(), out.len() + span.kana.len()));
        out.push_str(&span.kana);
    }
    out.extend(rest.map(|(kana, _)| *kana));
    (out, places)
}

/// 単語が登録したとおりに読まれるように、モデルの答えを変える。`places` は `take_kana` が返した範囲。
///
/// アクセントのある単語は、そこから新しい句を始め、途中で句を切らず、続く助詞も含めて句の中で下がる位置を決める。
pub fn take_accents(moras: &[&str], spans: &[Span], places: &[(usize, usize)], accents: &mut [Accent]) {
    let mut end = 0;
    let ends: Vec<usize> = moras
        .iter()
        .map(|mora| {
            end += mora.len();
            end
        })
        .collect();
    let words: Vec<(usize, usize, Option<usize>)> = spans
        .iter()
        .zip(places)
        .map(|(span, (start, end))| {
            (ends.partition_point(|e| e <= start), ends.partition_point(|e| e < end), span.accent)
        })
        .collect();
    for &(first, last, accent) in &words {
        // 長い音は ー で書いてあるので、ほかの拍は伸ばさない
        accents[first..=last].iter_mut().for_each(|a| a.long = false);
        if accent.is_some() {
            accents[first..last].iter_mut().for_each(|a| a.boundary = None);
            if first > 0 {
                accents[first - 1].boundary.get_or_insert(SP);
            }
        }
    }
    for (first, last, accent) in words {
        let Some(accent) = accent else { continue };
        let end = (last..moras.len()).find(|j| accents[*j].boundary.is_some()).unwrap_or(moras.len() - 1);
        for (j, a) in accents[first..=end].iter_mut().enumerate() {
            a.fall = j + 1 == accent;
        }
    }
}

/// 4 文字以上の単語か、熟語。短い単語は、大文字と小文字で読みが変わることがあるので辞書に入れない。
fn is_english(word: &str) -> bool {
    let letters = |w: &str| !w.is_empty() && w.bytes().all(|b| b.is_ascii_alphabetic());
    word.split(' ').all(letters) && (word.contains(' ') || word.len() >= 4)
}

/// ラテン文字か、文字に付く記号。
fn is_latin(c: char) -> bool {
    c.is_ascii_alphabetic()
        || matches!(c, 'À'..='Ö' | 'Ø'..='ö' | 'ø'..='ɏ' | 'Ḁ'..='ỿ' | '\u{300}'..='\u{36f}')
}

/// ASCII の文字だけでできた英単語の範囲。Zürich のような語は、まるごと除く。
fn ascii_runs(text: &str) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    let mut at = 0;
    for run in text.split(|c| !is_latin(c)) {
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
        Words::parse(&format!("{ENGLISH}\n{lines}\n")).unwrap()
    }

    fn replaced(text: &str) -> String {
        words().find(text, &Words::default()).0
    }

    #[test]
    fn replaces_whole_words_in_any_case() {
        assert_eq!(replaced("Wordとkeyword、word2、WORD"), "ワードとkeyword、ワード2、ワード");
        assert_eq!(replaced("Zürichのrich"), "Zürichのリッチ");
        assert_eq!(replaced("rich\u{301} é"), "rich\u{301} é");
    }

    #[test]
    fn prefers_the_longest_phrase() {
        assert_eq!(replaced("Thank  YOU tooと言う"), "サンキュー tooと言う");
        assert_eq!(replaced("Thank, you too"), "サンク, ユートゥー");
    }

    #[test]
    fn units_need_a_number_before_them() {
        assert_eq!(replaced("12kVと30 mphと3min"), "12キロボルトと30マイル毎時と3分");
        assert_eq!(replaced("kV、12KV、5kV2、5  kV"), "kV、12KV、5kV2、5  kV");
    }

    #[test]
    fn broken_dictionaries_are_errors() {
        for tsv in ["", "word\tワード", "x\nword\tワード"] {
            assert!(Words::parse(tsv).is_err(), "{tsv}");
        }
        for line in [
            "word",
            "it\tイット",
            "word\tわーど",
            "word\tワード\tx",
            "a  b\tエー",
            "word\tーワ",
            "word\tワ'ード",
            "深津\tフカツ",
        ] {
            assert!(Words::parse(&format!("{ENGLISH}\n{line}")).is_err(), "{line}");
        }
        for line in [
            " 深津\tフカツ",
            "深津\t",
            "深津\t'",
            "深津\tフ'カ'ツ",
            "深津\tフカ/ツ",
            "今日\tキ'ョウ",
            "今日\tョウ",
        ] {
            assert!(Words::parse(&format!("{DICTIONARY}\n{line}")).is_err(), "{line}");
        }
    }

    fn added(pairs: &[(&str, &str)]) -> Words {
        let mut words = Words::default();
        for (word, reading) in pairs {
            words.add(word, reading).unwrap();
        }
        words
    }

    fn span(start: usize, end: usize, kana: &str, accent: Option<usize>) -> Span {
        Span { start, end, kana: kana.into(), accent }
    }

    #[test]
    fn finds_the_longest_word_and_prefers_the_given_reading() {
        let words = added(&[("東京都", "トーキョ'ート"), ("市場", "シジョウ"), ("push", "プッシュ")]);
        let given = added(&[("京都", "キョ'ウト"), ("市場", "イ'チバ"), ("push", "オス")]);
        let (text, spans) = words.find("東京都と京都の市場でpush", &given);
        assert_eq!(text, "東京都と京都の市場でオス");
        assert_eq!(
            spans,
            [
                span(0, 3, "トーキョート", Some(3)),
                span(4, 6, "キョウト", Some(1)),
                span(7, 9, "イチバ", Some(1))
            ]
        );
    }

    #[test]
    fn words_next_to_letters_and_digits() {
        let words =
            added(&[("GPT", "ジーピーティー"), ("iPhone15", "アイフォンジューゴ"), ("3月", "サンガツ")]);
        assert_eq!(words.find("GPTとiPhone15は3月", &Words::default()).1.len(), 3);
        assert_eq!(words.find("gpt、GPTs、GPT4、iPhone150、13月、éGPT", &Words::default()).1, []);
        let words = added(&[("push", "プ'ッシュ"), ("push通知", "プッシュツ'ーチ"), ("5kV", "ゴキロ")]);
        let (text, spans) = words.find("push通知とPUSHと5kVと6 kV", &Words::default());
        assert_eq!(text, "push通知とプッシュと5kVと6キロボルト");
        let want = [
            span(0, 6, "プッシュツーチ", Some(4)),
            span(7, 11, "プッシュ", Some(1)),
            span(12, 15, "ゴキロ", None),
        ];
        assert_eq!(spans, want);
    }

    #[test]
    fn a_word_replaces_the_kana_of_its_characters() {
        let kana = [("フ", 0), ("カ", 0), ("ズ", 1), ("サ", 2), ("ン", 3)];
        assert_eq!(take_kana(&kana, &[span(0, 2, "フカツ", Some(2))]), ("フカツサン".into(), vec![(0, 9)]));
        assert_eq!(take_kana(&kana[..1], &[span(1, 2, "イ", Some(0))]), ("フイ".into(), vec![(3, 6)]));
    }
}
