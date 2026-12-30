//! 文章の表記を、モデルが学習したときの形に揃える。公式の実装の `text_normalization.py` と同じ規則。

use std::ops::Range;

use unicode_general_category::{GeneralCategory::*, get_general_category};
use unicode_normalization::UnicodeNormalization;

/// `text` の先頭にある `[説明]` か `<タグ>` の長さ(バイト)。なければ `None`。
fn tag_length(text: &str) -> Option<usize> {
    let open = text.chars().next().filter(|c| matches!(c, '[' | '<'))?;
    let close = if open == '[' { ']' } else { '>' };
    let end = text[1..].find([open, close])? + 1;
    text[end..].starts_with(close).then_some(end + 1)
}

/// 文章の中の `[説明]` と `<タグ>` の範囲。
pub fn tags(text: &str) -> Vec<Range<usize>> {
    let (mut out, mut at) = (Vec::new(), 0);
    while let Some(found) = text[at..].find(['[', '<']) {
        at += found;
        match tag_length(&text[at..]) {
            Some(length) => {
                out.push(at..at + length);
                at += length;
            }
            None => at += 1,
        }
    }
    out
}

/// 表記を揃える。`[説明]` と `<タグ>` は書いたとおりに残す。前後の空白は残る。
pub fn normalize(raw: &str) -> String {
    // タグを、文章にない文字で挟んだ番号に置き換えておき、最後に戻す
    let marker = ('\u{e000}'..).find(|c| !raw.contains(*c)).expect("使っていない文字がある");
    let (mut text, mut kept, mut at) = (String::new(), Vec::new(), 0);
    for tag in tags(raw) {
        text += &raw[at..tag.start];
        text += &format!("{marker}{}{marker}", kept.len());
        kept.push(&raw[tag.clone()]);
        at = tag.end;
    }
    text += &raw[at..];

    text = text.replace('\t', " ").replace("\\[n\\]", "").replace("[n]", "");
    let mut out = String::new();
    let mut dots = 0;
    for c in text.chars() {
        let c = match c {
            '\u{3000}' => ' ',
            '？' => '?',
            '！' => '!',
            '♥' => '♡',
            '●' | '◯' | '〇' => '○',
            '▼' | '♀' | '♂' | '《' | '》' | '≪' | '≫' | '①'..='⑥' => continue,
            '\u{23af}' | '\u{23e4}' | '\u{2500}' | '\u{2501}' => continue,
            '\u{2d7}' | '\u{2010}'..='\u{2012}' | '\u{2043}' | '\u{2212}' => '-',
            '\u{2015}' | '\u{2e3a}' | '\u{2e3b}' => '—',
            '\u{ff5e}' | '\u{301c}' => 'ー',
            c => c,
        };
        dots = if c == '…' { dots + 1 } else { 0 };
        if dots <= 2 {
            out.push(c);
        }
    }
    let mut out = strip_outer_brackets(&out).nfkc().collect::<String>();
    out = out.replace("...", "…").replace("..", "…");
    for (i, tag) in kept.iter().enumerate() {
        out = out.replace(&format!("{marker}{i}{marker}"), tag);
    }
    out
}

/// 全体を囲む括弧を外す。
fn strip_outer_brackets(mut text: &str) -> &str {
    loop {
        let (Some(open), Some(close)) = (text.chars().next(), text.chars().next_back()) else { return text };
        if !matches!((open, close), ('「', '」') | ('『', '』') | ('（', '）') | ('【', '】') | ('(', ')'))
        {
            return text;
        }
        let mut depth = 0;
        for (i, c) in text.char_indices() {
            depth += i32::from(c == open) - i32::from(c == close);
            if depth == 0 && i + c.len_utf8() < text.len() {
                return text;
            }
        }
        if depth != 0 {
            return text;
        }
        text = &text[open.len_utf8()..text.len() - close.len_utf8()];
    }
}

/// Python の `str.isspace` が空白とみなす文字。
fn is_space(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}')
}

/// Python の `str.strip`。
pub fn strip(text: &str) -> &str {
    text.trim_matches(is_space)
}

fn is_punctuation(c: char) -> bool {
    matches!(
        get_general_category(c),
        ConnectorPunctuation
            | DashPunctuation
            | OpenPunctuation
            | ClosePunctuation
            | InitialPunctuation
            | FinalPunctuation
            | OtherPunctuation
    )
}

/// 1 回で読めない文章を、タグの範囲を壊さない切れ目で分ける。分けられなければ `None`。
pub fn split_long(text: &str, duration_scale: f64) -> Option<Vec<String>> {
    // 切ってよい場所(そこまでの文字数、位置、切れ目の弱さ)
    let mut cuts: Vec<(usize, usize, u8)> = Vec::new();
    let (mut spoken, mut scope, mut brackets, mut priority) = (0usize, 0usize, 0usize, 4u8);
    let mut after_tag = false;
    let mut at = 0;
    while let Some(c) = text[at..].chars().next() {
        let start = at;
        let tag = tag_length(&text[at..]);
        let end = at + tag.unwrap_or(c.len_utf8());
        at = end;
        let next = text[end..].chars().next();
        let before = text[..start].chars().next_back();
        if after_tag && is_space(c) {
            continue;
        }
        if tag.is_some() {
            if text[start..].starts_with("</") {
                scope = scope.saturating_sub(1);
            } else if c == '<' {
                scope += 1;
            } else {
                after_tag = true;
                continue;
            }
        } else if "「『（(【".contains(c) {
            brackets += 1;
            continue;
        } else if matches!(c, '"' | '\'')
            && before.is_some_and(is_space)
            && next.is_some_and(|c| !is_space(c))
        {
            // 空白のあとの引用符は、次の言葉に付く
            continue;
        } else if "」』）)】\"'".contains(c) {
            brackets = brackets.saturating_sub(1);
        } else if "。!?…\n".contains(c) || c == '.' && next.is_some_and(is_space) {
            priority = u8::from(brackets > 0);
        } else if "、,;:".contains(c) {
            priority = 2;
        } else if is_space(c) {
            priority = priority.min(3);
        } else {
            spoken += usize::from(!is_punctuation(c));
            priority = 4;
        }
        after_tag = false;
        if scope == 0 && spoken > 0 {
            cuts.push((spoken, end, priority));
        }
    }

    let mut limit = ((100.0 / duration_scale.max(1.0)) as usize).max(1);
    if spoken <= limit {
        limit = (spoken / 2).max(1);
    }
    let mut parts = Vec::new();
    let (mut start, mut done, mut i) = (0, 0, 0);
    while spoken - done > limit {
        let mut best: Option<(usize, usize, u8)> = None;
        while let Some(cut) = cuts.get(i).filter(|c| c.0 <= done + limit) {
            if cut.0 > done && best.is_none_or(|b| cut.2 <= b.2) {
                best = Some(*cut);
            }
            i += 1;
        }
        let best = match best {
            Some(best) => best,
            // タグで囲んだ 1 続きが長いときは、その終わりまで延ばす
            None => match cuts.get(i) {
                Some(cut) if cut.0 < spoken => *cut,
                _ => break,
            },
        };
        parts.push(strip(&text[start..best.1]).to_owned());
        (done, start) = (best.0, best.1);
        while i > 0 && cuts[i - 1].1 > start {
            i -= 1;
        }
    }
    parts.push(strip(&text[start..]).to_owned());
    (parts.len() > 1).then_some(parts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn follows_the_official_rules() {
        for (raw, want) in [
            ("「こんにちは！」", "こんにちは!"),
            ("「A」と「B」", "「A」と「B」"),
            ("（（重ねた括弧））", "重ねた括弧"),
            ("待って……………", "待って……"),
            ("待って...", "待って…"),
            ("ＡＢＣ　１２３", "ABC 123"),
            ("①一番●②", "一番○"),
            ("えー〜—―", "えーー——"),
            ("a‐b", "a-b"),
            ("<whisper>ＡＢ</whisper>[ＡＢ]ＡＢ", "<whisper>AB</whisper>[ＡＢ]AB"),
            ("「[笑い]やあ」", "[笑い]やあ"),
            ("a < b", "a < b"),
        ] {
            assert_eq!(normalize(raw), want, "{raw}");
        }
    }

    #[test]
    fn long_text_is_cut_at_the_strongest_break() {
        let sentence = "あ".repeat(60) + "、" + &"い".repeat(20) + "。";
        let parts = split_long(&sentence.repeat(2), 1.0).unwrap();
        assert_eq!(parts, [sentence.clone(), sentence]);
        let scoped = format!("<fast>{}</fast>終わり", "あ。".repeat(120));
        assert_eq!(split_long(&scoped, 1.0).unwrap()[1], "終わり");
        assert!(split_long("<fast>ああああ</fast>", 1.0).is_none());
    }
}
