//! 文章を、1 回で読む長さに分ける。本家の `chibi_tts.text` と同じ規則。

const ENDS: &str = "。．！？!?…";
const OPENING: &str = "「『（(【〈《“‘";
const CLOSING: &str = "」』）)】〉》\"'”’";
const PAUSES: &str = "、，,";

/// JavaScript と同じ範囲の空白。
fn is_space(c: char) -> bool {
    c == '\u{feff}' || (c.is_whitespace() && c != '\u{85}')
}

/// 終わりの記号がない文章に「。」を足す。ないと、声が下がらずに途切れる。
pub fn finished(text: &str) -> String {
    let body = text.trim_end_matches(is_space);
    let last = body.trim_end_matches(|c| CLOSING.contains(c)).chars().next_back();
    if body.is_empty() || last.is_some_and(|c| ENDS.contains(c) || PAUSES.contains(c)) {
        text.to_owned()
    } else {
        format!("{body}。")
    }
}

/// 文ごとに分ける。かっこの中では分けない。
pub fn sentences(text: &str) -> Vec<String> {
    let mut parts: Vec<String> = Vec::new();
    for line in text.split(['\r', '\n']) {
        let line: Vec<&str> = line.split(is_space).filter(|word| !word.is_empty()).collect();
        let chars: Vec<char> = line.join(" ").chars().collect();
        let mut current = String::new();
        let (mut depth, mut ended) = (0, false);
        for (i, &c) in chars.iter().enumerate() {
            // 終わりの記号に続く閉じかっこや記号は、前の文に付ける
            if ended && (CLOSING.contains(c) || ENDS.contains(c)) {
                parts.last_mut().expect("文が 1 つ終わっている").push(c);
                continue;
            }
            ended = false;
            current.push(c);
            if OPENING.contains(c) {
                depth += 1;
            } else if CLOSING.contains(c) && depth > 0 {
                depth -= 1;
            } else if ENDS.contains(c) && depth == 0 && !is_decimal_point(&chars, i) {
                parts.push(std::mem::take(&mut current));
                ended = true;
            }
        }
        if !current.trim_matches(' ').is_empty() {
            parts.push(current);
        }
    }
    // 記号だけの部分は、前の文に付ける
    let mut merged: Vec<String> = Vec::new();
    for part in parts {
        match merged.last_mut() {
            Some(last) if !part.contains(char::is_alphanumeric) => last.push_str(&part),
            _ => merged.push(part),
        }
    }
    merged.retain(|part| part.contains(char::is_alphanumeric));
    merged.iter().map(|part| part.trim_matches(' ').to_owned()).collect()
}

/// 全角の「．」が数字にはさまれている(１．５)。
fn is_decimal_point(chars: &[char], i: usize) -> bool {
    let digit =
        |i: Option<usize>| i.and_then(|i| chars.get(i)).is_some_and(|c| matches!(c, '0'..='9' | '０'..='９'));
    chars[i] == '．' && digit(i.checked_sub(1)) && digit(Some(i + 1))
}

/// 長すぎる文を、読点などの後で分ける。なければ半分にする。2 文字以上が要る。
pub fn shorter(text: &str) -> Vec<&str> {
    let pieces: Vec<&str> = text.split_inclusive(['、', '，', ',', '；', ';', '：', ':']).collect();
    if pieces.len() > 1 {
        return pieces;
    }
    let half = text.chars().count().div_ceil(2);
    let (at, _) = text.char_indices().nth(half).expect("2 文字以上ある");
    vec![&text[..at], &text[at..]]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_after_final_marks() {
        assert_eq!(sentences("はい。いいえ！？　そう…"), ["はい。", "いいえ！？", "そう…"]);
        assert_eq!(sentences("「行く。帰る。」と言う。"), ["「行く。帰る。」と言う。"]);
        assert_eq!(sentences("行こう！」\r\n次"), ["行こう！」", "次"]);
        assert_eq!(sentences("１．５倍．次"), ["１．５倍．", "次"]);
        assert_eq!(sentences("ab.c  d"), ["ab.c d"]);
        assert_eq!(sentences("はい。 ♪\n…"), ["はい。 ♪…"]);
        assert!(sentences(" …\n♪").is_empty());
    }

    #[test]
    fn adds_a_final_mark() {
        assert_eq!(finished("はい \n"), "はい。");
        assert_eq!(finished("「はい」"), "「はい」。");
        assert_eq!(finished("「はい。」"), "「はい。」");
        assert_eq!(finished("はい、"), "はい、");
        assert_eq!(finished(" "), " ");
    }

    #[test]
    fn cuts_long_sentences() {
        assert_eq!(shorter("あ、い：う"), ["あ、", "い：", "う"]);
        assert_eq!(shorter("あいう、"), ["あい", "う、"]);
        assert_eq!(shorter("あいう"), ["あい", "う"]);
    }
}
