"""unicode-table.blood を作り直す: python3 make-unicode.py > unicode-table.blood"""
import unicodedata as u

HANGUL = range(0xAC00, 0xD7A4)  # 計算で分けたり合わせたりできるので、表に入れない


def quoted(lines, separator="\n"):
    return '"' + separator.join(lines).replace("\\", "\\\\").replace('"', '\\"').replace("$", "$$") + '"'


chars = [chr(c) for c in range(0x110000) if c not in HANGUL and not 0xD800 <= c < 0xE000]
apart = [c + u.normalize("NFKD", c) for c in chars if u.normalize("NFKD", c) != c]
joined = []
for c in chars:
    parts = u.decomposition(c)
    if " " in parts and "<" not in parts:
        pair = "".join(chr(int(p, 16)) for p in parts.split())
        if u.normalize("NFC", pair) == c:
            joined.append(pair + c)
classes = [f"{ord(c):x} {u.combining(c)}" for c in chars if u.combining(c)]
words = []
for c in range(0x110000):
    if u.category(chr(c))[0] in "LN":
        if words and words[-1][1] == c - 1:
            words[-1][1] = c
        else:
            words.append([c, c])
print(f"""namespace blood_chibi_tts

// make-unicode.py が Unicode {u.unidata_version} から作った表。手で直さない

/// 1 行に、もとの 1 文字と、NFKD で分けた形
const APART: str = {quoted(apart)}

/// 1 行に、続く 2 文字と、それを合わせた 1 文字
const JOINED: str = {quoted(joined)}

/// 結合文字と、並べ替えに使う番号(ccc)
const CLASSES: str = {quoted(classes, " ")}

/// 文字と数字の範囲(分類が L か N のもの)
const WORD_CHARS: str = {quoted([f"{a:x} {b:x}" for a, b in words], " ")}""")
