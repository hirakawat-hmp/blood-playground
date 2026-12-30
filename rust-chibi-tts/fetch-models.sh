#!/bin/sh
# 公開されている chibi-tts と chibi-yomi の 4 ビット版、英単語の辞書(合わせて 10 MB)を models/ に取得する
set -eu
cd "$(dirname "$0")"
mkdir -p models

fetch() { # 名前 SHA-256 URL
  check() { echo "$2  $1" | { sha256sum -c - 2>/dev/null || shasum -a 256 -c -; } >/dev/null 2>&1; }
  if ! { [ -f "models/$1" ] && check "models/$1" "$2"; }; then
    curl -fsSL --retry 3 -o "models/$1.part" "https://huggingface.co/simulacra-inc/$3"
    check "models/$1.part" "$2" || { echo "$1: 取得したファイルの SHA-256 が違います" >&2; exit 1; }
    mv "models/$1.part" "models/$1"
  fi
  echo "models/$1"
}

yomi=chibi-yomi/resolve/d76d99c3c193db5bdd3086cb1723e80fb70749fd
fetch chibi-tts-int4.gguf 1679d028b8a70e3fe5838b1b96be94ec3f97dd375dfd7122b038b9cdd1004fe2 \
  chibi-tts/resolve/f1d97065f3bd87586e2af41aef24e9acc8569c95/chibi-runtime/chibi-tts-int4.gguf
fetch chibi-yomi-int4.gguf a3257c28c7c8666c9918bcd59e9865098d94382af58bb515198816bade85a873 \
  "$yomi/chibi-runtime/chibi-yomi-int4.gguf"
fetch words.tsv 81fe65501b38d1428b8b23b721163d4cd80a2add9789f30fa1b66f799c0e5c3e "$yomi/words.tsv"
