#!/bin/sh
# 公開されている chibi-tts の 4 ビット版(3.1 MB)を models/ に取得する
set -eu
cd "$(dirname "$0")"
file=models/chibi-tts-int4.gguf
revision=f1d97065f3bd87586e2af41aef24e9acc8569c95
sha256=1679d028b8a70e3fe5838b1b96be94ec3f97dd375dfd7122b038b9cdd1004fe2

check() { echo "$sha256  $1" | { sha256sum -c - 2>/dev/null || shasum -a 256 -c -; } >/dev/null 2>&1; }

mkdir -p models
if ! { [ -f "$file" ] && check "$file"; }; then
  curl -fsSL --retry 3 -o "$file.part" \
    "https://huggingface.co/simulacra-inc/chibi-tts/resolve/$revision/chibi-runtime/chibi-tts-int4.gguf"
  check "$file.part" || { echo "取得したファイルの SHA-256 が違います" >&2; exit 1; }
  mv "$file.part" "$file"
fi
echo "$file"
