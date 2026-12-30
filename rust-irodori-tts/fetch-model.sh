#!/bin/sh
# Irodori-TTS v5-Small-MF の公開モデル(GGUF)を models/ に取得する
#   ./fetch-model.sh        8 ビット版(1.6 GB)
#   ./fetch-model.sh f16    16 ビット小数版(2.7 GB)。--exact で精度を確かめるときに使う
set -eu
cd "$(dirname "$0")"
mkdir -p models

case "${1:-q8}" in
q8) from=Q8_0 sha=4f490910588f6ca63165a397c822f7435d438830bbcbb68b36682c96b163d507 ;;
f16) from=F16 sha=9e4bff4595942fd2ac24fbeb05aeb98a421fd46cafe9ec95dd7c20dbee298b9d ;;
*) echo "q8 か f16 を指定してください" >&2; exit 1 ;;
esac
file=models/irodori-tts-v5-small-mf-${1:-q8}.gguf

check() { echo "$sha  $1" | { sha256sum -c - 2>/dev/null || shasum -a 256 -c -; } >/dev/null 2>&1; }
if ! { [ -f "$file" ] && check "$file"; }; then
  # 途中で切れたら、もう一度動かすと続きから取得する
  curl -fL --retry 3 -C - -o "$file.part" "https://huggingface.co/sakasegawa/Irodori-TTS-v5-Small-MF-GGUF/resolve/6b7f6db8ff613a2c176af66abca74abef3164246/Irodori-TTS-1.3B-MF-v5-$from.gguf"
  check "$file.part" || { rm "$file.part"; echo "$file: 取得したファイルの SHA-256 が違います" >&2; exit 1; }
  mv "$file.part" "$file"
fi
echo "$file"
