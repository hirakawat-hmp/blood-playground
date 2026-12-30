#!/usr/bin/env bash
# 本家の PyTorch 版で、照合用の数値と、計測に使う入力を作る
#   ./make.sh <出力先>
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$1"
out=$(cd "$1" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

runtime=5108208f8384fe90f5bcc4cec58a6d9a9b08fb5d
tts=https://huggingface.co/simulacra-inc/chibi-tts/resolve/f1d97065f3bd87586e2af41aef24e9acc8569c95
yomi=https://huggingface.co/simulacra-inc/chibi-yomi/resolve/d76d99c3c193db5bdd3086cb1723e80fb70749fd

git init -q "$work/runtime"
git -C "$work/runtime" fetch -q --depth 1 https://github.com/simulacra-inc/chibi-runtime "$runtime"
git -C "$work/runtime" checkout -q FETCH_HEAD

fetch() { # 保存先 URL SHA-256
  mkdir -p "$(dirname "$1")"
  curl -fsSL --retry 3 -o "$1" "$2"
  echo "$3  $1" | sha256sum --check --quiet
}
fetch "$out/models/chibi-tts-int4.gguf" $tts/chibi-runtime/chibi-tts-int4.gguf 1679d028b8a70e3fe5838b1b96be94ec3f97dd375dfd7122b038b9cdd1004fe2
fetch "$out/models/chibi-yomi-int4.gguf" $yomi/chibi-runtime/chibi-yomi-int4.gguf a3257c28c7c8666c9918bcd59e9865098d94382af58bb515198816bade85a873
fetch "$out/models/words.tsv" $yomi/words.tsv 81fe65501b38d1428b8b23b721163d4cd80a2add9789f30fa1b66f799c0e5c3e
fetch "$work/tts/model.safetensors" $tts/model.safetensors 863f3fa6dce356eb328f31266a624e83976b74df57d5e5d703c78aba40eb9092
fetch "$work/tts/config.json" $tts/config.json e45b8c853a4b15a78cbabbbe1d7a8524c1f378fe33ead0d3528044b94651d52a
fetch "$work/yomi/model.safetensors" $yomi/model.safetensors e39c28fdb8f839eb19b36f0d000b7000e5476e68c3a26f4c409241d8578037c0
fetch "$work/yomi/config.json" $yomi/config.json 53fdf23178303f662c08dbc213bc911945bb7c558948c305a466d5aac886de1b

cd "$work/runtime/reference/tts"
# 重みは公開の int4 ファイルを 32 ビット小数に広げたもの。丸めの差ではなく、実装の間違いだけが出る
uv run --locked python dump.py "$work/tts" "$out/reference" --weights-of "$out/models/chibi-tts-int4.gguf"
uv run --locked python "$here/prepare.py" "$here/sentences.txt" "$work/tts" "$work/yomi" "$out/models/words.tsv" "$out/bench.tsv"
