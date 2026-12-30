# bench/chibi-tts

[chibi-tts](https://github.com/simulacra-inc/chibi-tts) を書き直した `blood-chibi-tts` と `rust-chibi-tts` を、本家と同じ条件で照合、計測するための道具。

```sh
./make.sh data    # uv が要る。モデル、照合用の数値、計測用の入力ができる(約 14 MB)
```

| できるもの | 中身 |
| --- | --- |
| `models/` | 公開の int4 モデル(声と読み)と英単語の辞書 |
| `reference/<番号>-<名前>/` | 6 つの発話の、入力、本家の PyTorch 版の途中の数値、音声(`.npy`)。`meta.json` に声や話速。各ファイルの意味は [dump.py](https://github.com/simulacra-inc/chibi-runtime/blob/main/reference/tts/dump.py) の冒頭にある |
| `bench.tsv` | 計測用の 15 文。タブ区切りで、文、音素の番号、ピッチの値 |

## 照合

- 乱数の作り方は実装ごとに違うので、`noise.npy` と `phase_white.npy` を読み込んで使う。
- 重みは int4 のファイルを 32 ビット小数に広げたもの。PyTorch 版も同じ値で計算してある。
- 長さが本家と違った発話は、`durations.npy` の長さで続きを計算し、後ろの段階を比べる。

| 計算方法 | 合格の目安 |
| --- | --- |
| 32 ビット小数 | 長さが全部一致し、音声の SNR が 40 dB 以上 |
| 入力を 8 ビットに丸める整数計算 | 下の本家の誤差と同じ程度か、小さい |

本家の chibi-runtime も 8 ビットに丸めるので、PyTorch 版との差がある。長さは 133 音中 132 音が一致し、差の最大は `hidden` 0.057、`prosody` 0.17、`f0` 4.0 Hz、`acoustic` 0.43。F0 がわずかにずれると波形の位相がずれるので、この方法では音声の SNR を比べない(本家で -4〜0 dB)。

## 計測

- 声のモデルの入力は `bench.tsv`、重みは int4、声は `yamato`、話速 1、高さの変更なし。乱数の種は行番号(0 から)で、乱数を作る時間も含める。
- 読みのモデルは、同じ 15 文を英単語の辞書ありで読む。
- 1 スレッド。15 文を続けて合成する時間を 1 回とし、最初の 1 回を捨てて 5 回の中央値を取る。モデルの読み込みと WAV の書き出しは含めない。
- 比べる実装は同じマシンで続けて、できれば交互に動かす。CPU 専用の命令を使ってよい。
- 「何倍速か」は、できた音声の長さをかかった時間で割った値。

- 最大メモリは、声か読みのモデルだけを読み込んだプロセスの RSS の最大値。`peak.py` で測る。Python や Node.js の本体の分は、モデルを読み込む前の値として別に表示する。

本家は次のように測る。

```sh
# chibi-runtime(WebAssembly)。clone し、その README のとおり node tools/build.mjs で tts と yomi をビルドしておく。
# relaxed は 8 ビットに丸める計算、simd は 32 ビット小数
python3 peak.py node upstream.mjs ../../../chibi-runtime data tts relaxed

# PyTorch 版。<重み> は Hugging Face の chibi-tts か chibi-yomi の、model.safetensors と config.json があるフォルダ
uv sync --locked --project ../../../chibi-runtime/reference/tts
python3 peak.py ../../../chibi-runtime/reference/tts/.venv/bin/python upstream.py <重み> data tts
```
