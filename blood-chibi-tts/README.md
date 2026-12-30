<p align="center">
  <img src="assets/header.svg" alt="blood-chibi-tts" width="100%">
</p>

# blood-chibi-tts

日本語音声合成モデル [chibi-tts](https://github.com/simulacra-inc/chibi-tts) の推論を [Blood](https://github.com/anomalyco/blood) で一から書いたもの。漢字かな交じりの文章を渡すと、読みのモデル [chibi-yomi](https://github.com/simulacra-inc/chibi-yomi) で読みとアクセントを決め、24 kHz の音声を作る。CPU だけで動き、行列計算、FFT、Unicode の正規化も Blood で書いてある(外の C ライブラリは使わない)。

## 使い方

モデルは [bench/chibi-tts](../bench/chibi-tts) の `make.sh` で取得する。

```sh
(cd ../bench/chibi-tts && ./make.sh data)
BLOOD_CPU=native blood build --release -o chibi
./chibi speak ../bench/chibi-tts/data/models hello.wav "こんにちは。今日はいい天気ですね。" --voice mio
```

`BLOOD_CPU=native` は、動かすマシンの CPU 専用の命令を使う指定。x86-64 で AVX512 VNNI があると、整数の掛け算が大幅に速くなる。ない CPU では、`--exact` を付けた 32 ビット小数の計算のほうが速い。動作を確かめたのは Linux の x86-64 だけ。

| やりたいこと | 書き方 |
| --- | --- |
| 声、話速、高さ、抑揚、雑音の種を変える | `--voice mio --speed 1.2 --pitch-shift 2 --pitch-range 1.3 --seed 7` |
| 単語の読みとアクセントを決める | `--word "深津=フカ'ツ"`(何度でも書ける)。ファイルなら `--dictionary words.tsv` |
| 読みをカナで書く | `--kana "ハ'シオ/モッテ_ハシ'オ/ワタル"` |
| 読みを音素で書く | `--phones "<bos> ko1 N2 ni2 chi2 wa2 _ <eos>"` |
| 記号ごとの長さを変える | 表示された長さを直して `--durations "11 11 2 ..."` |
| 読みだけを調べる | `./chibi read <モデルのフォルダ> "文"` |

## 中身

| ファイル | 内容 |
| --- | --- |
| `speaker.blood`、`sentences.blood` | 文章を文に分け、文ごとに並列で読んで話す |
| `reader.blood` | 読みのモデル chibi-yomi |
| `words.blood`、`kana.blood`、`unicode.blood` | 辞書と登録した単語、カナから音素と高さへの変換、NFKC(標準ライブラリにないので、`make-unicode.py` で作った表を使う) |
| `tokens.blood`、`model.blood` | 母音の無声化と、声のモデル chibi-tts |
| `transformer.blood`、`matrix.blood`、`math.blood` | 2 つのモデルで使う Transformer の部品、行列の掛け算、exp や sin |
| `vocoder.blood`、`fft.blood`、`noise.blood`、`wav.blood` | 特徴から波形を作る |
| `weights.blood` | GGUF の重み(int4、int8、float16、float32)を読む |
| `check.blood`、`main.blood` | 本家との照合と、コマンド |

## 本家との照合

`./chibi check <モデルのフォルダ> <reference のフォルダ>` で、本家の PyTorch 版の途中の数値と比べる。

| | 長さの一致 | hidden | prosody | f0 | acoustic | 音声の SNR |
| --- | --- | --- | --- | --- | --- | --- |
| 32 ビット小数(`--exact`) | 133 / 133 | 0.00001 未満 | 0.00001 | 0.0003 Hz | 0.00001 | 58〜102 dB |
| 8 ビットに丸める(既定) | 131 / 133 | 0.053 | 0.14 | 3.2 Hz | 0.29 | 比べない |
| 本家の chibi-runtime(8 ビットに丸める) | 132 / 133 | 0.057 | 0.17 | 4.0 Hz | 0.43 | 比べない |

読みは、本家の PyTorch 版(重みは同じ int4 を広げたもの)と比べた。

- 32 ビット小数では、[chibi-tts のコーパス](https://github.com/simulacra-inc/chibi-tts/tree/main/src/chibi_tts/corpus) の 17,575 文すべてで、カナ、アクセント、伸ばす音、音素が一致した。本家の照合用の例(登録した単語 15 件と、記号や英単語の多い 31 文)と、でたらめな文字列 300 個も一致した。
- 8 ビットに丸めると、17,575 文のうち 17,494 文(99.5%)で声のモデルに渡す読みが一致した。

本家の chibi-runtime も 8 ビットに丸めるので、同じように少しずれる。

## 速さ

`./chibi bench <モデルのフォルダ> <bench.tsv>` で測る。最後に `tts` か `yomi` を付けると、そのモデルだけを測る。条件は [bench/chibi-tts](../bench/chibi-tts) を参照。

Intel Xeon 2.10 GHz(AVX512 VNNI あり)、1 スレッド、15 文(音声 55.9 秒)。声と読みを別のプロセスで動かし、全部を交互に 5 周した値の中央値。クラウドの仮想マシンで、同じプログラムでも 4 割ほど揺れる。この 2 つの表は、下の並列化などを入れる前の値。

| 声のモデル | 計算 | 時間 | 最大メモリ |
| --- | --- | --- | --- |
| 本家の PyTorch 版 | 32 ビット小数 | 1,058 ms(52 倍速) | 676 MiB(うち読み込む前 513) |
| 本家の chibi-runtime(SIMD) | 32 ビット小数 | 2,499 ms(22 倍速) | 85 MiB(うち読み込む前 38) |
| この実装(既定の x86-64-v3) | 32 ビット小数 | 920 ms(61 倍速) | 28 MiB |
| この実装(`BLOOD_CPU=sapphirerapids`) | 32 ビット小数 | 720 ms(78 倍速) | 28 MiB |
| 本家の chibi-runtime(relaxed SIMD) | 8 ビットに丸める | 2,040 ms(27 倍速) | 86 MiB(うち読み込む前 38) |
| この実装(`BLOOD_CPU=sapphirerapids`) | 8 ビットに丸める | 388 ms(144 倍速) | 16 MiB |

| 読みのモデル | 計算 | 時間 | 最大メモリ |
| --- | --- | --- | --- |
| 本家の PyTorch 版 | 32 ビット小数 | 287 ms | 714 MiB(うち読み込む前 513) |
| 本家の chibi-runtime(SIMD) | 32 ビット小数 | 765 ms | 74 MiB(うち読み込む前 38) |
| この実装(既定の x86-64-v3) | 32 ビット小数 | 283 ms | 59 MiB |
| この実装(`BLOOD_CPU=sapphirerapids`) | 32 ビット小数 | 259 ms | 59 MiB |
| 本家の chibi-runtime(relaxed SIMD) | 8 ビットに丸める | 439 ms | 75 MiB(うち読み込む前 38) |
| この実装(`BLOOD_CPU=sapphirerapids`) | 8 ビットに丸める | 84 ms | 31 MiB |

「読み込む前」は、Python と PyTorch、または Node.js の本体の分。PyTorch は `uv.lock` のとおりの GPU 対応版で、GPU 用のライブラリも含む。PyTorch 版は公開の 32 ビット小数の重み、ほかは int4 の重みを使う。chibi-runtime は WebAssembly で動くブラウザ向けの実装で、AVX512 を使えない(Node.js 22 で計測)。PyTorch は AVX512 を使う。

文章は、文ごとに並列で処理する。最後に長い文が残ってほかの CPU が空かないように、長い文から始める。同じ 15 文を 1 つの文章として渡し、読みから音声まで作る時間は次のとおり(8 ビットに丸める、4 vCPU)。並列数は CPU の数で決まり、環境変数 `BLOOD_THREADS` で変えられる。何並列でも、できる音声は同じ。

| 並列数 | 時間 | 最大メモリ |
| --- | --- | --- |
| 1 | 415 ms | 38 MiB |
| 2 | 210 ms | 43 MiB |
| 4 | 109 ms(513 倍速) | 52 MiB |

起動も並列にしている。短い 1 文(「こんにちは。」)を `speak` で作ると、モデルと辞書の読み込みから WAV の書き出しまで、コマンド全体で 29 ms(1 並列なら 38 ms)。

速くするために効いたこと:

- 入力の行を先に決まった長さで切り出しておく。Blood は添字をいつも確かめるが、こうすると掛け算のいちばん内側のループから確認が消える(声のモデルが 4 割ほど速くなった)。
- 注意機構の掛け算も整数にする。スコアは 16 ビットに丸め、上位と下位の 8 ビットに分けて掛けるので、小さなスコアを失わずに VNNI 命令を使える(2 割ほど)。
- 読み込みでは、2 つのモデル、読みのモデルの層、辞書を並列で用意し、文字の埋め込みは使う文字の分だけ広げる(短い 1 文が 58 ms から 29 ms)。
- softmax、最大と最小の検索、8 ビットへの丸めは、64 個ほどの短い固定長に区切り、途中の値をメモリに書き戻さない(声も読みも 5% 前後)。
- FFT は 8 本を横に並べ、1 回で 16 フレーム進める。

## 本家にあって、ここにないもの

- 学習、評価、声の追加(`train`、`evaluate`、`add-voice` など)
- ブラウザで動かすための部品(WebAssembly)と、モデルの自動ダウンロード
- 別の読みの道具 Haqumei の出力を受け取る変換

## もとにしたもの

計算の内容、読みと無声化の規則、単位の表、乱数の作り方は、[chibi-tts](https://github.com/simulacra-inc/chibi-tts)、[chibi-yomi](https://github.com/simulacra-inc/chibi-yomi)、[chibi-runtime](https://github.com/simulacra-inc/chibi-runtime)(いずれも Simulacra、Apache-2.0)に合わせている。モデルも Apache-2.0。
