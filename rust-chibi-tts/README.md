# rust-chibi-tts

日本語音声合成モデル [chibi-tts](https://github.com/simulacra-inc/chibi-tts) の推論を Rust で一から書いたもの。依存クレートはなく、CPU だけで動く。本家、Blood 版(`blood-chibi-tts`)、Rust 版を比べるために作っている。

いまは声のモデルだけに対応している。文章ではなく、音素とアクセントで書いた読みを渡す。

## 使い方

```sh
./fetch-model.sh    # 公開モデルを models/ に取得(3.1 MB)
cargo run --release -- --voice mio --output hello.wav "ko1 N2 ni2 chi2 wa2 _"
```

読みは 1 拍ごとに高さを付けて書く。1 は低い、2 は高い、3 は高くてこのあと下がる。`<sp>` はアクセント句の境目、`_` は間、`?` と `!` は文末。ほかのオプションは `--help` で見られる。

## 中身

| ファイル | 内容 |
| --- | --- |
| `src/gguf.rs` | モデルのファイルを読み、4 ビットなどの重みを 32 ビット小数に展開する |
| `src/text.rs` | 読みの解釈と、母音の無声化 |
| `src/model.rs` | 読みから音の長さ、声の高さ、波形のもとになる特徴を決める |
| `src/nn.rs`、`src/matrix.rs` | Transformer の部品と、行列の掛け算 |
| `src/vocoder.rs`、`src/fft.rs` | 特徴から 24 kHz の波形を作る |

- x86-64 では AVX2 と FMA がある CPU(Intel は Haswell 以降)が要る。`.cargo/config.toml` で指定している。
- 行列は 32 ビット小数で掛ける。本家の chibi-runtime は入力を 8 ビットに丸めて掛けるので、出力はわずかに違う。

## 本家との照合

`tests/synthetic.rs` は、中身が乱数の小さなモデルで、途中の値と音声を chibi-runtime(コミット `5108208`)と比べる。期待する値 `tests/fixtures/chibi-runtime.tsv` は、chibi-runtime のネイティブ版を、8 ビットに丸めずに計算させて作った。

`Model::speak_with` は、記号ごとの長さと乱数を外から渡せる。乱数の作り方が違う PyTorch 版と比べるときに使う。

## もとにしたもの

計算の内容、無声化の規則、乱数の作り方は、[chibi-tts](https://github.com/simulacra-inc/chibi-tts) と [chibi-runtime](https://github.com/simulacra-inc/chibi-runtime)(どちらも Simulacra、Apache-2.0)に合わせている。モデルも Apache-2.0。
