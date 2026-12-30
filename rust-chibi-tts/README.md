# rust-chibi-tts

日本語音声合成モデル [chibi-tts](https://github.com/simulacra-inc/chibi-tts) の推論を Rust で一から書いたもの。漢字かな交じりの文章を渡すと、読みのモデル [chibi-yomi](https://github.com/simulacra-inc/chibi-yomi) で読みとアクセントを決め、24 kHz の音声を作る。CPU だけで動く。本家、Blood 版(`blood-chibi-tts`)、Rust 版を比べるために作っている。

## 使い方

```sh
./fetch-models.sh    # 公開モデルと英単語の辞書を models/ に取得(10 MB)
cargo run --release -- --voice mio --output hello.wav "こんにちは。今日はいい天気ですね。"
```

読み間違える単語には、読みとアクセントを登録できる。`'` は声が下がる拍の後に付ける。先頭に書くと平板になり、なければモデルが決める。たくさんあるときは、1 行目を `chibi-yomi-words 3` にして、単語、タブ、読みを並べたファイルを `--words` で渡す。

```sh
cargo run --release -- --word "深津=フカ'ツ" "深津さんです。"
cargo run --release -- --kana "ハ'シヲ/モ'ッテ_ハシ'ヲ/ワタル。"    # カナの読みをそのまま話す
cargo run --release -- --read "今日はいい天気ですね。"              # 読みだけを表示する
```

ほかのオプションは `--help` で見られる。ライブラリの `speak` では、音ごとの長さを変えることや、別の読みのモデルを使うこともできる。その文章だけで使う単語は `Reader::read` に渡す。

x86-64 では AVX2 と FMA がある CPU(Intel は Haswell 以降)が要る。指定は `.cargo/config.toml` にあり、cargo はこれを、動かしたフォルダから上へ探す。ほかのクレートから使うときは、使う側にも同じ指定を書く。ないと数十倍遅くなるので、ビルドを止めている。

## 中身

| ファイル | 内容 |
| --- | --- |
| `src/lib.rs` | 文章を文に分けて読み、音声をつなげる `speak` |
| `src/reader.rs` | 読みのモデル chibi-yomi。文字からカナとアクセントを決める |
| `src/sentences.rs`、`src/words.rs`、`src/kana.rs` | 文の区切り、登録した単語と単位の読み、カナから音素と声の高さへの変換 |
| `src/text.rs` | 声のモデルに渡す記号と、母音の無声化 |
| `src/model.rs` | 声のモデル chibi-tts。音の長さ、声の高さ、波形のもとになる特徴を決める |
| `src/vocoder.rs`、`src/fft.rs` | 特徴から波形を作る |
| `src/nn.rs`、`src/matrix.rs`、`src/math.rs` | 2 つのモデルで使う Transformer の部品と、行列の掛け算 |
| `src/gguf.rs`、`src/load.rs` | モデルのファイルを読み、4 ビットなどの重みを 32 ビット小数に展開する |

- 行列は 32 ビット小数で掛ける。本家の chibi-runtime は入力を 8 ビットに丸めて掛けるので、出力はわずかに違う。
- 対象は本家の推論(文章から音声を作る部分)で、学習、評価、声の追加、GPU での計算、safetensors の読み込みはない。

## 本家との照合

- `cargo nextest run`: 中身が乱数の小さなモデルで、途中の値、音声、読みを chibi-runtime(コミット `5108208`、32 ビット小数で計算)と比べる。期待する値は `tests/fixtures/make.sh` で作り直せる。
- `cargo run --release --example reference -- <フォルダ>`: 公開モデルの途中の値と音声を、本家の PyTorch 版と比べる。
- `cargo run --release --example bench -- <フォルダ>`: 声のモデルの速さを測る。1 スレッドで 15 文を続けて合成し、最初の 1 回を捨てて 5 回の中央値を出す。

`<フォルダ>` には、`chibi-tts-bench` の `make.sh` で作る `data` を渡す。

## もとにしたもの

計算の内容、読みと無声化の規則、乱数の作り方は、[chibi-tts](https://github.com/simulacra-inc/chibi-tts)、[chibi-yomi](https://github.com/simulacra-inc/chibi-yomi)、[chibi-runtime](https://github.com/simulacra-inc/chibi-runtime)(いずれも Simulacra、Apache-2.0)に合わせている。モデルも Apache-2.0。
