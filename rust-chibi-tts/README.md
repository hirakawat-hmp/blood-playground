<p align="center">
  <img src="assets/header.svg" alt="rust-chibi-tts" width="100%">
</p>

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
| `src/simd.rs` | CPU にある命令を調べて使い分ける計算 |
| `src/avx512.rs`、`src/avx512/wave.rs`、`src/amx.rs` | AVX-512 と AMX がある CPU で使う、8 ビットの行列と attention、波形作り |
| `src/avx512/halves.rs` | 16 ビット小数 2 つに分けて掛ける行列と attention |
| `src/parallel.rs` | 文ごとの手分け |
| `src/gguf.rs`、`src/load.rs` | モデルのファイルを読み、4 ビットなどの重みを 32 ビット小数に展開する |

- 行列は、ふつうは 32 ビット小数で掛ける。`--rounded` を付けると 8 ビットに丸めて整数で掛け、結果が少し変わる(本家の chibi-runtime も 8 ビットに丸める)。速くなるのは AVX-512 VNNI がある CPU だけで、AMX もあるとさらに速い。
- `--bf16` を付けると、32 ビット小数を 16 ビット小数(bfloat16)2 つの和に分け、AMX で 3 回掛けて足す。結果は 32 ビット小数とほとんど同じになる。使うのは AMX-BF16 がある CPU だけで、ほかの CPU では 32 ビット小数のまま計算する。
- AVX-512 と AMX(Linux だけ)は、あるかどうかを動かすときに調べて使う。`--bf16` のほかは、どの命令を使っても、できる音声は 1 ビットも変わらない。
- 何文かある文章は、長い文から順に、文ごとに手分けして作る。`--threads` でスレッドの数を決められ、いくつにしても同じ音声になる。1 文だけなら速くならない。
- 対象は本家の推論(文章から音声を作る部分)で、学習、評価、声の追加、GPU での計算、safetensors の読み込みはない。

## 本家との照合

- `cargo nextest run`: 中身が乱数の小さなモデルで、途中の値、音声、読みを chibi-runtime(コミット `5108208`、32 ビット小数で計算)と比べる。期待する値は `tests/fixtures/make.sh` で作り直せる。
- `cargo run --release --example reference -- <フォルダ>`: 公開モデルの途中の値と音声を、本家の PyTorch 版と比べる。
- `cargo run --release --example bench -- <フォルダ>`: 声と読みのモデルの速さを測る。1 スレッドで 15 文を続けて処理し、最初の 1 回を捨てて 5 回の中央値を出す。続けて、文章を渡してから音声ができるまでを、1 スレッドと、CPU の数だけのスレッドで測る。

`<フォルダ>` には、`bench/chibi-tts` の `make.sh` で作る `data` を渡す。どちらの例も、`--rounded` を付けると 8 ビットに丸める計算、`--bf16` を付けると 16 ビット小数に分ける計算を調べる。

| | 32 ビット小数 | 16 ビット小数 2 つに分ける | 8 ビットに丸める |
| --- | --- | --- | --- |
| 記号ごとの長さの一致 | 133 / 133 | 133 / 133 | 131 / 133(違いは 1 フレーム) |
| 途中の値の差の最大 | 1e-5(F0 は 3e-4 Hz) | 1e-4(F0 は 2.2e-3 Hz) | hidden 0.052、prosody 0.12、F0 3.7 Hz、acoustic 0.33 |
| 音声の SN 比 | 56〜101 dB | 46〜100 dB | 比べない(F0 の差で位相がずれるため) |
| 声のモデルが 15 文(55.9 秒)を作る時間 | 520 ms(107 倍速) | 283 ms(197 倍速) | 183 ms(306 倍速) |
| 読みのモデルが 15 文を読む時間 | 150 ms | 72 ms | 28 ms |
| 両方で 15 文を作る時間、1 スレッド | 678 ms(82 倍速) | 365 ms(153 倍速) | 214 ms(261 倍速) |
| 同じく、4 スレッド | 172 ms(325 倍速) | 90 ms(621 倍速) | 57 ms(980 倍速) |
| 短い 1 文をコマンドで作る時間(読み込みから書き出しまで) | 46 ms | 45 ms | 28 ms |

差は PyTorch 版と比べたもの。時間は AVX-512 と AMX がある Xeon の仮想マシン(4 vCPU)で測り、コマンドの行と、書いてある行のほかは 1 スレッド。8 ビットに丸めると、本家のコーパス(17,575 項目)のうち 81 文で、声のモデルに渡す読みが 32 ビット小数のときと変わった。

本家の test 208 文を 16 ビット小数 2 つに分けて作ると、読みと音の長さは 32 ビット小数とすべて同じで、声の高さの差は平均 0.001 セントだった。音声認識モデルで調べた音素誤り率も、どちらも 0.64% で同じだった(8 ビットに丸めると 0.63%)。

## もとにしたもの

計算の内容、読みと無声化の規則、乱数の作り方は、[chibi-tts](https://github.com/simulacra-inc/chibi-tts)、[chibi-yomi](https://github.com/simulacra-inc/chibi-yomi)、[chibi-runtime](https://github.com/simulacra-inc/chibi-runtime)(いずれも Simulacra、Apache-2.0)に合わせている。モデルも Apache-2.0。
