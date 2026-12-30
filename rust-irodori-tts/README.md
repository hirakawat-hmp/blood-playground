<p align="center">
  <img src="assets/header.svg" alt="rust-irodori-tts" width="100%">
</p>

# rust-irodori-tts

日本語音声合成モデル [Irodori-TTS](https://github.com/Aratako/Irodori-TTS) の推論を Rust で一から書いたもの。文章を渡すと 48 kHz の音声を作る。参照の音声を渡すとその声で読み、話し方を言葉で指定することもできる。CPU だけでも動き、GPU も使える。できるだけ速くするために作っている。

対象は、4 回の計算で音声を作る [Irodori-TTS v5-Small-MF](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF)(13 億パラメータ)。

## 使い方

```sh
./fetch-model.sh    # 公開モデルを models/ に取得(1.6 GB)
cargo run --release -- --output hello.wav "こんにちは。今日はいい天気ですね。"
cargo run --release -- --voice me.wav "この声で読みます。"
cargo run --release -- --voice me.wav --style "とても嬉しそうに、弾んだ声で話している。" "合格しました!"
cargo run --release -- "<whisper>ここだけの話だけど、</whisper>[ため息]もう全部食べちゃった。"
```

`--voice` がないと、`--seed` ごとに違う声になる。60 秒に収まらない長さの文章は、自動で分けて同じ声で読む。前の音声の続きを作る `--previous`、長さの指定、1 行ずつ読む `--lines` などは `--help` で見られる。ライブラリとしては `Engine` を使う。

### GPU を使う

`--gpu` を付けると、時間のかかる部分(音声の潜在表現を作る本体と、波形の変換)を GPU で計算する。[wgpu](https://github.com/gfx-rs/wgpu) を使うので、Mac(Metal)、Windows(DirectX 12、Vulkan)、Linux(Vulkan)を同じプログラムで扱える。計算の正しさは、CPU 上で Vulkan を動かす SwiftShader で確かめた。実物の GPU ではまだ動かしておらず、速さも測っていない。

```sh
cargo run --release -- --gpu --voice me.wav "この声で読みます。"
```

GPU の計算は 32 ビット小数なので、既定の CPU の計算(8 ビット)より公式に近い音声になる。文章や声の特徴を読むモデルと、長さを決めるモデルは CPU で計算する。

参照の音声の音質は、作る音声にも写る。高い音が弱い録音を渡すと、こもった声になる(公式も同じ)。

参照の音声には、使ってよいと本人が認めた声を使う。公式の PyTorch 版と違い、作った音声に電子透かしは入らない。

## 動く CPU と速さ

15 文(62 秒)を、AMX がある Xeon の仮想マシンで作った時間。同じ 8 ビットのモデルで、C++ の実装 [irodori-cpu](https://github.com/nyosegawa/irodori-cpu) と交互に 5 回ずつ測った中央値。モデルと参照の音声の読み込みは含めない。

| | 1 スレッド | 4 スレッド | 最大メモリ(4 スレッド) |
| --- | --- | --- | --- |
| rust-irodori-tts | 10.4 秒(6.0 倍速) | 5.3 秒(11.8 倍速) | 861 MiB |
| irodori-cpu | 13.5 秒(4.7 倍速) | 6.9 秒(9.1 倍速) | 861 MiB |
| 公式の PyTorch 版(32 ビット小数、2 回の速い方) | | 44 秒(1.4 倍速) | 5,952 MiB |

4 スレッドの時間は、同じプログラムでも測るたびに 3 割ほど変わる。測り方は [bench/irodori-tts](../bench/irodori-tts) にある。

使う命令は、動かすときに調べて一番速いものを選ぶ。上の CPU で 4 スレッドのとき、使う命令を `--cpu` で制限すると、3〜5 秒の 1 文では次の速さになった。

| 命令 | ある CPU の例 | 速さ |
| --- | --- | --- |
| AMX | Xeon(Sapphire Rapids 以降) | 約 10 倍速 |
| AVX-512 VNNI | Xeon(Cascade Lake 以降)、Ryzen(Zen 4 以降) | 約 6 倍速 |
| AVX-VNNI | Core(Alder Lake 以降) | 約 2 倍速 |
| AVX2 | そのほかの x86-64 | 約 1 倍速 |
| なし(`portable`) | ARM(Apple シリコンなど) | 約 0.4 倍速 |

- x86-64 では AVX2 と FMA がある CPU(Intel は Haswell 以降)が要る。指定は `.cargo/config.toml` にある。ほかのクレートから使うときは、使う側にも同じ指定を書く。ないとビルドを止める。
- ARM 向けの命令はまだ使っていない。コンパイルできることだけを確かめていて、動かしてはいない。

## まだないもの

公式にあって、ここにはないもの。

- 40 回計算する v5-Small(言葉で声を作る機能を含む)と、DeNA の PDD 版(4 回、2 回)、軽いデコーダー
- 電子透かし(SilentCipher)
- LoRA、話者の埋め込み、計算済みの声のファイル(`.pt`)の読み込み
- 複数の文章をまとめて計算すること、学習

## 中身

| ファイル | 内容 |
| --- | --- |
| `src/lib.rs` | 文章の分割、長さの決定、声や続きの扱いなど、全体の流れ(`Engine`) |
| `src/normalize.rs`、`src/tokenizer.rs` | 文章の正規化と、記号への分割 |
| `src/text.rs` | 文章と話し方を読むモデル(ModernBERT) |
| `src/latent.rs`、`src/duration.rs` | 参照の音声と前の音声を読むモデル、長さを決めるモデル |
| `src/dit.rs`、`src/attention.rs`、`src/noise.rs` | 雑音から音声の潜在表現を作る本体。雑音は PyTorch と同じ数になる |
| `src/codec.rs`、`src/audio.rs` | 潜在表現と波形の変換(DAC-VAE)、WAV の読み書きと音量の調整 |
| `src/gpu.rs`、`src/gpu/` | wgpu での計算。行列の掛け算と、本体、波形の変換 |
| `src/linear.rs`、`src/kernels.rs`、`src/math.rs` | 行列の掛け算と、CPU の命令ごとの計算 |
| `src/gguf.rs`、`src/load.rs`、`src/buffer.rs`、`src/pool.rs` | モデルの読み込み、メモリ、スレッド |

- 行列は、重みも入力も 8 ビットに丸めて整数で掛ける。`--exact` を付けると 32 ビット小数で計算する。遅くなり、メモリも増える。
- 参照の音声を読むモデルの最初の段は、いつも 32 ビット小数で計算する。丸めると声がずれ、その声で読む音声が 3% ほど短くなったため。
- GPU には重みを 16 ビット小数で置き、計算は 32 ビット小数でする。GPU の特別な機能は使わない。
- AMX の命令は、Rust の安定版にまだ関数がないので `asm!` で書いている。

## 公式との照合

- `cargo nextest run`: 正規化、WAV、行列の計算などを、部品ごとに確かめる。モデル全体は、大きいので CI では確かめない。
- `cargo run --release --example reference -- <モデル> <フォルダ> <参照の WAV>`: 公開モデルの途中の値と音声を、公式の PyTorch 版(コミット `ee0d11b`)と比べる。`<フォルダ>` は [bench/irodori-tts](../bench/irodori-tts) の `dump.py` で作る。

文章だけ、参照の声、話し方の指定、タグ、前の音声の続きの 5 例の結果。

| | 32 ビット小数(`--exact`、F16 のモデル) | 8 ビット(既定) |
| --- | --- | --- |
| 記号への分割 | 全部一致 | 全部一致 |
| モデルが決める長さ | 差は 0.02 フレーム以下 | 差は 1.4 フレーム(0.06 秒)以下 |
| 音声の SN 比 | 30〜57 dB | 2〜11 dB(長さを公式に合わせて比べた) |

8 ビットの計算は、公式と同じ波形にはならない(irodori-cpu も同じ)。音声認識(Whisper large-v3-turbo)で 15 文を書き起こすと、文字の誤り率は 8 ビットが 5.2%、32 ビット小数が 4.5% だった。誤りの多くは「二十三度」と「23度」のような書き方の違い。人の耳での聞き比べはしていない。

## もとにしたもの

- 計算の内容と文章の扱い: [Irodori-TTS](https://github.com/Aratako/Irodori-TTS)(Aratako、MIT)。モデルも MIT
- モデルの変換済みファイル: [Irodori-TTS-v5-Small-MF-GGUF](https://huggingface.co/sakasegawa/Irodori-TTS-v5-Small-MF-GGUF)(sakasegawa)
- 8 ビットに丸める方式と、比べる相手: [irodori-cpu](https://github.com/nyosegawa/irodori-cpu)(nyosegawa、Apache-2.0)
