<p align="center">
  <img src="assets/header.svg" alt="Blood / Rust playground" width="100%">
</p>

# blood-playground

[Blood](https://github.com/anomalyco/blood) と [Rust](https://www.rust-lang.org/) で書いたプロトタイプ置き場。

> [!NOTE]
> ここはあくまでプレイグラウンド。プロダクトにするときは、[別のリポジトリに切り出す](#プロダクトにするとき)。

## プロトタイプ

| ディレクトリ | 言語 | 内容 |
| --- | --- | --- |
| [blood-chibi-tts](blood-chibi-tts) | Blood | 日本語音声合成モデル [chibi-tts](https://github.com/simulacra-inc/chibi-tts) の推論を一から書いたもの |
| [rust-chibi-tts](rust-chibi-tts) | Rust | 同じものの Rust 版 |
| [rust-irodori-tts](rust-irodori-tts) | Rust | 日本語音声合成モデル [Irodori-TTS](https://github.com/Aratako/Irodori-TTS) の推論を 一から書いたもの。CPU と GPU(wgpu)で動く |

複数のプロトタイプを同じ条件で照合、計測する道具は、プロトタイプと分けて `bench/` に置く。

| ディレクトリ | 対象 |
| --- | --- |
| [bench/chibi-tts](bench/chibi-tts) | `blood-chibi-tts` と `rust-chibi-tts` を本家と比べる |
| [bench/irodori-tts](bench/irodori-tts) | `rust-irodori-tts` を公式、irodori-cpu と比べる |

## 構成

1 ディレクトリ = 1 プロトタイプ(独立したパッケージ)。同じものを両方の言語で作るときは、`blood-chibi-tts` と `rust-chibi-tts` のように言語名を頭に付ける。

```
.
├── mise.toml          # 全体の基準になる Blood と Rust の版、確認用のタスク
├── rustfmt.toml       # Rust 共通の書式
├── bench/             # 照合、計測の道具(対象ごとに 1 ディレクトリ)
├── prototype-a/       # Blood
│   ├── package.blood
│   └── main.blood
└── prototype-b/       # Rust
    ├── mise.toml      # 別の版やツールが要るときだけ置く
    ├── Cargo.toml
    ├── Cargo.lock
    └── src/main.rs
```

## 準備

- [mise](https://mise.jdx.dev/) 2026.12.17 以降(古ければ `mise self-update` か、入れたパッケージマネージャーで更新)
- macOS 15 以降(Apple シリコン)なら Xcode Command Line Tools、Linux(glibc 2.27 以降)なら Clang 16 以降

```sh
mise trust
mise install
blood --version
cargo --version
```

Rust は mise が rustup を通して入れる。rustup がなければ、それも入る。

`blood` や `cargo` が見つからないときは、[mise をシェルで有効にする](https://mise.jdx.dev/getting-started.html)か、`mise exec -- blood ...` のように動かす。

## プロトタイプを追加する

### Blood

リポジトリのルートで:

```sh
blood new my-app
cd my-app
blood test
blood run
```

`package.blood`、`main.blood`、`.gitignore` などは `blood new` が作る。文法は `blood guide`、標準ライブラリは `blood guide std` で見られる。

### Rust

リポジトリのルートで:

```sh
cargo new my-app
cd my-app
cargo nextest run
cargo run
```

- テストは `cargo test` ではなく [cargo-nextest](https://nexte.st/) で動かす。ドキュメント内のテスト(doctest)だけは nextest が対応していないので、`cargo test --doc` を使う。
- `Cargo.lock` もコミットする。CI は `--locked` で動くので、ないと失敗する。
- クレートを分けたいときは、そのディレクトリの中でワークスペースにする。リポジトリのルートには `Cargo.toml` を置かない。

どちらの言語でも、追加したら上の[プロトタイプ](#プロトタイプ)の表に 1 行足す。

### 確かめる

PR を作ると、変更したプロトタイプだけが CI で確かめられる。手元では `mise run test:changed` で同じことができる。進め方は [運用ルール](CONTRIBUTING.md) を参照。

## プロダクトにするとき

このリポジトリの中では育てず、別のリポジトリに切り出す。リポジトリのルートで次を実行すると、そのディレクトリの履歴だけを持つブランチができる。

```sh
git subtree split --prefix=my-app -b my-app-split
git push <新しいリポジトリの URL> my-app-split:main
```

- ルートの `mise.toml` に書いた Blood や Rust の版は付いてこない。新しいリポジトリの `mise.toml` に書く。Rust なら `rustfmt.toml` もコピーする。
- CI も付いてこないので、新しいリポジトリで用意する。

## ディレクトリごとに版やツールを変える

そのディレクトリに `mise.toml` を置く。ルートの設定を引き継ぎ、書いたツールだけが上書きされる。

```toml
[tools]
blood = "0.0.26"
```

Blood は 1.0 まで互換性がないので、ルートの版を上げると既存のプロトタイプが動かなくなることがある。直さずに残すものは、この方法で元の版に固定する。

版は `mise.toml` だけで管理する。

- `package.blood` に `toolchain` を書くと、mise の版と関係なく Blood が自分で版を切り替える。
- `rust-toolchain.toml` を置いても、mise の版が優先されて効かない。WebAssembly などのターゲットを足すときも `mise.toml` に書く。

```toml
[tools]
rust = { version = "1.101.0", components = "clippy,rustfmt", targets = "wasm32-unknown-unknown" }
```

## Blood の更新

[blood-update](.github/workflows/blood-update.yml) が毎朝 7 時ごろ(日本時間)に新版を確認し、あればルートの `mise.toml` を更新する PR を作る。出て 24 時間たった版だけが対象。

- 全プロトタイプのテストとビルドの結果が、`blood-test` として PR に付く。手元では `mise run test` で同じテストを動かせる。
- PR をためても 1 本のまま、最新版に置き換わる。取り込みたいときに、[運用ルールの手順](CONTRIBUTING.md#blood-の更新-pr)でマージする。
- 自前の `mise.toml` で Blood の版を固定したディレクトリは、更新されない。

動かすには、GitHub の Settings > Actions > General で「Allow GitHub Actions to create and approve pull requests」を有効にする。すぐ確認したいときは、Actions の画面から手動で実行する。

## Rust の更新

Rust と cargo-nextest は自動では更新しない。上げるときは、ルートの `mise.toml` の版を書き換えて PR を作る。全プロトタイプが CI の対象になる。
