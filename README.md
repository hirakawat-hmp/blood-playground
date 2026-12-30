# blood-playground

[Blood](https://github.com/anomalyco/blood) で書いたプロトタイプ置き場。1 ディレクトリ = 1 プロトタイプ(独立した Blood パッケージ)。

```
.
├── mise.toml          # 全体の基準になる Blood の版
├── prototype-a/
│   ├── package.blood
│   └── main.blood
└── prototype-b/
    ├── mise.toml      # 別の版やツールが要るときだけ置く
    ├── package.blood
    └── main.blood
```

## 準備

- [mise](https://mise.jdx.dev/) 2026.12.17 以降(古ければ `mise self-update` か、入れたパッケージマネージャーで更新)
- macOS 15 以降(Apple シリコン)なら Xcode Command Line Tools、Linux(glibc 2.27 以降)なら Clang 16 以降

```sh
mise trust
mise install
blood --version
```

`blood` が見つからないときは、[mise をシェルで有効にする](https://mise.jdx.dev/getting-started.html)か、`mise exec -- blood ...` で動かす。

## プロトタイプを追加する

リポジトリのルートで:

```sh
blood new my-app
cd my-app
blood test
blood run
```

`package.blood`、`main.blood`、`.gitignore` などは `blood new` が作る。文法は `blood guide`、標準ライブラリは `blood guide std` で見られる。

PR を作ると、変更したプロトタイプだけが CI で確かめられる。手元では `mise run test:changed` で同じことができる。進め方は [運用ルール](CONTRIBUTING.md) を参照。

## ディレクトリごとに版やツールを変える

そのディレクトリに `mise.toml` を置く。ルートの設定を引き継ぎ、書いたツールだけが上書きされる。

```toml
[tools]
blood = "0.0.26"
```

Blood は 1.0 まで互換性がないので、ルートの版を上げると既存のプロトタイプが動かなくなることがある。直さずに残すものは、この方法で元の版に固定する。

版は `mise.toml` だけで管理する。`package.blood` に `toolchain` を書くと、mise の版と関係なく Blood が自分で版を切り替える。

## Blood の更新

[blood-update](.github/workflows/blood-update.yml) が毎朝 7 時ごろ(日本時間)に新版を確認し、あればルートの `mise.toml` を更新する PR を作る。出て 24 時間たった版だけが対象。

- 全プロトタイプのテストとビルドの結果が、`blood-test` として PR に付く。手元では `mise run test` で同じテストを動かせる。
- PR をためても 1 本のまま、最新版に置き換わる。取り込みたいときにマージする。
- 自前の `mise.toml` で Blood の版を固定したディレクトリは、更新されない。

動かすには、GitHub の Settings > Actions > General で「Allow GitHub Actions to create and approve pull requests」を有効にする。すぐ確認したいときは、Actions の画面から手動で実行する。
