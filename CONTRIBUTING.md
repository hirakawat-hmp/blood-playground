# 運用ルール

## 変更の流れ

1. `main` からブランチを切る。`main` には直接 push しない。
2. 手元で `mise run test:changed` を動かす。CI と同じ判定で、変更したプロトタイプだけを確かめる。新しいファイルは `git add` してから動かす。
3. PR を作る。1 つの PR で触るプロトタイプは、なるべく 1 つにする。
4. `ci` が通ったら、squash でマージする。

`main` は GitHub の保護ルールで守っていて、直接の push、強制 push、削除、`ci` が通っていない PR のマージはできない。

## CI

[ci](.github/workflows/ci.yml) が、PR を更新したときと `main` に入ったときに動く。対象のプロトタイプごとに、次を順に実行する。

| 言語 | 実行するもの |
| --- | --- |
| Blood | `blood check`、`blood test`、`blood build` |
| Rust | `cargo fmt --check`、`cargo clippy`(警告も失敗にする)、`cargo nextest run`、`cargo test --doc`(doctest だけ) |

| 変更した場所 | 対象 |
| --- | --- |
| プロトタイプのディレクトリ | そのディレクトリの全パッケージ(Rust はワークスペース単位) |
| ルートの `mise.toml`、`rustfmt.toml`、`ci.yml` | 全プロトタイプ |
| `bench/` や README などそれ以外 | なし(`ci` は成功になる) |

- PR では、最後のコミットだけでなく PR 全体の変更を見る。途中のコミットで壊したものを見逃さないため。
- テストがなくても失敗にはしない。
- Blood で `entry` がないライブラリは `build` を省く。
- Rust のドキュメント内のテスト(doctest)は、nextest が対応していないので `cargo test --doc` で動かす。ライブラリがないプロトタイプでは省く。

## ほかのプロトタイプを使う

リリース済みの版(タグ)を指定すれば、ほかのプロトタイプに依存してよい。隣のディレクトリを直接参照(Blood の `.Path`、Rust の `path`)はしない。依存先だけを変えたときに、依存元が CI の対象にならないため。

1. 使われる側は、`package.blood` か `Cargo.toml` の `version` を上げて `main` にマージし、そのコミットに `<ディレクトリ名>-v<version>` のタグを付ける。

   ```sh
   git switch main && git pull
   git tag greeter-v0.1.0
   git push origin greeter-v0.1.0
   ```

2. 使う側は、自分のディレクトリでタグを指定して追加する。`package.lock` や `Cargo.lock` もコミットする。

   ```sh
   # Blood
   blood pkg add github:hirakawat-hmp/blood-playground@greeter-v0.1.0 --path greeter
   # Rust
   cargo add greeter --git https://github.com/hirakawat-hmp/blood-playground --tag greeter-v0.1.0
   ```

- 使う側は、指定した版のまま変わらない。新しい版にするときは、新しいタグで依存を書き換える PR を作り、CI で確かめる。
- 一度付けたタグは動かさない。直すときは版を上げる。
- 依存先も、使う側の Blood や Rust の版でコンパイルされる。版の更新で依存先が動かなくなったら、直した版をリリースして取り込む。

## Blood の更新 PR

`blood-update` が作る PR には、全プロトタイプのテスト結果が `blood-test` として付く。ただし、`main` の保護ルールが求めるのは `ci` で、`blood-test` だけではマージできない。GitHub の制限で、ワークフローが作った PR の `ci` は承認するまで動かないので、次の順に進める。

1. `blood-test` が成功していることを確かめる。
2. PR の画面で「Approve workflows to run」を押す。PR が新しい版に更新されたら、もう一度押す。
3. `ci` が通ったら、squash でマージする。

失敗したら、その PR で直すか、該当のプロトタイプを元の版に固定する([README](README.md#ディレクトリごとに版やツールを変える))。

## ワークフローを追加、変更するとき

- 処理は `mise.toml` のタスクに書き、ワークフローからは `mise run` で呼ぶ。手元でも同じものを動かせるようにするため。
- プロトタイプごとにワークフローを増やさない。`ci` が自動で対象にする。デプロイなど、そのプロトタイプだけの処理は別のファイルにしてよい。
- `permissions: {}` から始め、必要な権限だけをジョブに付ける。`timeout-minutes` も必ず書く。
- 使う action は GitHub 公式と `jdx/mise-action` を基本にする。ほかを使うときは、コミットの SHA で固定する。
- 公開リポジトリなので、鍵やトークンはファイルに書かず GitHub の Secrets に置く。`pull_request_target` は使わない。
- 定期実行は、リポジトリに 60 日動きがないと GitHub に止められる。止まったら Actions の画面から有効に戻す。
