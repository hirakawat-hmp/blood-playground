#!/bin/sh
# 本家の chibi-runtime に、このフォルダの .tsv の値を計算させる。tests/common/mod.rs の仮のモデルを変えたら作り直す
set -eu
fixtures=$(cd "$(dirname "$0")" && pwd)
crate=$fixtures/../..
cd "$crate"
rm -rf target/fixtures
mkdir -p target/fixtures/make
cd target/fixtures
git clone -q https://github.com/simulacra-inc/chibi-runtime
git -C chibi-runtime checkout -q 5108208
# 入力を 8 ビットに丸めず、32 ビット小数で計算させる
matrix=chibi-runtime/crates/core/src/integer.rs
sed -i.bak 's/let integer = built/let integer = false \&\& built/' $matrix
! cmp -s $matrix $matrix.bak
cat > make/Cargo.toml <<EOF
[package]
name = "make"
version = "0.0.0"
edition = "2024"
[[bin]]
name = "make"
path = "$fixtures/make.rs"
[dependencies]
chibi-core = { path = "../chibi-runtime/crates/core" }
chibi-tts = { path = "../chibi-runtime/crates/tts" }
chibi-yomi = { path = "../chibi-runtime/crates/yomi" }
rust-chibi-tts = { path = "$crate" }
[workspace]
EOF
cd make
cargo run -q --release -- "$fixtures"
