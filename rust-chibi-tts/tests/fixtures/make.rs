#[path = "../common/mod.rs"]
mod common;

use std::fmt::Write;

use chibi_core::{gguf, memory};
use chibi_yomi::layer1::layer1;
use chibi_yomi::words::Words;
use rust_chibi_tts::Utterance;

fn join<T: ToString>(values: impl IntoIterator<Item = T>) -> String {
    values.into_iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" ")
}

fn voice() -> String {
    let file = gguf::read(memory::leak_aligned(&common::model(&common::SMALL))).unwrap();
    let model = chibi_tts::model::Model::new(&file).unwrap();
    let mut out = String::new();
    let cases = [
        ("kyo3 o1 wa1 _ ha1 re3 <sp> de1 su1 _", 0, 0.9f32, 0.1f32, 0f32),
        ("a1 shi2 ta3 wa1 ?", 1, 1.25, 0.0, 1.3),
    ];
    for (text, voice, speed, pitch_shift, pitch_range) in cases {
        let u = Utterance::parse(text).unwrap();
        let options = chibi_tts::model::Options { voice, speed, pitch_shift, pitch_range, seed: 3 };
        let (speech, stages) = model.stages(u.ids(), u.pitches(), &options, None, None, None).unwrap();
        writeln!(out, "utterance\t{text}\t{voice}\t{speed}\t{pitch_shift}\t{pitch_range}\t3").unwrap();
        writeln!(out, "durations\t{}", join(&speech.durations)).unwrap();
        let values = [
            ("hidden", &stages.hidden),
            ("predicted", &stages.predicted),
            ("prosody", &stages.prosody),
            ("f0", &speech.f0),
            ("acoustic", &stages.acoustic),
            ("audio", &speech.audio),
        ];
        for (name, x) in values {
            let step = x.len() / 24 + 1;
            writeln!(out, "{name}\t{}\t{step}\t{}", x.len(), join(x.iter().step_by(step))).unwrap();
        }
    }
    out
}

/// 文は NFKC で書いておく。
fn reading() -> String {
    let file = gguf::read(memory::leak_aligned(&common::yomi())).unwrap();
    let model = chibi_yomi::model::Model::new(&file).unwrap();
    let words = Words::parse(common::WORDS).unwrap();
    let mut out = String::new();
    let texts = [
        "今日は雨です。",
        "雨?",
        "今日、雨",
        "Cool でデス!",
        "5kgのアイ",
        "アイアイアイ",
        "すすすす、すすす",
        "日日日日日は。",
    ];
    for text in texts {
        let (replaced, spans) = words.find(text, &Words::default());
        let output = model.read(&replaced, &spans).unwrap();
        let layer = layer1(&replaced, &output.tokens, &output.long).unwrap();
        let symbols: Vec<&str> = layer.symbols.iter().map(String::as_str).collect();
        let pitches: Vec<usize> = layer.pitch.iter().map(|p| usize::from(*p)).collect();
        let u = Utterance::new(&symbols, &pitches).unwrap();
        writeln!(out, "{text}\t{}\t{}", join(u.ids()), join(u.pitches())).unwrap();
    }
    out
}

fn main() {
    let folder = std::env::args().nth(1).expect("書き出すフォルダを指定してください");
    std::fs::write(format!("{folder}/chibi-runtime.tsv"), voice()).unwrap();
    std::fs::write(format!("{folder}/chibi-yomi.tsv"), reading()).unwrap();
}
