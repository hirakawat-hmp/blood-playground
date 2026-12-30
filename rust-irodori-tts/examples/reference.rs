//! 公式の PyTorch 版の途中の値と比べる。値は bench/irodori-tts/dump.py で作る。
//!
//! 使い方: cargo run --release --example reference -- <モデル> <dump.py の出力先> <参照の WAV> [--exact] [--gpu] [--same-length]
//!
//! --same-length は、長さを公式に合わせる。8 ビットの計算だと長さが 1、2 フレーム変わり、そのままでは比べられない。

use std::collections::HashMap;
use std::path::Path;

use rust_irodori_tts::{Audio, Engine, Options, Precision, default_threads};

/// 32 ビットの値だけが入った npy ファイル。
fn npy(path: &Path) -> Option<Vec<f32>> {
    let bytes = std::fs::read(path).ok()?;
    let start = 10 + usize::from(u16::from_le_bytes([bytes[8], bytes[9]]));
    let whole = String::from_utf8_lossy(&bytes[10..start]).contains("<i4");
    let value = |b: &[u8; 4]| if whole { i32::from_le_bytes(*b) as f32 } else { f32::from_le_bytes(*b) };
    Some(bytes[start..].as_chunks::<4>().0.iter().map(value).collect())
}

/// 正しい値の大きさと、差の大きさの比(dB)。
fn snr(got: &[f32], want: &[f32]) -> f64 {
    let power = |x: &mut dyn Iterator<Item = f64>| x.map(|x| x * x).sum::<f64>();
    let signal = power(&mut want.iter().map(|x| f64::from(*x)));
    let noise = power(&mut got.iter().zip(want).map(|(a, b)| f64::from(a - b)));
    10.0 * (signal / noise).log10()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [model, folder, clip] = [0, 1, 2].map(|i| args.get(i).expect("引数が足りません").as_str());
    let exact = args.iter().any(|a| a == "--exact");
    let same_length = args.iter().any(|a| a == "--same-length");
    let gpu = args.iter().any(|a| a == "--gpu");
    let precision = if exact { Precision::Exact } else { Precision::Int8 };
    let mut engine = (if gpu { Engine::open_on_gpu } else { Engine::open })(
        Path::new(model),
        precision,
        default_threads(),
    )
    .unwrap();
    let clip = Audio::from_wav(&std::fs::read(clip).unwrap()).unwrap();
    let voice = engine.voice(std::slice::from_ref(&clip)).unwrap();
    let previous = engine.previous(&clip, "本日は晴天なり。").unwrap();
    let style = Some("とても嬉しそうに、弾んだ声で話している。".to_owned());
    let cases = [
        ("plain", "こんにちは。今日はとても良い天気ですね。", false, None, false),
        ("ref", "明日の会議は、午後三時から第二会議室で行います。", true, None, false),
        ("style", "え、本当に合格したの?おめでとう!", true, style, false),
        (
            "tags",
            "<whisper>ここだけの話なんだけど、</whisper>[ため息]実は<fast>もう全部食べちゃったんだ。</fast>",
            true,
            None,
            false,
        ),
        ("cont", "それでは、次のニュースです。", true, None, true),
    ];
    for (name, text, with_voice, style, with_previous) in cases {
        println!("{name}");
        let samples = npy(&Path::new(folder).join(format!("{name}.final.npy"))).map(|x| x.len() as f64);
        let seconds = samples.filter(|_| same_length).map(|x| x / 48_000.0);
        let mut seen: HashMap<String, usize> = HashMap::new();
        let mut trace = |stage: &str, got: &[f32]| {
            let n = seen.entry(stage.to_owned()).or_default();
            let file = match stage {
                "x" | "v" => format!("{name}.{stage}{n}.npy"),
                "frames" => format!("{name}.log_frames.npy"),
                "audio" => format!("{name}.final.npy"),
                _ if *n > 0 => return,
                _ => format!("{name}.{stage}.npy"),
            };
            *n += 1;
            let Some(mut want) = npy(&Path::new(folder).join(&file)) else {
                println!("  {file} がありません");
                return;
            };
            if stage == "frames" {
                want.iter_mut().for_each(|x| *x = x.exp_m1());
                println!("  frames {:.4}(公式 {:.4})", got[0], want[0]);
            } else if got.len() != want.len() {
                println!("  {stage} の数が違います: {} と {}", got.len(), want.len());
            } else {
                println!("  {stage} SN 比 {:.1} dB", snr(got, &want));
            }
        };
        engine
            .speak_traced(
                text,
                with_voice.then_some(&voice),
                with_previous.then_some(&previous),
                &Options { seed: 1, style, seconds, ..Options::default() },
                &mut trace,
            )
            .unwrap();
    }
}
