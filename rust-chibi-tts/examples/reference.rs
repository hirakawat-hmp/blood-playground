//! 本家の PyTorch 版が出した数値と比べる。長さが違うか、音声の SN 比が 40 dB 未満なら失敗する。
//!
//!   cargo run --release --example reference -- <chibi-tts-bench の data フォルダ>

use std::fs;
use std::path::Path;

use rust_chibi_tts::{Model, Options, Overrides, Utterance};

/// 32 ビットの値が並んだ npy ファイルの中身。
fn npy<T>(path: &Path, value: fn([u8; 4]) -> T) -> Vec<T> {
    let file = fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let start = 10 + usize::from(u16::from_le_bytes([file[8], file[9]]));
    file[start..].as_chunks().0.iter().map(|b| value(*b)).collect()
}

fn main() {
    let folder = std::env::args().nth(1).expect("data フォルダを指定してください");
    let folder = Path::new(&folder);
    let model = Model::new(&fs::read(folder.join("models/chibi-tts-int4.gguf")).unwrap()).unwrap();
    let mut cases: Vec<_> =
        fs::read_dir(folder.join("reference")).unwrap().map(|entry| entry.unwrap().path()).collect();
    cases.sort();
    for case in cases {
        let meta = fs::read_to_string(case.join("meta.json")).unwrap();
        let field = |name: &str| {
            let (_, rest) = meta.split_once(&format!("\"{name}\": ")).unwrap();
            rest.lines().next().unwrap().trim_end_matches(',').trim_matches('"')
        };
        let number = |name: &str| field(name).parse::<f32>().unwrap();
        let floats = |name: &str| npy(&case.join(name), f32::from_le_bytes);
        let integers = |name: &str| npy(&case.join(name), |b| u32::from_le_bytes(b) as usize);

        let utterance = Utterance::parse(field("layer1")).unwrap();
        assert_eq!(utterance.ids(), integers("ids.npy"));
        assert_eq!(utterance.pitches(), integers("stress.npy"));
        let options = Options {
            speed: number("speed"),
            pitch_shift: number("pitch_shift"),
            pitch_range: number("pitch_range"),
            ..Default::default()
        };
        let overrides = Overrides {
            noise: Some(floats("noise.npy")),
            phase_noise: case.join("phase_white.npy").exists().then(|| floats("phase_white.npy")),
            ..Default::default()
        };
        let voice = field("voice_index").parse().unwrap();
        let speech = model.speak_with(&utterance, voice, &options, overrides).unwrap();

        let s = &speech.stages;
        assert_eq!(s.durations, integers("durations.npy"));
        print!("{}: 長さは一致", case.file_name().unwrap().display());
        let stages = [
            ("hidden", &s.hidden),
            ("predicted", &s.predicted),
            ("prosody", &s.prosody),
            ("f0", &s.f0),
            ("acoustic", &s.acoustic),
        ];
        for (name, ours) in stages {
            let theirs = floats(&format!("{name}.npy"));
            assert_eq!(ours.len(), theirs.len());
            let worst = ours.iter().zip(&theirs).fold(0f32, |worst, (a, b)| worst.max((a - b).abs()));
            print!("、{name} {worst:.1e}");
        }
        let theirs = floats("audio.npy");
        assert_eq!(speech.audio.len(), theirs.len());
        let power = |values: &mut dyn Iterator<Item = f32>| values.map(|v| f64::from(v).powi(2)).sum::<f64>();
        let error = power(&mut speech.audio.iter().zip(&theirs).map(|(a, b)| a - b));
        let snr = 10.0 * (power(&mut theirs.iter().copied()) / error).log10();
        println!("、SN 比 {snr:.0} dB");
        assert!(snr >= 40.0);
    }
}
