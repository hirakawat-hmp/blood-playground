//! 中身が乱数のモデルで、モデル全体の計算を確かめる。

mod common;

use rust_chibi_tts::{Error, Model, Options, Overrides, Utterance};

fn utterance(text: &str) -> Utterance {
    Utterance::parse(text).unwrap()
}

fn assert_close(name: &str, got: &[f32], line: &str, tolerance: f32) {
    let mut cells = line.split('\t').skip(1);
    let mut size = || cells.next().unwrap().parse::<usize>().unwrap();
    let (length, step) = (size(), size());
    assert_eq!(got.len(), length, "{name}");
    let want = cells.next().unwrap().split(' ').map(|v| v.parse::<f32>().unwrap());
    for (i, (got, want)) in got.iter().step_by(step).zip(want).enumerate() {
        assert!((got - want).abs() <= tolerance, "{name}[{}]: {got}、本家は {want}", i * step);
    }
}

/// chibi-runtime(5108208)のネイティブ版を 32 ビット小数で計算させた値と比べる。
#[test]
fn matches_chibi_runtime() {
    let model = Model::new(&common::model(&common::SMALL)).unwrap();
    let mut lines = include_str!("fixtures/chibi-runtime.tsv").lines();
    let mut count = 0;
    while let Some(head) = lines.next() {
        let cells: Vec<&str> = head.split('\t').collect();
        let number = |i: usize| cells[i].parse::<f32>().unwrap();
        let options = Options {
            speed: number(3),
            pitch_shift: number(4),
            pitch_range: number(5),
            seed: number(6) as u32,
        };
        let speech = model.speak(&utterance(cells[1]), cells[2].parse().unwrap(), &options).unwrap();
        let s = &speech.stages;
        let durations: Vec<String> = s.durations.iter().map(|d| d.to_string()).collect();
        assert_eq!(lines.next().unwrap(), format!("durations\t{}", durations.join(" ")));
        assert_close("hidden", &s.hidden, lines.next().unwrap(), 2e-5);
        assert_close("predicted", &s.predicted, lines.next().unwrap(), 2e-5);
        assert_close("prosody", &s.prosody, lines.next().unwrap(), 2e-5);
        assert_close("f0", &s.f0, lines.next().unwrap(), 2e-3);
        assert_close("acoustic", &s.acoustic, lines.next().unwrap(), 4e-5);
        // 高さの丸め誤差は、倍音の位相では何百倍にもなる
        assert_close("audio", &speech.audio, lines.next().unwrap(), 2e-2);
        count += 1;
    }
    assert_eq!(count, 2);
}

#[test]
fn overrides_replace_the_values_in_between() {
    let model = Model::new(&common::model(&common::SMALL)).unwrap();
    let (u, options) = (utterance("a1 _"), Options::default());
    let speak = |overrides| model.speak_with(&u, 0, &options, overrides);
    // <bos> a _ <eos>
    let durations = Some(vec![4, 5, 0, 6]);
    let speech = speak(Overrides { durations: durations.clone(), ..Default::default() }).unwrap();
    assert_eq!(speech.stages.durations, [4, 5, 0, 6]);
    assert_eq!(speech.audio.len(), 15 * 256);

    let noise = Some(vec![0.0; 15 * 256]);
    let phase_noise = Some(vec![0.0; (2 * 15 + 3 + 4) * 257]);
    let quiet = speak(Overrides { durations, noise, phase_noise }).unwrap();
    assert_eq!(quiet.stages.f0, speech.stages.f0);
    assert_ne!(quiet.audio, speech.audio);

    let short = Overrides { noise: Some(vec![0.0; 3]), ..Default::default() };
    assert!(matches!(speak(short), Err(Error::Input(_))));
    let wrong = Overrides { durations: Some(vec![1]), ..Default::default() };
    assert!(matches!(speak(wrong), Err(Error::Input(_))));
}

#[test]
fn limits_are_errors() {
    let model = Model::new(&common::model(&common::SMALL)).unwrap();
    let u = utterance("a1");
    assert!(matches!(model.speak(&u, 2, &Options::default()), Err(Error::Input(_))));
    let fast = Options { speed: f32::NAN, ..Default::default() };
    assert!(matches!(model.speak(&u, 0, &fast), Err(Error::Input(_))));
    let long = utterance(&"a1 ".repeat(600));
    assert_eq!(model.speak(&long, 0, &Options::default()).unwrap_err(), Error::TooLong);
    let frames = Overrides { durations: Some(vec![1, 3000, 1]), ..Default::default() };
    assert_eq!(model.speak_with(&u, 0, &Options::default(), frames).unwrap_err(), Error::TooLong);
}
