//! 中身が乱数のモデルで、モデル全体の計算を確かめる。

mod common;

use rust_chibi_tts::{Error, Model, Options, Overrides, Precision, Reader, Utterance, Words, speak};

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
    let model = Model::new(&common::model(&common::SMALL), Precision::Exact).unwrap();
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
            phase_noise: None,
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
fn rounding_changes_the_values_only_a_little() {
    let u = utterance("ko1 N2 ni2 chi2 wa2 _ se1 ka2 i3 _");
    let speak = |precision, durations: Option<Vec<usize>>| {
        let model = Model::new(&common::model(&common::SMALL), precision).unwrap();
        let mut fix = |_: &[&'static str], frames: &mut [usize]| {
            if let Some(durations) = &durations {
                frames.copy_from_slice(durations);
            }
        };
        let overrides = Overrides { durations: Some(&mut fix), ..Default::default() };
        model.speak_with(&u, 0, &Options::default(), overrides).unwrap().stages
    };
    let exact = speak(Precision::Exact, None);
    let rounded = speak(Precision::Rounded, Some(exact.durations.clone()));
    for (name, a, b) in
        [("hidden", &exact.hidden, &rounded.hidden), ("acoustic", &exact.acoustic, &rounded.acoustic)]
    {
        let power = |values: &mut dyn Iterator<Item = f32>| values.map(|v| v * v).sum::<f32>();
        let error = power(&mut a.iter().zip(b).map(|(a, b)| a - b)) / power(&mut a.iter().copied());
        assert!(error > 0.0 && error.sqrt() < 0.05, "{name}: {}", error.sqrt());
    }
}

#[test]
fn splitting_into_halves_hardly_changes_the_values() {
    let u = utterance("ko1 N2 ni2 chi2 wa2 _ se1 ka2 i3 _");
    let speak = |precision| {
        let model = Model::new(&common::model(&common::SMALL), precision).unwrap();
        model.speak(&u, 0, &Options::default()).unwrap().stages
    };
    let (exact, halves) = (speak(Precision::Exact), speak(Precision::Halves));
    assert_eq!(exact.durations, halves.durations);
    for (name, a, b) in
        [("hidden", &exact.hidden, &halves.hidden), ("acoustic", &exact.acoustic, &halves.acoustic)]
    {
        let power = |values: &mut dyn Iterator<Item = f32>| values.map(|v| v * v).sum::<f32>();
        let error = power(&mut a.iter().zip(b).map(|(a, b)| a - b)) / power(&mut a.iter().copied());
        assert!(error.sqrt() < 1e-4, "{name}: {}", error.sqrt());
    }
}

#[test]
fn overrides_replace_the_values_in_between() {
    let model = Model::new(&common::model(&common::SMALL), Precision::Exact).unwrap();
    let (u, options) = (utterance("a1 _"), Options::default());
    let speak = |overrides: Overrides| model.speak_with(&u, 0, &options, overrides);
    // <bos> a _ <eos>
    let mut fixed = |symbols: &[&'static str], frames: &mut [usize]| {
        assert_eq!(symbols, ["<bos>", "a", "_", "<eos>"]);
        frames.copy_from_slice(&[4, 5, 0, 6]);
    };
    let speech = speak(Overrides { durations: Some(&mut fixed), ..Default::default() }).unwrap();
    assert_eq!(speech.stages.durations, [4, 5, 0, 6]);
    assert_eq!(speech.audio.len(), 15 * 256);

    let noise = Some(vec![0.0; 15 * 256]);
    let phase_noise = Some(vec![0.0; (2 * 15 + 3 + 4) * 257]);
    let quiet = speak(Overrides { durations: Some(&mut fixed), noise, phase_noise }).unwrap();
    assert_eq!(quiet.stages.f0, speech.stages.f0);
    assert_ne!(quiet.audio, speech.audio);

    let short = Overrides { noise: Some(vec![0.0; 3]), ..Default::default() };
    assert!(matches!(speak(short), Err(Error::Input(_))));
}

#[test]
fn limits_are_errors() {
    let model = Model::new(&common::model(&common::SMALL), Precision::Exact).unwrap();
    let u = utterance("a1");
    assert!(matches!(model.speak(&u, 2, &Options::default()), Err(Error::Input(_))));
    let fast = Options { speed: f32::NAN, ..Default::default() };
    assert!(matches!(model.speak(&u, 0, &fast), Err(Error::Input(_))));
    let long = utterance(&"a1 ".repeat(600));
    assert_eq!(model.speak(&long, 0, &Options::default()).unwrap_err(), Error::TooLong);
    let mut endless = |_: &[&'static str], frames: &mut [usize]| frames[1] = 3000;
    let frames = Overrides { durations: Some(&mut endless), ..Default::default() };
    assert_eq!(model.speak_with(&u, 0, &Options::default(), frames).unwrap_err(), Error::TooLong);
}

fn reader() -> Reader {
    let mut reader = Reader::new(&common::yomi(), Precision::Exact).unwrap();
    reader.words = Words::parse(common::WORDS).unwrap();
    reader
}

fn numbers(line: &str) -> Vec<usize> {
    line.split(' ').map(|n| n.parse().unwrap()).collect()
}

#[test]
fn reads_like_chibi_runtime() {
    let (reader, none) = (reader(), Words::default());
    let mut count = 0;
    for line in include_str!("fixtures/chibi-yomi.tsv").lines() {
        let cells: Vec<&str> = line.split('\t').collect();
        let read = reader.read(cells[0], &none).unwrap().unwrap().utterance();
        assert_eq!(read.ids(), numbers(cells[1]), "{}", cells[0]);
        assert_eq!(read.pitches(), numbers(cells[2]), "{}", cells[0]);
        count += 1;
    }
    assert_eq!(count, 8);
    assert_eq!(reader.read(" ", &none).unwrap(), None);
    // 半角カナなどは NFKC でそろえてから読む
    assert_eq!(reader.read("ﾃﾞｽ", &none).unwrap(), reader.read("デス", &none).unwrap());
    assert_eq!(reader.read(&"雨".repeat(25), &none).unwrap_err(), Error::TooLong);
}

/// 文ごとの音声がつながる。長すぎる文は分けて読む。
#[test]
fn speaks_every_sentence() {
    let (reader, model) = (reader(), Model::new(&common::model(&common::SMALL), Precision::Exact).unwrap());
    let read = |sentence: &str| Ok(reader.read(sentence, &Words::default())?.map(|r| r.utterance()));
    let heard = std::sync::Mutex::new(Vec::new());
    let shorten = |sentence: &str, symbols: &[&'static str], frames: &mut [usize]| {
        assert_eq!(symbols.len(), frames.len());
        heard.lock().unwrap().push(sentence.to_owned());
        frames.fill(1);
    };
    let text = format!("雨?{}", "今日は雨です、".repeat(4));
    let spoken = speak(&model, &text, 0, &Options::default(), 1, read, Some(&shorten)).unwrap();
    let heard = heard.lock().unwrap().clone();
    assert_eq!(heard, ["雨?", "今日は雨です、", "今日は雨です、", "今日は雨です、", "今日は雨です、"]);
    assert_eq!(
        spoken.utterances.iter().map(|(sentence, _)| sentence).collect::<Vec<_>>(),
        heard.iter().collect::<Vec<_>>()
    );
    let symbols: usize = spoken.utterances.iter().map(|(_, u)| u.ids().len()).sum();
    assert_eq!(spoken.audio.len(), 256 * symbols);
    assert_eq!(speak(&model, "", 0, &Options::default(), 1, read, None).unwrap().audio, []);

    // 同時に作っても同じ音声になる。途中で長すぎると分かった文があっても、後ろの文の乱数はずれない
    let slow = |sentence: &str, _: &[&'static str], frames: &mut [usize]| {
        frames.fill(if sentence == "雨雨。" { 10_000 } else { 2 });
    };
    let speak = |text: &str, threads, timing| {
        speak(&model, text, 0, &Options::default(), threads, read, Some(timing)).unwrap()
    };
    let text = "雨?今日は雨です。雨雨。今日は雨です。雨?";
    let (one, four) = (speak(text, 1, &slow), speak(text, 4, &slow));
    assert_eq!(one, four);
    let split = one.utterances.iter().map(|(sentence, _)| sentence.as_str()).collect::<String>();
    assert!(split.starts_with("雨?今日は雨です。雨") && one.utterances.len() > 5, "{:?}", one.utterances);
    assert_ne!(one.audio, speak(&text.replace("雨雨。", "雨。"), 1, &slow).audio);
}

/// 登録した単語は、モデルが何と読んでも、登録したとおりになる。
#[test]
fn registered_words_are_read_as_given() {
    let mut reader = reader();
    reader.words.extend(Words::parse("chibi-yomi-words 3\n雨\tア'メ\n今日\tキョ'ー\n").unwrap());
    let mut given = Words::default();
    given.add("雨", "'アメ").unwrap();
    let tokens = |given: &Words| reader.read("今日は雨", given).unwrap().unwrap().tokens;
    let (usual, once) = (tokens(&Words::default()), tokens(&given));
    assert!(usual.starts_with("キョ'ー") && usual.ends_with("ア'メ"), "{usual}");
    assert!(once.starts_with("キョ'ー") && once.ends_with("/アメ") | once.ends_with("_アメ"), "{once}");
}

#[test]
fn the_phase_can_be_kept_still() {
    let model = Model::new(&common::model(&common::SMALL), Precision::Exact).unwrap();
    let speak = |voice, phase_noise| {
        let options = Options { phase_noise, ..Default::default() };
        model.speak(&utterance("a1 _"), voice, &options).unwrap().audio
    };
    // 0 番の声は揺れ、1 番の声は揺れない
    assert_ne!(speak(0, Some(0.0)), speak(0, None));
    assert_eq!(speak(1, Some(0.0)), speak(1, None));
    assert_ne!(speak(1, Some(0.5)), speak(1, None));
}
