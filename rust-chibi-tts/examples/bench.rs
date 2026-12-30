//! bench/chibi-tts の条件で、声と読みのモデルの速さを測る。
//!
//!   cargo run --release --example bench -- <bench/chibi-tts の data フォルダ> [--rounded | --bf16]

use std::fs;
use std::time::Instant;

use rust_chibi_tts::{Model, Options, Precision, Reader, Words, speak};

fn main() {
    let folder = std::env::args().nth(1).expect("data フォルダを指定してください");
    let precision = match std::env::args().nth(2).as_deref() {
        None => Precision::Exact,
        Some("--rounded") => Precision::Rounded,
        Some("--bf16") => Precision::Halves,
        Some(other) => panic!("{other} というオプションはありません"),
    };
    let read = |name: &str| fs::read(format!("{folder}/{name}")).unwrap_or_else(|e| panic!("{name}: {e}"));
    let text = |name: &str| String::from_utf8(read(name)).unwrap();
    let model = Model::new(&read("models/chibi-tts-int4.gguf"), precision).unwrap();
    let mut reader = Reader::new(&read("models/chibi-yomi-int4.gguf"), precision).unwrap();
    reader.words = Words::parse(&text("models/words.tsv")).unwrap();
    let tsv = text("bench.tsv");
    let lines: Vec<Vec<&str>> = tsv.lines().map(|line| line.split('\t').collect()).collect();
    let numbers = |cell: &str| cell.split(' ').map(|n| n.parse().unwrap()).collect::<Vec<usize>>();
    let read_all = || -> Vec<_> {
        let read = |cells: &Vec<&str>| reader.read(cells[0], &Words::default()).unwrap().unwrap().utterance();
        lines.iter().map(read).collect()
    };
    let utterances = read_all();
    for (utterance, cells) in utterances.iter().zip(&lines) {
        assert_eq!(utterance.ids(), numbers(cells[1]), "{}", cells[0]);
        assert_eq!(utterance.pitches(), numbers(cells[2]), "{}", cells[0]);
    }

    let mut samples = 0;
    let voice = median(|| {
        let speak =
            |(seed, u)| model.speak(u, 0, &Options { seed, ..Default::default() }).unwrap().audio.len();
        samples = (0..).zip(&utterances).map(speak).sum();
    });
    let seconds = samples as f64 / f64::from(model.sample_rate());
    println!("声: {seconds:.2} 秒の音声を {:.0} ms で作成({:.0} 倍速)", voice * 1e3, seconds / voice);
    println!("読み: {:.0} ms", median(|| drop(read_all())) * 1e3);

    // ここまでは 1 スレッド。文章を渡して音声ができるまでは、文ごとに手分けできる
    let text: String = lines.iter().map(|cells| cells[0]).collect();
    let read = |sentence: &str| Ok(reader.read(sentence, &Words::default())?.map(|r| r.utterance()));
    for threads in [1, std::thread::available_parallelism().map_or(1, usize::from)] {
        let whole =
            median(|| drop(speak(&model, &text, 0, &Options::default(), threads, read, None).unwrap()));
        println!("読みと声、{threads} スレッド: {:.0} ms({:.0} 倍速)", whole * 1e3, seconds / whole);
    }
}

/// 最初の 1 回を捨てた、5 回の中央値(秒)。
fn median(mut work: impl FnMut()) -> f64 {
    work();
    let mut times: [f64; 5] = std::array::from_fn(|_| {
        let start = Instant::now();
        work();
        start.elapsed().as_secs_f64()
    });
    times.sort_by(f64::total_cmp);
    times[2]
}
