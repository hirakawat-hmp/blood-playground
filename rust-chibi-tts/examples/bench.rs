//! chibi-tts-bench の条件で、声のモデルの速さを測る。
//!
//!   cargo run --release --example bench -- <chibi-tts-bench の data フォルダ>

use std::fs;
use std::time::Instant;

use rust_chibi_tts::{Model, Options, Reader, Words};

fn main() {
    let folder = std::env::args().nth(1).expect("data フォルダを指定してください");
    let read = |name: &str| fs::read(format!("{folder}/{name}")).unwrap_or_else(|e| panic!("{name}: {e}"));
    let text = |name: &str| String::from_utf8(read(name)).unwrap();
    let model = Model::new(&read("models/chibi-tts-int4.gguf")).unwrap();
    let mut reader = Reader::new(&read("models/chibi-yomi-int4.gguf")).unwrap();
    reader.words = Words::parse(&text("models/words.tsv")).unwrap();
    let utterance = |line: &str| {
        let cells: Vec<&str> = line.split('\t').collect();
        let numbers = |cell: &str| cell.split(' ').map(|n| n.parse().unwrap()).collect::<Vec<usize>>();
        let utterance = reader.read(cells[0], &Words::default()).unwrap().unwrap().utterance();
        assert_eq!(utterance.ids(), numbers(cells[1]), "{}", cells[0]);
        assert_eq!(utterance.pitches(), numbers(cells[2]), "{}", cells[0]);
        utterance
    };
    let utterances: Vec<_> = text("bench.tsv").lines().map(utterance).collect();

    let mut samples = 0;
    let mut run = || {
        let start = Instant::now();
        let speak =
            |(seed, u)| model.speak(u, 0, &Options { seed, ..Default::default() }).unwrap().audio.len();
        samples = (0..).zip(&utterances).map(speak).sum();
        start.elapsed().as_secs_f64()
    };
    run();
    let mut times: [f64; 5] = std::array::from_fn(|_| run());
    times.sort_by(f64::total_cmp);
    let seconds = samples as f64 / f64::from(model.sample_rate());
    println!("{seconds:.2} 秒の音声を {:.0} ms で作成({:.0} 倍速)", times[2] * 1e3, seconds / times[2]);
}
