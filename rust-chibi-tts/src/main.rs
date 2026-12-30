use std::fs;
use std::process::ExitCode;
use std::time::Instant;

use rust_chibi_tts::{Model, Options, Reader, speak, wav};

const USAGE: &str = "\
使い方: rust-chibi-tts [オプション] <文章>
  例: rust-chibi-tts \"こんにちは。今日はいい天気ですね。\"

  --models <フォルダ>    モデルの置き場所(既定: models)
  --voice <名前>         声(既定: モデルの最初の声)
  --output <ファイル>    書き出す WAV(既定: out.wav)
  --speed <数>           速さ(既定: 1)
  --pitch-shift <数>     声の高さに足す値。0.058 で約半音(既定: 0)
  --pitch-range <数>     抑揚の大きさ(既定: 1)
  --seed <数>            雑音を決める数(既定: 0)
";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "--help" || a == "-h") {
        print!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    match run(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(why) => {
            eprintln!("{why}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: Vec<String>) -> Result<(), String> {
    let mut options = Options::default();
    let (mut folder, mut output) = ("models".to_owned(), "out.wav".to_owned());
    let mut voice = None;
    let mut text = None;
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        if !arg.starts_with("--") {
            if text.replace(arg).is_some() {
                return Err("文章は 1 つだけ渡してください".into());
            }
            continue;
        }
        let value = args.next().ok_or_else(|| format!("{arg} の値がありません"))?;
        let number = || value.parse::<f32>().map_err(|_| format!("{arg} には数を指定してください"));
        match arg.as_str() {
            "--models" => folder = value,
            "--voice" => voice = Some(value),
            "--output" => output = value,
            "--speed" => options.speed = number()?,
            "--pitch-shift" => options.pitch_shift = number()?,
            "--pitch-range" => options.pitch_range = number()?,
            "--seed" => {
                options.seed = value.parse().map_err(|_| "--seed には 0 以上の整数を指定してください")?;
            }
            _ => return Err(format!("{arg} というオプションはありません")),
        }
    }
    let text = text.ok_or("文章がありません。使い方は --help で見られます")?;

    let read = |name: &str| {
        fs::read(format!("{folder}/{name}"))
            .map_err(|e| format!("{folder}/{name} を開けません({e})。fetch-models.sh で取得できます"))
    };
    let words = String::from_utf8(read("words.tsv")?).map_err(|_| "words.tsv が UTF-8 ではありません")?;
    let reader = Reader::new(&read("chibi-yomi-int4.gguf")?, &words).map_err(|e| e.to_string())?;
    let model = Model::new(&read("chibi-tts-int4.gguf")?).map_err(|e| e.to_string())?;
    let voice = match voice {
        None => 0,
        Some(name) => model.voices().iter().position(|v| *v == name).ok_or_else(|| {
            format!("{name} という声はありません。使えるのは {}", model.voices().join("、"))
        })?,
    };

    let start = Instant::now();
    let audio = speak(&reader, &model, &text, voice, &options).map_err(|e| e.to_string())?;
    if audio.is_empty() {
        return Err("読めるところがありません".into());
    }
    let took = start.elapsed().as_secs_f64();
    fs::write(&output, wav::encode(&audio, model.sample_rate()))
        .map_err(|e| format!("{output} に書けません: {e}"))?;
    let seconds = audio.len() as f64 / f64::from(model.sample_rate());
    println!("{output}: {seconds:.2} 秒の音声を {:.1} ms で作成({:.0} 倍速)", took * 1e3, seconds / took);
    Ok(())
}
