use std::io::{BufRead, Write};
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;
use std::{fs, io};

use rust_irodori_tts::{
    Audio, Cpu, Engine, Options, Precision, Speech, Voice, cpu, default_threads, limit_cpu,
};

const USAGE: &str = "\
使い方: rust-irodori-tts [オプション] <文章>
  例: rust-irodori-tts --voice me.wav \"こんにちは。今日はいい天気ですね。\"

読むもの(どちらか)
  <文章>                   <whisper>ささやき</whisper> や [ため息] のようなタグも書ける
  --lines                  標準入力から 1 行ずつ読み、<出力>-1.wav、<出力>-2.wav … に書く

声と話し方
  --voice <WAV>            この音声の声で読む。何度でも書け、つなげて 1 つの声にする
                           なければ、seed ごとに違う声になる
  --style <説明>           話し方。例: --style \"とても嬉しそうに、弾んだ声で話している。\"
  --previous <WAV>         この音声の続きを作る。--previous-text も要る
  --previous-text <文章>   続きを作る前の音声が話している文章
  --seed <数>              雑音を決める数(既定: 0)
  --count <数>             seed を変えて、いくつも作る(既定: 1)

長さ
  --seconds <数>           音声の長さ(既定: モデルが決める)
  --duration-scale <数>    モデルが決めた長さに掛ける数(既定: 1)
  --min-seconds <数>       長さの下限(既定: 0.5)
  --max-seconds <数>       長さの上限(既定: 60)
  --no-trim                話し終わったあとの無音を残す
  --no-split               60 秒に収まらない文章も、分けずに 1 回で作る(長さは 60 秒になる)

計算
  --gpu                    本体と波形の計算を GPU でする
  --steps <数>             計算の回数(既定: 4)
  --exact                  8 ビットに丸めず、32 ビット小数で計算する。遅い
  --threads <数>           使うスレッドの数(既定: CPU の数)
  --cpu <命令>             使う命令の上限。amx、avx512、avx2、portable(既定: 使える一番速いもの)

ファイル
  --model <ファイル>       モデル(既定: models/irodori-tts-v5-small-mf-q8.gguf)
  --output <ファイル>      書き出す WAV(既定: out.wav)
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
    let (mut model, mut output) = ("models/irodori-tts-v5-small-mf-q8.gguf".to_owned(), "out.wav".to_owned());
    let (mut texts, mut voices, mut previous, mut previous_text) = (Vec::new(), Vec::new(), None, None);
    let (mut precision, mut threads, mut lines, mut count) = (Precision::Int8, default_threads(), false, 1);
    let mut gpu = false;
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--lines" => lines = true,
            "--no-trim" => options.trim = false,
            "--no-split" => options.split = false,
            "--gpu" => gpu = true,
            "--exact" => precision = Precision::Exact,
            _ if !arg.starts_with("--") => texts.push(arg),
            _ => {
                let value = args.next().ok_or_else(|| format!("{arg} の値がありません"))?;
                let number = || value.parse::<f64>().map_err(|_| format!("{arg} には数を指定してください"));
                let whole =
                    || value.parse::<u64>().map_err(|_| format!("{arg} には 0 以上の整数を指定してください"));
                match arg.as_str() {
                    "--voice" => voices.push(value),
                    "--style" => options.style = Some(value),
                    "--previous" => previous = Some(value),
                    "--previous-text" => previous_text = Some(value),
                    "--seed" => options.seed = whole()?,
                    "--count" => count = whole()?.max(1),
                    "--seconds" => options.seconds = Some(number()?),
                    "--duration-scale" => options.duration_scale = number()?,
                    "--min-seconds" => options.min_seconds = number()?,
                    "--max-seconds" => options.max_seconds = Some(number()?),
                    "--steps" => options.steps = whole()? as usize,
                    "--threads" => threads = whole()?.max(1) as usize,
                    "--cpu" => {
                        limit_cpu(match value.as_str() {
                            "amx" => Cpu::Amx,
                            "avx512" => Cpu::Avx512,
                            "avx2" => Cpu::Avx2,
                            "portable" => Cpu::Portable,
                            _ => {
                                return Err(
                                    "--cpu には amx、avx512、avx2、portable のどれかを指定してください"
                                        .into(),
                                );
                            }
                        });
                    }
                    "--model" => model = value,
                    "--output" => output = value,
                    _ => return Err(format!("{arg} というオプションはありません")),
                }
            }
        }
    }
    if texts.len() > 1 || texts.is_empty() != lines {
        return Err("文章を 1 つ渡すか、--lines を付けてください。使い方は --help で見られます".into());
    }
    if previous.is_some() != previous_text.is_some() {
        return Err("--previous と --previous-text は、両方を指定してください".into());
    }

    let start = Instant::now();
    let mut engine =
        (if gpu { Engine::open_on_gpu } else { Engine::open })(Path::new(&model), precision, threads)
            .map_err(|e| {
                let hint = if Path::new(&model).exists() {
                    ""
                } else {
                    "。公開モデルは fetch-model.sh で取得できます"
                };
                format!("{model}: {e}{hint}")
            })?;
    if !gpu && cpu() < Cpu::Avx512 && precision == Precision::Int8 {
        eprintln!("注意: この CPU には AVX-512 VNNI も AMX もないので、遅くなります");
    }
    let clips = voices.iter().map(|path| wav(path)).collect::<Result<Vec<_>, _>>()?;
    let voice: Option<Voice> =
        (!clips.is_empty()).then(|| engine.voice(&clips)).transpose().map_err(|e| e.to_string())?;
    let previous = match (previous, previous_text) {
        (Some(path), Some(text)) => {
            Some(engine.previous(&wav(&path)?, &text).map_err(|e| format!("{path}: {e}"))?)
        }
        _ => None,
    };
    let gpu = engine.gpu().map(|name| format!("{name}、")).unwrap_or_default();
    println!("準備: {:.0} ms({gpu}{:?}、{threads} スレッド)", start.elapsed().as_secs_f64() * 1e3, cpu());

    let mut say = |text: &str, output: &str, options: &Options| {
        let start = Instant::now();
        let speech =
            engine.speak(text, voice.as_ref(), previous.as_ref(), options).map_err(|e| e.to_string())?;
        report(speech, output, start)
    };
    let (stem, end) = output.rsplit_once('.').unwrap_or((&output, "wav"));
    if lines {
        let mut n = 0;
        for line in io::stdin().lock().lines() {
            let line = line.map_err(|e| e.to_string())?;
            if !line.trim().is_empty() {
                n += 1;
                say(&line, &format!("{stem}-{n}.{end}"), &options)?;
            }
        }
        return Ok(());
    }
    for i in 0..count {
        let output = if count == 1 { output.clone() } else { format!("{stem}-{}.{end}", i + 1) };
        // 公式の実装と同じ間隔で seed をずらす
        let seed = options.seed.wrapping_add(i * 100_000);
        say(&texts[0], &output, &Options { seed, ..options.clone() })?;
    }
    Ok(())
}

fn wav(path: &str) -> Result<Audio, String> {
    let bytes = fs::read(path).map_err(|e| format!("{path} を開けません: {e}"))?;
    Audio::from_wav(&bytes).map_err(|e| format!("{path}: {e}"))
}

fn report(speech: Speech, output: &str, start: Instant) -> Result<(), String> {
    let took = start.elapsed().as_secs_f64();
    let Speech { mut audio, timing, parts } = speech;
    audio.limit();
    let folder = Path::new(output).parent().unwrap_or(Path::new(""));
    fs::create_dir_all(folder)
        .and_then(|()| fs::write(output, audio.to_wav()))
        .map_err(|e| format!("{output} に書けません: {e}"))?;
    let seconds = audio.samples.len() as f64 / f64::from(audio.rate);
    let ms = |t: std::time::Duration| t.as_secs_f64() * 1e3;
    let split = if parts.len() > 1 { format!("、{} 回に分割", parts.len()) } else { String::new() };
    println!(
        "{output}: {seconds:.2} 秒の音声を {:.0} ms で作成({:.1} 倍速、文章 {:.0}、本体 {:.0}、波形 {:.0} ms{split})",
        took * 1e3,
        seconds / took,
        ms(timing.text),
        ms(timing.sample),
        ms(timing.decode),
    );
    io::stdout().flush().map_err(|e| e.to_string())
}
