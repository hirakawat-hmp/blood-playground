use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;
use std::{fs, io};

use rust_chibi_tts::{Model, Options, Precision, Reader, Reading, Utterance, Words, limit_peak, speak, wav};

const USAGE: &str = "\
使い方: rust-chibi-tts [オプション] <文章>
  例: rust-chibi-tts \"こんにちは。今日はいい天気ですね。\"

読むもの(どれか 1 種類。--kana と --phonemes は、並べると順につなぐ)
  <文章>
  --text-file <ファイル>   文章の入った UTF-8 のファイル
  --kana <読み>            カナの読み。' のあとで声が下がり、/ は句の境目、_ は間
                           例: --kana \"ハ'シヲ/モ'ッテ_ハシ'ヲ/ワタル。\"
  --phonemes <読み>        音素の読み。1 拍ごとに 1 低、2 高、3 高くてこのあと下がる
                           例: --phonemes \"ko1 N2 ni2 chi2 wa2 _\"

単語の登録(何度でも書ける。あとに書いたものを優先する)
  --word <単語>=<読み>     例: --word \"深津=フカ'ツ\"。' を先頭に書くと平板、なければモデルが決める
  --words <ファイル>       辞書。1 行目は chibi-yomi-words 3、あとは単語、タブ、読み

話し方
  --voice <名前>           声(既定: モデルの最初の声)
  --speed <数>             速さ(既定: 1)
  --pitch-shift <数>       声の高さに足す値。0.058 で約半音(既定: 0)
  --pitch-range <数>       抑揚の大きさ(既定: 1)
  --phase-noise <数>       位相を揺らす幅(既定: 声ごとの値)
  --seed <数>              雑音を決める数(既定: 0)
  --no-peak-limit          大きすぎる音量を抑えない

計算
  --threads <数>           同時に作る文の数(既定: CPU の数)。できる音声は変わらない
  --bf16                   16 ビット小数に分けて速く計算する。結果は 32 ビット小数とほとんど同じ。
                           AMX-BF16 がない CPU では、32 ビット小数のまま計算する
  --rounded                8 ビットに丸めて速く計算する。結果は少し変わる。
                           AVX-512 VNNI がない CPU では、かえって遅い

ファイル
  --output <ファイル>      書き出す WAV(既定: out.wav)
  --models <フォルダ>      モデルの置き場所(既定: models)
  --model <ファイル>       声のモデル(既定: <フォルダ>/chibi-tts-int4.gguf)
  --yomi <ファイル>        読みのモデル(既定: <フォルダ>/chibi-yomi-int4.gguf)
  --dictionary <ファイル>  英単語の辞書(既定: <フォルダ>/words.tsv)
  --no-dictionary          英単語の辞書を使わない

  --read                   音声は作らず、1 文ずつ読みを JSON で表示する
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

enum Source {
    Text(String),
    Utterances(Vec<Utterance>),
}

fn run(args: Vec<String>) -> Result<(), String> {
    let mut options = Options::default();
    let (mut folder, mut output) = ("models".to_owned(), "out.wav".to_owned());
    let (mut model, mut yomi, mut dictionary, mut voice) = (None, None, None, None);
    let mut precision = Precision::Exact;
    let mut threads = std::thread::available_parallelism().map_or(1, usize::from);
    let (mut limit, mut use_dictionary, mut only_read) = (true, true, false);
    let (mut texts, mut utterances, mut words) = (Vec::new(), Vec::new(), Words::default());
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--no-peak-limit" => limit = false,
            "--no-dictionary" => use_dictionary = false,
            "--read" => only_read = true,
            "--rounded" => precision = Precision::Rounded,
            "--bf16" => precision = Precision::Halves,
            _ if !arg.starts_with("--") => texts.push(arg),
            _ => {
                let value = args.next().ok_or_else(|| format!("{arg} の値がありません"))?;
                let number = || value.parse::<f32>().map_err(|_| format!("{arg} には数を指定してください"));
                match arg.as_str() {
                    "--text-file" => texts.push(text(&value)?),
                    "--kana" => utterances.push(kana(&value)?),
                    "--phonemes" => utterances.push(Utterance::parse(&value).map_err(|e| e.to_string())?),
                    "--word" => {
                        let (word, reading) =
                            value.split_once('=').ok_or("--word は 単語=読み の形で指定してください")?;
                        words.add(word, reading).map_err(|e| e.to_string())?;
                    }
                    "--words" => words.extend(parse_words(&value)?),
                    "--voice" => voice = Some(value),
                    "--speed" => options.speed = number()?,
                    "--pitch-shift" => options.pitch_shift = number()?,
                    "--pitch-range" => options.pitch_range = number()?,
                    "--phase-noise" => options.phase_noise = Some(number()?),
                    "--seed" => {
                        options.seed =
                            value.parse().map_err(|_| "--seed には 0 以上の整数を指定してください")?;
                    }
                    "--threads" => {
                        let count = value.parse::<std::num::NonZeroUsize>();
                        threads = count.map_err(|_| "--threads には 1 以上の整数を指定してください")?.get();
                    }
                    "--output" => output = value,
                    "--models" => folder = value,
                    "--model" => model = Some(value),
                    "--yomi" => yomi = Some(value),
                    "--dictionary" => dictionary = Some(value),
                    _ => return Err(format!("{arg} というオプションはありません")),
                }
            }
        }
    }
    let source = match (texts.pop(), texts.is_empty(), utterances.is_empty()) {
        (Some(text), true, true) => Source::Text(text),
        (None, _, false) if !only_read => Source::Utterances(utterances),
        (None, _, true) => return Err("文章がありません。使い方は --help で見られます".into()),
        _ => return Err("読むものは 1 種類だけ渡してください。--read には文章が要ります".into()),
    };

    // 3 つのファイルを同時に読み込む。使わないものは読まない
    let (reader, model) = std::thread::scope(|scope| {
        let model = (!only_read).then(|| {
            let path = model.unwrap_or_else(|| format!("{folder}/chibi-tts-int4.gguf"));
            scope.spawn(move || Model::new(&read(&path)?, precision).map_err(|e| format!("{path}: {e}")))
        });
        let reader = if let Source::Text(_) = source {
            let path = dictionary.unwrap_or_else(|| format!("{folder}/words.tsv"));
            let dictionary = use_dictionary.then(|| scope.spawn(move || parse_words(&path)));
            let path = yomi.unwrap_or_else(|| format!("{folder}/chibi-yomi-int4.gguf"));
            let mut reader = Reader::new(&read(&path)?, precision).map_err(|e| format!("{path}: {e}"))?;
            if let Some(dictionary) = dictionary {
                reader.words = join(dictionary)?;
            }
            reader.words.extend(words);
            Some(reader)
        } else {
            None
        };
        Ok::<_, String>((reader, model.map(join).transpose()?))
    })?;
    let reading = |sentence: &str| {
        reader.as_ref().expect("文章を読むときは、モデルを読み込んである").read(sentence, &Words::default())
    };
    if let (true, Source::Text(text)) = (only_read, &source) {
        for sentence in rust_chibi_tts::sentences(text) {
            if let Some(reading) = reading(&sentence).map_err(|e| format!("{sentence}: {e}"))? {
                println!("{}", json(&reading));
            }
        }
        return Ok(());
    }

    let model = model.expect("読むだけのとき以外は、読み込んである");
    let voice = match voice {
        None => 0,
        Some(name) => model.voices().iter().position(|v| *v == name).ok_or_else(|| {
            format!("{name} という声はありません。使えるのは {}", model.voices().join("、"))
        })?,
    };

    let start = Instant::now();
    let (mut audio, utterances) = match source {
        Source::Text(text) => {
            let read = |sentence: &str| Ok(reading(sentence)?.map(|r| r.utterance()));
            let spoken =
                speak(&model, &text, voice, &options, threads, read, None).map_err(|e| e.to_string())?;
            (spoken.audio, spoken.utterances.into_iter().map(|(_, utterance)| utterance).collect())
        }
        Source::Utterances(utterances) => {
            let mut audio = Vec::new();
            for utterance in &utterances {
                audio.extend(model.speak(utterance, voice, &options).map_err(|e| e.to_string())?.audio);
                // 本家と同じく、1 つごとに雑音を変える
                options.seed = options.seed.wrapping_add(1);
            }
            (audio, utterances)
        }
    };
    if audio.is_empty() {
        return Err("読めるところがありません。chibi-tts は日本語の文だけを読みます".into());
    }
    if limit {
        limit_peak(&mut audio);
    }
    let took = start.elapsed().as_secs_f64();
    for utterance in &utterances {
        println!("{}", utterance.symbols().join(" "));
    }
    let folder = Path::new(&output).parent().unwrap_or(Path::new(""));
    fs::create_dir_all(folder)
        .and_then(|()| fs::write(&output, wav::encode(&audio, model.sample_rate())))
        .map_err(|e| format!("{output} に書けません: {e}"))?;
    let seconds = audio.len() as f64 / f64::from(model.sample_rate());
    println!("{output}: {seconds:.2} 秒の音声を {:.1} ms で作成({:.0} 倍速)", took * 1e3, seconds / took);
    Ok(())
}

/// スレッドの結果。途中で止まっていたら、こちらも止まる。
fn join<T>(thread: std::thread::ScopedJoinHandle<T>) -> T {
    thread.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))
}

fn read(path: &str) -> Result<Vec<u8>, String> {
    fs::read(path).map_err(|e| {
        let hint = if e.kind() == io::ErrorKind::NotFound {
            "。公開モデルは fetch-models.sh で取得できます"
        } else {
            ""
        };
        format!("{path} を開けません: {e}{hint}")
    })
}

fn text(path: &str) -> Result<String, String> {
    fs::read_to_string(path).map_err(|e| format!("{path} を読めません: {e}"))
}

fn parse_words(path: &str) -> Result<Words, String> {
    Words::parse(&text(path)?).map_err(|e| format!("{path}: {e}"))
}

/// 最後の記号で文末の種類を決める。なければ「。」とみなす。
fn kana(reading: &str) -> Result<Utterance, String> {
    let kana = reading.trim_end_matches(['。', '！', '？', '!', '?']);
    let end = Some(&reading[kana.len()..]).filter(|end| !end.is_empty()).unwrap_or("。");
    Reading::from_kana(kana, &[], end).map(|r| r.utterance()).map_err(|e| e.to_string())
}

/// どの文字列もカナか記号なので、エスケープは要らない。
fn json(r: &Reading) -> String {
    format!(
        r#"{{"tokens": "{}", "kana": "{}", "long": {:?}, "symbols": {:?}, "pitch": {:?}}}"#,
        r.tokens, r.kana, r.long, r.symbols, r.pitches
    )
}
