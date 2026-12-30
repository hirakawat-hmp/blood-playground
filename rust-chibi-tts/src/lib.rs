//! 日本語音声合成モデル chibi-tts の推論。文章を chibi-yomi で読みに変え、24 kHz の音声を作る。
//!
//! 計算は本家の Python 版 `chibi_tts` と `chibi_yomi` の `model.py`、`infer.py` に合わせている。

// rustdoc には rustflags が渡らない
#[cfg(all(target_arch = "x86_64", not(target_feature = "fma"), not(any(doc, doctest))))]
compile_error!(
    "x86-64-v3 向けにビルドしてください。.cargo/config.toml は、cargo を動かすフォルダから上だけが読まれます"
);

mod error;
mod fft;
mod gguf;
mod kana;
mod load;
mod math;
mod matrix;
mod model;
mod nn;
mod reader;
mod sentences;
mod text;
mod vocoder;
pub mod wav;
mod words;

pub use error::Error;
pub use model::{Model, Options, Overrides, Speech, Stages, Utterance};
pub use reader::Reader;

/// これを超える音量の音声は、全体を縮めてここに収める。
const PEAK: f32 = 0.99;

/// 文章を読む。文ごとに分けて音声を作り、つなげる。読めるところがなければ、空の音声を返す。
///
/// 本家と同じく、`options.seed` は 1 回分ごとに 1 つずつ増やす。
pub fn speak(
    reader: &Reader,
    model: &Model,
    text: &str,
    voice: usize,
    options: &Options,
) -> Result<Vec<f32>, Error> {
    let mut options = options.clone();
    let mut audio = Vec::new();
    // 次に読む文が最後に来る
    let mut rest = sentences::sentences(&sentences::finished(text));
    rest.reverse();
    while let Some(sentence) = rest.pop() {
        let utterance = reader.read(&sentence);
        let speech = utterance.and_then(|u| u.map(|u| model.speak(&u, voice, &options)).transpose());
        match speech {
            Ok(None) => {}
            Ok(Some(speech)) => {
                audio.extend(speech.audio);
                options.seed = options.seed.wrapping_add(1);
            }
            Err(Error::TooLong) if sentence.chars().count() > 1 => {
                rest.extend(sentences::shorter(&sentence).into_iter().rev().map(str::to_owned));
            }
            Err(why) => return Err(why),
        }
    }
    limit_peak(&mut audio);
    Ok(audio)
}

/// 音割れしないように、大きすぎる音声を全体ごと小さくする。
fn limit_peak(audio: &mut [f32]) {
    let loudest = audio.iter().fold(0f32, |top, v| top.max(v.abs()));
    if loudest > PEAK {
        for v in audio {
            *v *= PEAK / loudest;
        }
    }
}

#[test]
fn only_loud_audio_is_scaled() {
    let (mut loud, mut quiet) = ([0.5, -1.98], [0.5, -0.9]);
    limit_peak(&mut loud);
    limit_peak(&mut quiet);
    assert_eq!((loud, quiet), ([0.25, -0.99], [0.5, -0.9]));
}
