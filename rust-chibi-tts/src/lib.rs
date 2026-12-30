//! 日本語音声合成モデル chibi-tts の推論。文章を chibi-yomi で読みに変え、24 kHz の音声を作る。
//!
//! 計算は本家の Python 版 `chibi_tts` と `chibi_yomi` の `model.py`、`infer.py` に合わせている。

// rustdoc には rustflags が渡らない
#[cfg(all(target_arch = "x86_64", not(target_feature = "fma"), not(any(doc, doctest))))]
compile_error!(
    "x86-64-v3 向けにビルドしてください。.cargo/config.toml は、cargo を動かすフォルダから上だけが読まれます"
);

#[cfg(target_arch = "x86_64")]
mod amx;
#[cfg(target_arch = "x86_64")]
mod avx512;
mod error;
mod fft;
mod gguf;
mod kana;
mod load;
mod math;
mod matrix;
mod model;
mod nn;
mod parallel;
mod reader;
mod sentences;
mod simd;
mod text;
mod vocoder;
pub mod wav;
mod words;

pub use error::Error;
pub use kana::Reading;
pub use matrix::Precision;
pub use model::{ChangeFrames, Model, Options, Overrides, Speech, Stages, Utterance};
pub use reader::Reader;
pub use words::Words;

use unicode_normalization::UnicodeNormalization;

/// 本家と同じく、声のモデルが 1 回で読める記号の数から、これだけ余裕を取る。
const MARGIN: usize = 12;

/// もとの文、[`Utterance::symbols`] と同じ記号、記号ごとのフレーム数を受け取り、フレーム数を書き換える関数。
/// 何文かを同時に作るときは、文の順には呼ばれない。
pub type ChangeTiming<'a> = &'a (dyn Fn(&str, &[&'static str], &mut [usize]) + Sync);

/// `speak` が作った音声。
#[derive(Clone, Debug, PartialEq)]
pub struct Spoken {
    pub audio: Vec<f32>,
    /// 1 回分ずつの、もとの文(長すぎれば、その一部)と読み。
    pub utterances: Vec<(String, Utterance)>,
}

/// 文章を読む。文ごとに分けて音声を作り、つなげる。読めるところがなければ、空の音声を返す。
///
/// `read` は、NFKC にした 1 文を読む関数。読める音がなければ `None`、長すぎれば [`Error::TooLong`] を返す。
/// [`Reader`] のほか、別の読みのモデルも使える。`durations` があれば、音ごとの長さを
/// 書き換える。
///
/// `threads` は、同時に作る文の数の上限。いくつにしても、できる音声は同じ。
///
/// 本家と同じく、`options.seed` は 1 回分ごとに 1 つずつ増やす。音量は [`limit_peak`] で抑えられる。
pub fn speak(
    model: &Model,
    text: &str,
    voice: usize,
    options: &Options,
    threads: usize,
    read: impl Fn(&str) -> Result<Option<Utterance>, Error> + Sync,
    durations: Option<ChangeTiming>,
) -> Result<Spoken, Error> {
    let read_all = |sentences: &[String]| -> Result<Vec<(String, Utterance)>, Error> {
        let pieces =
            parallel::map(threads, sentences, String::len, |_, sentence| read_pieces(model, sentence, &read));
        Ok(pieces.into_iter().collect::<Result<Vec<_>, _>>()?.concat())
    };
    let mut utterances = read_all(&sentences(text))?;
    let mut audio: Vec<Vec<f32>> = Vec::new();
    while audio.len() < utterances.len() {
        let first = audio.len();
        let results = parallel::map(
            threads,
            &utterances[first..],
            |(_, u)| u.ids().len(),
            |i, (sentence, utterance)| {
                let seed = options.seed.wrapping_add((first + i) as u32);
                let mut change = |symbols: &[&'static str], frames: &mut [usize]| {
                    if let Some(durations) = durations {
                        durations(sentence, symbols, frames);
                    }
                };
                let overrides = Overrides { durations: Some(&mut change), ..Default::default() };
                Ok(model.speak_with(utterance, voice, &Options { seed, ..options.clone() }, overrides)?.audio)
            },
        );
        for result in results {
            let at = audio.len();
            match result {
                Ok(speech) => audio.push(speech),
                // 音にすると長すぎた。分けると後ろの文の乱数の種がずれるので、ここから作り直す
                Err(Error::TooLong) if utterances[at].0.chars().count() > 1 => {
                    let parts: Vec<String> =
                        sentences::shorter(&utterances[at].0).into_iter().map(str::to_owned).collect();
                    utterances.splice(at..=at, read_all(&parts)?);
                    break;
                }
                Err(why) => return Err(why),
            }
        }
    }
    Ok(Spoken { audio: audio.concat(), utterances })
}

/// 1 文を読む。声のモデルに長すぎれば、分けて読む。
fn read_pieces(
    model: &Model,
    sentence: &str,
    read: impl Fn(&str) -> Result<Option<Utterance>, Error>,
) -> Result<Vec<(String, Utterance)>, Error> {
    let mut pieces = Vec::new();
    // 次に読む部分が最後に来る
    let mut rest = vec![sentence];
    while let Some(sentence) = rest.pop() {
        match read(sentence.nfkc().collect::<String>().trim()) {
            Ok(None) => {}
            Ok(Some(utterance)) if utterance.ids().len() + MARGIN <= model.max_tokens() => {
                pieces.push((sentence.to_owned(), utterance));
            }
            Ok(Some(_)) | Err(Error::TooLong) if sentence.chars().count() > 1 => {
                rest.extend(sentences::shorter(sentence).into_iter().rev());
            }
            Ok(Some(_)) => return Err(Error::TooLong),
            Err(why) => return Err(why),
        }
    }
    Ok(pieces)
}

/// 文章を文ごとに分ける。終わりの記号がなければ「。」を足す。
pub fn sentences(text: &str) -> Vec<String> {
    sentences::sentences(&sentences::finished(text))
}

/// 音割れしないように、一番大きい音が 0.99 を超える音声を、全体ごと小さくする。
pub fn limit_peak(audio: &mut [f32]) {
    const PEAK: f32 = 0.99;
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
