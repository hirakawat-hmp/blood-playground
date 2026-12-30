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
pub use kana::Reading;
pub use matrix::Precision;
pub use model::{ChangeFrames, Model, Options, Overrides, Speech, Stages, Utterance};
pub use reader::Reader;
pub use words::Words;

use unicode_normalization::UnicodeNormalization;

/// 本家と同じく、声のモデルが 1 回で読める記号の数から、これだけ余裕を取る。
const MARGIN: usize = 12;

/// もとの文、[`Utterance::symbols`] と同じ記号、記号ごとのフレーム数を受け取り、フレーム数を書き換える関数。
pub type ChangeTiming<'a> = &'a mut dyn FnMut(&str, &[&'static str], &mut [usize]);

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
/// 本家と同じく、`options.seed` は 1 回分ごとに 1 つずつ増やす。音量は [`limit_peak`] で抑えられる。
pub fn speak(
    model: &Model,
    text: &str,
    voice: usize,
    options: &Options,
    mut read: impl FnMut(&str) -> Result<Option<Utterance>, Error>,
    mut durations: Option<ChangeTiming>,
) -> Result<Spoken, Error> {
    let mut options = options.clone();
    let mut spoken = Spoken { audio: Vec::new(), utterances: Vec::new() };
    // 次に読む文が最後に来る
    let mut rest = sentences(text);
    rest.reverse();
    while let Some(sentence) = rest.pop() {
        let speech = read(sentence.nfkc().collect::<String>().trim()).and_then(|utterance| {
            let Some(utterance) = utterance else { return Ok(None) };
            if utterance.ids().len() + MARGIN > model.max_tokens() {
                return Err(Error::TooLong);
            }
            let mut change = |symbols: &[&'static str], frames: &mut [usize]| {
                if let Some(durations) = &mut durations {
                    durations(&sentence, symbols, frames);
                }
            };
            let overrides = Overrides { durations: Some(&mut change), ..Default::default() };
            let speech = model.speak_with(&utterance, voice, &options, overrides)?;
            Ok(Some((speech.audio, utterance)))
        });
        match speech {
            Ok(None) => {}
            Ok(Some((audio, utterance))) => {
                spoken.audio.extend(audio);
                spoken.utterances.push((sentence, utterance));
                options.seed = options.seed.wrapping_add(1);
            }
            Err(Error::TooLong) if sentence.chars().count() > 1 => {
                rest.extend(sentences::shorter(&sentence).into_iter().rev().map(str::to_owned));
            }
            Err(why) => return Err(why),
        }
    }
    Ok(spoken)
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
