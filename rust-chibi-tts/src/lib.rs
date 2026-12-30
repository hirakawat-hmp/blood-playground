//! 日本語音声合成モデル chibi-tts の推論。読み(レイヤー 1)を受け取り、24 kHz の音声を作る。
//!
//! 計算は本家の Python 版 `chibi_tts` の `model.py` と `infer.py` に合わせている。

mod error;
mod fft;
pub mod gguf;
mod math;
mod matrix;
mod model;
mod nn;
pub mod text;
mod vocoder;
pub mod wav;

pub use error::Error;
pub use model::{Model, Options, Overrides, Speech, Stages, Utterance};

/// これを超える音量の音声は、全体を縮めてここに収める。
const PEAK: f32 = 0.99;

/// 音割れしないように、大きすぎる音声を全体ごと小さくする。
pub fn limit_peak(audio: &mut [f32]) {
    let loudest = audio.iter().fold(0f32, |top, v| top.max(v.abs()));
    if loudest > PEAK {
        for v in audio {
            *v *= PEAK / loudest;
        }
    }
}
