//! 日本語音声合成モデル Irodori-TTS v5 の、推論エンジン。CPU だけで動き、GPU も使える。

mod attention;
mod audio;
mod buffer;
mod codec;
mod dit;
mod duration;
mod error;
mod gguf;
mod gpu;
mod kernels;
mod latent;
mod linear;
mod load;
mod math;
mod noise;
mod normalize;
mod pool;
mod text;
mod tokenizer;

use std::path::Path;
use std::time::{Duration as Time, Instant};

pub use audio::Audio;
pub use error::Error;
pub use kernels::{Cpu, cpu, limit_cpu};

use codec::{Decoder, Encoder, HOP, LATENT};
use dit::{Context, ContextWeights, Dit};
use duration::Duration;
use gguf::Gguf;
use gpu::Gpu;
use latent::LatentEncoder;
use load::Loader;
use pool::Pool;
use text::{Backbone, Projector};
use tokenizer::Tokenizer;

#[cfg(all(target_arch = "x86_64", not(all(target_feature = "avx2", target_feature = "fma"))))]
compile_error!("AVX2 と FMA を使う指定でビルドしてください(.cargo/config.toml を参照)");

/// 作る音声と、参照の音声のサンプリング周波数。
pub const SAMPLE_RATE: u32 = 48_000;
/// 1 回の計算で作れる長さ。
const MAX_FRAMES: usize = 1500;
/// 分けた文章の間に入れる無音。
const PAUSE: usize = 14_400;
const MAX_PARTS: usize = 256;

/// 計算の仕方。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    /// 行列の掛け算を 8 ビット整数でする。
    Int8,
    /// 32 ビット小数のまま計算する。遅く、メモリも多く使う。公式の実装と比べるときに使う。
    Exact,
}

/// 声や話し方、長さの指定。
#[derive(Clone, Debug, PartialEq)]
pub struct Options {
    /// 話し方の説明(例: 「とても嬉しそうに、弾んだ声で話している。」)。
    pub style: Option<String>,
    /// 長さ(秒)。なければモデルが決める。
    pub seconds: Option<f64>,
    /// モデルが決めた長さに掛ける数。
    pub duration_scale: f64,
    /// 長さの下限と上限(秒)。
    pub min_seconds: f64,
    pub max_seconds: Option<f64>,
    pub seed: u64,
    /// 計算の回数。
    pub steps: usize,
    /// 話し終わったあとの無音を切る。
    pub trim: bool,
    /// 1 回で作れない長さ(60 秒より長いか、記号が多すぎる)の文章を、分けて読む。
    pub split: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            style: None,
            seconds: None,
            duration_scale: 1.0,
            min_seconds: 0.5,
            max_seconds: None,
            seed: 0,
            steps: 4,
            trim: true,
            split: true,
        }
    }
}

/// 参照の音声から作った声。何度でも使える。
pub struct Voice {
    /// 話者の特徴の平均。長さを決めるのに使う。
    mean: Vec<f32>,
    context: Context,
}

/// 続きを作る前の音声と、その文章。
pub struct Previous {
    latent: Vec<f32>,
    text: String,
}

/// かかった時間。
#[derive(Clone, Copy, Debug, Default)]
pub struct Timing {
    /// 文章を読み、長さを決める。
    pub text: Time,
    /// 音声の潜在表現を作る。
    pub sample: Time,
    /// 潜在表現を音声にする。
    pub decode: Time,
}

/// 作った音声。
pub struct Speech {
    pub audio: Audio,
    pub timing: Timing,
    /// 1 回ごとに読んだ文章。分けなければ 1 つ。
    pub parts: Vec<String>,
}

/// 途中の値を見るための窓口。公式の実装と比べるときに使う。
pub type Trace<'a> = &'a mut dyn FnMut(&str, &[f32]);

struct Prefix {
    encoder: LatentEncoder,
    context: ContextWeights,
}

struct Style {
    backbone: Backbone,
    projector: Projector,
    context: ContextWeights,
}

struct Speaker {
    encoder: LatentEncoder,
    context: ContextWeights,
}

pub struct Engine {
    file: Gguf,
    pool: Pool,
    /// あれば、本体と波形の変換をここで計算する。
    gpu: Option<Gpu>,
    precision: Precision,
    tokenizer: Tokenizer,
    text: Backbone,
    projector: Projector,
    text_context: ContextWeights,
    duration: Duration,
    dit: Dit,
    decoder: Decoder,
    // 使うときに読み込む
    codec: Option<Encoder>,
    speaker: Option<Speaker>,
    style: Option<Style>,
    prefix: Option<Prefix>,
    /// 直前に読んだ話し方の説明と、その特徴。
    last_style: Option<(String, Vec<f32>)>,
}

/// まだ読み込んでいなければ読み込む。
fn ready<T>(slot: &mut Option<T>, load: impl FnOnce() -> Result<T, Error>) -> Result<&T, Error> {
    if slot.is_none() {
        *slot = Some(load()?);
    }
    Ok(slot.as_ref().expect("いま入れた"))
}

fn input(why: impl Into<String>) -> Error {
    Error::Input(why.into())
}

/// 使える CPU の数。
pub fn default_threads() -> usize {
    std::thread::available_parallelism().map_or(1, usize::from)
}

impl Engine {
    /// CPU だけで動かす。
    pub fn open(model: &Path, precision: Precision, threads: usize) -> Result<Self, Error> {
        Self::open_with(model, precision, threads, None)
    }

    /// 時間のかかる本体と波形の変換を、GPU で動かす。どちらも 32 ビット小数で計算し、`precision` は、CPU に残る
    /// 部分(文章や声の特徴を読むモデル)の計算だけを決める。
    pub fn open_on_gpu(model: &Path, precision: Precision, threads: usize) -> Result<Self, Error> {
        Self::open_with(model, precision, threads, Some(Gpu::open()?))
    }

    /// 使っている GPU の名前。
    pub fn gpu(&self) -> Option<&str> {
        self.gpu.as_ref().map(|gpu| &gpu.name[..])
    }

    fn open_with(
        model: &Path,
        precision: Precision,
        threads: usize,
        gpu: Option<Gpu>,
    ) -> Result<Self, Error> {
        let file = Gguf::open(model)?;
        file.require("general.architecture", "irodori-tts")?;
        file.require("irodori-tts.text.backbone", "modernbert")?;
        file.require("irodori-tts.text.normalizer", "v5")?;
        if file.size("irodori-tts.latent_dim")? != LATENT {
            return Err(Error::Model("潜在表現の幅が 32 ではありません".into()));
        }
        let pool = Pool::new(threads);
        let l = Loader { file: &file, pool: &pool, exact: precision == Precision::Exact };
        Ok(Engine {
            tokenizer: Tokenizer::load(&file)?,
            text: Backbone::load(&l, "text")?,
            // 小さくて、丸めると長さがずれやすい
            projector: Projector::load(&l.exact(), "text")?,
            text_context: ContextWeights::load(&l, "text")?,
            duration: Duration::load(&l)?,
            dit: Dit::load(&l, gpu.as_ref())?,
            decoder: Decoder::load(&l, gpu.as_ref())?,
            codec: None,
            speaker: None,
            style: None,
            prefix: None,
            last_style: None,
            precision,
            file,
            pool,
            gpu,
        })
    }

    /// 音声を潜在表現にする。
    fn encode(&mut self, audio: &Audio, limit: Option<f64>) -> Result<Vec<f32>, Error> {
        let mut audio = audio.clone();
        if let Some(seconds) = limit {
            audio.samples.truncate((seconds * f64::from(audio.rate)) as usize);
        }
        let mut audio = audio.resample(SAMPLE_RATE);
        audio.normalize(-16.0);
        let l = Loader { file: &self.file, pool: &self.pool, exact: self.precision == Precision::Exact };
        ready(&mut self.codec, || Encoder::load(&l, self.gpu.as_ref()))?.run(
            &self.pool,
            self.gpu.as_ref(),
            &audio.samples,
        )
    }

    /// 参照の音声から声を作る。いくつか渡すと、つなげて 1 つの声にする。合わせて 120 秒までを使う。
    pub fn voice(&mut self, clips: &[Audio]) -> Result<Voice, Error> {
        let limit = self.file.number("irodori-tts.reference.max_seconds")?;
        let most = (limit * f64::from(SAMPLE_RATE) / HOP as f64).ceil() as usize * LATENT;
        let mut latent = Vec::new();
        for clip in clips {
            latent.extend(self.encode(clip, (clips.len() == 1).then_some(limit))?);
            if latent.len() >= most {
                break;
            }
        }
        latent.truncate(most);
        if latent.is_empty() {
            return Err(input("参照の音声がありません"));
        }
        self.voice_of(&latent)
    }

    fn voice_of(&mut self, latent: &[f32]) -> Result<Voice, Error> {
        let l = Loader { file: &self.file, pool: &self.pool, exact: self.precision == Precision::Exact };
        let speaker = ready(&mut self.speaker, || {
            Ok(Speaker {
                encoder: LatentEncoder::load(&l, "speaker")?,
                context: ContextWeights::load(&l, "speaker")?,
            })
        })?;
        let x = speaker.encoder.with_mean(&self.pool, latent);
        let context = self.dit.context(&self.pool, &speaker.context, &x, None);
        let mean = x[..self.file.size("irodori-tts.speaker.dim")?].to_vec();
        Ok(Voice { mean, context })
    }

    /// 続きを作るために、前の音声と、その文章を読む。
    pub fn previous(&mut self, audio: &Audio, text: &str) -> Result<Previous, Error> {
        let text = normalize::normalize(text);
        if normalize::strip(&text).is_empty() {
            return Err(input("前の音声の文章がありません"));
        }
        Ok(Previous { latent: self.encode(audio, None)?, text })
    }

    /// 文章を読む音声を作る。
    pub fn speak(
        &mut self,
        text: &str,
        voice: Option<&Voice>,
        previous: Option<&Previous>,
        options: &Options,
    ) -> Result<Speech, Error> {
        self.speak_traced(text, voice, previous, options, &mut |_, _| {})
    }

    /// 音声を作りながら、途中の値を `trace` に渡す。
    pub fn speak_traced(
        &mut self,
        text: &str,
        voice: Option<&Voice>,
        previous: Option<&Previous>,
        options: &Options,
        trace: Trace,
    ) -> Result<Speech, Error> {
        check(options)?;
        let text = normalize::normalize(text);
        if normalize::strip(&text).is_empty() {
            return Err(input("文章に、読めるところがありません"));
        }
        let split =
            options.split && options.seconds.is_none() && options.max_seconds.is_none() && previous.is_none();
        let mut waiting = vec![text];
        let mut options = options.clone();
        let mut speech = Speech {
            audio: Audio { samples: Vec::new(), rate: SAMPLE_RATE },
            timing: Timing::default(),
            parts: Vec::new(),
        };
        // 声の指定がなければ、最初に作った音声の声で、残りを読む
        let mut found: Option<Voice> = None;
        while let Some(part) = waiting.pop() {
            let voice = voice.or(found.as_ref());
            let start = Instant::now();
            let Some(plan) = self.plan(&part, voice, previous, &options, split, trace)? else {
                let parts = normalize::split_long(&part, options.duration_scale).ok_or_else(|| {
                    input("文章が長すぎて 1 回では読めず、タグの外に分けられるところもありません")
                })?;
                waiting.extend(parts.into_iter().rev());
                if waiting.len() + speech.parts.len() > MAX_PARTS {
                    return Err(input(format!(
                        "文章が長すぎます({MAX_PARTS} 個より多く分けることになります)"
                    )));
                }
                continue;
            };
            speech.timing.text += start.elapsed();
            let (latent, history) =
                self.sample(&plan, voice, previous, &options, &mut speech.timing, trace)?;
            if !speech.parts.is_empty() {
                speech.audio.samples.resize(speech.audio.samples.len() + PAUSE, 0.0);
            }
            let end = flat_from(&latent);
            let keep = if options.trim && end > 0 { plan.samples.min(end * HOP) } else { plan.samples };
            let start = Instant::now();
            let mut all = history;
            let from = all.len() / LATENT;
            all.extend_from_slice(&latent);
            let mut audio =
                self.decoder.run(&self.pool, self.gpu.as_ref(), &all, from, from + keep.div_ceil(HOP))?;
            audio.truncate(keep);
            trace("audio", &audio);
            speech.audio.samples.extend(audio);
            speech.timing.decode += start.elapsed();
            if voice.is_none() && !waiting.is_empty() {
                found = Some(self.voice_of(&latent[..end.max(1) * LATENT])?);
            }
            speech.parts.push(normalize::strip(&part).to_owned());
            options.seed = options.seed.wrapping_add(1);
        }
        Ok(speech)
    }

    fn encode_text(&self, l: &Loader, ids: &[usize]) -> Result<Vec<f32>, Error> {
        Ok(self.projector.run(&self.pool, self.text.run(l, ids)?))
    }

    /// 文章を読み、長さを決める。`split` のとき、1 回で作れない長さなら `None`。
    fn plan(
        &mut self,
        text: &str,
        voice: Option<&Voice>,
        previous: Option<&Previous>,
        options: &Options,
        split: bool,
        trace: Trace,
    ) -> Result<Option<Plan>, Error> {
        let most = self.file.size("irodori-tts.text.max_tokens")?;
        let whole = match previous {
            None => text.to_owned(),
            Some(previous) => previous.text.clone() + text,
        };
        let ids = self.tokenizer.encode(normalize::strip(&whole));
        if ids.len() > most {
            if split {
                return Ok(None);
            }
            return Err(input(format!("文章が長すぎます({} 語。上限は {most} 語)", ids.len())));
        }
        trace("text_ids", &ids.iter().map(|x| *x as f32).collect::<Vec<_>>());
        if let Some(style) = options.style.as_deref().filter(|s| !normalize::strip(s).is_empty()) {
            self.read_style(style)?;
        } else {
            self.last_style = None;
        }
        let l = Loader { file: &self.file, pool: &self.pool, exact: self.precision == Precision::Exact };
        let state = self.encode_text(&l, &ids)?;
        trace("text", &state);
        let style = self.last_style.as_ref().map(|s| &s.1[..]);
        if let Some(style) = style {
            trace("style", style);
        }

        let limit = match previous {
            None => MAX_FRAMES,
            // 前の音声を見るところを、1 秒ぶんは残す
            Some(_) => MAX_FRAMES - self.file.size("irodori-tts.prefix.min_frames")?,
        };
        let rate = f64::from(SAMPLE_RATE);
        let seconds = |frames: usize| (frames * HOP) as f64 / rate;
        let max_seconds = options.max_seconds.unwrap_or(f64::INFINITY).min(seconds(limit));
        let (frames, samples) = match options.seconds {
            Some(length) => {
                let length = length.max(options.min_seconds).min(max_seconds);
                let samples = ((length * rate) as usize).max(1);
                (samples.div_ceil(HOP), samples)
            }
            None => {
                // 長さは、新しく読む文章だけから決める
                let new;
                let (ids, state) = match previous {
                    None => (&ids, &state),
                    Some(_) => {
                        let ids = self.tokenizer.encode(normalize::strip(text));
                        let state = self.encode_text(&l, &ids)?;
                        new = (ids, state);
                        (&new.0, &new.1)
                    }
                };
                let tokens: Vec<&str> = ids.iter().map(|id| self.tokenizer.token(*id)).collect();
                let mean = voice.map(|v| &v.mean[..]);
                let frames = self.duration.frames(&self.pool, ids, &tokens, state, mean, None, style);
                trace("frames", &[frames]);
                let frames = (f64::from(frames) * options.duration_scale).round_ties_even() as usize;
                if split && frames > MAX_FRAMES {
                    return Ok(None);
                }
                let max_samples = (max_seconds * rate) as usize;
                let least = ((options.min_seconds * rate / HOP as f64).ceil() as usize).max(1);
                let frames = frames.min((max_samples / HOP).max(1)).max(least);
                (frames, (frames * HOP).min(max_samples))
            }
        };
        Ok(Some(Plan { text: state, frames, samples }))
    }

    /// 話し方の説明を読んで、`last_style` に入れる。
    fn read_style(&mut self, style: &str) -> Result<(), Error> {
        if self.last_style.as_ref().is_some_and(|s| s.0 == style) {
            return Ok(());
        }
        if !self.file.flag("irodori-tts.style_condition") {
            return Err(input("このモデルは、話し方の説明に対応していません"));
        }
        let l = Loader { file: &self.file, pool: &self.pool, exact: self.precision == Precision::Exact };
        let ids = self.tokenizer.encode(&(self.file.text("irodori-tts.style.prefix")?.to_owned() + style));
        let most = self.file.size("irodori-tts.style.max_tokens")?;
        if ids.len() > most {
            return Err(input(format!("話し方の説明が長すぎます({} 語。上限は {most} 語)", ids.len())));
        }
        let model = ready(&mut self.style, || {
            Ok(Style {
                backbone: Backbone::load(&l, "caption")?,
                projector: Projector::load(&l, "style")?,
                context: ContextWeights::load(&l, "style")?,
            })
        })?;
        let state = model.projector.run(&self.pool, model.backbone.run(&l, &ids)?);
        self.last_style = Some((style.to_owned(), state));
        Ok(())
    }

    /// 潜在表現を作る。音声にするときに要る、直前の潜在表現も返す。
    fn sample(
        &mut self,
        plan: &Plan,
        voice: Option<&Voice>,
        previous: Option<&Previous>,
        options: &Options,
        timing: &mut Timing,
        trace: Trace,
    ) -> Result<(Vec<f32>, Vec<f32>), Error> {
        let start = Instant::now();
        let l = Loader { file: &self.file, pool: &self.pool, exact: self.precision == Precision::Exact };
        let mut contexts = vec![self.dit.context(&self.pool, &self.text_context, &plan.text, None)];
        if let (Some((_, state)), Some(style)) = (&self.last_style, &self.style) {
            contexts.push(self.dit.context(&self.pool, &style.context, state, None));
        }
        let (mut from, mut history) = (0, Vec::new());
        if let Some(previous) = previous {
            let prefix = ready(&mut self.prefix, || {
                Ok(Prefix {
                    encoder: LatentEncoder::load(&l, "prefix")?,
                    context: ContextWeights::load(&l, "prefix")?,
                })
            })?;
            let most = (MAX_FRAMES - plan.frames).min(self.file.size("irodori-tts.prefix.max_frames")?);
            let frames = previous.latent.len() / LATENT;
            let latent = &previous.latent[frames.saturating_sub(most) * LATENT..];
            from = latent.len() / LATENT;
            let x = prefix.encoder.run(&self.pool, latent);
            trace("prefix", &x);
            let patch = prefix.encoder.patch;
            let rope = self.dit.rope((0..from.div_ceil(patch)).map(|i| i * patch));
            contexts.push(self.dit.context(&self.pool, &prefix.context, &x, Some(&rope)));
            let near = self.file.size("irodori-tts.prefix.decode_frames")?;
            history = latent[from.saturating_sub(near) * LATENT..].to_vec();
        }
        let contexts: Vec<&Context> = contexts.iter().chain(voice.map(|v| &v.context)).collect();
        let keys = self.dit.pack(&self.pool, self.gpu.as_ref(), &contexts);
        let noise = noise::normal(options.seed, plan.frames * LATENT);
        let step = |x: &[f32], v: &[f32]| {
            trace("x", x);
            trace("v", v);
        };
        let latent = self.dit.sample(&l, self.gpu.as_ref(), noise, from, &keys, options.steps, step)?;
        trace("latent", &latent);
        timing.sample += start.elapsed();
        Ok((latent, history))
    }
}

struct Plan {
    text: Vec<f32>,
    frames: usize,
    samples: usize,
}

fn check(o: &Options) -> Result<(), Error> {
    let positive = |x: f64| x.is_finite() && x > 0.0;
    if !positive(o.duration_scale) || !positive(o.min_seconds) || o.seconds.is_some_and(|x| !positive(x)) {
        return Err(input("長さには、0 より大きい数を指定してください"));
    }
    if o.max_seconds.is_some_and(|x| x.is_nan() || x < o.min_seconds) {
        return Err(input("長さの上限が、下限より短くなっています"));
    }
    if !(1..=1000).contains(&o.steps) {
        return Err(input("計算の回数は 1 から 1000 までです"));
    }
    Ok(())
}

/// 話し終わりのフレーム。モデルは、そのあとを 0 に近い値で埋める。
fn flat_from(latent: &[f32]) -> usize {
    const WINDOW: usize = 20;
    let frames = latent.len() / LATENT;
    let count = (WINDOW * LATENT) as f64;
    let flat = |from: usize| {
        // 終わりのあとは 0 が続くとみなす
        let window = &latent[from * LATENT..((from + WINDOW) * LATENT).min(latent.len())];
        let mean = window.iter().map(|x| f64::from(*x)).sum::<f64>() / count;
        let square = window.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>() / count;
        (square - mean * mean).max(0.0).sqrt() < 0.05 && mean.abs() < 0.1
    };
    (0..frames).find(|from| flat(*from)).unwrap_or(frames)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speech_ends_where_the_latent_goes_flat() {
        let mut latent = vec![1.0; 30 * LATENT];
        latent.iter_mut().step_by(2).for_each(|x| *x = -1.0);
        assert_eq!(flat_from(&latent), 30);
        latent.extend(vec![0.0; 40 * LATENT]);
        assert_eq!(flat_from(&latent), 30);
        assert_eq!(flat_from(&[]), 0);
    }
}
