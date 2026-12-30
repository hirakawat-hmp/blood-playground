//! モデル全体。読みから音の長さ、声の高さ、波形の順に決める。

use crate::load::Loader;
use crate::matrix::Precision;
use crate::nn::{Block, Conv, Depthwise, LayerNorm, Linear, Stack, Turns, add, gelu_all};
use crate::text::{BOS, EOS, SYMBOLS, VOWELS, id, is_phone};
use crate::vocoder::{Noise, Vocoder, fade_edges};
use crate::{Error, gguf::Gguf};

/// 記号の長さを決める畳み込みが見る行数。
const TAPS: usize = 3;
/// 1 つの記号に付けられるフレーム数の上限。
const LONGEST: f32 = 400.0;

/// ファイルに書かれている設定。
pub(crate) struct Config {
    pub voices: Vec<String>,
    pub sample_rate: f32,
    pub hop: usize,
    pub synth_fft: usize,
    pub synth_hop: usize,
    pub noise_fft: usize,
    pub noise_hop: usize,
    pub cep_causal: usize,
    pub cep_anti: usize,
    pub noise_cep: usize,
    pub harmonic_limit: f32,
    /// 声ごとの、位相を揺らす幅(ラジアン)。
    pub phase_noise: Vec<f32>,
    pub phase_noise_start: f32,
    pub phase_noise_full: f32,
    pub phase_noise_smooth: usize,
    channels: usize,
    heads: usize,
    feedforward: usize,
    kernel: usize,
    f0_min: f32,
    f0_max: f32,
    pitch_reference: f32,
    max_tokens: usize,
    max_frames: usize,
}

impl Config {
    fn read(g: &Gguf) -> Result<Self, Error> {
        let int = |name: &str| g.u32(&format!("chibi-tts.{name}")).map(|v| v as usize);
        let float = |name: &str| g.f32(&format!("chibi-tts.{name}"));
        let c = Config {
            voices: g.strings("chibi-tts.voices")?,
            sample_rate: int("sample_rate")? as f32,
            hop: int("hop")?,
            synth_fft: int("synth_fft")?,
            synth_hop: int("synth_hop")?,
            noise_fft: int("noise_fft")?,
            noise_hop: int("noise_hop")?,
            cep_causal: int("cep_causal")?,
            cep_anti: int("cep_anti")?,
            noise_cep: int("noise_cep")?,
            harmonic_limit: float("harmonic_limit")?,
            phase_noise: g.f32s("chibi-tts.phase_noise")?,
            phase_noise_start: float("phase_noise_start")?,
            phase_noise_full: float("phase_noise_full")?,
            phase_noise_smooth: int("phase_noise_smooth")?,
            channels: int("channels")?,
            heads: int("heads")?,
            feedforward: int("feedforward")?,
            kernel: int("kernel")?,
            f0_min: float("f0_min")?,
            f0_max: float("f0_max")?,
            pitch_reference: float("pitch_reference_hz")?,
            max_tokens: int("max_tokens")?,
            max_frames: int("max_frames")?,
        };
        // 計算の途中で範囲外を読んだり止まったりする値だけを、先に断る
        let filter = |fft: usize, hop: usize| {
            fft.is_power_of_two() && hop > 0 && fft == 4 * hop && c.hop.is_multiple_of(hop)
        };
        let ok = !c.voices.is_empty()
            && c.phase_noise.len() == c.voices.len()
            && c.hop > 0
            && c.sample_rate > 0.0
            && filter(c.synth_fft, c.synth_hop)
            && filter(c.noise_fft, c.noise_hop)
            && c.cep_causal > 0
            && c.cep_causal + c.cep_anti < c.synth_fft / 2
            && (1..c.noise_fft / 2).contains(&c.noise_cep)
            && c.heads > 0
            && c.channels > 0
            && c.channels.is_multiple_of(2 * c.heads)
            && c.feedforward > 0
            && !c.kernel.is_multiple_of(2)
            && c.f0_min <= c.f0_max;
        if ok { Ok(c) } else { Err(Error::Model("設定の値が正しくありません".into())) }
    }
}

impl Loader<'_> {
    fn conv(&self, name: &str, inputs: usize, outputs: usize) -> Result<Conv, Error> {
        Ok(Conv { linear: self.linear(name, TAPS * inputs, outputs)?, taps: TAPS })
    }

    fn depthwise(&self, name: &str, width: usize, taps: usize) -> Result<Depthwise, Error> {
        let weight = self.table(name, width, taps)?;
        let turned = (0..taps).flat_map(|k| (0..width).map(move |c| (c, k)));
        Ok(Depthwise {
            weight: turned.map(|(c, k)| weight[c * taps + k]).collect(),
            bias: self.file.tensor(&format!("{name}.bias"), &[width])?,
        })
    }

    fn stack(&self, name: &str, layers: &str, c: &Config) -> Result<Stack, Error> {
        let (width, layers) = (c.channels, self.file.u32(&format!("chibi-tts.{layers}"))?);
        let block = |k: u32| {
            let at = format!("{name}.blocks.{k}");
            Ok(Block {
                norm1: self.norm(&format!("{at}.norm1"), width)?,
                attention: self.attention(
                    ["qkv.weight", "qkv.bias", "out"].map(|part| format!("{at}.attention.{part}")),
                    width,
                    c.heads,
                )?,
                norm2: self.norm(&format!("{at}.norm2"), width)?,
                depthwise: self.depthwise(&format!("{at}.depthwise"), width, c.kernel)?,
                expand: self.linear(&format!("{at}.expand"), width, c.feedforward)?,
                project: self.linear(&format!("{at}.project"), c.feedforward, width)?,
            })
        };
        Ok(Stack {
            blocks: (0..layers).map(block).collect::<Result<_, _>>()?,
            norm: self.norm(&format!("{name}.norm"), width)?,
        })
    }
}

/// 記号ごとに、フレーム数の対数と、間(ま)を置くかどうかを決める。
struct Durations {
    conv1: Conv,
    norm1: LayerNorm,
    conv2: Conv,
    norm2: LayerNorm,
    out: Linear,
}

impl Durations {
    fn apply(&self, hidden: &[f32], tokens: usize) -> Vec<f32> {
        let mut x = self.conv1.apply(hidden, tokens);
        gelu_all(&mut x);
        self.norm1.apply(&mut x);
        let mut x = self.conv2.apply(&x, tokens);
        gelu_all(&mut x);
        self.norm2.apply(&mut x);
        self.out.apply(&x, tokens)
    }
}

pub struct Model {
    config: Config,
    tokens: Vec<f32>,
    pitches: Vec<f32>,
    voices: Vec<f32>,
    encoder: Stack,
    durations: Durations,
    frame_voices: Vec<f32>,
    frame_position: Linear,
    prosody: Stack,
    prosody_head: Linear,
    prosody_projection: Linear,
    acoustic: Stack,
    vocoder: Vocoder,
    turns: Turns,
}

/// 1 回で読む分の読み。[`Utterance::new`](crate::Utterance::new) が作る。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Utterance {
    pub(crate) ids: Vec<usize>,
    pub(crate) pitches: Vec<usize>,
}

/// 話し方。
#[derive(Clone, Debug, PartialEq)]
pub struct Options {
    /// 0.25 から 4。大きいほど速い。
    pub speed: f32,
    /// 声の高さの対数に足す値。0.058 で約半音上がる。
    pub pitch_shift: f32,
    /// 抑揚の大きさ。0 から 3 で、0 なら平らになる。
    pub pitch_range: f32,
    /// 雑音を決める数。同じ値なら同じ音声になる。
    pub seed: u32,
    /// 位相を揺らす幅(ラジアン)。`None` なら、モデルが声ごとに持つ値を使う。
    pub phase_noise: Option<f32>,
}

impl Default for Options {
    fn default() -> Self {
        Options { speed: 1.0, pitch_shift: 0.0, pitch_range: 1.0, seed: 0, phase_noise: None }
    }
}

/// モデルが決めた、記号ごとのフレーム数を書き換える関数。1 つ目は [`Utterance::symbols`] と同じ記号。
/// 0 にした記号は鳴らさない。1 フレームの長さは [`Model::frame_ms`]。
pub type ChangeFrames<'a> = &'a mut dyn FnMut(&[&'static str], &mut [usize]);

/// 途中の値を差し替えるもの。音ごとの長さを変えるときや、ほかの実装と数値を比べるときに使う。
#[derive(Default)]
pub struct Overrides<'a> {
    pub durations: Option<ChangeFrames<'a>>,
    /// 雑音のもとになる乱数。1 サンプルに 1 つ。
    pub noise: Option<Vec<f32>>,
    /// 位相を揺らす乱数。[2 × フレーム + 3 + 2 × phase_noise_smooth, synth_fft / 2 + 1]。
    pub phase_noise: Option<Vec<f32>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Speech {
    pub audio: Vec<f32>,
    pub stages: Stages,
}

/// 途中の値。ほかの実装と比べるために残す。
#[derive(Clone, Debug, PartialEq)]
pub struct Stages {
    /// 読みの特徴 [記号, 幅]。
    pub hidden: Vec<f32>,
    /// log(1 + フレーム数) と、間を置くかどうか(正なら置く) [記号, 2]。
    pub predicted: Vec<f32>,
    /// 記号ごとのフレーム数。
    pub durations: Vec<usize>,
    /// 高さの対数、声帯が震えるかどうか(正なら震える)、音量 [フレーム, 3]。
    pub prosody: Vec<f32>,
    /// フレームごとの声の高さ(Hz)。
    pub f0: Vec<f32>,
    /// 波形のもとになる特徴 [フレーム, 幅]。
    pub acoustic: Vec<f32>,
}

impl Model {
    /// chibi-runtime 用に公開されている GGUF ファイル(レイアウト 2)の中身から作る。
    pub fn new(file: &[u8], precision: Precision) -> Result<Self, Error> {
        let g = Gguf::read(file)?;
        g.require_model("chibi-tts")?;
        g.require("chibi-tts.input.layout", "ja-l1-1")?;
        g.require("chibi-tts.input.devoice", "devoice-v2")?;
        if g.strings("chibi-tts.input.symbols")? != SYMBOLS {
            return Err(Error::Model("読みの記号の並びが違います".into()));
        }
        let pitches = g.u32("chibi-tts.input.pitch_values")? as usize;
        if pitches != 4 {
            return Err(Error::Model("声の高さの段階が 4 つではありません".into()));
        }

        let c = Config::read(&g)?;
        let load = Loader { file: &g, precision };
        let (width, voices) = (c.channels, c.voices.len());
        let predictor = g.u32("chibi-tts.predictor_channels")? as usize;
        if predictor == 0 {
            return Err(Error::Model("設定の値が正しくありません".into()));
        }
        let harmonic =
            load.linear("vocoder.harmonic", width, c.cep_causal + c.cep_anti + c.hop / c.synth_hop)?;
        let noise = load.linear("vocoder.noise", width, c.noise_cep + c.hop / c.noise_hop)?;
        Ok(Model {
            tokens: load.table("tokens", SYMBOLS.len(), width)?,
            pitches: load.table("stress", pitches, width)?,
            voices: load.table("voices", voices, width)?,
            encoder: load.stack("encoder", "encoder_layers", &c)?,
            durations: Durations {
                conv1: load.conv("duration.conv1", width, predictor)?,
                norm1: load.norm("duration.norm1", predictor)?,
                conv2: load.conv("duration.conv2", predictor, predictor)?,
                norm2: load.norm("duration.norm2", predictor)?,
                out: load.linear("duration.out", predictor, 2)?,
            },
            frame_voices: load.table("frame_voices", voices, width)?,
            frame_position: load.linear("frame_position", 3, width)?,
            prosody: load.stack("prosody_stack", "prosody_layers", &c)?,
            prosody_head: load.linear("prosody_head", width, 3)?,
            prosody_projection: load.linear("prosody_projection", 3, width)?,
            acoustic: load.stack("acoustic_stack", "acoustic_layers", &c)?,
            vocoder: Vocoder::new(&c, harmonic, noise),
            turns: Turns::new(c.max_frames.max(c.max_tokens), c.channels / c.heads),
            config: c,
        })
    }

    /// 声の名前。並びが `speak` の `voice` の番号になる。
    pub fn voices(&self) -> &[String] {
        &self.config.voices
    }

    pub fn sample_rate(&self) -> u32 {
        self.config.sample_rate as u32
    }

    /// 1 フレームの長さ(ミリ秒)。
    pub fn frame_ms(&self) -> f32 {
        1000.0 * self.config.hop as f32 / self.config.sample_rate
    }

    /// 1 回で読める記号の数。
    pub fn max_tokens(&self) -> usize {
        self.config.max_tokens
    }

    /// 1 回分の読みから音声を作る。
    pub fn speak(&self, utterance: &Utterance, voice: usize, options: &Options) -> Result<Speech, Error> {
        self.speak_with(utterance, voice, options, Overrides::default())
    }

    /// 途中の値を差し替えて音声を作る。
    pub fn speak_with(
        &self,
        utterance: &Utterance,
        voice: usize,
        options: &Options,
        overrides: Overrides<'_>,
    ) -> Result<Speech, Error> {
        let c = &self.config;
        let ids = &utterance.ids;
        if voice >= c.voices.len() {
            return Err(Error::Input(format!("声の番号 {voice} はありません")));
        }
        if !(0.25..=4.0).contains(&options.speed)
            || !options.pitch_shift.is_finite()
            || !(0.0..=3.0).contains(&options.pitch_range)
            || !options.phase_noise.is_none_or(|depth| depth.is_finite() && depth >= 0.0)
        {
            return Err(Error::Input(
                "速さは 0.25 から 4、抑揚は 0 から 3、高さに足す値は有限の数、位相の揺れは 0 以上で指定してください".into(),
            ));
        }
        if ids.len() > c.max_tokens {
            return Err(Error::TooLong);
        }

        let hidden = self.encode(utterance, voice);
        let predicted = self.durations.apply(&hidden, ids.len());
        let mut durations = frame_counts(&predicted, ids, options.speed);
        if let Some(change) = overrides.durations {
            change(&utterance.symbols(), &mut durations);
        }
        let frames = durations.iter().fold(0usize, |sum, d| sum.saturating_add(*d));
        if frames > c.max_frames {
            return Err(Error::TooLong);
        }
        if frames == 0 {
            return Err(Error::Input("フレームが 1 つもありません".into()));
        }

        let owners: Vec<usize> =
            durations.iter().enumerate().flat_map(|(t, count)| std::iter::repeat_n(t, *count)).collect();
        let melody =
            self.prosody.apply(self.expand(&hidden, &durations, &owners, voice), frames, &self.turns);
        let mut prosody = self.prosody_head.apply(&melody, frames);
        for (p, owner) in prosody.as_chunks_mut::<3>().0.iter_mut().zip(&owners) {
            if VOWELS.contains(&SYMBOLS[ids[*owner]]) {
                p[1] = p[1].max(2.0);
            }
        }
        widen_pitch(&mut prosody, options.pitch_range);

        let condition: Vec<f32> = prosody
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|p| [p[0].clamp(-2.0, 1.8), if p[1] > 0.0 { 1.0 } else { 0.0 }, p[2].clamp(-4.5, 3.0)])
            .collect();
        let mut x = self.prosody_projection.apply(&condition, frames);
        add(&mut x, &melody);
        let acoustic = self.acoustic.apply(x, frames, &self.turns);

        let hz =
            |p: &[f32; 3]| (c.pitch_reference * (p[0] + options.pitch_shift).exp()).clamp(c.f0_min, c.f0_max);
        let f0: Vec<f32> = prosody.as_chunks::<3>().0.iter().map(hz).collect();
        let depth = options.phase_noise.unwrap_or(c.phase_noise[voice]);
        let mut noise = Noise::new(c, depth, frames, options.seed);
        replace(&mut noise.breath, overrides.noise)?;
        replace(&mut noise.phase, overrides.phase_noise)?;
        let mut audio = self.vocoder.apply(c, &acoustic, &f0, depth, &noise);
        fade_edges(&mut audio, durations[0] * c.hop, durations[ids.len() - 1] * c.hop);
        Ok(Speech { audio, stages: Stages { hidden, predicted, durations, prosody, f0, acoustic } })
    }

    fn encode(&self, utterance: &Utterance, voice: usize) -> Vec<f32> {
        let width = self.config.channels;
        let mut x = Vec::with_capacity(utterance.ids.len() * width);
        for (id, pitch) in utterance.ids.iter().zip(&utterance.pitches) {
            let start = x.len();
            x.extend_from_slice(&self.tokens[id * width..][..width]);
            add(&mut x[start..], &self.pitches[pitch * width..][..width]);
            add(&mut x[start..], &self.voices[voice * width..][..width]);
        }
        self.encoder.apply(x, utterance.ids.len(), &self.turns)
    }

    /// 記号の特徴をフレーム数だけ繰り返し、記号の中での位置を足す。`owners` は各フレームの記号。
    fn expand(&self, hidden: &[f32], durations: &[usize], owners: &[usize], voice: usize) -> Vec<f32> {
        let width = self.config.channels;
        let places: Vec<f32> = durations
            .iter()
            .flat_map(|&count| (0..count).map(move |k| (k, count as f32)))
            .flat_map(|(k, count)| {
                let relative = (k as f32 + 0.5) / count;
                [relative, 1.0 - relative, count.ln_1p() / 4.0]
            })
            .collect();
        let mut x = self.frame_position.apply(&places, owners.len());
        for (row, owner) in x.chunks_exact_mut(width).zip(owners) {
            add(row, &hidden[owner * width..][..width]);
            add(row, &self.frame_voices[voice * width..][..width]);
        }
        x
    }
}

fn frame_counts(predicted: &[f32], ids: &[usize], speed: f32) -> Vec<usize> {
    let count = |(p, id): (&[f32; 2], &usize)| {
        let symbol = SYMBOLS[*id];
        // 音素と両端は必ず鳴らす。それ以外の記号は、間を置くと判断したときだけ
        if !is_phone(symbol) && symbol != BOS && symbol != EOS && p[1] <= 0.0 {
            return 0;
        }
        (p[0].clamp(0.0, LONGEST.ln_1p()).exp_m1() / speed).round_ties_even().max(1.0) as usize
    };
    predicted.as_chunks::<2>().0.iter().zip(ids).map(count).collect()
}

/// 高さの動きを、声帯が震えるフレームの平均を中心に `range` 倍にする。
fn widen_pitch(prosody: &mut [f32], range: f32) {
    if range == 1.0 {
        return;
    }
    let voiced = || prosody.as_chunks::<3>().0.iter().filter(|p| p[1] > 0.0);
    let mean = voiced().map(|p| p[0]).sum::<f32>() / voiced().count().max(1) as f32;
    for p in prosody.as_chunks_mut::<3>().0 {
        p[0] = mean + (p[0] - mean) * range;
    }
}

fn replace(noise: &mut Vec<f32>, given: Option<Vec<f32>>) -> Result<(), Error> {
    let Some(given) = given else { return Ok(()) };
    if given.len() != noise.len() {
        return Err(Error::Input(format!("乱数が {} 個あります({} 個のはず)", given.len(), noise.len())));
    }
    *noise = given;
    Ok(())
}

impl Utterance {
    pub(crate) fn from_symbols(symbols: &[&str], pitches: Vec<usize>) -> Self {
        let ids = symbols.iter().map(|s| id(s).expect("記号は確かめてある")).collect();
        Utterance { ids, pitches }
    }

    /// 無声化したあとの記号。無声化した母音は大文字になる。
    pub fn symbols(&self) -> Vec<&'static str> {
        self.ids.iter().map(|id| SYMBOLS[*id]).collect()
    }

    /// 記号の番号。無声化したあとのもの。
    pub fn ids(&self) -> &[usize] {
        &self.ids
    }

    /// 記号ごとの声の高さ。
    pub fn pitches(&self) -> &[usize] {
        &self.pitches
    }
}

#[test]
fn pauses_can_be_dropped_and_lengths_are_limited() {
    let ids = ["a", "<sp>", "<sp>", "a", "a", "a"].map(|s| id(s).unwrap());
    let log = |frames: f32| frames.ln_1p();
    let predicted = [log(4.0), -1.0, log(4.0), -1.0, log(4.0), 1.0, 9.0, 1.0, log(5.0), 1.0, -1.0, 1.0];
    assert_eq!(frame_counts(&predicted, &ids, 1.0), [4, 0, 4, 400, 5, 1]);
    // 半分は偶数に丸める
    assert_eq!(frame_counts(&predicted, &ids, 2.0), [2, 0, 2, 200, 2, 1]);
}
