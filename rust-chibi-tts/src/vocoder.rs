//! フレームごとの特徴から波形を作る。声の高さで並べたパルスと雑音を、それぞれフレームごとのフィルターに通して足す。

use std::f64::consts::PI;

#[cfg(target_arch = "x86_64")]
use crate::avx512::Avx512;
use crate::fft::{Fft, LANES};
use crate::math::{exp, sin_cos};
use crate::model::Config;
use crate::nn::Linear;

const TWO_PI: f32 = std::f32::consts::TAU;

/// フィルターの細かさ。`fft` 個の値ごとに `hop` ずつずらしてかける。
pub struct Filter {
    pub fft: Fft,
    pub hop: usize,
    pub window: Vec<f32>,
}

impl Filter {
    fn new(size: usize, hop: usize) -> Self {
        let hann = |n: usize| (0.5 - 0.5 * (2.0 * PI * n as f64 / size as f64).cos()) as f32;
        Filter { fft: Fft::new(size), hop, window: (0..size).map(hann).collect() }
    }

    /// `source` を `frames` 個の区間に分けてフィルターをかけ、重ねて足す。
    ///
    /// `cepstrum(f, buffer)` は区間 `f` のフィルターの係数を、0 で埋めた `buffer` に書く。
    /// `phase(f)` は、周波数ごとに足す位相。空なら足さない。
    fn apply<'p>(
        &self,
        source: &[f32],
        frames: usize,
        cepstrum: impl Fn(usize, &mut [f32]),
        phase: impl Fn(usize) -> &'p [f32],
    ) -> Vec<f32> {
        let size = self.fft.size();
        let (half, hop) = (size / 2, self.hop);
        // 前後に窓の半分ずつの余白を置く。区間はまとめて変換するので、余る分も取っておく
        let mut padded = vec![0f32; frames.next_multiple_of(32) * hop + size];
        padded[half..half + source.len()].copy_from_slice(source);
        #[cfg(target_arch = "x86_64")]
        let sum = Avx512::find().and_then(|cpu| cpu.overlap(self, &padded, frames, &cepstrum, &phase));
        #[cfg(not(target_arch = "x86_64"))]
        let sum = None;
        let sum = sum.unwrap_or_else(|| self.overlap(&padded, frames, cepstrum, phase));
        // 窓を 2 回かけた分を割り戻す
        let mut weight = vec![0f32; frames * hop + size];
        for f in 0..frames {
            for (total, w) in weight[f * hop..].iter_mut().zip(&self.window) {
                *total += w * w;
            }
        }
        let body = half..half + source.len();
        sum[body.clone()].iter().zip(&weight[body]).map(|(s, w)| s / w).collect()
    }

    /// 区間ごとに変換し、窓をかけて重ねる。
    fn overlap<'p>(
        &self,
        padded: &[f32],
        frames: usize,
        cepstrum: impl Fn(usize, &mut [f32]),
        phase: impl Fn(usize) -> &'p [f32],
    ) -> Vec<f32> {
        const BATCH: usize = 2 * LANES;
        let size = self.fft.size();
        let (half, hop) = (size / 2, self.hop);
        let mut sum = vec![0f32; padded.len()];
        let zeros = |count: usize| vec![[0f32; LANES]; count];
        let (mut re, mut im) = (zeros(size), zeros(size));
        let (mut gains, mut angles) = (zeros(half + 1), zeros(half + 1));
        let mut spectra = [(); 2].map(|()| (zeros(half + 1), zeros(half + 1)));
        let mut coefficients = vec![0f32; size];
        for first in (0..frames).step_by(BATCH) {
            // 偶数番目の区間と奇数番目の区間に分ける
            for (j, (out_re, out_im)) in spectra.iter_mut().enumerate() {
                im.fill([0.0; LANES]);
                // 音と係数はどちらも実数なので、実部と虚部に入れて 1 回で変換し、あとで分ける
                for l in 0..LANES {
                    let f = first + 2 * l + j;
                    for ((x, w), &to) in padded[f * hop..].iter().zip(&self.window).zip(&self.fft.place) {
                        re[to][l] = x * w;
                    }
                    if f < frames {
                        coefficients.fill(0.0);
                        cepstrum(f, &mut coefficients);
                        for (c, &to) in coefficients.iter().zip(&self.fft.place) {
                            im[to][l] = *c;
                        }
                    }
                }
                self.fft.forward(&mut re, &mut im);
                for k in 0..=half {
                    let m = (size - k) % size;
                    for l in 0..LANES {
                        out_re[k][l] = (re[k][l] + re[m][l]) * 0.5;
                        out_im[k][l] = (im[k][l] - im[m][l]) * 0.5;
                        gains[k][l] = (im[k][l] + im[m][l]) * 0.5;
                        angles[k][l] = (re[m][l] - re[k][l]) * 0.5;
                    }
                }
                for l in 0..LANES {
                    let f = first + 2 * l + j;
                    if f < frames {
                        for (angle, sway) in angles.iter_mut().zip(phase(f)) {
                            angle[l] += sway;
                        }
                    }
                }
                let response = gains.as_flattened().iter().zip(angles.as_flattened());
                let values = out_re.as_flattened_mut().iter_mut().zip(out_im.as_flattened_mut());
                for ((a, b), (gain, angle)) in values.zip(response) {
                    let gain = exp(gain.clamp(-14.0, 6.0));
                    let (sin, cos) = sin_cos(*angle);
                    (*a, *b) = (gain * (*a * cos - *b * sin), gain * (*a * sin + *b * cos));
                }
                // 実数の波形では、両端の周波数に虚部がない
                (out_im[0], out_im[half]) = ([0.0; LANES], [0.0; LANES]);
            }
            // 2 区間の波形を実部と虚部に入れて、1 回で逆変換する。共役をとると、順変換で逆変換ができる
            let [(xr, xi), (yr, yi)] = &spectra;
            for k in 0..=half {
                let to = self.fft.place[k];
                for l in 0..LANES {
                    re[to][l] = xr[k][l] - yi[k][l];
                    im[to][l] = -(xi[k][l] + yr[k][l]);
                }
            }
            for k in 1..half {
                let to = self.fft.place[size - k];
                for l in 0..LANES {
                    re[to][l] = xr[k][l] + yi[k][l];
                    im[to][l] = xi[k][l] - yr[k][l];
                }
            }
            self.fft.forward(&mut re, &mut im);
            let scale = 1.0 / size as f32;
            for l in 0..LANES {
                let f = first + 2 * l;
                for ((s, v), w) in sum[f * hop..].iter_mut().zip(&re).zip(&self.window) {
                    *s += v[l] * scale * w;
                }
                for ((s, v), w) in sum[(f + 1) * hop..].iter_mut().zip(&im).zip(&self.window) {
                    *s -= v[l] * scale * w;
                }
            }
        }
        sum
    }
}

pub struct Vocoder {
    harmonic: Linear,
    noise: Linear,
    harmonic_filter: Filter,
    noise_filter: Filter,
}

/// 雑音のもとになる標準正規乱数。
pub struct Noise {
    /// 1 サンプルに 1 つ。
    pub breath: Vec<f32>,
    /// 位相を揺らす雑音。揺らさない声では空。
    pub phase: Vec<f32>,
}

impl Noise {
    pub fn new(c: &Config, depth: f32, frames: usize, seed: u32) -> Self {
        let phase = if depth > 0.0 { phase_len(c, frames) } else { 0 };
        Noise { breath: gaussian(frames * c.hop, seed), phase: gaussian(phase, seed.wrapping_add(104_729)) }
    }
}

/// 位相を揺らすのに要る乱数の数。
fn phase_len(c: &Config, frames: usize) -> usize {
    (frames * (c.hop / c.synth_hop) + 3 + 2 * c.phase_noise_smooth) * (c.synth_fft / 2 + 1)
}

impl Vocoder {
    pub fn new(c: &Config, harmonic: Linear, noise: Linear) -> Self {
        let harmonic_filter = Filter::new(c.synth_fft, c.synth_hop);
        Vocoder { harmonic, noise, harmonic_filter, noise_filter: Filter::new(c.noise_fft, c.noise_hop) }
    }

    /// `hidden` は [フレーム, 幅]、`f0` はフレームごとの声の高さ(Hz)、`depth` は位相を揺らす幅。
    pub fn apply(&self, c: &Config, hidden: &[f32], f0: &[f32], depth: f32, noise: &Noise) -> Vec<f32> {
        let frames = f0.len();
        assert!(noise.breath.len() == frames * c.hop);
        let lifter = |i: usize| if i == 0 { 2.0 } else { 1.0 / (1.0 + i as f32 / 4.0) };
        let lifter: Vec<f32> = (0..=c.cep_causal.max(c.cep_anti).max(c.noise_cep)).map(lifter).collect();

        // パルス。フィルターの形は隣のフレームとの中間にし、音量だけを区間ごとに変える
        let steps = c.hop / c.synth_hop;
        let shapes = self.harmonic.apply(hidden, frames);
        let shape = |t: usize| &shapes[t * self.harmonic.bias.len()..][..self.harmonic.bias.len()];
        let bins = c.synth_fft / 2 + 1;
        let sway = if noise.phase.is_empty() {
            Vec::new()
        } else {
            assert!(noise.phase.len() == phase_len(c, frames));
            phase_field(c, &noise.phase, depth)
        };
        let pulses = pulse_train(f0, c.sample_rate, c.hop, c.harmonic_limit);
        let mut wave = self.harmonic_filter.apply(
            &pulses,
            steps * frames + 3,
            |f, out| {
                let f = f.min(steps * frames - 1);
                let (here, next) = (shape(f / steps), shape(((f + 1) / steps).min(frames - 1)));
                let between =
                    |from: usize| here[from..].iter().zip(&next[from..]).map(|(a, b)| 0.5 * (a + b));
                let causal = out[..c.cep_causal].iter_mut();
                for ((o, v), l) in causal.zip(between(0)).zip(&lifter) {
                    *o = v * l;
                }
                let anti = out[c.synth_fft - c.cep_anti..].iter_mut().rev();
                for ((o, v), l) in anti.zip(between(c.cep_causal)).zip(&lifter[1..]) {
                    *o = v * l;
                }
                out[0] += here[c.cep_causal + c.cep_anti + f % steps];
            },
            |f| if sway.is_empty() { &[] } else { &sway[f * bins..][..bins] },
        );

        // 息や子音の雑音
        let steps = c.hop / c.noise_hop;
        let shapes = self.noise.apply(hidden, frames);
        let shape = |t: usize| &shapes[t * self.noise.bias.len()..][..self.noise.bias.len()];
        let breath = self.noise_filter.apply(
            &noise.breath,
            steps * frames + 3,
            |f, out| {
                let f = f.min(steps * frames - 1);
                let here = shape(f / steps);
                for ((o, v), l) in out[..c.noise_cep].iter_mut().zip(here).zip(&lifter) {
                    *o = v * l;
                }
                out[0] += here[c.noise_cep + f % steps];
            },
            |_| &[],
        );
        crate::nn::add(&mut wave, &breath);
        wave
    }
}

/// `f0` の高さで並ぶパルス。`limit × sample_rate` より上の倍音は入れない。
fn pulse_train(f0: &[f32], sample_rate: f32, hop: usize, limit: f32) -> Vec<f32> {
    // 位相は、1 周を 2^24 に分けた整数でフレームをまたぐ。誤差がたまらない
    const CYCLE: u32 = 1 << 24;
    let knots: Vec<f32> = f0.iter().map(|hz| hz.max(1.0).ln()).collect();
    let mut wave = vec![0f32; f0.len() * hop];
    let (mut frequency, mut cycles) = (vec![0f32; hop], vec![0f32; hop]);
    let mut carried = 0u32;
    for (t, out) in wave.chunks_exact_mut(hop).enumerate() {
        let (here, next) = (knots[t], knots[(t + 1).min(knots.len() - 1)]);
        for (n, f) in frequency.iter_mut().enumerate() {
            let ramp = n as f32 / hop as f32;
            *f = exp(here * (1.0 - ramp) + next * ramp);
        }
        // PyTorch の cumsum と同じく、64 ビットで足して 32 ビットに丸める
        let mut total = 0f64;
        for (cycle, f) in cycles.iter_mut().zip(&frequency) {
            total += f64::from(f / sample_rate);
            *cycle = total as f32;
        }
        let start = carried as f32 / CYCLE as f32;
        for ((o, cycle), f) in out.iter_mut().zip(&cycles).zip(&frequency) {
            let cycle = cycle + start;
            let theta = TWO_PI * (cycle - cycle.floor());
            let harmonics = (limit * sample_rate / f).max(1.0);
            let whole = harmonics.floor();
            let below = 2.0 * sin_cos(theta / 2.0).0;
            let peak = sin_cos((whole + 0.5) * theta).0 / below - 0.5;
            let core = if below.abs() < 1e-6 { whole } else { peak };
            let top = (harmonics - whole) * sin_cos((whole + 1.0) * theta).1;
            *o = (core + top) * (2.0 / harmonics).sqrt();
        }
        let last = cycles[hop - 1];
        let step = ((last - last.floor()) * CYCLE as f32).round_ties_even() as u32;
        carried = (carried + step) % CYCLE;
    }
    wave
}

/// 位相の揺れ [区間, 周波数]。`white` を時間方向になめらかにし、高い周波数ほど大きくする。
fn phase_field(c: &Config, white: &[f32], depth: f32) -> Vec<f32> {
    let bins = c.synth_fft / 2 + 1;
    let width = 2 * c.phase_noise_smooth + 1;
    let hann = |n: usize| 0.5 - 0.5 * (2.0 * PI * (n + 1) as f64 / (width + 2) as f64).cos();
    let norm = (0..width).map(|n| hann(n).powi(2)).sum::<f64>().sqrt();
    let kernel: Vec<f32> = (0..width).map(|n| (hann(n) / norm) as f32).collect();
    let ramp = |k: usize| {
        let hz = k as f32 * (c.sample_rate / c.synth_fft as f32);
        ((hz - c.phase_noise_start) / (c.phase_noise_full - c.phase_noise_start)).clamp(0.0, 1.0)
    };
    let ramp: Vec<f32> = (0..bins).map(|k| depth * ramp(k)).collect();
    let mut field = vec![0f32; white.len() - (width - 1) * bins];
    for (s, row) in field.chunks_exact_mut(bins).enumerate() {
        for (j, weight) in kernel.iter().enumerate() {
            for (o, v) in row.iter_mut().zip(&white[(s + j) * bins..]) {
                *o += weight * v;
            }
        }
        for (o, r) in row.iter_mut().zip(&ramp) {
            *o *= r;
        }
    }
    field
}

/// 最初と最後の記号の区間を、だんだん音が出て、だんだん消えるようにする。`lead` と `trail` はそのサンプル数。
pub fn fade_edges(wave: &mut [f32], lead: usize, trail: usize) {
    // 区間の最初の 1/4 は無音にし、次の 1/4 で音量を上げる
    let gain = |from_edge: f32, length: usize| {
        let quarter = length as f32 / 4.0;
        if quarter == 0.0 {
            return 1.0;
        }
        let x = ((from_edge - quarter) / quarter.max(1.0)).clamp(0.0, 1.0);
        0.5 - 0.5 * (std::f32::consts::PI * x).cos()
    };
    let samples = wave.len();
    for (n, v) in wave.iter_mut().enumerate().take(lead / 2 + 1) {
        *v *= gain(n as f32, lead);
    }
    for (n, v) in wave.iter_mut().enumerate().skip(samples.saturating_sub(trail / 2 + 1)) {
        *v *= gain((samples - n) as f32, trail);
    }
}

/// 標準正規乱数。chibi-runtime と同じ作り方なので、同じ `seed` なら同じ雑音になる(PyTorch とは違う)。
fn gaussian(count: usize, seed: u32) -> Vec<f32> {
    #[cfg(target_arch = "x86_64")]
    if let Some(cpu) = Avx512::find() {
        return cpu.gaussian(count, seed);
    }
    plain_gaussian(count, seed)
}

fn plain_gaussian(count: usize, seed: u32) -> Vec<f32> {
    // 0 以上 1 未満の k 番目の乱数(mulberry32)
    let uniform = |k: u32| {
        let state = seed.wrapping_add(0x9E37_79B9).wrapping_add(0x6D2B_79F5u32.wrapping_mul(k + 1));
        let mut z = (state ^ (state >> 15)).wrapping_mul(state | 1);
        z ^= z.wrapping_add((z ^ (z >> 7)).wrapping_mul(z | 61));
        ((z ^ (z >> 14)) >> 8) as f32 / 16_777_216.0
    };
    // Box-Muller 法で、2 つずつ作る
    let mut out = vec![0f32; count.next_multiple_of(2)];
    for (k, pair) in (0u32..).step_by(2).zip(out.as_chunks_mut::<2>().0) {
        let radius = (-2.0 * (1.0 - uniform(k)).ln()).sqrt();
        let (sin, cos) = sin_cos(TWO_PI * uniform(k + 1));
        pair[0] = radius * cos;
        pair[1] = radius * sin;
    }
    out.truncate(count);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_filter_keeps_the_sound() {
        let source: Vec<f32> = (0..256).map(|n| ((n * 37 % 101) as f32 - 50.0) / 50.0).collect();
        // 区間の数が奇数のときと偶数のとき
        for (length, frames) in [(256, 19), (240, 18)] {
            let got = Filter::new(64, 16).apply(&source[..length], frames, |_, _| {}, |_| &[]);
            assert_eq!(got.len(), length);
            for (a, b) in got.iter().zip(&source) {
                assert!((a - b).abs() < 1e-5, "{a} {b}");
            }
        }
    }

    #[test]
    fn pulses_repeat_at_f0_with_unit_power() {
        // 周期はちょうど 100 サンプル
        let wave = pulse_train(&[240.0; 40], 24_000.0, 256, 0.47);
        for n in 5000..5100 {
            assert!((wave[n] - wave[n + 100]).abs() < 0.02, "{n}");
        }
        let power = wave[5000..10_000].iter().map(|v| v * v).sum::<f32>() / 5000.0;
        assert!((power - 1.0).abs() < 0.01, "{power}");
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx512_matches_to_the_last_bit() {
        let Some(cpu) = Avx512::find() else { return };
        // 対数の計算は、標準の f32::ln が別の式になる OS では最後の桁が変わりうる
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        assert_eq!(cpu.gaussian(100_001, 7), plain_gaussian(100_001, 7));

        // FFT の段の数が奇数のときと偶数のとき
        for size in [64, 128] {
            let filter = Filter::new(size, size / 4);
            let frames = 37;
            let mut padded = plain_gaussian(frames * filter.hop, 1);
            // 使うときと同じく、最後の区間より後ろは無音
            padded.resize(64 * filter.hop + size, 0.0);
            let shapes = plain_gaussian(frames * size, 2);
            let phases = plain_gaussian(frames * size, 3);
            let cepstrum = |f: usize, out: &mut [f32]| out.copy_from_slice(&shapes[f * size..][..size]);
            for swaying in [false, true] {
                let bins = if swaying { size / 2 + 1 } else { 0 };
                let phase = |f: usize| &phases[f * size..][..bins];
                let want = filter.overlap(&padded, frames, cepstrum, phase);
                let got = cpu.overlap(&filter, &padded, frames, &cepstrum, &phase);
                assert_eq!(got.unwrap(), want);
            }
        }
    }

    #[test]
    fn noise_is_standard_normal() {
        let noise = gaussian(1_000_001, 7);
        assert_eq!(noise.len(), 1_000_001);
        let mean = noise.iter().map(|v| f64::from(*v)).sum::<f64>() / 1e6;
        let variance = noise.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / 1e6;
        assert!(mean.abs() < 0.005 && (variance - 1.0).abs() < 0.01, "{mean} {variance}");
    }

    #[test]
    fn edges_fade() {
        let mut wave = vec![1.0; 1000];
        fade_edges(&mut wave, 400, 200);
        assert!(wave[..=100].iter().chain(&wave[950..]).all(|v| *v == 0.0));
        assert!((wave[150] - 0.5).abs() < 1e-6 && (wave[925] - 0.5).abs() < 1e-6);
        assert!(wave[200..=900].iter().all(|v| *v == 1.0));
    }
}
