//! モデルの部品。値はどれも [行, 幅] を行ごとに並べたもの。

#[cfg(target_arch = "x86_64")]
use crate::avx512::{Avx512, halves::Bf16};
use crate::math::{gelu, sum};
use crate::matrix::{After, Packed, Precision};
use crate::simd::wide;

pub struct Linear {
    pub weight: Packed,
    pub bias: Vec<f32>,
}

impl Linear {
    pub fn apply(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let mut y = vec![0f32; rows * self.bias.len()];
        self.write(x, After::Write, &mut y);
        y
    }

    /// 計算した値を `after` のとおりに `out` に書く。
    fn write(&self, x: &[f32], after: After, out: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        if let (Packed::Rounded(weight), Some(cpu)) = (&self.weight, Avx512::find()) {
            return cpu.multiply(weight, x, &self.bias, after, out);
        }
        #[cfg(target_arch = "x86_64")]
        if let Packed::Halves(weight, cpu) = &self.weight {
            return cpu.multiply(weight, x, &self.bias, after, out);
        }
        if after == After::Add {
            let mut y = vec![0f32; out.len()];
            self.write(x, After::Write, &mut y);
            return add(out, &y);
        }
        self.weight.multiply(x, out);
        for row in out.chunks_exact_mut(self.bias.len()) {
            add(row, &self.bias);
        }
        match after {
            After::Gelu => gelu_all(out),
            After::Relu => out.iter_mut().for_each(|v| *v = v.max(0.0)),
            After::Write | After::Add => {}
        }
    }
}

/// 一度に計算する行数。途中の値が CPU のキャッシュに収まるように、少しずつ最後まで進める。
/// 長い発話でも、行数の 2 乗のメモリを使わずに済む。
const STRIP: usize = 96;

/// `y` を `expand`、`activation`、`project` に順に通して、`x` に足す。
fn feed_forward(x: &mut [f32], y: &[f32], expand: &Linear, activation: After, project: &Linear) {
    let (narrow, broad) = (project.bias.len(), expand.bias.len());
    let mut middle = vec![0f32; STRIP.min(x.len() / narrow) * broad];
    for (x, y) in x.chunks_mut(STRIP * narrow).zip(y.chunks(STRIP * narrow)) {
        let middle = &mut middle[..x.len() / narrow * broad];
        expand.write(y, activation, middle);
        project.write(middle, After::Add, x);
    }
}

pub fn add(x: &mut [f32], y: &[f32]) {
    for (a, b) in x.iter_mut().zip(y) {
        *a += b;
    }
}

pub fn gelu_all(x: &mut [f32]) {
    wide(|| {
        for v in x {
            *v = gelu(*v);
        }
    });
}

pub struct LayerNorm {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl LayerNorm {
    pub fn of(&self, x: &[f32]) -> Vec<f32> {
        let mut y = x.to_vec();
        self.apply(&mut y);
        y
    }

    pub fn apply(&self, x: &mut [f32]) {
        let width = self.weight.len();
        for row in x.chunks_exact_mut(width) {
            let mean = sum(row, |v| v) / width as f32;
            let variance = sum(row, |v| (v - mean) * (v - mean)) / width as f32;
            let scale = 1.0 / (variance + 1e-5).sqrt();
            for ((v, w), b) in row.iter_mut().zip(&self.weight).zip(&self.bias) {
                *v = (*v - mean) * scale * w + b;
            }
        }
    }
}

/// 行の方向の畳み込み。範囲外の行は 0 とみなす。
pub struct Conv {
    /// 入力は、使う行を順につないだもの。
    pub linear: Linear,
    pub taps: usize,
}

impl Conv {
    pub fn apply(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let width = x.len() / rows;
        let mut windows = vec![0f32; rows * self.taps * width];
        for (t, window) in windows.chunks_exact_mut(self.taps * width).enumerate() {
            for (tap, to) in window.chunks_exact_mut(width).enumerate() {
                if let Some(from) = source_row(t, tap, self.taps, rows) {
                    to.copy_from_slice(&x[from * width..][..width]);
                }
            }
        }
        self.linear.apply(&windows, rows)
    }
}

/// 列ごとに独立した畳み込み。
pub struct Depthwise {
    /// [使う行, 幅]
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl Depthwise {
    fn apply(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let width = self.bias.len();
        let taps = self.weight.len() / width;
        let mut y = self.bias.repeat(rows);
        for (t, out) in y.chunks_exact_mut(width).enumerate() {
            for (tap, weight) in self.weight.chunks_exact(width).enumerate() {
                if let Some(from) = source_row(t, tap, taps, rows) {
                    for ((o, v), w) in out.iter_mut().zip(&x[from * width..]).zip(weight) {
                        *o = v.mul_add(*w, *o);
                    }
                }
            }
        }
        y
    }
}

/// 中心が `t` の窓で、`tap` 番目にあたる行。範囲外なら `None`。
fn source_row(t: usize, tap: usize, taps: usize, rows: usize) -> Option<usize> {
    (t + tap).checked_sub(taps / 2).filter(|row| *row < rows)
}

pub struct Attention {
    pub q: Linear,
    /// k と v を並べて作る。
    pub kv: Linear,
    pub out: Linear,
    /// q、k、v どうしの掛け算の計算方法
    pub precision: Precision,
    pub heads: usize,
}

impl Attention {
    /// `x` の各行から `memory` を見る。`turns` があれば、q と k を行の位置に合わせて回転させる。
    pub fn apply(&self, x: &[f32], memory: &[f32], turns: Option<&Turns>) -> Vec<f32> {
        let channels = self.out.bias.len();
        let (rows, count) = (x.len() / channels, memory.len() / channels);
        let (q, kv) = (self.q.apply(x, rows), self.kv.apply(memory, count));
        #[cfg(target_arch = "x86_64")]
        {
            let fast = match self.precision {
                Precision::Exact => None,
                Precision::Rounded => {
                    Avx512::find().and_then(|cpu| cpu.attend(&q, &kv, channels, self.heads, turns))
                }
                Precision::Halves => {
                    Bf16::find().and_then(|cpu| cpu.attend(&q, &kv, channels, self.heads, turns))
                }
            };
            if let Some(mixed) = fast {
                return self.out.apply(&mixed, rows);
            }
        }
        self.out.apply(&attend(&q, &kv, channels, self.heads, turns, self.precision), rows)
    }
}

/// head ごとに、`q` [行, 幅] の各行から `kv` [行, 幅 × 2] を見る。
pub fn attend(
    q: &[f32],
    kv: &[f32],
    channels: usize,
    heads: usize,
    turns: Option<&Turns>,
    precision: Precision,
) -> Vec<f32> {
    let width = channels / heads;
    let (rows, count) = (q.len() / channels, kv.len() / (2 * channels));
    let scale = 1.0 / (width as f32).sqrt();
    // 1 つの head の分を取り出す
    let gather = |from: &[f32], stride: usize, first: usize, out: &mut [f32]| {
        for (t, out) in out.chunks_exact_mut(width).enumerate() {
            let from = &from[t * stride + first..][..width];
            match turns {
                Some(turns) => rotate(from, turns.at(t), out),
                None => out.copy_from_slice(from),
            }
        }
    };
    let mut mixed = vec![0f32; rows * channels];
    let (mut queries, mut keys) = (vec![0f32; rows * width], vec![0f32; count * width]);
    let mut scores = vec![0f32; STRIP.min(rows) * count];
    let mut strip = vec![0f32; STRIP.min(rows) * width];
    for first in (0..channels).step_by(width) {
        gather(q, channels, first, &mut queries);
        gather(kv, 2 * channels, first, &mut keys);
        let keys = Packed::new(width, count, precision, |t, column| {
            column.copy_from_slice(&keys[t * width..][..width]);
        });
        let values = Packed::new(count, width, precision, |i, column| {
            for (v, kv) in column.iter_mut().zip(kv.chunks_exact(2 * channels)) {
                *v = kv[channels + first + i];
            }
        });
        for (s, queries) in queries.chunks(STRIP * width).enumerate() {
            let rows = queries.len() / width;
            let (scores, strip) = (&mut scores[..rows * count], &mut strip[..rows * width]);
            keys.multiply(queries, scores);
            values.mix(scores, scale, strip);
            for (r, row) in strip.chunks_exact(width).enumerate() {
                mixed[(s * STRIP + r) * channels + first..][..width].copy_from_slice(row);
            }
        }
    }
    mixed
}

/// 声のモデルのブロック。
pub struct Block {
    pub norm1: LayerNorm,
    pub attention: Attention,
    pub norm2: LayerNorm,
    pub depthwise: Depthwise,
    pub expand: Linear,
    pub project: Linear,
}

/// 声のモデルのブロックを重ねたもの。
pub struct Stack {
    pub blocks: Vec<Block>,
    pub norm: LayerNorm,
}

impl Stack {
    pub fn apply(&self, mut x: Vec<f32>, rows: usize, turns: &Turns) -> Vec<f32> {
        for block in &self.blocks {
            let y = block.norm1.of(&x);
            add(&mut x, &block.attention.apply(&y, &y, Some(turns)));
            let y = block.norm2.of(&x);
            let y = block.depthwise.apply(&y, rows);
            feed_forward(&mut x, &y, &block.expand, After::Gelu, &block.project);
        }
        self.norm.apply(&mut x);
        x
    }
}

/// 読みのモデルの層。PyTorch の TransformerEncoderLayer と TransformerDecoderLayer(どちらも norm_first、ReLU)。
pub struct Layer {
    pub norm1: LayerNorm,
    pub attention: Attention,
    /// 文字を見る attention。DecoderLayer だけにある。
    pub cross: Option<(LayerNorm, Attention)>,
    pub norm2: LayerNorm,
    pub expand: Linear,
    pub project: Linear,
}

impl Layer {
    /// `memory` は `cross` が見る値。
    pub fn apply(&self, x: &mut [f32], memory: &[f32]) {
        let y = self.norm1.of(x);
        add(x, &self.attention.apply(&y, &y, None));
        if let Some((norm, cross)) = &self.cross {
            let y = norm.of(x);
            add(x, &cross.apply(&y, memory, None));
        }
        feed_forward(x, &self.norm2.of(x), &self.expand, After::Relu, &self.project);
    }
}

/// 位置ごとの回転。
pub struct Turns {
    /// どちらも [位置, 幅]。値 2 つをまとめて回すので、同じ値が 2 つずつ並ぶ。
    cos: Vec<f32>,
    sin: Vec<f32>,
    width: usize,
}

impl Turns {
    pub fn new(rows: usize, width: usize) -> Self {
        let rates: Vec<f32> =
            (0..width).map(|i| 1.0 / 10000f32.powf((i / 2 * 2) as f32 / width as f32)).collect();
        let table = |f: fn(f32) -> f32| {
            (0..rows).flat_map(|t| rates.iter().map(move |rate| f(t as f32 * rate))).collect()
        };
        Turns { cos: table(f32::cos), sin: table(f32::sin), width }
    }

    /// 位置 `t` の (cos, sin)。
    pub fn at(&self, t: usize) -> (&[f32], &[f32]) {
        let row = t * self.width..(t + 1) * self.width;
        (&self.cos[row.clone()], &self.sin[row])
    }
}

fn rotate(x: &[f32], (cos, sin): (&[f32], &[f32]), out: &mut [f32]) {
    for (i, (o, v)) in out.as_chunks_mut::<2>().0.iter_mut().zip(x.as_chunks::<2>().0).enumerate() {
        let (cos, sin) = (cos[2 * i], sin[2 * i]);
        o[0] = v[0] * cos - v[1] * sin;
        o[1] = v[0] * sin + v[1] * cos;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::noise;

    #[test]
    fn conv_pads_with_zeros() {
        // 幅 1、3 行分の重み 1、10、100
        let weight =
            Packed::new(3, 1, Precision::Exact, |_, column| column.copy_from_slice(&[1.0, 10.0, 100.0]));
        let conv = Conv { linear: Linear { weight, bias: vec![0.5] }, taps: 3 };
        assert_eq!(conv.apply(&[1.0, 2.0, 3.0], 3), [210.5, 321.5, 32.5]);
        let depthwise = Depthwise { weight: vec![1.0, 10.0, 100.0], bias: vec![0.5] };
        assert_eq!(depthwise.apply(&[1.0, 2.0, 3.0], 3), [210.5, 321.5, 32.5]);
    }

    #[test]
    fn layer_norm_centers_and_scales() {
        let norm = LayerNorm { weight: vec![2.0; 20], bias: vec![1.0; 20] };
        let mut x: Vec<f32> = (0..20).map(|i| if i % 2 == 0 { 3.0 } else { 5.0 }).collect();
        norm.apply(&mut x);
        for (i, v) in x.iter().enumerate() {
            let want = if i % 2 == 0 { -1.0 } else { 3.0 };
            assert!((v - want).abs() < 1e-4, "{v}");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn attention_with_avx512_matches_to_the_last_bit() {
        let Some(cpu) = Avx512::find() else { return };
        for (rows, count, heads) in [(1, 1, 1), (17, 31, 2), (70, 65, 4)] {
            let channels = 64;
            let (q, kv) = (noise(rows * channels, 1), noise(count * 2 * channels, 2));
            let turns = Turns::new(rows.max(count), channels / heads);
            for turns in [None, Some(&turns)] {
                let want = attend(&q, &kv, channels, heads, turns, Precision::Rounded);
                assert_eq!(cpu.attend(&q, &kv, channels, heads, turns).unwrap(), want);
            }
        }
    }
}
