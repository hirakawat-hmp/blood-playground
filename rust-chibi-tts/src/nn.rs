//! モデルの部品。値はどれも [行, 幅] を行ごとに並べたもの。

use crate::math::{exp, gelu};
use crate::matrix::Packed;

pub struct Linear {
    pub weight: Packed,
    pub bias: Vec<f32>,
}

impl Linear {
    pub fn apply(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let mut y = vec![0f32; rows * self.bias.len()];
        self.weight.multiply(x, &mut y);
        for row in y.chunks_exact_mut(self.bias.len()) {
            add(row, &self.bias);
        }
        y
    }
}

pub fn add(x: &mut [f32], y: &[f32]) {
    for (a, b) in x.iter_mut().zip(y) {
        *a += b;
    }
}

pub fn gelu_all(x: &mut [f32]) {
    for v in x {
        *v = gelu(*v);
    }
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

/// `f` を通した値の合計。16 個の小計に分けて足し、SIMD にする。
#[inline(always)]
fn sum(x: &[f32], f: impl Fn(f32) -> f32) -> f32 {
    let mut lanes = [0f32; 16];
    let (chunks, rest) = x.as_chunks::<16>();
    let rest: f32 = rest.iter().map(|v| f(*v)).sum();
    for chunk in chunks {
        for (lane, v) in lanes.iter_mut().zip(chunk) {
            *lane += f(*v);
        }
    }
    lanes.iter().sum::<f32>() + rest
}

fn softmax(row: &mut [f32], scale: f32) {
    let top = row.iter().fold(f32::NEG_INFINITY, |top, v| top.max(*v));
    for v in row.iter_mut() {
        *v = exp((*v - top) * scale);
    }
    let inverse = 1.0 / sum(row, |v| v);
    for v in row {
        *v *= inverse;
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
    pub heads: usize,
}

impl Attention {
    /// `x` の各行から `memory` を見る。`rotary` があれば、q と k を行の位置に合わせて回転させる。
    pub fn apply(&self, x: &[f32], memory: &[f32], rotary: Option<&[(f32, f32)]>) -> Vec<f32> {
        // 一度に計算する行数。長い発話でも、行数の 2 乗のメモリを使わないようにする
        const STRIP: usize = 48;
        let channels = self.out.bias.len();
        let width = channels / self.heads;
        let (rows, count) = (x.len() / channels, memory.len() / channels);
        let scale = 1.0 / (width as f32).sqrt();
        let (q, kv) = (self.q.apply(x, rows), self.kv.apply(memory, count));
        // 1 つの head の分を取り出す
        let gather = |from: &[f32], stride: usize, first: usize, out: &mut [f32]| {
            for (t, out) in out.chunks_exact_mut(width).enumerate() {
                let from = &from[t * stride + first..][..width];
                match rotary {
                    Some(turns) => rotate(from, &turns[t * width / 2..][..width / 2], out),
                    None => out.copy_from_slice(from),
                }
            }
        };
        let mut mixed = vec![0f32; rows * channels];
        let (mut queries, mut keys) = (vec![0f32; rows * width], vec![0f32; count * width]);
        let mut scores = vec![0f32; STRIP.min(rows) * count];
        let mut strip = vec![0f32; STRIP.min(rows) * width];
        for first in (0..channels).step_by(width) {
            gather(&q, channels, first, &mut queries);
            gather(&kv, 2 * channels, first, &mut keys);
            let keys = Packed::new(width, count, |i, t| keys[t * width + i]);
            let values = Packed::new(count, width, |t, i| kv[(2 * t + 1) * channels + first + i]);
            for (s, queries) in queries.chunks(STRIP * width).enumerate() {
                let rows = queries.len() / width;
                let (scores, strip) = (&mut scores[..rows * count], &mut strip[..rows * width]);
                keys.multiply(queries, scores);
                for row in scores.chunks_exact_mut(count) {
                    softmax(row, scale);
                }
                values.multiply(scores, strip);
                for (r, row) in strip.chunks_exact(width).enumerate() {
                    mixed[(s * STRIP + r) * channels + first..][..width].copy_from_slice(row);
                }
            }
        }
        self.out.apply(&mixed, rows)
    }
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
    pub fn apply(&self, mut x: Vec<f32>, rows: usize, heads: usize) -> Vec<f32> {
        let rotary = rotary_table(rows, x.len() / rows / heads);
        for block in &self.blocks {
            let y = block.norm1.of(&x);
            add(&mut x, &block.attention.apply(&y, &y, Some(&rotary)));
            let y = block.norm2.of(&x);
            let mut y = block.expand.apply(&block.depthwise.apply(&y, rows), rows);
            gelu_all(&mut y);
            add(&mut x, &block.project.apply(&y, rows));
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
    pub fn apply(&self, x: &mut [f32], rows: usize, memory: &[f32]) {
        let y = self.norm1.of(x);
        add(x, &self.attention.apply(&y, &y, None));
        if let Some((norm, cross)) = &self.cross {
            let y = norm.of(x);
            add(x, &cross.apply(&y, memory, None));
        }
        let mut y = self.expand.apply(&self.norm2.of(x), rows);
        for v in &mut y {
            *v = v.max(0.0);
        }
        add(x, &self.project.apply(&y, rows));
    }
}

/// 位置ごとの回転 (cos, sin) を [行, 幅 / 2] に並べたもの。
fn rotary_table(rows: usize, width: usize) -> Vec<(f32, f32)> {
    let turn = |t: usize, i: usize| {
        let angle = t as f32 * (1.0 / 10000f32.powf((2 * i) as f32 / width as f32));
        (angle.cos(), angle.sin())
    };
    (0..rows).flat_map(|t| (0..width / 2).map(move |i| turn(t, i))).collect()
}

fn rotate(x: &[f32], turns: &[(f32, f32)], out: &mut [f32]) {
    for ((o, v), (cos, sin)) in out.as_chunks_mut::<2>().0.iter_mut().zip(x.as_chunks::<2>().0).zip(turns) {
        o[0] = v[0] * cos - v[1] * sin;
        o[1] = v[0] * sin + v[1] * cos;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conv_pads_with_zeros() {
        // 幅 1、3 行分の重み 1、10、100
        let weight = Packed::new(3, 1, |i, _| [1.0, 10.0, 100.0][i]);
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

    #[test]
    fn softmax_sums_to_one() {
        let mut row = vec![0.0, 2.0f32.ln(), -1000.0];
        softmax(&mut row, 1.0);
        assert!((row[0] - 1.0 / 3.0).abs() < 1e-6 && (row[1] - 2.0 / 3.0).abs() < 1e-6);
        assert!(row[2] < 1e-30);
    }
}
