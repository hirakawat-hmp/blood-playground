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

pub struct Block {
    pub norm1: LayerNorm,
    pub qkv: Linear,
    pub out: Linear,
    pub norm2: LayerNorm,
    pub depthwise: Depthwise,
    pub expand: Linear,
    pub project: Linear,
}

/// Transformer のブロックを重ねたもの。
pub struct Stack {
    pub heads: usize,
    pub blocks: Vec<Block>,
    pub norm: LayerNorm,
}

impl Stack {
    pub fn apply(&self, mut x: Vec<f32>, rows: usize) -> Vec<f32> {
        let channels = x.len() / rows;
        let rotary = rotary_table(rows, channels / self.heads);
        for block in &self.blocks {
            let mut y = x.clone();
            block.norm1.apply(&mut y);
            add(&mut x, &self.attention(block, &y, rows, &rotary));
            let mut y = x.clone();
            block.norm2.apply(&mut y);
            let mut y = block.expand.apply(&block.depthwise.apply(&y, rows), rows);
            gelu_all(&mut y);
            add(&mut x, &block.project.apply(&y, rows));
        }
        self.norm.apply(&mut x);
        x
    }

    fn attention(&self, block: &Block, x: &[f32], rows: usize, rotary: &[(f32, f32)]) -> Vec<f32> {
        // 一度に計算する行数。長い発話でも、行数の 2 乗のメモリを使わないようにする
        const STRIP: usize = 48;
        let channels = x.len() / rows;
        let width = channels / self.heads;
        let scale = 1.0 / (width as f32).sqrt();
        let qkv = block.qkv.apply(x, rows);
        let mut mixed = vec![0f32; rows * channels];
        let (mut q, mut k) = (vec![0f32; rows * width], vec![0f32; rows * width]);
        let mut scores = vec![0f32; STRIP.min(rows) * rows];
        let mut strip = vec![0f32; STRIP.min(rows) * width];
        for head in 0..self.heads {
            let part = |t: usize, which: usize| &qkv[(3 * t + which) * channels + head * width..][..width];
            for t in 0..rows {
                let turns = &rotary[t * width / 2..][..width / 2];
                rotate(part(t, 0), turns, &mut q[t * width..][..width]);
                rotate(part(t, 1), turns, &mut k[t * width..][..width]);
            }
            let keys = Packed::new(width, rows, |i, t| k[t * width + i]);
            let values = Packed::new(rows, width, |t, i| part(t, 2)[i]);
            for (s, q) in q.chunks(STRIP * width).enumerate() {
                let count = q.len() / width;
                let (scores, strip) = (&mut scores[..count * rows], &mut strip[..count * width]);
                keys.multiply(q, scores);
                for row in scores.chunks_exact_mut(rows) {
                    softmax(row, scale);
                }
                values.multiply(scores, strip);
                for (r, row) in strip.chunks_exact(width).enumerate() {
                    let at = (s * STRIP + r) * channels + head * width;
                    mixed[at..at + width].copy_from_slice(row);
                }
            }
        }
        block.out.apply(&mixed, rows)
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
