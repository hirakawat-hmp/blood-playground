//! 行列の掛け算。右側の行列を先に帯に並べ替えておき、左側を 6 行ずつ掛ける。

use crate::math::{ROUND, exp, larger, reduce, smaller, sum};

const ROWS: usize = 6;

/// 行列の掛け算の計算方法。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Precision {
    /// 32 ビット小数のまま計算する。
    #[default]
    Exact,
    /// 掛ける前に 8 ビットに丸め、整数で計算する。結果は少し変わる。
    /// shortcut: 速くなるのは AVX-512 VNNI がある CPU だけ。ほかの CPU でも速さが要るなら、専用の命令で書き足す
    Rounded,
}

/// 掛け算の右側に置く [入力, 出力] の行列。
pub enum Packed {
    Exact(Panels),
    Rounded(Rounded),
}

impl Packed {
    pub fn new(
        inputs: usize,
        outputs: usize,
        precision: Precision,
        at: impl Fn(usize, usize) -> f32,
    ) -> Self {
        assert!(inputs > 0 && outputs > 0);
        match precision {
            Precision::Exact => Packed::Exact(Panels::new(inputs, outputs, at)),
            Precision::Rounded => Packed::Rounded(Rounded::new(inputs, outputs, at)),
        }
    }

    /// `x` [行, 入力] との積 [行, 出力] を `out` に書く。
    pub fn multiply(&self, x: &[f32], out: &mut [f32]) {
        match self {
            Packed::Exact(w) => w.multiply(x, out),
            Packed::Rounded(w) => w.multiply(x, out),
        }
    }

    /// 行ごとに `scores * scale` をソフトマックスで割合にし、それとの積を `out` に書く。`scores` は壊れる。
    pub fn mix(&self, scores: &mut [f32], scale: f32, out: &mut [f32]) {
        match self {
            Packed::Exact(w) => {
                for row in scores.chunks_exact_mut(w.inputs) {
                    softmax(row, scale);
                }
                w.multiply(scores, out);
            }
            Packed::Rounded(w) => w.mix(scores, scale, out),
        }
    }
}

fn softmax(row: &mut [f32], scale: f32) {
    let top = reduce(row, f32::NEG_INFINITY, larger);
    for v in row.iter_mut() {
        *v = exp((*v - top) * scale);
    }
    let inverse = 1.0 / sum(row, |v| v);
    for v in row {
        *v *= inverse;
    }
}

const COLUMNS: usize = 16;

pub struct Panels {
    /// 帯ごとに、入力の数だけ並ぶ。端の帯で余る列は 0。
    panels: Vec<[f32; COLUMNS]>,
    inputs: usize,
    outputs: usize,
}

impl Panels {
    fn new(inputs: usize, outputs: usize, at: impl Fn(usize, usize) -> f32) -> Self {
        let mut panels = Vec::with_capacity(outputs.div_ceil(COLUMNS) * inputs);
        for first in (0..outputs).step_by(COLUMNS) {
            for i in 0..inputs {
                panels.push(std::array::from_fn(
                    |j| {
                        if first + j < outputs { at(i, first + j) } else { 0.0 }
                    },
                ));
            }
        }
        Panels { panels, inputs, outputs }
    }

    fn multiply(&self, x: &[f32], out: &mut [f32]) {
        let rows = x.len() / self.inputs;
        assert!(x.len() == rows * self.inputs && out.len() == rows * self.outputs);
        for (p, panel) in self.panels.chunks_exact(self.inputs).enumerate() {
            let first = p * COLUMNS;
            let width = COLUMNS.min(self.outputs - first);
            let mut row = 0;
            while row < rows {
                let x = &x[row * self.inputs..];
                let mut store = |sums: &[[f32; COLUMNS]]| {
                    for (r, sum) in sums.iter().enumerate() {
                        let at = (row + r) * self.outputs + first;
                        out[at..at + width].copy_from_slice(&sum[..width]);
                    }
                };
                if rows - row >= ROWS {
                    store(&kernel::<ROWS>(x, panel));
                    row += ROWS;
                } else {
                    store(&kernel::<1>(x, panel));
                    row += 1;
                }
            }
        }
    }
}

/// `x` の先頭 `R` 行と帯 1 つの積。
#[inline(always)]
fn kernel<const R: usize>(x: &[f32], panel: &[[f32; COLUMNS]]) -> [[f32; COLUMNS]; R] {
    let inputs = panel.len();
    let rows: [&[f32]; R] = std::array::from_fn(|r| &x[r * inputs..][..inputs]);
    let mut sums = [[0f32; COLUMNS]; R];
    for (k, weights) in panel.iter().enumerate() {
        for (sum, row) in sums.iter_mut().zip(rows) {
            let v = row[k];
            for (s, w) in sum.iter_mut().zip(weights) {
                *s = v.mul_add(*w, *s);
            }
        }
    }
    sums
}

/// 整数の行列で 1 つの帯に入る出力の数。
const WIDE: usize = 32;

/// 続いた 4 つの入力に掛ける値を、出力ごとに並べたもの。
type Group = [[i8; 4]; WIDE];

/// 出力ごとに 8 ビットに丸めた行列。
pub struct Rounded {
    /// 帯ごとに、入力の数 / 4 だけ並ぶ。余るところは 0。
    panels: Vec<Group>,
    inputs: usize,
    outputs: usize,
    /// 出力ごとの、整数の 1 にあたる値と、丸めた値の合計。
    steps: Vec<f32>,
    sums: Vec<f32>,
}

/// 8 ビットにした行。もとの値は `low + step * バイト`。
struct Row {
    /// 積を足す先の行
    to: usize,
    step: f32,
    low: f32,
}

impl Rounded {
    fn new(inputs: usize, outputs: usize, at: impl Fn(usize, usize) -> f32) -> Self {
        let groups = inputs.div_ceil(4);
        let mut panels = vec![[[0; 4]; WIDE]; outputs.div_ceil(WIDE) * groups];
        let (mut steps, mut sums) = (Vec::with_capacity(outputs), Vec::with_capacity(outputs));
        let mut column = vec![0f32; groups * 4];
        for o in 0..outputs {
            for (i, v) in column[..inputs].iter_mut().enumerate() {
                *v = at(i, o);
            }
            let largest = reduce(&column, 0.0, |a, b| larger(a, b.abs()));
            let step = if largest > 0.0 { largest / 127.0 } else { 1.0 };
            let mut sum = 0;
            let panel = &mut panels[o / WIDE * groups..][..groups];
            for (group, values) in panel.iter_mut().zip(column.as_chunks::<4>().0) {
                let rounded = values.map(|v| (v * (1.0 / step) + ROUND).to_bits() as i8);
                sum += rounded.iter().map(|q| i32::from(*q)).sum::<i32>();
                group[o % WIDE] = rounded;
            }
            steps.push(step);
            sums.push(step * sum as f32);
        }
        Rounded { panels, inputs, outputs, steps, sums }
    }

    fn multiply(&self, x: &[f32], out: &mut [f32]) {
        let stride = self.inputs.next_multiple_of(4);
        let mut bytes = vec![0u8; x.len() / self.inputs * stride];
        let mut rows = Vec::with_capacity(x.len() / self.inputs);
        for (to, (x, bytes)) in x.chunks_exact(self.inputs).zip(bytes.chunks_exact_mut(stride)).enumerate() {
            let low = reduce(x, f32::INFINITY, smaller);
            let high = reduce(x, f32::NEG_INFINITY, larger);
            let step = if high > low { (high - low) / 255.0 } else { 1.0 };
            let inverse = 1.0 / step;
            for (b, v) in bytes.iter_mut().zip(x) {
                *b = ((v - low) * inverse + ROUND).to_bits() as u8;
            }
            rows.push(Row { to, step, low });
        }
        self.add_products(&bytes, &rows, out);
    }

    /// 8 ビットでは小さな割合が消えるので、16 ビットに丸め、上位と下位を別の行として掛ける。
    fn mix(&self, scores: &[f32], scale: f32, out: &mut [f32]) {
        let stride = self.inputs.next_multiple_of(4);
        let mut bytes = vec![0u8; 2 * (scores.len() / self.inputs) * stride];
        let mut rows = Vec::with_capacity(2 * (scores.len() / self.inputs));
        let mut whole = vec![0u32; self.inputs];
        let lines = scores.chunks_exact(self.inputs).zip(bytes.chunks_exact_mut(2 * stride));
        for (to, (scores, bytes)) in lines.enumerate() {
            let top = reduce(scores, f32::NEG_INFINITY, larger);
            for (whole, v) in whole.iter_mut().zip(scores) {
                *whole = (exp((v - top) * scale) * 65535.0 + ROUND).to_bits() & 0xffff;
            }
            let total: u32 = whole.iter().sum();
            let (high, low) = bytes.split_at_mut(stride);
            for ((h, l), whole) in high.iter_mut().zip(low).zip(&whole) {
                (*h, *l) = ((whole >> 8) as u8, *whole as u8);
            }
            let step = 1.0 / total as f32;
            rows.push(Row { to, step: step * 256.0, low: 0.0 });
            rows.push(Row { to, step, low: 0.0 });
        }
        self.add_products(&bytes, &rows, out);
    }

    /// `bytes` の行ごとの積を、行き先の行に足し合わせて `out` に書く。
    fn add_products(&self, bytes: &[u8], rows: &[Row], out: &mut [f32]) {
        out.fill(0.0);
        let groups = self.inputs.div_ceil(4);
        let bytes = bytes.as_chunks::<4>().0;
        let fast = has_vnni();
        for (p, panel) in self.panels.chunks_exact(groups).enumerate() {
            let columns = p * WIDE..self.outputs.min((p + 1) * WIDE);
            let (steps, sums) = (&self.steps[columns.clone()], &self.sums[columns.clone()]);
            let mut store = |products: &[[i32; WIDE]], rows: &[Row]| {
                for (product, row) in products.iter().zip(rows) {
                    let out = &mut out[row.to * self.outputs..][columns.clone()];
                    for (((o, v), step), sum) in out.iter_mut().zip(product).zip(steps).zip(sums) {
                        *o += *v as f32 * row.step * step + row.low * sum;
                    }
                }
            };
            let (tiles, rest) = rows.as_chunks::<ROWS>();
            for (t, rows) in tiles.iter().enumerate() {
                store(&dot::<ROWS>(&bytes[t * ROWS * groups..], panel, fast), rows);
            }
            for (r, row) in rest.iter().enumerate() {
                let bytes = &bytes[(tiles.len() * ROWS + r) * groups..];
                store(&dot::<1>(bytes, panel, fast), std::slice::from_ref(row));
            }
        }
    }
}

fn has_vnni() -> bool {
    #[cfg(target_arch = "x86_64")]
    return is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512vnni");
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// `x` の先頭 `R` 行と帯 1 つの積。`fast` は `has_vnni` の値。
fn dot<const R: usize>(x: &[[u8; 4]], panel: &[Group], fast: bool) -> [[i32; WIDE]; R] {
    let rows = std::array::from_fn(|r| &x[r * panel.len()..][..panel.len()]);
    #[cfg(target_arch = "x86_64")]
    if fast {
        // SAFETY: 使う命令がこの CPU にあることを has_vnni で確かめてある
        return unsafe { dot_vnni(rows, panel) };
    }
    let _ = fast;
    dot_plain(rows, panel)
}

fn dot_plain<const R: usize>(rows: [&[[u8; 4]]; R], panel: &[Group]) -> [[i32; WIDE]; R] {
    rows.map(|row| {
        let mut sums = [0i32; WIDE];
        for (x, weights) in row.iter().zip(panel) {
            let x = x.map(i32::from);
            for (sum, w) in sums.iter_mut().zip(weights) {
                let w = w.map(i32::from);
                *sum += x[0] * w[0] + x[1] * w[1] + x[2] * w[2] + x[3] * w[3];
            }
        }
        sums
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni")]
fn dot_vnni<const R: usize>(rows: [&[[u8; 4]]; R], panel: &[Group]) -> [[i32; WIDE]; R] {
    use std::arch::x86_64::{
        _mm512_dpbusd_epi32, _mm512_loadu_si512, _mm512_set1_epi32, _mm512_setzero_si512, _mm512_storeu_si512,
    };
    let mut sums = [[_mm512_setzero_si512(); 2]; R];
    for (k, weights) in panel.iter().enumerate() {
        let weights = weights.as_ptr();
        // SAFETY: Group は 128 バイトなので、64 バイトずつ 2 つ読める
        let weights =
            unsafe { [_mm512_loadu_si512(weights.cast()), _mm512_loadu_si512(weights.add(16).cast())] };
        for (sum, row) in sums.iter_mut().zip(rows) {
            let x = _mm512_set1_epi32(i32::from_le_bytes(row[k]));
            sum[0] = _mm512_dpbusd_epi32(sum[0], x, weights[0]);
            sum[1] = _mm512_dpbusd_epi32(sum[1], x, weights[1]);
        }
    }
    let mut out = [[0i32; WIDE]; R];
    for (out, sum) in out.iter_mut().zip(sums) {
        // SAFETY: out は i32 が 32 個で 128 バイトなので、64 バイトずつ 2 つ書ける
        unsafe {
            _mm512_storeu_si512(out.as_mut_ptr().cast(), sum[0]);
            _mm512_storeu_si512(out.as_mut_ptr().add(16).cast(), sum[1]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_the_definition() {
        for (rows, inputs, outputs) in [(1, 1, 1), (6, 3, 16), (13, 5, 35), (7, 32, 17)] {
            let x: Vec<f32> = (0..rows * inputs).map(|i| (i * 7 % 11) as f32 - 5.0).collect();
            let w = |i: usize, o: usize| ((i * 5 + o * 3) % 13) as f32 - 6.0;
            let mut got = vec![f32::NAN; rows * outputs];
            Packed::new(inputs, outputs, Precision::Exact, w).multiply(&x, &mut got);
            for r in 0..rows {
                for o in 0..outputs {
                    let want: f32 = (0..inputs).map(|i| x[r * inputs + i] * w(i, o)).sum();
                    assert_eq!(got[r * outputs + o], want, "{rows}x{inputs}x{outputs} ({r}, {o})");
                }
            }
        }
    }

    /// 決まった並びの、-1 から 1 の値。
    fn noise(count: usize, mut seed: u32) -> Vec<f32> {
        let next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1 << 23) as f32 - 1.0
        };
        std::iter::repeat_with(next).take(count).collect()
    }

    #[test]
    fn rounding_stays_within_its_steps() {
        for (rows, inputs, outputs) in [(1, 1, 1), (6, 4, 32), (13, 37, 70)] {
            let (x, w) = (noise(rows * inputs, 1), noise(inputs * outputs, 2));
            // 1 つだけ大きく、残りは 8 ビットだと消える割合
            let mut shares: Vec<f32> = x.iter().map(|v| v.abs() * 1e-3 + 1e-6).collect();
            for row in shares.chunks_exact_mut(inputs) {
                row[0] = 0.0;
                row[0] = 1.0 - row.iter().sum::<f32>();
            }
            let mut scores: Vec<f32> = shares.iter().map(|v| v.ln()).collect();
            let packed = Packed::new(inputs, outputs, Precision::Rounded, |i, o| w[i * outputs + o]);
            let (mut multiplied, mut mixed) =
                (vec![f32::NAN; rows * outputs], vec![f32::NAN; rows * outputs]);
            packed.multiply(&x, &mut multiplied);
            packed.mix(&mut scores, 1.0, &mut mixed);
            for r in 0..rows {
                for o in 0..outputs {
                    // 積の誤差は、片方の誤差(刻みの半分)ともう片方の大きさの積を足したものより小さい
                    let check = |x: &[f32], got: &[f32], half_step: f32| {
                        let x = &x[r * inputs..][..inputs];
                        let want: f32 = (0..inputs).map(|i| x[i] * w[i * outputs + o]).sum();
                        let size: f32 = x.iter().map(|v| v.abs()).sum();
                        let bound = size * 0.5 / 127.0 + inputs as f32 * half_step + 1e-5;
                        let got = got[r * outputs + o];
                        assert!((got - want).abs() <= bound, "{inputs}x{outputs} ({r}, {o}): {got} {want}");
                    };
                    check(&x, &multiplied, 1.0 / 255.0);
                    check(&shares, &mixed, 0.5 / 65535.0);
                }
            }
        }
    }

    #[test]
    fn both_integer_kernels_agree() {
        if !has_vnni() {
            return;
        }
        let bytes: Vec<[u8; 4]> = noise(6 * 9, 3).iter().map(|v| v.to_bits().to_le_bytes()).collect();
        // 一番大きい値どうしの積も、途中であふれない
        let mut panel = vec![[[-127i8; 4]; WIDE]; 9];
        for (i, v) in noise(8 * WIDE, 4).iter().enumerate() {
            panel[i / WIDE][i % WIDE] = v.to_bits().to_le_bytes().map(u8::cast_signed);
        }
        let largest = [[255u8; 4]; 6 * 9];
        for x in [&bytes[..], &largest] {
            assert_eq!(dot::<6>(x, &panel, true), dot::<6>(x, &panel, false));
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
