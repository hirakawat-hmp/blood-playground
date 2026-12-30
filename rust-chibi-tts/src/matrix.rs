//! 行列の掛け算。右側の行列を先に帯に並べ替えておき、左側を 6 行ずつ掛ける。

#[cfg(target_arch = "x86_64")]
use crate::avx512::halves::{Bf16, Halves};
use crate::math::{ROUND, exp, larger, reduce, smaller, sum};
use crate::simd::{self, COLUMNS, Group, WIDE, wide};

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
    /// 32 ビット小数を 16 ビット 2 つに分け、3 回掛けて足す。32 ビット小数とほとんど同じ精度で、速い。
    /// 専用の命令(AMX-BF16)がない CPU では [`Exact`](Self::Exact) と同じ計算をする。
    Halves,
}

/// 積を書く前にすること。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum After {
    Write,
    Gelu,
    Relu,
    /// 書く先にある値に足す
    Add,
}

/// 掛け算の右側に置く [入力, 出力] の行列。
pub enum Packed {
    Exact(Panels),
    Rounded(Rounded),
    #[cfg(target_arch = "x86_64")]
    Halves(Halves, Bf16),
}

impl Packed {
    /// `fill(出力, 値)` は、その出力の入力ごとの値を書く。
    pub fn new(
        inputs: usize,
        outputs: usize,
        precision: Precision,
        fill: impl Fn(usize, &mut [f32]),
    ) -> Self {
        assert!(inputs > 0 && outputs > 0);
        #[cfg(target_arch = "x86_64")]
        if precision == Precision::Halves
            && let Some(cpu) = Bf16::find()
        {
            return Packed::Halves(cpu.pack(inputs, outputs, fill), cpu);
        }
        match precision {
            Precision::Exact | Precision::Halves => Packed::Exact(Panels::new(inputs, outputs, fill)),
            Precision::Rounded => Packed::Rounded(Rounded::new(inputs, outputs, fill)),
        }
    }

    /// `x` [行, 入力] との積 [行, 出力] を `out` に書く。
    pub fn multiply(&self, x: &[f32], out: &mut [f32]) {
        match self {
            Packed::Exact(w) => w.multiply(x, out),
            Packed::Rounded(w) => w.multiply(x, out),
            #[cfg(target_arch = "x86_64")]
            Packed::Halves(w, cpu) => cpu.multiply(w, x, &vec![0.0; w.outputs], After::Write, out),
        }
    }

    /// 行ごとに `scores * scale` をソフトマックスで割合にし、それとの積を `out` に書く。`scores` は壊れる。
    pub fn mix(&self, scores: &mut [f32], scale: f32, out: &mut [f32]) {
        let inputs = match self {
            Packed::Exact(w) => w.inputs,
            Packed::Rounded(w) => return w.mix(scores, scale, out),
            #[cfg(target_arch = "x86_64")]
            Packed::Halves(w, _) => w.inputs,
        };
        for row in scores.chunks_exact_mut(inputs) {
            wide(|| softmax(row, scale));
        }
        self.multiply(scores, out);
    }
}

#[inline(always)]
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

pub struct Panels {
    /// 帯ごとに、入力の数だけ並ぶ。端の帯で余る列は 0。
    panels: Vec<[f32; COLUMNS]>,
    inputs: usize,
    outputs: usize,
}

impl Panels {
    fn new(inputs: usize, outputs: usize, fill: impl Fn(usize, &mut [f32])) -> Self {
        let mut panels = Vec::with_capacity(outputs.div_ceil(COLUMNS) * inputs);
        let mut columns = vec![0f32; COLUMNS * inputs];
        for first in (0..outputs).step_by(COLUMNS) {
            let count = COLUMNS.min(outputs - first);
            for (j, column) in columns.chunks_exact_mut(inputs).enumerate().take(count) {
                fill(first + j, column);
            }
            columns[count * inputs..].fill(0.0);
            panels.extend((0..inputs).map(|i| std::array::from_fn(|j| columns[j * inputs + i])));
        }
        Panels { panels, inputs, outputs }
    }

    fn multiply(&self, x: &[f32], out: &mut [f32]) {
        let rows = x.len() / self.inputs;
        assert!(x.len() == rows * self.inputs && out.len() == rows * self.outputs);
        // AVX-512 ならレジスターが多いので、帯を 2 つずつ、行を 12 ずつ掛ける
        let avx512 = simd::has_avx512();
        let together = if avx512 { 2 } else { 1 };
        for (p, panels) in self.panels.chunks(together * self.inputs).enumerate() {
            let first = p * together * COLUMNS;
            let mut row = 0;
            while row < rows {
                let (x, out) = (&x[row * self.inputs..], &mut out[row * self.outputs..]);
                row += match (panels.len() / self.inputs, rows - row) {
                    (2, 12..) => self.tile::<12, 2>(x, panels, first, out, avx512),
                    (2, 4..) => self.tile::<4, 2>(x, panels, first, out, avx512),
                    (2, _) => self.tile::<1, 2>(x, panels, first, out, avx512),
                    (_, ROWS..) => self.tile::<ROWS, 1>(x, panels, first, out, avx512),
                    _ => self.tile::<1, 1>(x, panels, first, out, avx512),
                };
            }
        }
    }

    /// `x` の先頭 `R` 行と帯 `P` 個の積を、`out` の先頭 `R` 行の `first` 列目から書く。`R` を返す。
    fn tile<const R: usize, const P: usize>(
        &self,
        x: &[f32],
        panels: &[[f32; COLUMNS]],
        first: usize,
        out: &mut [f32],
        avx512: bool,
    ) -> usize {
        let rows: [&[f32]; R] = std::array::from_fn(|r| &x[r * self.inputs..][..self.inputs]);
        let panels: [&[[f32; COLUMNS]]; P] =
            std::array::from_fn(|p| &panels[p * self.inputs..][..self.inputs]);
        let sums = simd::multiply(rows, panels, avx512);
        for (sums, out) in sums.iter().zip(out.chunks_exact_mut(self.outputs)) {
            // 端の帯で余る列は書かない
            for (o, sum) in out[first..].iter_mut().zip(sums.as_flattened()) {
                *o = *sum;
            }
        }
        R
    }
}

/// 出力ごとに 8 ビットに丸めた行列。
pub struct Rounded {
    /// 帯ごとに `groups` 個並ぶ。余るところは 0。
    pub panels: Vec<Group>,
    /// 入力 4 つずつの組の数。64 バイトずつ読めるように、16 の倍数にする。
    pub groups: usize,
    pub inputs: usize,
    pub outputs: usize,
    /// 出力ごとの、整数の 1 にあたる値と、丸めた値の合計。
    pub steps: Vec<f32>,
    pub sums: Vec<f32>,
}

/// 8 ビットにした行。もとの値は `low + step * バイト`。
struct Row {
    /// 積を足す先の行
    to: usize,
    step: f32,
    low: f32,
}

impl Rounded {
    fn new(inputs: usize, outputs: usize, fill: impl Fn(usize, &mut [f32])) -> Self {
        let groups = inputs.next_multiple_of(64) / 4;
        let mut panels = vec![Group([[0; 4]; WIDE]); outputs.div_ceil(WIDE) * groups];
        let (mut steps, mut sums) = (Vec::with_capacity(outputs), Vec::with_capacity(outputs));
        let mut column = vec![0f32; groups * 4];
        for o in 0..outputs {
            fill(o, &mut column[..inputs]);
            let largest = reduce(&column, 0.0, |a, b| larger(a, b.abs()));
            let step = if largest > 0.0 { largest / 127.0 } else { 1.0 };
            let mut sum = 0;
            let panel = &mut panels[o / WIDE * groups..][..groups];
            for (group, values) in panel.iter_mut().zip(column.as_chunks::<4>().0) {
                let rounded = values.map(|v| (v * (1.0 / step) + ROUND).to_bits() as i8);
                sum += rounded.iter().map(|q| i32::from(*q)).sum::<i32>();
                group.0[o % WIDE] = rounded;
            }
            steps.push(step);
            sums.push(step * sum as f32);
        }
        Rounded { panels, groups, inputs, outputs, steps, sums }
    }

    fn multiply(&self, x: &[f32], out: &mut [f32]) {
        let stride = 4 * self.groups;
        let mut bytes = vec![0u8; x.len() / self.inputs * stride];
        let mut rows = Vec::with_capacity(x.len() / self.inputs);
        for (to, (x, bytes)) in x.chunks_exact(self.inputs).zip(bytes.chunks_exact_mut(stride)).enumerate() {
            let (step, low) = wide(|| round_row(x, bytes));
            rows.push(Row { to, step, low });
        }
        self.add_products(&bytes, &rows, out);
    }

    /// 8 ビットでは小さな割合が消えるので、16 ビットに丸め、上位と下位を別の行として掛ける。
    fn mix(&self, scores: &[f32], scale: f32, out: &mut [f32]) {
        let stride = 4 * self.groups;
        let mut bytes = vec![0u8; 2 * (scores.len() / self.inputs) * stride];
        let mut rows = Vec::with_capacity(2 * (scores.len() / self.inputs));
        let mut whole = vec![0u32; self.inputs];
        let lines = scores.chunks_exact(self.inputs).zip(bytes.chunks_exact_mut(2 * stride));
        for (to, (scores, bytes)) in lines.enumerate() {
            let (high, low) = bytes.split_at_mut(stride);
            let step = wide(|| round_shares(scores, scale, &mut whole, high, low));
            rows.push(Row { to, step: step * 256.0, low: 0.0 });
            rows.push(Row { to, step, low: 0.0 });
        }
        self.add_products(&bytes, &rows, out);
    }

    /// `bytes` の行ごとの積を、行き先の行に足し合わせて `out` に書く。
    fn add_products(&self, bytes: &[u8], rows: &[Row], out: &mut [f32]) {
        out.fill(0.0);
        let groups = self.groups;
        let bytes = bytes.as_chunks::<4>().0;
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
                store(&simd::dot::<ROWS>(&bytes[t * ROWS * groups..], panel), rows);
            }
            for (r, row) in rest.iter().enumerate() {
                let bytes = &bytes[(tiles.len() * ROWS + r) * groups..];
                store(&simd::dot::<1>(bytes, panel), std::slice::from_ref(row));
            }
        }
    }
}

/// 行を 0 から 255 に丸める。1 にあたる値と、0 にあたる値を返す。
#[inline(always)]
fn round_row(x: &[f32], bytes: &mut [u8]) -> (f32, f32) {
    let low = reduce(x, f32::INFINITY, smaller);
    let high = reduce(x, f32::NEG_INFINITY, larger);
    let step = if high > low { (high - low) / 255.0 } else { 1.0 };
    let inverse = 1.0 / step;
    for (b, v) in bytes.iter_mut().zip(x) {
        *b = ((v - low) * inverse + ROUND).to_bits() as u8;
    }
    (step, low)
}

/// `scores * scale` のソフトマックスを、一番大きい値が 65535 になるように丸め、上位と下位の 8 ビットに分ける。
/// 1 にあたる値を返す。`whole` は途中の値の置き場所。
#[inline(always)]
fn round_shares(scores: &[f32], scale: f32, whole: &mut [u32], high: &mut [u8], low: &mut [u8]) -> f32 {
    let top = reduce(scores, f32::NEG_INFINITY, larger);
    for (whole, v) in whole.iter_mut().zip(scores) {
        *whole = (exp((v - top) * scale) * 65535.0 + ROUND).to_bits() & 0xffff;
    }
    let total: u32 = whole.iter().sum();
    for ((h, l), whole) in high.iter_mut().zip(low).zip(whole) {
        (*h, *l) = ((*whole >> 8) as u8, *whole as u8);
    }
    1.0 / total as f32
}

/// 決まった並びの、-1 から 1 の値。
#[cfg(test)]
pub fn noise(count: usize, mut seed: u32) -> Vec<f32> {
    let next = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / (1 << 23) as f32 - 1.0
    };
    std::iter::repeat_with(next).take(count).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_the_definition() {
        for (rows, inputs, outputs) in [(1, 1, 1), (6, 3, 16), (13, 5, 35), (7, 32, 17), (17, 9, 52)] {
            let x: Vec<f32> = (0..rows * inputs).map(|i| (i * 7 % 11) as f32 - 5.0).collect();
            let w = |i: usize, o: usize| ((i * 5 + o * 3) % 13) as f32 - 6.0;
            let mut got = vec![f32::NAN; rows * outputs];
            let fill = |o: usize, column: &mut [f32]| (0..).zip(column).for_each(|(i, v)| *v = w(i, o));
            Packed::new(inputs, outputs, Precision::Exact, fill).multiply(&x, &mut got);
            for r in 0..rows {
                for o in 0..outputs {
                    let want: f32 = (0..inputs).map(|i| x[r * inputs + i] * w(i, o)).sum();
                    assert_eq!(got[r * outputs + o], want, "{rows}x{inputs}x{outputs} ({r}, {o})");
                }
            }
        }
    }

    #[test]
    fn rounding_stays_within_its_steps() {
        for (rows, inputs, outputs) in [(1, 1, 1), (6, 4, 32), (13, 37, 70), (35, 130, 33)] {
            let (x, w) = (noise(rows * inputs, 1), noise(inputs * outputs, 2));
            // 1 つだけ大きく、残りは 8 ビットだと消える割合
            let mut shares: Vec<f32> = x.iter().map(|v| v.abs() * 1e-3 + 1e-6).collect();
            for row in shares.chunks_exact_mut(inputs) {
                row[0] = 0.0;
                row[0] = 1.0 - row.iter().sum::<f32>();
            }
            let mut scores: Vec<f32> = shares.iter().map(|v| v.ln()).collect();
            let packed = Packed::new(inputs, outputs, Precision::Rounded, |o, column| {
                (0..).zip(column).for_each(|(i, v)| *v = w[i * outputs + o]);
            });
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
    fn softmax_sums_to_one() {
        let mut row = vec![0.0, 2.0f32.ln(), -1000.0];
        softmax(&mut row, 1.0);
        assert!((row[0] - 1.0 / 3.0).abs() < 1e-6 && (row[1] - 2.0 / 3.0).abs() < 1e-6);
        assert!(row[2] < 1e-30);
    }
}
