//! 行列の掛け算。右側の行列を先に 16 列ずつの帯に並べ替えておき、左側を 6 行ずつ掛ける。

const COLUMNS: usize = 16;
const ROWS: usize = 6;

/// 掛け算の右側に置く [入力, 出力] の行列。
pub struct Packed {
    /// 帯ごとに、入力の数だけ並ぶ。端の帯で余る列は 0。
    panels: Vec<[f32; COLUMNS]>,
    inputs: usize,
    outputs: usize,
}

impl Packed {
    pub fn new(inputs: usize, outputs: usize, at: impl Fn(usize, usize) -> f32) -> Self {
        assert!(inputs > 0 && outputs > 0);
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
        Packed { panels, inputs, outputs }
    }

    /// `x` [行, 入力] との積 [行, 出力] を `out` に書く。
    pub fn multiply(&self, x: &[f32], out: &mut [f32]) {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_the_definition() {
        for (rows, inputs, outputs) in [(1, 1, 1), (6, 3, 16), (13, 5, 35), (7, 32, 17)] {
            let x: Vec<f32> = (0..rows * inputs).map(|i| (i * 7 % 11) as f32 - 5.0).collect();
            let w = |i: usize, o: usize| ((i * 5 + o * 3) % 13) as f32 - 6.0;
            let mut got = vec![f32::NAN; rows * outputs];
            Packed::new(inputs, outputs, w).multiply(&x, &mut got);
            for r in 0..rows {
                for o in 0..outputs {
                    let want: f32 = (0..inputs).map(|i| x[r * inputs + i] * w(i, o)).sum();
                    assert_eq!(got[r * outputs + o], want, "{rows}x{inputs}x{outputs} ({r}, {o})");
                }
            }
        }
    }
}
