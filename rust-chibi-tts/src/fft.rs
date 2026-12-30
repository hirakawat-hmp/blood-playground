//! 長さが 2 のべき乗の高速フーリエ変換(FFT)。[`LANES`] 本をまとめて変換し、SIMD にする。

use std::f64::consts::PI;

pub const LANES: usize = 8;

/// 同じ番目の値を、本ごとに並べたもの。
pub type Lanes = [f32; LANES];

pub struct Fft {
    /// `forward` に渡すとき、n 番目の値を置く場所。
    pub place: Vec<usize>,
    /// 2 段ずつまとめた計算ごとの、3 種類の回転 (cos, sin)。
    pub stages: Vec<Vec<[(f32, f32); 3]>>,
}

impl Fft {
    pub fn new(size: usize) -> Self {
        assert!(size.is_power_of_two() && size >= 4);
        let bits = size.trailing_zeros();
        let turn = |k: usize, quarter: usize| {
            let angle = -PI * k as f64 / (2 * quarter) as f64;
            (angle.cos() as f32, angle.sin() as f32)
        };
        let stage =
            |quarter: usize| (0..quarter).map(|k| [2 * k, k, 3 * k].map(|k| turn(k, quarter))).collect();
        Fft {
            place: (0..size).map(|i| i.reverse_bits() >> (usize::BITS - bits)).collect(),
            stages: (bits % 2..bits).step_by(2).map(|b| stage(1 << b)).collect(),
        }
    }

    pub fn size(&self) -> usize {
        self.place.len()
    }

    /// 実部と虚部を、その場で変換後の値に置き換える。入力は `place` の順、出力は周波数の順。
    pub fn forward(&self, re: &mut [Lanes], im: &mut [Lanes]) {
        assert!(re.len() == self.size() && im.len() == self.size());
        // 段の数が奇数なら、1 段だけ先に計算する
        if self.size().trailing_zeros() % 2 == 1 {
            for x in [&mut *re, im] {
                for pair in x.as_chunks_mut::<2>().0 {
                    let [a, b] = *pair;
                    *pair = [add(a, b), sub(a, b)];
                }
            }
        }
        for turns in &self.stages {
            let quarter = turns.len();
            for (re, im) in re.chunks_exact_mut(4 * quarter).zip(im.chunks_exact_mut(4 * quarter)) {
                let (re, im) = (split(re), split(im));
                let ([r0, r1, r2, r3], [i0, i1, i2, i3]) = (re, im);
                for (k, [t1, t2, t3]) in turns.iter().enumerate() {
                    let (ar, ai) = (r0[k], i0[k]);
                    let (br, bi) = rotate(r1[k], i1[k], *t1);
                    let (cr, ci) = rotate(r2[k], i2[k], *t2);
                    let (dr, di) = rotate(r3[k], i3[k], *t3);
                    let (pr, pi, qr, qi) = (add(ar, br), add(ai, bi), sub(ar, br), sub(ai, bi));
                    let (sr, si, tr, ti) = (add(cr, dr), add(ci, di), sub(cr, dr), sub(ci, di));
                    (r0[k], i0[k]) = (add(pr, sr), add(pi, si));
                    (r1[k], i1[k]) = (add(qr, ti), sub(qi, tr));
                    (r2[k], i2[k]) = (sub(pr, sr), sub(pi, si));
                    (r3[k], i3[k]) = (sub(qr, ti), add(qi, tr));
                }
            }
        }
    }
}

/// 同じ長さの 4 つに分ける。
pub fn split<T>(x: &mut [T]) -> [&mut [T]; 4] {
    let quarter = x.len() / 4;
    let (front, back) = x.split_at_mut(2 * quarter);
    let ((a, b), (c, d)) = (front.split_at_mut(quarter), back.split_at_mut(quarter));
    [a, b, c, d]
}

#[inline(always)]
fn add(a: Lanes, b: Lanes) -> Lanes {
    std::array::from_fn(|l| a[l] + b[l])
}

#[inline(always)]
fn sub(a: Lanes, b: Lanes) -> Lanes {
    std::array::from_fn(|l| a[l] - b[l])
}

#[inline(always)]
fn rotate(re: Lanes, im: Lanes, (cos, sin): (f32, f32)) -> (Lanes, Lanes) {
    (std::array::from_fn(|l| re[l] * cos - im[l] * sin), std::array::from_fn(|l| re[l] * sin + im[l] * cos))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_the_definition() {
        for size in [4, 32, 64] {
            let x = |n: usize, l: usize| ((n * 7 + l) % 13) as f32 - 6.0;
            let y = |n: usize, l: usize| ((n * 5 + 3 * l) % 11) as f32 - 5.0;
            let fft = Fft::new(size);
            let (mut re, mut im) = (vec![[0f32; LANES]; size], vec![[0f32; LANES]; size]);
            for (n, &to) in fft.place.iter().enumerate() {
                re[to] = std::array::from_fn(|l| x(n, l));
                im[to] = std::array::from_fn(|l| y(n, l));
            }
            fft.forward(&mut re, &mut im);
            for k in 0..size {
                for l in 0..LANES {
                    let (mut want_re, mut want_im) = (0f64, 0f64);
                    for n in 0..size {
                        let (sin, cos) = (-2.0 * PI * (k * n % size) as f64 / size as f64).sin_cos();
                        want_re += f64::from(x(n, l)) * cos - f64::from(y(n, l)) * sin;
                        want_im += f64::from(x(n, l)) * sin + f64::from(y(n, l)) * cos;
                    }
                    let (re, im) = (re[k][l], im[k][l]);
                    assert!((f64::from(re) - want_re).abs() < 1e-4, "{size} {k} {l}: {re} {want_re}");
                    assert!((f64::from(im) - want_im).abs() < 1e-4, "{size} {k} {l}: {im} {want_im}");
                }
            }
        }
    }
}
