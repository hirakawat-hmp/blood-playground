//! 長さが 2 のべき乗の高速フーリエ変換(FFT)。

use std::f64::consts::PI;

pub struct Fft {
    reversed: Vec<usize>,
    /// 3 段目からの、段ごとの回転 (cos, sin)。
    stages: Vec<(Vec<f32>, Vec<f32>)>,
}

impl Fft {
    pub fn new(size: usize) -> Self {
        assert!(size.is_power_of_two() && size >= 4);
        let bits = size.trailing_zeros();
        let stage = |half: usize| {
            let angle = move |k: usize| -PI * k as f64 / half as f64;
            let cos = (0..half).map(|k| angle(k).cos() as f32).collect();
            (cos, (0..half).map(|k| angle(k).sin() as f32).collect())
        };
        Fft {
            reversed: (0..size).map(|i| i.reverse_bits() >> (usize::BITS - bits)).collect(),
            stages: (2..bits).map(|b| stage(1 << b)).collect(),
        }
    }

    pub fn size(&self) -> usize {
        self.reversed.len()
    }

    /// 実部と虚部を、その場で変換後の値に置き換える。
    pub fn forward(&self, re: &mut [f32], im: &mut [f32]) {
        assert!(re.len() == self.size() && im.len() == self.size());
        for (i, &j) in self.reversed.iter().enumerate() {
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        // 最初の 2 段は掛け算が要らないので、4 個ずつまとめて計算する
        for (re, im) in re.as_chunks_mut::<4>().0.iter_mut().zip(im.as_chunks_mut::<4>().0) {
            let ([a, b, c, d], [e, f, g, h]) = (*re, *im);
            let ((r0, r1, r2, r3), (i0, i1, i2, i3)) =
                ((a + b, a - b, c + d, c - d), (e + f, e - f, g + h, g - h));
            *re = [r0 + r2, r1 + i3, r0 - r2, r1 - i3];
            *im = [i0 + i2, i1 - r3, i0 - i2, i1 + r3];
        }
        for (cos, sin) in &self.stages {
            let half = cos.len();
            for (re, im) in re.chunks_exact_mut(2 * half).zip(im.chunks_exact_mut(2 * half)) {
                let (re_a, re_b) = re.split_at_mut(half);
                let (im_a, im_b) = im.split_at_mut(half);
                for ((((ra, ia), rb), ib), (c, s)) in
                    re_a.iter_mut().zip(im_a).zip(re_b).zip(im_b).zip(cos.iter().zip(sin))
                {
                    let (x, y) = (*rb * c - *ib * s, *rb * s + *ib * c);
                    (*rb, *ib) = (*ra - x, *ia - y);
                    *ra += x;
                    *ia += y;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_the_definition() {
        let size = 64;
        let (x, y): (Vec<f32>, Vec<f32>) =
            (0..size).map(|n| ((n * 7 % 13) as f32 - 6.0, (n * 5 % 11) as f32 - 5.0)).unzip();
        let (mut re, mut im) = (x.clone(), y.clone());
        Fft::new(size).forward(&mut re, &mut im);
        for k in 0..size {
            let (mut want_re, mut want_im) = (0f64, 0f64);
            for n in 0..size {
                let (sin, cos) = (-2.0 * PI * (k * n % size) as f64 / size as f64).sin_cos();
                want_re += f64::from(x[n]) * cos - f64::from(y[n]) * sin;
                want_im += f64::from(x[n]) * sin + f64::from(y[n]) * cos;
            }
            assert!((f64::from(re[k]) - want_re).abs() < 1e-4, "{k}: {} {want_re}", re[k]);
            assert!((f64::from(im[k]) - want_im).abs() < 1e-4, "{k}: {} {want_im}", im[k]);
        }
    }
}
