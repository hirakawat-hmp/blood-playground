//! 分岐も関数呼び出しもない多項式の近似。繰り返しの中で使うと、コンパイラーが SIMD 命令に変える。

/// 足すと、小数点以下が丸められて整数が仮数の下の桁に入る数(1.5 × 2^23)。
pub const ROUND: f32 = 12_582_912.0;

/// `f` で 1 つにまとめた値。16 個に分けて進め、SIMD にする。順序によらない `f` に使う。
#[inline(always)]
pub fn reduce(x: &[f32], first: f32, f: impl Fn(f32, f32) -> f32) -> f32 {
    let mut lanes = [first; 16];
    let (chunks, rest) = x.as_chunks::<16>();
    for chunk in chunks {
        for (lane, v) in lanes.iter_mut().zip(chunk) {
            *lane = f(*lane, *v);
        }
    }
    lanes.iter().chain(rest).fold(first, |a, b| f(a, *b))
}

/// `f` を通した値の合計。16 個の小計に分けて足し、SIMD にする。
#[inline(always)]
pub fn sum(x: &[f32], f: impl Fn(f32) -> f32) -> f32 {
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

/// 大きいほう。`f32::max` は NaN の扱いのために SIMD にならない。
#[inline(always)]
pub fn larger(a: f32, b: f32) -> f32 {
    if b > a { b } else { a }
}

/// 小さいほう。`larger` と同じ理由で使う。
#[inline(always)]
pub fn smaller(a: f32, b: f32) -> f32 {
    if b < a { b } else { a }
}

/// `exp` の多項式の係数。
pub const EXP: [f32; 7] = [1.398_199_9e-3, 8.333_452e-3, 4.166_579_6e-2, 1.666_666_5e-1, 0.5, 1.0, 1.0];

/// `gelu` の多項式の係数。
pub const ERF: [f32; 4] = [-1.453_152, 1.421_413_7, -0.284_496_74, 0.254_829_6];

/// e^x。x は約 -87 から 88 に収める。
#[inline(always)]
pub fn exp(x: f32) -> f32 {
    let x = x.clamp(-87.3, 88.0);
    let shifted = x * std::f32::consts::LOG2_E + ROUND;
    let n = shifted - ROUND;
    let r = n.mul_add(2.121_944_4e-4, n.mul_add(-0.693_359_4, x));
    let mut y = 1.987_569_1e-4;
    for c in EXP {
        y = r.mul_add(y, c);
    }
    y * f32::from_bits(shifted.to_bits().wrapping_add(127) << 23)
}

/// (sin x, cos x)。|x| が 10^4 くらいまで使える。
#[inline(always)]
pub fn sin_cos(x: f32) -> (f32, f32) {
    let shifted = x * std::f32::consts::FRAC_2_PI + ROUND;
    let n = shifted - ROUND;
    let quadrant = shifted.to_bits();
    let r = n.mul_add(-7.549_79e-8, n.mul_add(-4.837_513e-4, n.mul_add(-1.570_312_5, x)));
    let r2 = r * r;
    let s = r2.mul_add(r2.mul_add(-1.951_529_6e-4, 8.332_161e-3), -1.666_665_5e-1);
    let s = (r * r2).mul_add(s, r);
    let c = r2.mul_add(r2.mul_add(2.443_315_7e-5, -1.388_731_6e-3), 4.166_664_6e-2);
    let c = (r2 * r2).mul_add(c, r2.mul_add(-0.5, 1.0));
    let (sin, cos) = if quadrant & 1 == 0 { (s, c) } else { (c, s) };
    let flip = |v: f32, q: u32| f32::from_bits(v.to_bits() ^ (q & 2) << 30);
    (flip(sin, quadrant), flip(cos, quadrant.wrapping_add(1)))
}

/// 誤差関数を使う、近似ではないほうの GELU(PyTorch の既定)。
#[inline(always)]
pub fn gelu(x: f32) -> f32 {
    // Abramowitz と Stegun の 7.1.26。誤差は 1.5e-7 以下
    let z = x.abs() * std::f32::consts::FRAC_1_SQRT_2;
    let t = 1.0 / z.mul_add(0.327_591_1, 1.0);
    let mut y = 1.061_405_4;
    for c in ERF {
        y = t.mul_add(y, c);
    }
    // 標準正規分布で |x| より外側にある片側の確率
    let tail = 0.5 * t * y * exp(-z * z);
    if x < 0.0 { x * tail } else { x - x * tail }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_is_close() {
        for i in -87_000..88_000 {
            let x = i as f32 * 1e-3;
            let want = f64::from(x).exp();
            assert!((f64::from(exp(x)) / want - 1.0).abs() < 3e-7, "exp({x})");
        }
    }

    #[test]
    fn sin_cos_is_close() {
        for i in -200_000..200_000 {
            let x = i as f32 * 0.02;
            let ((s, c), (want_s, want_c)) = (sin_cos(x), f64::from(x).sin_cos());
            assert!((f64::from(s) - want_s).abs() < 1e-6, "sin({x})");
            assert!((f64::from(c) - want_c).abs() < 1e-6, "cos({x})");
        }
    }

    #[test]
    fn gelu_matches_known_values() {
        // x·Φ(x)
        let known = [
            (0.0, 0.0),
            (1.0, 0.841_344_8),
            (-1.0, -0.158_655_26),
            (0.5, 0.345_731_23),
            (-3.0, -0.004_049_694),
            (6.0, 5.999_999_994),
        ];
        for (x, want) in known {
            assert!((gelu(x) - want).abs() < 5e-7, "gelu({x}) = {}", gelu(x));
        }
    }
}
