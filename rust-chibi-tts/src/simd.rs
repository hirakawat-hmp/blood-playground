//! CPU にある命令を調べ、あれば使う計算。`unsafe` は、ここと `amx.rs`、`avx512.rs` にだけ書く。
//!
//! 小数の計算は、どの命令を使っても結果が 1 ビットも変わらない。

/// 小数の行列で 1 つの帯に入る出力の数。
pub const COLUMNS: usize = 16;

/// 整数の行列で 1 つの帯に入る出力の数。
pub const WIDE: usize = 32;

/// 続いた 4 つの入力に掛ける値を、出力ごとに並べたもの。
#[derive(Clone, Copy)]
#[repr(align(64))]
pub struct Group(pub [[i8; 4]; WIDE]);

pub fn has_avx512() -> bool {
    #[cfg(target_arch = "x86_64")]
    return is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512dq")
        && is_x86_feature_detected!("avx512vl");
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// `f` を、あれば AVX-512 の命令で計算する。効くのは、`f` の中に展開される繰り返しだけ。
#[inline]
pub fn wide<T>(f: impl FnOnce() -> T) -> T {
    #[cfg(target_arch = "x86_64")]
    if has_avx512() {
        #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
        fn run<T>(f: impl FnOnce() -> T) -> T {
            f()
        }
        // SAFETY: 使う命令がこの CPU にあることを確かめてある
        return unsafe { run(f) };
    }
    f()
}

/// 小数の行 `R` 本と帯 `P` 個の積。
#[inline(always)]
pub fn multiply<const R: usize, const P: usize>(
    rows: [&[f32]; R],
    panels: [&[[f32; COLUMNS]]; P],
    avx512: bool,
) -> [[[f32; COLUMNS]; P]; R] {
    #[cfg(target_arch = "x86_64")]
    if avx512 {
        // SAFETY: `avx512` は `has_avx512` の値
        return unsafe { multiply_avx512(rows, panels) };
    }
    let _ = avx512;
    let mut sums = [[[0f32; COLUMNS]; P]; R];
    for k in 0..panels[0].len() {
        for (sums, row) in sums.iter_mut().zip(rows) {
            let v = row[k];
            for (sum, panel) in sums.iter_mut().zip(panels) {
                for (s, w) in sum.iter_mut().zip(&panel[k]) {
                    *s = v.mul_add(*w, *s);
                }
            }
        }
    }
    sums
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn multiply_avx512<const R: usize, const P: usize>(
    rows: [&[f32]; R],
    panels: [&[[f32; COLUMNS]]; P],
) -> [[[f32; COLUMNS]; P]; R] {
    use std::arch::x86_64::{
        _mm512_fmadd_ps, _mm512_loadu_ps, _mm512_set1_ps, _mm512_setzero_ps, _mm512_storeu_ps,
    };
    let mut sums = [[_mm512_setzero_ps(); P]; R];
    for k in 0..panels[0].len() {
        // SAFETY: 帯の 1 行は f32 が 16 個
        let weights = panels.map(|panel| unsafe { _mm512_loadu_ps(panel[k].as_ptr()) });
        for (sums, row) in sums.iter_mut().zip(rows) {
            let v = _mm512_set1_ps(row[k]);
            for (sum, w) in sums.iter_mut().zip(weights) {
                *sum = _mm512_fmadd_ps(v, w, *sum);
            }
        }
    }
    let mut out = [[[0f32; COLUMNS]; P]; R];
    for (out, sum) in out.as_flattened_mut().iter_mut().zip(sums.as_flattened()) {
        // SAFETY: out の 1 行は f32 が 16 個
        unsafe { _mm512_storeu_ps(out.as_mut_ptr(), *sum) };
    }
    out
}

/// `x` の先頭 `R` 行と帯 1 つの積。
pub fn dot<const R: usize>(x: &[[u8; 4]], panel: &[Group]) -> [[i32; WIDE]; R] {
    std::array::from_fn(|r| {
        let row = &x[r * panel.len()..][..panel.len()];
        let mut sums = [0i32; WIDE];
        for (x, weights) in row.iter().zip(panel) {
            let x = x.map(i32::from);
            for (sum, w) in sums.iter_mut().zip(&weights.0) {
                let w = w.map(i32::from);
                *sum += x[0] * w[0] + x[1] * w[1] + x[2] * w[2] + x[3] * w[3];
            }
        }
        sums
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 決まった並びのバイト。
    fn bytes(count: usize, mut seed: u32) -> Vec<[u8; 4]> {
        let next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed ^ seed >> 15).to_le_bytes()
        };
        std::iter::repeat_with(next).take(count).collect()
    }

    #[test]
    fn float_kernels_agree_to_the_last_bit() {
        if !has_avx512() {
            return;
        }
        let value = |b: &[u8; 4]| f32::from(b[0]) / 7.0 - 18.0;
        let x: Vec<f32> = bytes(12 * 9, 1).iter().map(value).collect();
        let w: Vec<f32> = bytes(2 * 9 * COLUMNS, 2).iter().map(value).collect();
        let (first, second) = w.as_chunks::<COLUMNS>().0.split_at(9);
        let rows: [&[f32]; 12] = std::array::from_fn(|r| &x[r * 9..][..9]);
        assert_eq!(multiply(rows, [first, second], true), multiply(rows, [first, second], false));
        assert_eq!(multiply([rows[0]], [first], true), multiply([rows[0]], [first], false));
    }
}
