//! CPU にある命令を調べ、あれば使う計算。`unsafe` はここにだけ書く。
//!
//! 小数の計算は、どの命令を使っても結果が 1 ビットも変わらない。

/// 小数の行列で 1 つの帯に入る出力の数。
pub const COLUMNS: usize = 16;

/// 整数の行列で 1 つの帯に入る出力の数。
pub const WIDE: usize = 32;

/// 続いた 4 つの入力に掛ける値を、出力ごとに並べたもの。
pub type Group = [[i8; 4]; WIDE];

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

/// 整数の行列の計算方法。結果はどれも同じ。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Integers {
    Plain,
    /// AVX-512 VNNI
    Vnni,
    /// 行列専用の命令。1 度に 16 行ずつ、4 バイトの組も 16 個ずつ読む
    Amx,
}

impl Integers {
    /// この CPU で一番速いもの。
    pub fn best() -> Self {
        #[cfg(target_arch = "x86_64")]
        if amx::ready() {
            return Integers::Amx;
        } else if has_vnni() {
            return Integers::Vnni;
        }
        Integers::Plain
    }
}

#[cfg(target_arch = "x86_64")]
fn has_vnni() -> bool {
    is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512vnni")
}

/// `x` の先頭 `R` 行と帯 1 つの積。`vnni` なら AVX-512 VNNI を使う。
pub fn dot<const R: usize>(x: &[[u8; 4]], panel: &[Group], vnni: bool) -> [[i32; WIDE]; R] {
    let rows = std::array::from_fn(|r| &x[r * panel.len()..][..panel.len()]);
    #[cfg(target_arch = "x86_64")]
    if vnni && has_vnni() {
        // SAFETY: 使う命令がこの CPU にあることを確かめてある
        return unsafe { dot_vnni(rows, panel) };
    }
    let _ = vnni;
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

/// 行列専用の命令 AMX。使えるのは Linux だけ(ほかの OS では、使う許可の取り方が違う)。
#[cfg(target_arch = "x86_64")]
pub mod amx {
    use std::arch::asm;
    use std::sync::LazyLock;

    use super::{Group, WIDE};

    /// 1 度に掛ける行の数と、組の数の単位。
    pub const ROWS: usize = 16;

    /// CPU に命令があり、OS から使う許可をもらえたか。許可はプロセス全体に効く。
    pub fn ready() -> bool {
        static READY: LazyLock<bool> = LazyLock::new(|| {
            let tiles = 1 << 24;
            let integers = 1 << 25;
            let found = std::arch::x86_64::__cpuid(0).eax >= 7
                && std::arch::x86_64::__cpuid_count(7, 0).edx & (tiles | integers) == tiles | integers;
            found && super::has_avx512() && allowed()
        });
        *READY
    }

    #[cfg(target_os = "linux")]
    fn allowed() -> bool {
        // arch_prctl(ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA)。古い Linux なら失敗が返るだけ
        let mut result = 158i64;
        // SAFETY: メモリに触らないシステムコール。書き換わるレジスターは全部書いてある
        unsafe {
            asm!("syscall", inlateout("rax") result, in("rdi") 0x1023, in("rsi") 18,
                out("rcx") _, out("r11") _, options(nostack));
        }
        result == 0
    }

    #[cfg(not(target_os = "linux"))]
    fn allowed() -> bool {
        false
    }

    /// AMX のレジスターの設定。設定はスレッドごとなので、別のスレッドには渡せない。
    pub struct Tiles(std::marker::PhantomData<*const ()>);

    #[repr(C, align(64))]
    struct Config {
        palette: u8,
        start: u8,
        reserved: [u8; 14],
        bytes: [u16; 16],
        rows: [u8; 16],
    }

    impl Tiles {
        pub fn new() -> Self {
            assert!(ready());
            // 8 枚とも 16 行、1 行 64 バイト
            let config = Config {
                palette: 1,
                start: 0,
                reserved: [0; 14],
                bytes: std::array::from_fn(|t| if t < 8 { 64 } else { 0 }),
                rows: std::array::from_fn(|t| if t < 8 { 16 } else { 0 }),
            };
            // SAFETY: 命令と許可があることを確かめてあり、config は決められた 64 バイトの形
            unsafe { asm!("ldtilecfg [{}]", in(reg) &config, options(nostack, readonly)) };
            Tiles(std::marker::PhantomData)
        }

        /// `x` の先頭 32 行と帯 1 つの積。`x` が 32 行に足りなければ、先頭 16 行だけを計算する。
        pub fn dot(&self, x: &[[u8; 4]], panel: &[Group], out: &mut [[i32; WIDE]; 2 * ROWS]) {
            let groups = panel.len();
            let both = x.len() >= 2 * ROWS * groups;
            assert!(groups > 0 && groups.is_multiple_of(16) && x.len() >= ROWS * groups);
            let second = if both { ROWS } else { 0 };
            // SAFETY: 1 枚は 64 バイトを 16 行読む。x は 16 行(both なら 32 行)、panel は 128 バイトの
            // 組が 16 の倍数個、out は 128 バイトが 32 行あることを、上の assert と型で確かめてある
            unsafe {
                asm!(
                    "tilezero tmm0", "tilezero tmm1", "tilezero tmm2", "tilezero tmm3",
                    "2:",
                    "tileloadd tmm4, [{x} + {x_stride}]",
                    "tileloadd tmm6, [{w} + {stride}]",
                    "tileloadd tmm7, [{w} + {stride} + 64]",
                    "tdpbusd tmm0, tmm4, tmm6",
                    "tdpbusd tmm1, tmm4, tmm7",
                    "test {second}, {second}",
                    "jz 3f",
                    "tileloadd tmm5, [{y} + {x_stride}]",
                    "tdpbusd tmm2, tmm5, tmm6",
                    "tdpbusd tmm3, tmm5, tmm7",
                    "3:",
                    "add {x}, 64", "add {y}, 64", "add {w}, 2048",
                    "dec {count}",
                    "jnz 2b",
                    "tilestored [{out} + {stride}], tmm0",
                    "tilestored [{out} + {stride} + 64], tmm1",
                    "tilestored [{out} + {stride} + 2048], tmm2",
                    "tilestored [{out} + {stride} + 2112], tmm3",
                    x = inout(reg) x.as_ptr() => _,
                    y = inout(reg) x.as_ptr().add(second * groups) => _,
                    x_stride = in(reg) groups * 4,
                    w = inout(reg) panel.as_ptr() => _,
                    stride = in(reg) size_of::<Group>(),
                    second = in(reg) second,
                    count = inout(reg) groups / 16 => _,
                    out = in(reg) out.as_mut_ptr(),
                    out("tmm0") _, out("tmm1") _, out("tmm2") _, out("tmm3") _,
                    out("tmm4") _, out("tmm5") _, out("tmm6") _, out("tmm7") _,
                    options(nostack)
                );
            }
        }
    }

    impl Drop for Tiles {
        fn drop(&mut self) {
            // SAFETY: `new` でした設定を元に戻すだけ
            unsafe { asm!("tilerelease", options(nostack, nomem)) };
        }
    }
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

    #[test]
    fn integer_kernels_agree() {
        const GROUPS: usize = 48;
        const ROWS: usize = 32;
        let random = bytes(ROWS * GROUPS, 3);
        // 一番大きい値どうしの積も、途中であふれない
        let largest = vec![[255u8; 4]; ROWS * GROUPS];
        let mut panel = vec![[[-127i8; 4]; WIDE]; GROUPS];
        for (w, b) in panel.as_flattened_mut()[WIDE..].iter_mut().zip(bytes(WIDE * 40, 4)) {
            *w = b.map(u8::cast_signed);
        }
        for x in [&random, &largest] {
            let want = dot::<ROWS>(x, &panel, false);
            assert_eq!(dot::<ROWS>(x, &panel, true), want);
            #[cfg(target_arch = "x86_64")]
            if amx::ready() {
                let tiles = amx::Tiles::new();
                let mut got = [[0; WIDE]; ROWS];
                tiles.dot(x, &panel, &mut got);
                assert_eq!(got, want);
                tiles.dot(&x[..16 * GROUPS], &panel, &mut got);
                assert_eq!(got[..16], want[..16]);
            }
        }
    }
}
