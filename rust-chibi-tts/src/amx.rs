//! 行列専用の命令 AMX。使えるのは Linux だけ(ほかの OS では、使う許可の取り方が違う)。

use std::arch::asm;
use std::sync::LazyLock;

use crate::simd::{Group, WIDE, has_avx512};

/// 1 度に掛ける行の数と、組の数の単位。
pub const ROWS: usize = 16;

/// CPU に命令があり、OS から使う許可をもらえたか。許可はプロセス全体に効く。
pub fn ready() -> bool {
    static READY: LazyLock<bool> = LazyLock::new(|| {
        let tiles = 1 << 24;
        let integers = 1 << 25;
        let found = std::arch::x86_64::__cpuid(0).eax >= 7
            && std::arch::x86_64::__cpuid_count(7, 0).edx & (tiles | integers) == tiles | integers;
        found && has_avx512() && allowed()
    });
    *READY
}

/// 16 ビット小数(bfloat16)の掛け算もできるか。
pub fn ready_for_halves() -> bool {
    // 仮想マシンの中では cpuid が数十マイクロ秒かかるので、1 回だけ調べる
    static READY: LazyLock<bool> =
        LazyLock::new(|| ready() && std::arch::x86_64::__cpuid_count(7, 0).edx & 1 << 22 != 0);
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

    /// 上位と下位に分けた `x` [32 行, 組] と帯 1 つの積。下位どうしの積だけ省く。
    /// 16 行ずつなので、`rows` が 16 以下なら後ろの 16 行は計算しない。
    pub fn dot_halves(
        &self,
        x: (&[u8], &[u8]),
        rows: usize,
        panel: (&[Group], &[Group]),
        out: &mut [[f32; WIDE]; 2 * ROWS],
    ) {
        assert!(ready_for_halves());
        let groups = panel.0.len();
        let stride = groups * 4;
        assert!(groups > 0 && groups.is_multiple_of(16) && panel.1.len() == groups);
        assert!(x.0.len() == 2 * ROWS * stride && x.1.len() == 2 * ROWS * stride);
        let second = if rows > ROWS { ROWS * stride } else { 0 };
        // SAFETY: 1 枚は 64 バイトを 16 行読む。x はどちらも 32 行、panel はどちらも 128 バイトの
        // 組が 16 の倍数個、out は 128 バイトが 32 行あることを、上の assert と型で確かめてある
        unsafe {
            asm!(
                "tilezero tmm0", "tilezero tmm1", "tilezero tmm2", "tilezero tmm3",
                "2:",
                // 小さい順に足す。x の上位 × 重みの下位
                "tileloadd tmm4, [{high} + {x_stride}]",
                "tileloadd tmm6, [{w_low} + {stride}]",
                "tileloadd tmm7, [{w_low} + {stride} + 64]",
                "tdpbf16ps tmm0, tmm4, tmm6",
                "tdpbf16ps tmm1, tmm4, tmm7",
                "test {second}, {second}",
                "jz 3f",
                "tileloadd tmm5, [{high_second} + {x_stride}]",
                "tdpbf16ps tmm2, tmm5, tmm6",
                "tdpbf16ps tmm3, tmm5, tmm7",
                "3:",
                // 上位 × 上位
                "tileloadd tmm6, [{w_high} + {stride}]",
                "tileloadd tmm7, [{w_high} + {stride} + 64]",
                "tdpbf16ps tmm0, tmm4, tmm6",
                "tdpbf16ps tmm1, tmm4, tmm7",
                // x の下位 × 重みの上位
                "tileloadd tmm4, [{low} + {x_stride}]",
                "tdpbf16ps tmm0, tmm4, tmm6",
                "tdpbf16ps tmm1, tmm4, tmm7",
                "test {second}, {second}",
                "jz 4f",
                "tdpbf16ps tmm2, tmm5, tmm6",
                "tdpbf16ps tmm3, tmm5, tmm7",
                "tileloadd tmm5, [{low_second} + {x_stride}]",
                "tdpbf16ps tmm2, tmm5, tmm6",
                "tdpbf16ps tmm3, tmm5, tmm7",
                "4:",
                "add {high}, 64", "add {high_second}, 64", "add {low}, 64", "add {low_second}, 64",
                "add {w_high}, 2048", "add {w_low}, 2048",
                "dec {count}",
                "jnz 2b",
                "tilestored [{out} + {stride}], tmm0",
                "tilestored [{out} + {stride} + 64], tmm1",
                "tilestored [{out} + {stride} + 2048], tmm2",
                "tilestored [{out} + {stride} + 2112], tmm3",
                high = inout(reg) x.0.as_ptr() => _,
                high_second = inout(reg) x.0.as_ptr().add(second) => _,
                low = inout(reg) x.1.as_ptr() => _,
                low_second = inout(reg) x.1.as_ptr().add(second) => _,
                x_stride = in(reg) stride,
                w_high = inout(reg) panel.0.as_ptr() => _,
                w_low = inout(reg) panel.1.as_ptr() => _,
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
