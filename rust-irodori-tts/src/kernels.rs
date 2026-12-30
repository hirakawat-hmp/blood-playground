//! 行列の掛け算の一番内側。CPU の命令ごとに用意し、動かすときに選ぶ。
//!
//! 重みは出力 32 個ずつの帯に分け、帯の中は入力 4 バイトごとに 128 バイト(出力 32 個ぶん)並べる。
//! 入力の 4 バイトは、32 ビット小数なら 1 個、BF16 なら 2 個、8 ビット整数なら 4 個。どの型でも並びは同じになる。

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use crate::buffer::Buffer;

/// 帯の幅(出力の数)。
pub const PANEL: usize = 32;
/// 4 バイト 1 組の入力に対応する重みのバイト数。
pub const GROUP: usize = 4 * PANEL;
/// AMX で一度に掛ける、重みの組の数の目安。20 KB になる。
#[cfg(target_arch = "x86_64")]
const PIECE: usize = 160;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    F32,
    /// 上位 16 ビットだけの小数。AMX がある CPU の注意機構だけで使う。
    Bf16,
    /// 入力は 128 を足した符号なし、重みは符号つきの 8 ビット。
    Int8,
}

impl Format {
    /// 値 1 つのバイト数。
    pub fn bytes(self) -> usize {
        match self {
            Format::F32 => 4,
            Format::Bf16 => 2,
            Format::Int8 => 1,
        }
    }
}

/// 使う命令。後ろほど速い。
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum Cpu {
    /// どの CPU でも動く。
    Portable = 1,
    /// AVX2。8 ビット整数の積和(AVX-VNNI)もあれば使う。
    Avx2 = 2,
    /// AVX-512 と、その 8 ビット整数の積和(VNNI)。
    Avx512 = 3,
    /// 行列専用の命令(Intel の AMX)。
    Amx = 4,
}

static CPU: AtomicU8 = AtomicU8::new(0);

/// いま使っている命令。
pub fn cpu() -> Cpu {
    match CPU.load(Relaxed) {
        0 => limit_cpu(Cpu::Amx),
        1 => Cpu::Portable,
        2 => Cpu::Avx2,
        3 => Cpu::Avx512,
        _ => Cpu::Amx,
    }
}

/// `most` までの命令のうち、この CPU にある一番速いものを使う。エンジンを作る前に呼ぶ。
pub fn limit_cpu(most: Cpu) -> Cpu {
    let found = detect().min(most);
    CPU.store(found as u8, Relaxed);
    found
}

#[cfg(target_arch = "x86_64")]
fn detect() -> Cpu {
    let wide = is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512dq")
        && is_x86_feature_detected!("avx512vl")
        && is_x86_feature_detected!("avx512vnni");
    match wide {
        // .cargo/config.toml の指定で、AVX2 はいつも使える
        false => Cpu::Avx2,
        true if amx::available() => Cpu::Amx,
        true => Cpu::Avx512,
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn detect() -> Cpu {
    Cpu::Portable
}

/// 入力と重みの、続けて掛けられる一区間。
#[derive(Clone, Copy)]
pub struct Segment {
    pub rows: *const u8,
    pub weights: *const u8,
    /// 4 バイト組の数。どの区間も、[`tile_groups`] で決まる数の倍数にする。
    pub groups: usize,
}

/// 入力 1 行のバイト数から、AMX のタイル 1 枚に入れる組の数と、切り上げた全体の組の数を決める。
pub fn tile_groups(bytes: usize) -> (usize, usize) {
    let groups = bytes.div_ceil(4);
    let steps = groups.div_ceil(16);
    let tile = groups.div_ceil(steps);
    (tile, tile * steps)
}

/// 掛け算の結果。8 ビットなら i32、ほかは f32 のビット。
pub type Sums = [u32; PANEL];

/// 続けて帯を計算する間、CPU の設定を保つ。
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub struct Session {
    cpu: Cpu,
    format: Format,
    rows: usize,
    /// AMX のタイル 1 枚の行数と、入力の組の数。
    height: usize,
    tile: usize,
    /// AMX で、区切った重みと、途中までの和を置く場所。
    pieces: Vec<Segment>,
    sums: Buffer<u32>,
}

impl Session {
    /// `rows` 行の入力に、`tile` 組ずつ掛けていく準備をする。
    pub fn new(format: Format, rows: usize, tile: usize) -> Self {
        let cpu = match (cpu(), format) {
            (Cpu::Amx, Format::F32) => Cpu::Avx512,
            (Cpu::Amx, _) => Cpu::Amx,
            (cpu, Format::Bf16) => unreachable!("{cpu:?} では BF16 を使わない"),
            (cpu, _) => cpu,
        };
        // 行を均等に分ける。最後のタイルは、はみ出した行も計算して捨てる
        let height = rows.div_ceil(rows.div_ceil(16).max(1)).max(1);
        #[cfg(target_arch = "x86_64")]
        if cpu == Cpu::Amx {
            // SAFETY: AMX があることは detect で確かめた
            unsafe { amx::configure(height, tile) };
        }
        Session { cpu, format, rows, height, tile, pieces: Vec::new(), sums: Buffer::default() }
    }

    /// 1 つの帯を計算する。何行か終わるたびに `done(最初の行, 行ごとの結果)` を呼ぶ。
    ///
    /// # Safety
    /// 各区間の重みは `groups * GROUP` バイト、入力は `stride` バイトおきに `rows` 行(AMX ではさらに 15 行)読める
    /// こと。`segments` の `groups` は `new` に渡した `tile` の倍数であること。
    #[inline(always)]
    pub unsafe fn panel(
        &mut self,
        segments: &[Segment],
        stride: usize,
        mut done: impl FnMut(usize, &[Sums]),
    ) {
        #[cfg(target_arch = "x86_64")]
        if self.cpu == Cpu::Amx {
            // SAFETY: 呼び出し側が範囲を、detect が命令を確かめている
            return unsafe { self.panel_in_pieces(segments, stride, done) };
        }
        let mut out = [[0; PANEL]; 10];
        let mut from = 0;
        while from < self.rows {
            let count = (self.rows - from).min(if self.cpu == Cpu::Avx512 { 10 } else { 3 });
            // SAFETY: 呼び出し側が範囲を、detect が命令を確かめている
            unsafe {
                match (self.cpu, self.format) {
                    #[cfg(target_arch = "x86_64")]
                    (Cpu::Avx512, format) => {
                        avx512::block(format == Format::Int8, segments, from, stride, count, &mut out);
                    }
                    #[cfg(target_arch = "x86_64")]
                    (Cpu::Avx2, format) => {
                        avx2::block(format == Format::Int8, segments, from, stride, count, &mut out);
                    }
                    (_, Format::Int8) => portable::int8(segments, from, stride, count, &mut out),
                    (_, _) => portable::f32(segments, from, stride, count, &mut out),
                }
            }
            done(from, &out[..count]);
            from += count;
        }
    }

    /// AMX で帯を計算する。重みが L1 キャッシュに収まる長さずつ、すべての行に掛けてから次へ進む。
    #[cfg(target_arch = "x86_64")]
    unsafe fn panel_in_pieces(
        &mut self,
        segments: &[Segment],
        stride: usize,
        mut done: impl FnMut(usize, &[Sums]),
    ) {
        self.pieces.clear();
        let most = PIECE / self.tile * self.tile;
        for s in segments {
            for at in (0..s.groups).step_by(most) {
                self.pieces.push(Segment {
                    rows: s.rows.wrapping_add(4 * at),
                    weights: s.weights.wrapping_add(at * GROUP),
                    groups: most.min(s.groups - at),
                });
            }
        }
        let two = 2 * self.height;
        self.sums.resize(self.rows.next_multiple_of(two) * PANEL);
        let mut next = 0;
        while next < self.pieces.len() {
            let first = next;
            let mut groups = 0;
            while next < self.pieces.len() && (next == first || groups + self.pieces[next].groups <= PIECE) {
                groups += self.pieces[next].groups;
                next += 1;
            }
            for (i, from) in (0..self.rows).step_by(two).enumerate() {
                let count = (self.rows - from).min(two);
                let list = &self.pieces[first..next];
                let out = &mut self.sums[from * PANEL..][..two * PANEL];
                let ahead = list[list.len() - 1];
                let ahead = ahead.weights.wrapping_add(ahead.groups * GROUP + i * groups / self.tile * 512);
                // SAFETY: 呼び出し側が範囲を、detect が命令を確かめている
                unsafe {
                    let input = (from * stride, stride);
                    let shape = (self.height, count > self.height, self.tile);
                    amx::block(self.format, first > 0, list, input, shape, ahead, out.as_mut_ptr());
                }
                if next == self.pieces.len() {
                    done(from, &out.as_chunks().0[..count]);
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
impl Drop for Session {
    fn drop(&mut self) {
        if self.cpu == Cpu::Amx {
            // SAFETY: AMX がある CPU だけでここに来る
            unsafe { amx::release() };
        }
    }
}

/// AMX の命令は、安定版の Rust にはまだ関数がないので、アセンブリで書く。
#[cfg(target_arch = "x86_64")]
mod amx {
    use super::{Format, GROUP, PANEL, Segment};
    use std::arch::asm;

    pub fn available() -> bool {
        let edx = std::arch::x86_64::__cpuid_count(7, 0).edx;
        let has = |bit: u32| edx >> bit & 1 == 1;
        // BF16、タイル、8 ビット整数
        has(22) && has(24) && has(25) && permitted()
    }

    /// タイルの保存場所は大きいので、Linux では使う前に許可を取る。
    #[cfg(target_os = "linux")]
    fn permitted() -> bool {
        const ARCH_PRCTL: i64 = 158;
        const ARCH_REQ_XCOMP_PERM: u64 = 0x1023;
        const XTILEDATA: u64 = 18;
        let result: i64;
        // SAFETY: このプロセスの設定を変えるだけの呼び出し
        unsafe {
            asm!("syscall", inlateout("rax") ARCH_PRCTL => result, in("rdi") ARCH_REQ_XCOMP_PERM,
                in("rsi") XTILEDATA, out("rcx") _, out("r11") _, options(nostack));
        }
        result == 0
    }

    #[cfg(not(target_os = "linux"))]
    fn permitted() -> bool {
        false
    }

    /// 結果 4 枚(tmm0〜3)、入力 2 枚(tmm4、5)、重み 2 枚(tmm6、7)の形を決める。
    pub unsafe fn configure(height: usize, tile: usize) {
        #[repr(align(64))]
        struct Config([u8; 64]);
        let mut c = Config([0; 64]);
        c.0[0] = 1;
        for (i, (rows, columns)) in
            [(height, 16); 4].into_iter().chain([(height, tile); 2]).chain([(tile, 16); 2]).enumerate()
        {
            c.0[16 + 2 * i] = 4 * columns as u8;
            c.0[48 + i] = rows as u8;
        }
        // SAFETY: 呼び出し側が AMX の有無を確かめる
        unsafe { asm!("ldtilecfg [{}]", in(reg) c.0.as_ptr(), options(nostack, readonly)) };
    }

    pub unsafe fn release() {
        // SAFETY: 同上
        unsafe {
            asm!("tilerelease", out("tmm0") _, out("tmm1") _, out("tmm2") _, out("tmm3") _, out("tmm4") _,
                out("tmm5") _, out("tmm6") _, out("tmm7") _, options(nostack, nomem));
        }
    }

    macro_rules! multiply {
        // 重み 2 枚と、入力 1 枚か 2 枚を掛ける。結果は `$start` で用意し、`$end` でしまう
        (run $op:literal, [$($start:expr),*], [$($second:expr),*], [$($end:expr),*], $x:expr) => {
            asm!(
                $($start,)*
                "2:",
                "mov {a}, [{s}]", "mov {w}, [{s} + 8]", "mov {n}, [{s} + 16]",
                "add {a}, {offset}",
                "3:",
                // 次に掛ける重みを、少しずつメモリから運んでおく
                "prefetcht1 [{p}]", "prefetcht1 [{p} + 64]", "prefetcht1 [{p} + 128]", "prefetcht1 [{p} + 192]",
                "prefetcht1 [{p} + 256]", "prefetcht1 [{p} + 320]", "prefetcht1 [{p} + 384]",
                "prefetcht1 [{p} + 448]", "add {p}, 512",
                "tileloadd tmm4, [{a} + {stride}*1]",
                "tileloadd tmm6, [{w} + {group}*1]",
                concat!($op, " tmm0, tmm4, tmm6"),
                "tileloadd tmm7, [{w} + {group}*1 + 64]",
                concat!($op, " tmm1, tmm4, tmm7"),
                $($second,)*
                "lea {a}, [{a} + {tile}*4]",
                "mov {t}, {tile}", "shl {t}, 7", "add {w}, {t}",
                "sub {n}, {tile}",
                "jnz 3b",
                "add {s}, 24", "cmp {s}, {end}", "jne 2b",
                $($end,)*
                s = inout(reg) $x.list.start => _, end = in(reg) $x.list.end,
                a = out(reg) _, w = out(reg) _, n = out(reg) _, t = out(reg) _,
                offset = in(reg) $x.offset, lower = in(reg) $x.lower, stride = in(reg) $x.stride,
                tile = in(reg) $x.tile, group = in(reg) GROUP, p = inout(reg) $x.ahead => _,
                o = in(reg) $x.out, o2 = in(reg) $x.out.wrapping_add($x.lower / $x.stride * PANEL),
                out("tmm0") _, out("tmm1") _, out("tmm2") _, out("tmm3") _, out("tmm4") _,
                out("tmm5") _, out("tmm6") _, out("tmm7") _, options(nostack)
            )
        };
        (two $op:literal, [$($start:expr),*], $x:expr) => {
            multiply!(run $op, [$($start),*], [
                "add {a}, {lower}", "tileloadd tmm5, [{a} + {stride}*1]", "sub {a}, {lower}",
                concat!($op, " tmm2, tmm5, tmm6"), concat!($op, " tmm3, tmm5, tmm7")
            ], [
                "tilestored [{o} + {group}*1], tmm0", "tilestored [{o} + {group}*1 + 64], tmm1",
                "tilestored [{o2} + {group}*1], tmm2", "tilestored [{o2} + {group}*1 + 64], tmm3"
            ], $x)
        };
        (one $op:literal, [$($start:expr),*], $x:expr) => {
            multiply!(run $op, [$($start),*], [], [
                "tilestored [{o} + {group}*1], tmm0", "tilestored [{o} + {group}*1 + 64], tmm1",
                "/* {lower} {o2} */"
            ], $x)
        };
        ($op:literal, $two:expr, $more:expr, $x:expr) => {
            match ($two, $more) {
                (true, false) => multiply!(
                    two $op, ["tilezero tmm0", "tilezero tmm1", "tilezero tmm2", "tilezero tmm3"], $x
                ),
                (true, true) => multiply!(two $op, [
                    "tileloadd tmm0, [{o} + {group}*1]", "tileloadd tmm1, [{o} + {group}*1 + 64]",
                    "tileloadd tmm2, [{o2} + {group}*1]", "tileloadd tmm3, [{o2} + {group}*1 + 64]"
                ], $x),
                (false, false) => multiply!(one $op, ["tilezero tmm0", "tilezero tmm1"], $x),
                (false, true) => multiply!(one $op, [
                    "tileloadd tmm0, [{o} + {group}*1]", "tileloadd tmm1, [{o} + {group}*1 + 64]"
                ], $x),
            }
        };
    }

    /// アセンブリに渡す値。
    struct Input {
        list: std::ops::Range<*const Segment>,
        offset: usize,
        lower: usize,
        stride: usize,
        tile: usize,
        ahead: *const u8,
        out: *mut u32,
    }

    /// 出力 32 個、入力 `height` 行(`two` なら 2 倍)を計算する。`more` なら、`out` にある途中の和に足していく。
    pub unsafe fn block(
        format: Format,
        more: bool,
        segments: &[Segment],
        (offset, stride): (usize, usize),
        (height, two, tile): (usize, bool, usize),
        ahead: *const u8,
        out: *mut u32,
    ) {
        // アセンブリが読む並び
        const { assert!(size_of::<Segment>() == 24) };
        let x =
            Input { list: segments.as_ptr_range(), offset, lower: height * stride, stride, tile, ahead, out };
        // SAFETY: 範囲は Session::panel の約束による。区間の数が 0 のときは呼ばれない
        unsafe {
            match format {
                Format::Int8 => multiply!("tdpbusd", two, more, x),
                _ => multiply!("tdpbf16ps", two, more, x),
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use super::{GROUP, Segment, Sums};
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    unsafe fn rows<const R: usize, const INT8: bool>(
        segments: &[Segment],
        from: usize,
        stride: usize,
        out: &mut [Sums; 10],
    ) {
        let mut sums = [[_mm512_setzero_si512(); 2]; R];
        for s in segments {
            for g in 0..s.groups {
                // SAFETY: 範囲は Session::panel の約束による
                unsafe {
                    let w = s.weights.add(g * GROUP);
                    let (w0, w1) = (_mm512_loadu_si512(w.cast()), _mm512_loadu_si512(w.add(64).cast()));
                    for (r, sum) in sums.iter_mut().enumerate() {
                        let a = s.rows.add((from + r) * stride + 4 * g).cast::<i32>().read_unaligned();
                        let a = _mm512_set1_epi32(a);
                        for (sum, w) in sum.iter_mut().zip([w0, w1]) {
                            *sum = if INT8 {
                                _mm512_dpbusd_epi32(*sum, a, w)
                            } else {
                                let (a, w) = (_mm512_castsi512_ps(a), _mm512_castsi512_ps(w));
                                _mm512_castps_si512(_mm512_fmadd_ps(a, w, _mm512_castsi512_ps(*sum)))
                            };
                        }
                    }
                }
            }
        }
        for (sum, out) in sums.iter().zip(out) {
            // SAFETY: out の 1 行は 128 バイト
            unsafe {
                _mm512_storeu_si512(out.as_mut_ptr().cast(), sum[0]);
                _mm512_storeu_si512(out.as_mut_ptr().add(16).cast(), sum[1]);
            }
        }
    }

    pub unsafe fn block(
        int8: bool,
        segments: &[Segment],
        from: usize,
        stride: usize,
        count: usize,
        out: &mut [Sums; 10],
    ) {
        macro_rules! pick {
            ($($n:literal)*) => {
                match (count, int8) {
                    $(($n, true) => rows::<$n, true>(segments, from, stride, out),
                    ($n, false) => rows::<$n, false>(segments, from, stride, out),)*
                    _ => unreachable!(),
                }
            };
        }
        // SAFETY: 呼び出し側が守る
        unsafe { pick!(1 2 3 4 5 6 7 8 9 10) }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{GROUP, Segment, Sums};
    use std::arch::x86_64::*;

    /// 符号なしの `a` と符号つきの `w` の積を、4 個ずつ足す。
    #[inline(always)]
    fn four(a: __m256i, w: __m256i) -> __m256i {
        // SAFETY: .cargo/config.toml の指定で、AVX2 はいつも使える
        unsafe {
            // 16 ビットに 2 つ足すとあふれるので、偶数番目と奇数番目を分けて掛ける
            let (low, ones) = (_mm256_set1_epi16(255), _mm256_set1_epi16(1));
            let even = _mm256_maddubs_epi16(_mm256_and_si256(a, low), w);
            let odd = _mm256_maddubs_epi16(_mm256_andnot_si256(low, a), w);
            _mm256_add_epi32(_mm256_madd_epi16(even, ones), _mm256_madd_epi16(odd, ones))
        }
    }

    macro_rules! kernels {
        ($name:ident, $feature:literal, $add:expr) => {
            #[target_feature(enable = $feature)]
            unsafe fn $name<const R: usize, const INT8: bool>(
                segments: &[Segment],
                from: usize,
                stride: usize,
                out: &mut [Sums; 10],
            ) {
                let mut sums = [[_mm256_setzero_si256(); 4]; R];
                for s in segments {
                    for g in 0..s.groups {
                        // SAFETY: 範囲は Session::panel の約束による
                        unsafe {
                            let w = s.weights.add(g * GROUP).cast::<__m256i>();
                            for (r, sum) in sums.iter_mut().enumerate() {
                                let a =
                                    s.rows.add((from + r) * stride + 4 * g).cast::<i32>().read_unaligned();
                                let a = _mm256_set1_epi32(a);
                                for (i, sum) in sum.iter_mut().enumerate() {
                                    let w = _mm256_loadu_si256(w.add(i));
                                    *sum = if INT8 {
                                        $add(*sum, a, w)
                                    } else {
                                        let (a, w) = (_mm256_castsi256_ps(a), _mm256_castsi256_ps(w));
                                        _mm256_castps_si256(_mm256_fmadd_ps(a, w, _mm256_castsi256_ps(*sum)))
                                    };
                                }
                            }
                        }
                    }
                }
                for (sum, out) in sums.iter().zip(out) {
                    for (sum, out) in sum.iter().zip(out.as_chunks_mut::<8>().0) {
                        // SAFETY: out は 32 バイト
                        unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast(), *sum) };
                    }
                }
            }
        };
    }
    kernels!(plain, "avx2,fma", |sum, a, w| _mm256_add_epi32(sum, four(a, w)));
    kernels!(vnni, "avx2,fma,avxvnni", |sum, a, w| _mm256_dpbusd_avx_epi32(sum, a, w));

    pub unsafe fn block(
        int8: bool,
        segments: &[Segment],
        from: usize,
        stride: usize,
        count: usize,
        out: &mut [Sums; 10],
    ) {
        macro_rules! pick {
            ($name:ident, $($n:literal)*) => {
                match (count, int8) {
                    $(($n, true) => $name::<$n, true>(segments, from, stride, out),
                    ($n, false) => $name::<$n, false>(segments, from, stride, out),)*
                    _ => unreachable!(),
                }
            };
        }
        // SAFETY: 範囲は呼び出し側が守る。命令があることは、ここと .cargo/config.toml で確かめている
        unsafe { if is_x86_feature_detected!("avxvnni") { pick!(vnni, 1 2 3) } else { pick!(plain, 1 2 3) } }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// 一番大きい値どうしを足しても、あふれない。
        #[test]
        fn sums_of_four_do_not_overflow() {
            for (a, w) in [
                ([255; 32], [127i8; 32]),
                ([255; 32], [-127; 32]),
                (
                    [1, 255, 0, 128].repeat(8).try_into().unwrap(),
                    [-127, 3, 127, 127].repeat(8).try_into().unwrap(),
                ),
            ] {
                let a: [u8; 32] = a;
                let want: i32 = a[..4].iter().zip(&w[..4]).map(|(a, w)| i32::from(*a) * i32::from(*w)).sum();
                // SAFETY: どちらも 32 バイトの配列
                let got: [i32; 8] = unsafe {
                    std::mem::transmute(four(
                        std::mem::transmute::<[u8; 32], __m256i>(a),
                        std::mem::transmute::<[i8; 32], __m256i>(w),
                    ))
                };
                assert_eq!(got, [want; 8]);
            }
        }
    }
}

/// 普通の計算で書いたもの。コンパイラーが、その CPU の SIMD 命令にする。
mod portable {
    use super::{GROUP, PANEL, Segment, Sums};

    pub unsafe fn int8(segments: &[Segment], from: usize, stride: usize, count: usize, out: &mut [Sums; 10]) {
        for (r, out) in out[..count].iter_mut().enumerate() {
            let mut sums = [0i32; PANEL];
            for s in segments {
                for g in 0..s.groups {
                    // SAFETY: 範囲は Session::panel の約束による
                    let (a, w) = unsafe {
                        (
                            &*s.rows.add((from + r) * stride + 4 * g).cast::<[u8; 4]>(),
                            &*s.weights.add(g * GROUP).cast::<[[i8; 4]; PANEL]>(),
                        )
                    };
                    for (sum, w) in sums.iter_mut().zip(w) {
                        let mut four = 0;
                        for (a, w) in a.iter().zip(w) {
                            four += i32::from(*a) * i32::from(*w);
                        }
                        *sum += four;
                    }
                }
            }
            *out = sums.map(i32::cast_unsigned);
        }
    }

    pub unsafe fn f32(segments: &[Segment], from: usize, stride: usize, count: usize, out: &mut [Sums; 10]) {
        for (r, out) in out[..count].iter_mut().enumerate() {
            let mut sums = [0f32; PANEL];
            for s in segments {
                for g in 0..s.groups {
                    // SAFETY: 範囲は Session::panel の約束による。どちらも 4 バイトに揃えてある
                    let (a, w) = unsafe {
                        (
                            *s.rows.add((from + r) * stride + 4 * g).cast::<f32>(),
                            &*s.weights.add(g * GROUP).cast::<[f32; PANEL]>(),
                        )
                    };
                    for (sum, w) in sums.iter_mut().zip(w) {
                        *sum = a.mul_add(*w, *sum);
                    }
                }
            }
            *out = sums.map(f32::to_bits);
        }
    }
}
