//! 波形作り。FFT を 16 本ずつまとめて進める。

use std::arch::x86_64::*;

use super::{exp, load, splat, store};
use crate::fft::Fft;
use crate::math::ROUND;
use crate::vocoder::Filter;

/// まとめて計算する本数。1 回で、偶数番目と奇数番目の区間を 16 個ずつ進める。
const LANES: usize = 16;

/// [`crate::vocoder`] の `Filter::overlap` と同じ計算。ずらす幅と窓の長さは 16 の倍数。
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
pub fn overlap<'p>(
    Filter { fft, hop, window }: &Filter,
    padded: &[f32],
    frames: usize,
    cepstrum: &dyn Fn(usize, &mut [f32]),
    phase: &dyn Fn(usize) -> &'p [f32],
) -> Vec<f32> {
    let size = window.len();
    let half = size / 2;
    let zero = _mm512_setzero_ps();
    let windows = window.as_chunks::<LANES>().0;
    let mut sum = vec![0f32; padded.len()];
    let (mut re, mut im) = (vec![zero; size], vec![zero; size]);
    let mut spectra = [(); 2].map(|()| (vec![zero; half + 1], vec![zero; half + 1]));
    let mut coefficients = vec![0f32; LANES * size];
    for first in (0..frames).step_by(2 * LANES) {
        for (j, (out_re, out_im)) in spectra.iter_mut().enumerate() {
            coefficients.fill(0.0);
            for (l, row) in coefficients.chunks_exact_mut(size).enumerate() {
                if first + 2 * l + j < frames {
                    cepstrum(first + 2 * l + j, row);
                }
            }
            for ((n, window), place) in
                (0..size).step_by(LANES).zip(windows).zip(fft.place.as_chunks::<LANES>().0)
            {
                let window = load(window);
                let mut sound = [zero; LANES];
                let mut shape = [zero; LANES];
                for l in 0..LANES {
                    sound[l] = _mm512_mul_ps(at(padded, (first + 2 * l + j) * hop + n), window);
                    shape[l] = at(&coefficients, l * size + n);
                }
                for ((&to, x), c) in place.iter().zip(transpose(sound)).zip(transpose(shape)) {
                    (re[to], im[to]) = (x, c);
                }
            }
            forward(fft, &mut re, &mut im);
            let mut sway = [zero; LANES];
            let swaying = !phase(first).is_empty();
            for k in 0..=half {
                if swaying && k % LANES == 0 {
                    for (l, sway) in sway.iter_mut().enumerate() {
                        let mut row = [0f32; LANES];
                        if first + 2 * l + j < frames {
                            let from = &phase(first + 2 * l + j)[k..];
                            let count = from.len().min(LANES);
                            row[..count].copy_from_slice(&from[..count]);
                        }
                        *sway = load(&row);
                    }
                    sway = transpose(sway);
                }
                let m = (size - k) % size;
                let half_of = |v| _mm512_mul_ps(v, splat(0.5));
                let a = half_of(_mm512_add_ps(re[k], re[m]));
                let b = half_of(_mm512_sub_ps(im[k], im[m]));
                let gain = half_of(_mm512_add_ps(im[k], im[m]));
                let mut angle = half_of(_mm512_sub_ps(re[m], re[k]));
                if swaying {
                    angle = _mm512_add_ps(angle, sway[k % LANES]);
                }
                let gain = exp(_mm512_min_ps(_mm512_max_ps(gain, splat(-14.0)), splat(6.0)));
                let (sin, cos) = sin_cos(angle);
                out_re[k] = _mm512_mul_ps(gain, _mm512_sub_ps(_mm512_mul_ps(a, cos), _mm512_mul_ps(b, sin)));
                out_im[k] = _mm512_mul_ps(gain, _mm512_add_ps(_mm512_mul_ps(a, sin), _mm512_mul_ps(b, cos)));
            }
            (out_im[0], out_im[half]) = (zero, zero);
        }
        let [(xr, xi), (yr, yi)] = &spectra;
        for k in 0..=half {
            let to = fft.place[k];
            re[to] = _mm512_sub_ps(xr[k], yi[k]);
            im[to] = _mm512_xor_ps(_mm512_add_ps(xi[k], yr[k]), splat(-0.0));
        }
        for k in 1..half {
            let to = fft.place[size - k];
            re[to] = _mm512_add_ps(xr[k], yi[k]);
            im[to] = _mm512_sub_ps(xi[k], yr[k]);
        }
        forward(fft, &mut re, &mut im);
        let scale = splat(1.0 / size as f32);
        // 後ろの列から足すと、どの場所にも区間の順に足すことになり、足し算の誤差まで同じになる
        for (n, window) in (0..size).step_by(LANES).zip(windows).rev() {
            let window = load(window);
            let waves = [&re, &im].map(|x| transpose(*x[n..].first_chunk().unwrap()));
            for l in 0..LANES {
                let part = |wave: __m512| _mm512_mul_ps(_mm512_mul_ps(wave, scale), window);
                let to = (first + 2 * l) * hop + n;
                let to: &mut [f32; LANES] = sum[to..].first_chunk_mut().unwrap();
                store(to, _mm512_add_ps(load(to), part(waves[0][l])));
                let to = (first + 2 * l + 1) * hop + n;
                let to: &mut [f32; LANES] = sum[to..].first_chunk_mut().unwrap();
                store(to, _mm512_sub_ps(load(to), part(waves[1][l])));
            }
        }
    }
    sum
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
fn at(x: &[f32], from: usize) -> __m512 {
    load(x[from..].first_chunk().unwrap())
}

/// [`Fft::forward`] と同じ計算。
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
fn forward(fft: &Fft, re: &mut [__m512], im: &mut [__m512]) {
    if fft.size().trailing_zeros() % 2 == 1 {
        for x in [&mut *re, &mut *im] {
            for [a, b] in x.as_chunks_mut::<2>().0 {
                (*a, *b) = (_mm512_add_ps(*a, *b), _mm512_sub_ps(*a, *b));
            }
        }
    }
    for turns in &fft.stages {
        let quarter = turns.len();
        for (re, im) in re.chunks_exact_mut(4 * quarter).zip(im.chunks_exact_mut(4 * quarter)) {
            let ([r0, r1, r2, r3], [i0, i1, i2, i3]) = (crate::fft::split(re), crate::fft::split(im));
            for (k, [t1, t2, t3]) in turns.iter().enumerate() {
                let (ar, ai) = (r0[k], i0[k]);
                // k が 0 なら回転しない
                let turn = |re, im, turn| if k == 0 { (re, im) } else { rotate(re, im, turn) };
                let (br, bi) = turn(r1[k], i1[k], *t1);
                let (cr, ci) = turn(r2[k], i2[k], *t2);
                let (dr, di) = turn(r3[k], i3[k], *t3);
                let (pr, pi) = (_mm512_add_ps(ar, br), _mm512_add_ps(ai, bi));
                let (qr, qi) = (_mm512_sub_ps(ar, br), _mm512_sub_ps(ai, bi));
                let (sr, si) = (_mm512_add_ps(cr, dr), _mm512_add_ps(ci, di));
                let (tr, ti) = (_mm512_sub_ps(cr, dr), _mm512_sub_ps(ci, di));
                (r0[k], i0[k]) = (_mm512_add_ps(pr, sr), _mm512_add_ps(pi, si));
                (r1[k], i1[k]) = (_mm512_add_ps(qr, ti), _mm512_sub_ps(qi, tr));
                (r2[k], i2[k]) = (_mm512_sub_ps(pr, sr), _mm512_sub_ps(pi, si));
                (r3[k], i3[k]) = (_mm512_sub_ps(qr, ti), _mm512_add_ps(qi, tr));
            }
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
fn rotate(re: __m512, im: __m512, (cos, sin): (f32, f32)) -> (__m512, __m512) {
    let (cos, sin) = (splat(cos), splat(sin));
    (
        _mm512_sub_ps(_mm512_mul_ps(re, cos), _mm512_mul_ps(im, sin)),
        _mm512_add_ps(_mm512_mul_ps(re, sin), _mm512_mul_ps(im, cos)),
    )
}

/// 16 × 16 の縦と横を入れ替える。
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
fn transpose(mut r: [__m512; LANES]) -> [__m512; LANES] {
    let mut t = r;
    for i in 0..8 {
        t[2 * i] = _mm512_unpacklo_ps(r[2 * i], r[2 * i + 1]);
        t[2 * i + 1] = _mm512_unpackhi_ps(r[2 * i], r[2 * i + 1]);
    }
    for i in 0..4 {
        let [a, b, c, d] = [0, 1, 2, 3].map(|j| _mm512_castps_pd(t[4 * i + j]));
        r[4 * i] = _mm512_castpd_ps(_mm512_unpacklo_pd(a, c));
        r[4 * i + 1] = _mm512_castpd_ps(_mm512_unpackhi_pd(a, c));
        r[4 * i + 2] = _mm512_castpd_ps(_mm512_unpacklo_pd(b, d));
        r[4 * i + 3] = _mm512_castpd_ps(_mm512_unpackhi_pd(b, d));
    }
    for i in 0..4 {
        for h in [0, 8] {
            t[h + i] = _mm512_shuffle_f32x4::<0x88>(r[h + i], r[h + 4 + i]);
            t[h + 4 + i] = _mm512_shuffle_f32x4::<0xdd>(r[h + i], r[h + 4 + i]);
        }
    }
    for i in 0..8 {
        r[i] = _mm512_shuffle_f32x4::<0x88>(t[i], t[8 + i]);
        r[8 + i] = _mm512_shuffle_f32x4::<0xdd>(t[i], t[8 + i]);
    }
    r
}

/// [`crate::math::sin_cos`] と同じ計算。
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
fn sin_cos(x: __m512) -> (__m512, __m512) {
    let fma = |a, b, c| _mm512_fmadd_ps(a, b, c);
    let shifted = _mm512_add_ps(_mm512_mul_ps(x, splat(std::f32::consts::FRAC_2_PI)), splat(ROUND));
    let n = _mm512_sub_ps(shifted, splat(ROUND));
    let quadrant = _mm512_castps_si512(shifted);
    let r = fma(n, splat(-4.837_513e-4), fma(n, splat(-1.570_312_5), x));
    let r = fma(n, splat(-7.549_79e-8), r);
    let r2 = _mm512_mul_ps(r, r);
    let s = fma(r2, fma(r2, splat(-1.951_529_6e-4), splat(8.332_161e-3)), splat(-1.666_665_5e-1));
    let s = fma(_mm512_mul_ps(r, r2), s, r);
    let c = fma(r2, fma(r2, splat(2.443_315_7e-5), splat(-1.388_731_6e-3)), splat(4.166_664_6e-2));
    let c = fma(_mm512_mul_ps(r2, r2), c, fma(r2, splat(-0.5), splat(1.0)));
    let one = _mm512_set1_epi32(1);
    let odd = _mm512_test_epi32_mask(quadrant, one);
    let (sin, cos) = (_mm512_mask_mov_ps(s, odd, c), _mm512_mask_mov_ps(c, odd, s));
    let flip = |v, q| {
        let sign = _mm512_slli_epi32::<30>(_mm512_and_si512(q, _mm512_set1_epi32(2)));
        _mm512_xor_ps(v, _mm512_castsi512_ps(sign))
    };
    (flip(sin, quadrant), flip(cos, _mm512_add_epi32(quadrant, one)))
}

/// [`crate::vocoder`] の `gaussian` と同じ計算。
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
pub fn gaussian(count: usize, seed: u32) -> Vec<f32> {
    let ints = |v: u32| _mm512_set1_epi32(v.cast_signed());
    let one = ints(1);
    let uniform = |k| {
        let state = _mm512_mullo_epi32(ints(0x6D2B_79F5), _mm512_add_epi32(k, one));
        let state = _mm512_add_epi32(ints(seed.wrapping_add(0x9E37_79B9)), state);
        let mixed = _mm512_xor_si512(state, _mm512_srli_epi32::<15>(state));
        let z = _mm512_mullo_epi32(mixed, _mm512_or_si512(state, one));
        let mixed = _mm512_xor_si512(z, _mm512_srli_epi32::<7>(z));
        let mixed = _mm512_mullo_epi32(mixed, _mm512_or_si512(z, ints(61)));
        let z = _mm512_xor_si512(z, _mm512_add_epi32(z, mixed));
        let z = _mm512_srli_epi32::<8>(_mm512_xor_si512(z, _mm512_srli_epi32::<14>(z)));
        _mm512_mul_ps(_mm512_cvtepi32_ps(z), splat(1.0 / 16_777_216.0))
    };
    let evens = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    let front = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
    let back = _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
    let mut out = vec![0f32; count.next_multiple_of(2 * LANES)];
    for (first, [a, b]) in (0u32..).step_by(2 * LANES).zip(out.as_chunks_mut::<LANES>().0.as_chunks_mut().0) {
        let k = _mm512_add_epi32(ints(first), evens);
        let log = ln(_mm512_sub_ps(splat(1.0), uniform(k)));
        let radius = _mm512_sqrt_ps(_mm512_mul_ps(splat(-2.0), log));
        let angle = _mm512_mul_ps(splat(std::f32::consts::TAU), uniform(_mm512_add_epi32(k, one)));
        let (sin, cos) = sin_cos(angle);
        let (x, y) = (_mm512_mul_ps(radius, cos), _mm512_mul_ps(radius, sin));
        store(a, _mm512_permutex2var_ps(x, front, y));
        store(b, _mm512_permutex2var_ps(x, back, y));
    }
    out.truncate(count);
    out
}

/// 自然対数。Linux の標準の `logf` と同じ計算なので、`f32::ln` と同じ値になる。`x` は 0 より大きいふつうの数。
/// 式と表は Arm の optimized-routines(MIT または Apache-2.0)の logf による。
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
fn ln(x: __m512) -> __m512 {
    // 仮数を 16 に区切り、区間ごとに代表の値の逆数とその対数を持っておく
    const INVERSE: [f64; 16] = [
        1.398_907_162_146_528,
        1.340_314_189_663_799_8,
        1.286_432_210_124_115,
        1.236_715_021_426_989_5,
        1.190_697_716_671_175_2,
        1.147_982_102_055_642_9,
        1.108_225_144_827_215_8,
        1.071_129_741_305_738_1,
        1.036_437_278_977_283,
        1.0,
        0.949_285_979_573_905_7,
        0.895_104_942_860_900_4,
        0.847_682_162_035_110_3,
        0.805_031_485_169_200_1,
        0.766_467_100_884_310_8,
        0.731_428_603_316_328,
    ];
    const LOG: [f64; 16] = [
        -0.335_691_333_328_822_84,
        -0.292_904_056_377_407_4,
        -0.251_872_658_093_736_9,
        -0.212_458_688_071_172_55,
        -0.174_539_451_837_456_34,
        -0.138_005_707_231_975_8,
        -0.102_759_766_985_451_39,
        -0.068_713_924_470_205_25,
        -0.035_789_138_739_822_8,
        0.0,
        0.052_045_177_429_294_96,
        0.110_814_312_987_879_42,
        0.165_249_522_369_514_3,
        0.216_873_890_316_999_77,
        0.265_963_502_812_139_7,
        0.312_755_666_407_355_7,
    ];
    let table = |x: &[f64; 16]| {
        let double = |x: &[f64]| _mm512_setr_pd(x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]);
        (double(&x[..8]), double(&x[8..]))
    };
    let (inverse, log) = (table(&INVERSE), table(&LOG));
    let bits = _mm512_castps_si512(x);
    let from = _mm512_sub_epi32(bits, _mm512_set1_epi32(0x3f33_0000));
    let (part, power) = (_mm512_srli_epi32::<19>(from), _mm512_srai_epi32::<23>(from));
    let mantissa = _mm512_sub_epi32(bits, _mm512_slli_epi32::<23>(power));
    let half = |z: __m256, part: __m256i, power: __m256i| {
        let part = _mm512_cvtepu32_epi64(part);
        let inverse = _mm512_permutex2var_pd(inverse.0, part, inverse.1);
        let log = _mm512_permutex2var_pd(log.0, part, log.1);
        let r = _mm512_fmsub_pd(_mm512_cvtps_pd(z), inverse, _mm512_set1_pd(1.0));
        let base = _mm512_fmadd_pd(_mm512_cvtepi32_pd(power), _mm512_set1_pd(std::f64::consts::LN_2), log);
        let r2 = _mm512_mul_pd(r, r);
        let y = _mm512_set1_pd(0.333_456_765_744_066);
        let y = _mm512_fmadd_pd(y, r, _mm512_set1_pd(-0.499_999_748_580_210_3));
        let y = _mm512_fmadd_pd(_mm512_set1_pd(-0.250_893_422_142_371_54), r2, y);
        _mm512_cvtpd_ps(_mm512_fmadd_pd(y, r2, _mm512_add_pd(base, r)))
    };
    let z = _mm512_castsi512_ps(mantissa);
    let front = half(_mm512_castps512_ps256(z), _mm512_castsi512_si256(part), _mm512_castsi512_si256(power));
    let back = half(
        _mm512_extractf32x8_ps::<1>(z),
        _mm512_extracti64x4_epi64::<1>(part),
        _mm512_extracti64x4_epi64::<1>(power),
    );
    _mm512_insertf32x8::<1>(_mm512_castps256_ps512(front), back)
}
