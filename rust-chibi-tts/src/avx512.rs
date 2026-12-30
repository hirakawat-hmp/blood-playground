//! AVX-512 VNNI がある CPU で、8 ビットの計算を途中の値をためずに最後まで進める版。
//!
//! 結果は、ほかの CPU で使う版([`crate::matrix`] と [`crate::nn`])と 1 ビットも変わらない。

use std::arch::x86_64::*;
use std::sync::LazyLock;

use crate::amx;
use crate::matrix::{After, Rounded};
use crate::nn::Turns;
use crate::simd::{Group, WIDE};
use crate::vocoder::Filter;

pub mod halves;
mod wave;

/// 一度に進める行の数。AMX のレジスター 2 枚分。
const ROWS: usize = 32;

/// [`Avx512::find`] で命令があることを確かめた CPU。
#[derive(Clone, Copy)]
pub struct Avx512(());

impl Avx512 {
    pub fn find() -> Option<Self> {
        static FOUND: LazyLock<bool> =
            LazyLock::new(|| crate::simd::has_avx512() && is_x86_feature_detected!("avx512vnni"));
        FOUND.then_some(Avx512(()))
    }

    /// `x` [行, 入力] と `weight` の積に `bias` を足し、`after` のとおりに `out` へ書く。
    pub fn multiply(self, weight: &Rounded, x: &[f32], bias: &[f32], after: After, out: &mut [f32]) {
        // SAFETY: 使う命令がこの CPU にあることは、`find` で確かめてある
        unsafe { multiply(weight, x, bias, after, out) }
    }

    /// head ごとの attention。`q` は [行, 幅]、`kv` は [memory の行, 幅 × 2]。
    /// 扱えない幅なら `None` を返す。
    pub fn attend(
        self,
        q: &[f32],
        kv: &[f32],
        channels: usize,
        heads: usize,
        turns: Option<&Turns>,
    ) -> Option<Vec<f32>> {
        let width = channels / heads;
        // SAFETY: 使う命令がこの CPU にあることは、`find` で確かめてある
        (width.is_multiple_of(16) && width <= 64).then(|| unsafe { attend(q, kv, channels, width, turns) })
    }

    /// 重ねる前の波形作り。ずらす幅と窓の長さが 16 の倍数でなければ `None` を返す。
    pub fn overlap<'p>(
        self,
        filter: &Filter,
        padded: &[f32],
        frames: usize,
        cepstrum: &dyn Fn(usize, &mut [f32]),
        phase: &dyn Fn(usize) -> &'p [f32],
    ) -> Option<Vec<f32>> {
        (filter.hop.is_multiple_of(16) && filter.window.len().is_multiple_of(16))
            // SAFETY: 使う命令がこの CPU にあることは、`find` で確かめてある
            .then(|| unsafe { wave::overlap(filter, padded, frames, cepstrum, phase) })
    }

    /// 標準正規乱数。
    pub fn gaussian(self, count: usize, seed: u32) -> Vec<f32> {
        // SAFETY: 使う命令がこの CPU にあることは、`find` で確かめてある
        unsafe { wave::gaussian(count, seed) }
    }
}

#[repr(align(64))]
struct Aligned<T>(T);

type Products = [[i32; WIDE]; ROWS];

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
fn splat(v: f32) -> __m512 {
    _mm512_set1_ps(v)
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
fn load(x: &[f32; 16]) -> __m512 {
    // SAFETY: 16 個あることは型で決まっている
    unsafe { _mm512_loadu_ps(x.as_ptr()) }
}

/// `x` の先頭の 16 個。足りないところは 0。
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
fn load_part(x: &[f32]) -> __m512 {
    if let Some(x) = x.first_chunk() {
        return load(x);
    }
    let mut part = [0f32; 16];
    part[..x.len()].copy_from_slice(x);
    load(&part)
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
fn store(x: &mut [f32; 16], v: __m512) {
    // SAFETY: 16 個あることは型で決まっている
    unsafe { _mm512_storeu_ps(x.as_mut_ptr(), v) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
fn load_ints(x: &[i32; 16]) -> __m512i {
    // SAFETY: 16 個あることは型で決まっている
    unsafe { _mm512_loadu_si512(x.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
fn store_ints(x: &mut [i32; 16], v: __m512i) {
    // SAFETY: 16 個あることは型で決まっている
    unsafe { _mm512_storeu_si512(x.as_mut_ptr().cast(), v) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
fn load_groups(x: &[[i8; 4]; 16]) -> __m512i {
    // SAFETY: 64 バイトあることは型で決まっている
    unsafe { _mm512_loadu_si512(x.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
fn store_groups(x: &mut [[i8; 4]; 16], v: __m512i) {
    // SAFETY: 64 バイトあることは型で決まっている
    unsafe { _mm512_storeu_si512(x.as_mut_ptr().cast(), v) }
}

/// 各レーンの下位 8 ビットを書く。
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
fn store_bytes(x: &mut [u8; 16], v: __m512i) {
    // SAFETY: 16 バイトあることは型で決まっている
    unsafe { _mm_storeu_si128(x.as_mut_ptr().cast(), _mm512_cvtepi32_epi8(v)) }
}

/// 16 ビットのレーンの下位 8 ビットを書く。
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
fn store_halves(x: &mut [u8; 32], v: __m512i) {
    // SAFETY: 32 バイトあることは型で決まっている
    unsafe { _mm256_storeu_si256(x.as_mut_ptr().cast(), _mm512_cvtepi16_epi8(v)) }
}

/// 小数点以下を丸めた整数。下位 23 ビットだけが正しい。
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
fn round(v: __m512) -> __m512i {
    _mm512_castps_si512(_mm512_add_ps(v, splat(crate::math::ROUND)))
}

/// [`crate::math::exp`] と同じ計算。
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
fn exp(x: __m512) -> __m512 {
    let x = _mm512_min_ps(_mm512_max_ps(x, splat(-87.3)), splat(88.0));
    let shifted = _mm512_add_ps(_mm512_mul_ps(x, splat(std::f32::consts::LOG2_E)), splat(crate::math::ROUND));
    let n = _mm512_sub_ps(shifted, splat(crate::math::ROUND));
    let r = _mm512_fmadd_ps(n, splat(2.121_944_4e-4), _mm512_fmadd_ps(n, splat(-0.693_359_4), x));
    let mut y = splat(1.987_569_1e-4);
    for c in crate::math::EXP {
        y = _mm512_fmadd_ps(r, y, splat(c));
    }
    let power = _mm512_add_epi32(_mm512_castps_si512(shifted), _mm512_set1_epi32(127));
    _mm512_mul_ps(y, _mm512_castsi512_ps(_mm512_slli_epi32::<23>(power)))
}

/// [`crate::math::gelu`] と同じ計算。
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
fn gelu(x: __m512) -> __m512 {
    let z = _mm512_mul_ps(_mm512_abs_ps(x), splat(std::f32::consts::FRAC_1_SQRT_2));
    let t = _mm512_div_ps(splat(1.0), _mm512_fmadd_ps(z, splat(0.327_591_1), splat(1.0)));
    let mut y = splat(1.061_405_4);
    for c in crate::math::ERF {
        y = _mm512_fmadd_ps(t, y, splat(c));
    }
    let bell = exp(_mm512_mul_ps(_mm512_xor_ps(z, splat(-0.0)), z));
    let tail = _mm512_mul_ps(_mm512_mul_ps(_mm512_mul_ps(splat(0.5), t), y), bell);
    let part = _mm512_mul_ps(x, tail);
    let negative = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(x, _mm512_setzero_ps());
    _mm512_mask_mov_ps(_mm512_sub_ps(x, part), negative, part)
}

/// 行を 0 から 255 に丸める。1 にあたる値と、0 にあたる値を返す。
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
fn round_row(x: &[f32], bytes: &mut [u8]) -> (f32, f32) {
    let (lines, rest) = x.as_chunks::<16>();
    // 端数は、最小値と最大値を変えないように、あるものの繰り返しで埋める
    let last: [f32; 16] = std::array::from_fn(|i| if rest.is_empty() { x[0] } else { rest[i % rest.len()] });
    let (mut low, mut high) = ([load(&last); 2], [load(&last); 2]);
    let (pairs, odd) = lines.as_chunks::<2>();
    for pair in pairs {
        for i in 0..2 {
            low[i] = _mm512_min_ps(low[i], load(&pair[i]));
            high[i] = _mm512_max_ps(high[i], load(&pair[i]));
        }
    }
    for line in odd {
        low[0] = _mm512_min_ps(low[0], load(line));
        high[0] = _mm512_max_ps(high[0], load(line));
    }
    let low = _mm512_reduce_min_ps(_mm512_min_ps(low[0], low[1]));
    let high = _mm512_reduce_max_ps(_mm512_max_ps(high[0], high[1]));
    let step = if high > low { (high - low) / 255.0 } else { 1.0 };
    let (from, inverse) = (splat(low), splat(1.0 / step));
    let (to, end) = bytes.as_chunks_mut::<16>();
    for (to, line) in to.iter_mut().zip(lines) {
        store_bytes(to, round(_mm512_mul_ps(_mm512_sub_ps(load(line), from), inverse)));
    }
    if !rest.is_empty() {
        let mut whole = [0u8; 16];
        store_bytes(&mut whole, round(_mm512_mul_ps(_mm512_sub_ps(load(&last), from), inverse)));
        let to = to.get_mut(lines.len()).map_or(end, |to| to.as_mut_slice());
        to[..rest.len()].copy_from_slice(&whole[..rest.len()]);
    }
    (step, low)
}

/// `x` の先頭 `rows` 行と帯 1 つの積。`x` にはいつも `ROWS` 行ある。`out` の残りの行は何になるか決まらない。
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
fn products(tiles: Option<&amx::Tiles>, x: &[[u8; 4]], rows: usize, panel: &[Group], out: &mut Products) {
    if let Some(tiles) = tiles {
        // 16 行ずつ計算する
        return tiles.dot(&x[..rows.next_multiple_of(16) * panel.len()], panel, out);
    }
    const R: usize = 8;
    let mut row = 0;
    while row < rows {
        let x = &x[row * panel.len()..];
        if rows - row >= R {
            out[row..][..R].copy_from_slice(&dot::<R>(x, panel));
            row += R;
        } else {
            out[row..][..1].copy_from_slice(&dot::<1>(x, panel));
            row += 1;
        }
    }
}

/// `x` の先頭 `R` 行と帯 1 つの積。
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
fn dot<const R: usize>(x: &[[u8; 4]], panel: &[Group]) -> [[i32; WIDE]; R] {
    let rows: [&[[u8; 4]]; R] = std::array::from_fn(|r| &x[r * panel.len()..][..panel.len()]);
    let mut sums = [[_mm512_setzero_si512(); 2]; R];
    for (k, weights) in panel.iter().enumerate() {
        let [a, b] = weights.0.as_chunks::<16>().0 else { unreachable!() };
        let weights = [load_groups(a), load_groups(b)];
        for (sum, row) in sums.iter_mut().zip(rows) {
            let x = _mm512_set1_epi32(i32::from_le_bytes(row[k]));
            sum[0] = _mm512_dpbusd_epi32(sum[0], x, weights[0]);
            sum[1] = _mm512_dpbusd_epi32(sum[1], x, weights[1]);
        }
    }
    let mut out = [[0i32; WIDE]; R];
    for (out, sum) in out.iter_mut().zip(sums) {
        for (out, sum) in out.as_chunks_mut().0.iter_mut().zip(sum) {
            store_ints(out, sum);
        }
    }
    out
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
fn multiply(w: &Rounded, x: &[f32], bias: &[f32], after: After, out: &mut [f32]) {
    let (rows, stride) = (x.len() / w.inputs, w.groups * 4);
    assert!(x.len() == rows * w.inputs && out.len() == rows * w.outputs);
    assert!(bias.len() == w.outputs && w.outputs.is_multiple_of(WIDE));
    let tiles = amx::ready().then(amx::Tiles::new);
    let mut bytes = Vec::new();
    let bytes = aligned(&mut bytes, ROWS * stride);
    let mut sums = Aligned([[0; WIDE]; ROWS]);
    let (steps, totals, bias) = (w.steps.as_chunks().0, w.sums.as_chunks().0, bias.as_chunks().0);
    for (x, out) in x.chunks(ROWS * w.inputs).zip(out.chunks_mut(ROWS * w.outputs)) {
        let rows = x.len() / w.inputs;
        let mut scale = [(0.0, 0.0); ROWS];
        for ((x, bytes), scale) in
            x.chunks_exact(w.inputs).zip(bytes.chunks_exact_mut(stride)).zip(&mut scale)
        {
            *scale = round_row(x, bytes);
        }
        for (p, panel) in w.panels.chunks_exact(w.groups).enumerate() {
            products(tiles.as_ref(), bytes.as_chunks().0, rows, panel, &mut sums.0);
            for half in 0..2 {
                let at = 2 * p + half;
                let (step, total, bias) = (load(&steps[at]), load(&totals[at]), load(&bias[at]));
                for ((sums, out), scale) in sums.0.iter().zip(out.chunks_exact_mut(w.outputs)).zip(&scale) {
                    let v = restore(&sums.as_chunks().0[half], *scale, step, total);
                    let v = _mm512_add_ps(v, bias);
                    finish(after, v, &mut out.as_chunks_mut().0[at]);
                }
            }
        }
    }
}

/// `v` を `after` のとおりに書く。
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
fn finish(after: After, v: __m512, out: &mut [f32; 16]) {
    let v = match after {
        After::Write => v,
        After::Gelu => gelu(v),
        After::Relu => _mm512_max_ps(v, _mm512_setzero_ps()),
        After::Add => _mm512_add_ps(load(out), v),
    };
    store(out, v);
}

/// 整数の積を小数に戻す。
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
fn restore(sums: &[i32; 16], (step, low): (f32, f32), steps: __m512, totals: __m512) -> __m512 {
    let v = _mm512_mul_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(load_ints(sums)), splat(step)), steps);
    _mm512_add_ps(v, _mm512_mul_ps(splat(low), totals))
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
fn attend(q: &[f32], kv: &[f32], channels: usize, width: usize, turns: Option<&Turns>) -> Vec<f32> {
    let (rows, count) = (q.len() / channels, kv.len() / (2 * channels));
    let scale = 1.0 / (width as f32).sqrt();
    // 1 行に並べる点数の数と、値の行列の組の数
    let (wide, groups) = (count.next_multiple_of(WIDE), count.next_multiple_of(64) / 4);
    let mut mixed = vec![0f32; rows * channels];
    let mut queries = Vec::new();
    let queries = aligned(&mut queries, rows * width);
    let blank = Group([[0; 4]; WIDE]);
    let (mut keys, mut values) = (vec![blank; wide / WIDE * 16], vec![blank; width.div_ceil(WIDE) * groups]);
    let (mut key_steps, mut key_sums) = (vec![0f32; wide], vec![0f32; wide]);
    let mut scores = Vec::new();
    let scores = aligned(&mut scores, ROWS * wide);
    let mut shares = Vec::new();
    let shares = aligned(&mut shares, 2 * ROWS * groups * 4);
    let mut bytes = Aligned([[0u8; 64]; ROWS]);
    let mut sums = Aligned([[0; WIDE]; ROWS]);
    let tiles = amx::ready().then(amx::Tiles::new);
    for first in (0..channels).step_by(width) {
        for (t, (q, to)) in q.chunks_exact(channels).zip(queries.chunks_exact_mut(width)).enumerate() {
            turn(&q[first..][..width], turns, t, to);
        }
        for (t, kv) in kv.chunks_exact(2 * channels).enumerate() {
            let panel = &mut keys[t / WIDE * 16..][..16];
            (key_steps[t], key_sums[t]) = round_key(&kv[first..][..width], turns, t, panel, t % WIDE);
        }
        let mut value_steps = [[0f32; 16]; 4];
        for (at, step) in value_steps.iter_mut().enumerate().take(width / 16) {
            let panel = &mut values[at / 2 * groups..][..groups];
            *step = round_values(&kv[channels + first + at * 16..], 2 * channels, panel, at % 2);
        }
        for (s, queries) in queries.chunks(ROWS * width).enumerate() {
            let rows = queries.len() / width;
            let mut row_scale = [(0.0, 0.0); ROWS];
            for ((q, bytes), scale) in queries.chunks_exact(width).zip(&mut bytes.0).zip(&mut row_scale) {
                *scale = round_row(q, bytes);
            }
            for (p, panel) in keys.as_chunks::<16>().0.iter().enumerate() {
                products(tiles.as_ref(), bytes.0.as_flattened().as_chunks().0, rows, panel, &mut sums.0);
                for half in 0..2 {
                    let at = 2 * p + half;
                    let (step, total) =
                        (load(&key_steps.as_chunks().0[at]), load(&key_sums.as_chunks().0[at]));
                    for ((sums, scores), scale) in
                        sums.0.iter().zip(scores.chunks_exact_mut(wide)).zip(&row_scale).take(rows)
                    {
                        let v = restore(&sums.as_chunks().0[half], *scale, step, total);
                        store(&mut scores.as_chunks_mut().0[at], v);
                    }
                }
            }
            let mut share = [0f32; ROWS];
            let to = shares.chunks_exact_mut(2 * groups * 4);
            for ((scores, to), share) in scores.chunks_exact_mut(wide).zip(to).zip(&mut share).take(rows) {
                // ない行の割合は 0 になる
                scores[count..].fill(f32::NEG_INFINITY);
                let (high, low) = to.split_at_mut(groups * 4);
                *share = round_shares(scores, scale, high, low);
            }
            // 1 行が上位と下位の 2 行になっているので、半分ずつ掛ける
            let parts = shares.as_chunks::<4>().0.chunks_exact(ROWS * groups);
            for (part, shares) in parts.enumerate().take(rows.div_ceil(ROWS / 2)) {
                let from = part * ROWS / 2;
                let count = (rows - from).min(ROWS / 2);
                for (p, panel) in values.chunks_exact(groups).enumerate() {
                    products(tiles.as_ref(), shares, 2 * count, panel, &mut sums.0);
                    for (half, steps) in
                        value_steps[2 * p..].iter().enumerate().take(2.min(width / 16 - 2 * p))
                    {
                        let steps = load(steps);
                        for (r, [high, low]) in sums.0.as_chunks().0.iter().enumerate().take(count) {
                            let share = share[from + r];
                            let part = |sums: &[i32; WIDE], share: f32| {
                                let v = _mm512_cvtepi32_ps(load_ints(&sums.as_chunks().0[half]));
                                _mm512_mul_ps(_mm512_mul_ps(v, splat(share)), steps)
                            };
                            let v = _mm512_add_ps(part(high, share * 256.0), part(low, share));
                            let to = &mut mixed[(s * ROWS + from + r) * channels + first..][..width];
                            store(&mut to.as_chunks_mut().0[2 * p + half], v);
                        }
                    }
                }
            }
        }
    }
    mixed
}

/// 位置 `t` に合わせて回転させる。`turns` がなければ写すだけ。
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
fn turn(x: &[f32], turns: Option<&Turns>, t: usize, to: &mut [f32]) {
    let Some(turns) = turns else { return to.copy_from_slice(x) };
    let (cos, sin) = turns.at(t);
    let lines = x.as_chunks().0.iter().zip(to.as_chunks_mut().0);
    for ((x, to), (cos, sin)) in lines.zip(cos.as_chunks().0.iter().zip(sin.as_chunks().0)) {
        let x = load(x);
        let along = _mm512_mul_ps(x, load(cos));
        let across = _mm512_mul_ps(_mm512_permute_ps::<0b10_11_00_01>(x), load(sin));
        // 偶数番目は引き、奇数番目は足す
        store(to, _mm512_mask_sub_ps(_mm512_add_ps(along, across), 0x5555, along, across));
    }
}

/// 回転させた k の 1 行を 8 ビットに丸め、帯の `column` 列目に入れる。1 にあたる値と、丸めた値の合計を返す。
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
fn round_key(k: &[f32], turns: Option<&Turns>, t: usize, panel: &mut [Group], column: usize) -> (f32, f32) {
    let mut row = [0f32; 64];
    turn(k, turns, t, &mut row[..k.len()]);
    let row = row.as_chunks::<16>().0;
    let mut largest = _mm512_setzero_ps();
    for v in row {
        largest = _mm512_max_ps(largest, _mm512_abs_ps(load(v)));
    }
    let largest = _mm512_reduce_max_ps(largest);
    let step = if largest > 0.0 { largest / 127.0 } else { 1.0 };
    let inverse = splat(1.0 / step);
    let mut sum = _mm512_setzero_si512();
    for (v, groups) in row.iter().zip(panel.as_chunks_mut::<4>().0) {
        let v = round(_mm512_mul_ps(load(v), inverse));
        sum = _mm512_add_epi32(sum, _mm512_srai_epi32::<24>(_mm512_slli_epi32::<24>(v)));
        let mut bytes = [0u8; 16];
        store_bytes(&mut bytes, v);
        for (group, bytes) in groups.iter_mut().zip(bytes.as_chunks().0) {
            group.0[column] = bytes.map(u8::cast_signed);
        }
    }
    (step, step * _mm512_reduce_add_epi32(sum) as f32)
}

/// `v` の先頭から `stride` おきにある行の 16 列を列ごとに丸め、帯の前半か後半に入れる。1 にあたる値を返す。
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
fn round_values(v: &[f32], stride: usize, panel: &mut [Group], half: usize) -> [f32; 16] {
    let row = |v: &[f32]| load(v.first_chunk().unwrap());
    let mut largest = _mm512_setzero_ps();
    for v in v.chunks(stride) {
        largest = _mm512_max_ps(largest, _mm512_abs_ps(row(v)));
    }
    let some = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(largest, _mm512_setzero_ps());
    let step = _mm512_mask_div_ps(splat(1.0), some, largest, splat(127.0));
    let inverse = _mm512_div_ps(splat(1.0), step);
    for (v, group) in v.chunks(4 * stride).zip(panel) {
        let mut lines = [_mm512_setzero_si512(); 4];
        for (line, v) in lines.iter_mut().zip(v.chunks(stride)) {
            *line = _mm512_and_si512(round(_mm512_mul_ps(row(v), inverse)), _mm512_set1_epi32(0xff));
        }
        let [a, b, c, d] = lines;
        let front = _mm512_or_si512(a, _mm512_slli_epi32::<8>(b));
        let back = _mm512_or_si512(_mm512_slli_epi32::<16>(c), _mm512_slli_epi32::<24>(d));
        store_groups(&mut group.0.as_chunks_mut().0[half], _mm512_or_si512(front, back));
    }
    let mut steps = [0f32; 16];
    store(&mut steps, step);
    steps
}

/// `scores * scale` のソフトマックスを 16 ビットに丸め、上位と下位の 8 ビットに分ける。1 にあたる値を返す。
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
fn round_shares(scores: &[f32], scale: f32, high: &mut [u8], low: &mut [u8]) -> f32 {
    let scores = scores.as_chunks::<16>().0;
    let mut top = [splat(f32::NEG_INFINITY); 2];
    for pair in scores.as_chunks::<2>().0 {
        for i in 0..2 {
            top[i] = _mm512_max_ps(top[i], load(&pair[i]));
        }
    }
    let top = splat(_mm512_reduce_max_ps(_mm512_max_ps(top[0], top[1])));
    let mut total = _mm512_setzero_si512();
    let evens = {
        let mut evens = [0u16; 32];
        for (i, v) in (0..).zip(&mut evens) {
            *v = 2 * i;
        }
        // SAFETY: 64 バイトあることは型で決まっている
        unsafe { _mm512_loadu_si512(evens.as_ptr().cast()) }
    };
    for ((pair, high), low) in
        scores.as_chunks::<2>().0.iter().zip(high.as_chunks_mut().0).zip(low.as_chunks_mut().0)
    {
        let whole = |x: &[f32; 16]| {
            let share = exp(_mm512_mul_ps(_mm512_sub_ps(load(x), top), splat(scale)));
            _mm512_and_si512(round(_mm512_mul_ps(share, splat(65535.0))), _mm512_set1_epi32(0xffff))
        };
        let (a, b) = (whole(&pair[0]), whole(&pair[1]));
        total = _mm512_add_epi32(total, _mm512_add_epi32(a, b));
        // 32 ビットの下半分だけを 32 個集める
        let whole = _mm512_permutex2var_epi16(a, evens, b);
        store_halves(high, _mm512_srli_epi16::<8>(whole));
        store_halves(low, whole);
    }
    1.0 / _mm512_reduce_add_epi32(total).cast_unsigned() as f32
}

/// `buffer` に取った `count` 個の 0。64 バイトの境目から始めると、読み書きが速い。
fn aligned<T: Copy + Default>(buffer: &mut Vec<T>, count: usize) -> &mut [T] {
    buffer.resize(count + 64 / size_of::<T>(), T::default());
    let start = buffer.as_ptr().align_offset(64);
    &mut buffer[start..][..count]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::{Packed, Precision, noise};

    #[test]
    fn every_way_of_multiplying_integers_agrees() {
        if Avx512::find().is_none() {
            return;
        }
        const GROUPS: usize = 48;
        let random: Vec<[u8; 4]> =
            noise(ROWS * GROUPS, 3).iter().map(|v| v.to_bits().to_le_bytes()).collect();
        // 一番大きい値どうしの積も、途中であふれない
        let largest = vec![[255u8; 4]; ROWS * GROUPS];
        let mut panel = vec![Group([[-127i8; 4]; WIDE]); GROUPS];
        for (w, v) in panel[8..].iter_mut().flat_map(|g| &mut g.0).zip(noise(40 * WIDE, 4)) {
            *w = v.to_bits().to_le_bytes().map(u8::cast_signed);
        }
        let tiles = amx::ready().then(amx::Tiles::new);
        for (x, rows) in [(&random, 32), (&largest, 32), (&random, 1), (&random, 17)] {
            let want = crate::simd::dot::<ROWS>(x, &panel);
            for tiles in [None, tiles.as_ref()] {
                let mut got = [[0; WIDE]; ROWS];
                // SAFETY: 命令があることは確かめてある
                unsafe { products(tiles, x, rows, &panel, &mut got) };
                assert_eq!(got[..rows], want[..rows]);
            }
        }
    }

    #[test]
    fn multiplying_matches_the_plain_version_to_the_last_bit() {
        let Some(cpu) = Avx512::find() else { return };
        for (rows, inputs, outputs) in [(1, 4, 32), (17, 36, 64), (33, 64, 96), (70, 100, 32)] {
            let (x, w) = (noise(rows * inputs, 1), noise(inputs * outputs, 2));
            let bias = noise(outputs, 3);
            let packed = Packed::new(inputs, outputs, Precision::Rounded, |o, column| {
                column.copy_from_slice(&w[o * inputs..][..inputs]);
            });
            let mut plain = vec![0f32; rows * outputs];
            packed.multiply(&x, &mut plain);
            let Packed::Rounded(packed) = packed else { unreachable!() };
            for after in [After::Write, After::Gelu, After::Relu, After::Add] {
                let mut got = vec![0.5f32; rows * outputs];
                cpu.multiply(&packed, &x, &bias, after, &mut got);
                for (i, (got, v)) in got.iter().zip(&plain).enumerate() {
                    let v = v + bias[i % outputs];
                    let want = match after {
                        After::Write => v,
                        After::Gelu => crate::math::gelu(v),
                        After::Relu => v.max(0.0),
                        After::Add => 0.5 + v,
                    };
                    assert_eq!(*got, want, "{rows}x{inputs}x{outputs} {after:?} {i}");
                }
            }
        }
    }
}
