//! 32 ビット小数を 16 ビット小数(bfloat16)2 つの和に分け、AMX で掛ける計算。
//!
//! 上位どうし、上位と下位、下位と上位の 3 回を掛けて足す。省くのは下位どうしの積だけなので、
//! 32 ビット小数のまま掛けるのとほとんど同じ精度になる。

use std::arch::x86_64::*;
use std::sync::LazyLock;

use super::{Aligned, Avx512, ROWS, aligned, exp, finish, load, load_part, splat, store, turn};
use crate::amx;
use crate::matrix::After;
use crate::nn::Turns;
use crate::simd::{Group, WIDE};

/// 1 つの行列を、上位と下位の 16 ビットに分けたもの。
pub struct Halves {
    /// 帯ごとに `groups` 個並ぶ。1 組は、続いた 2 つの入力に掛ける値。余るところは 0。
    high: Vec<Group>,
    low: Vec<Group>,
    groups: usize,
    pub inputs: usize,
    pub outputs: usize,
}

type Sums = Aligned<[[f32; WIDE]; ROWS]>;

/// [`Bf16::find`] で命令があることを確かめた CPU。
#[derive(Clone, Copy)]
pub struct Bf16(());

impl Bf16 {
    pub fn find() -> Option<Self> {
        static FOUND: LazyLock<bool> = LazyLock::new(|| {
            Avx512::find().is_some() && is_x86_feature_detected!("avx512bf16") && amx::ready_for_halves()
        });
        FOUND.then_some(Bf16(()))
    }

    /// `fill(出力, 値)` は、その出力の入力ごとの値を書く。
    pub fn pack(self, inputs: usize, outputs: usize, fill: impl Fn(usize, &mut [f32])) -> Halves {
        let groups = inputs.next_multiple_of(32) / 2;
        let blank = vec![Group([[0; 4]; WIDE]); outputs.div_ceil(WIDE) * groups];
        let mut packed = Halves { high: blank.clone(), low: blank, groups, inputs, outputs };
        let mut column = vec![0f32; inputs];
        for o in 0..outputs {
            fill(o, &mut column);
            let panel = o / WIDE * groups..(o / WIDE + 1) * groups;
            let (high, low) = (&mut packed.high[panel.clone()], &mut packed.low[panel]);
            // SAFETY: 使う命令がこの CPU にあることは、`find` で確かめてある
            unsafe { pack_column(&column, high, low, o % WIDE) };
        }
        packed
    }

    /// `x` [行, 入力] と `weight` の積に `bias` を足し、`after` のとおりに `out` へ書く。
    pub fn multiply(self, weight: &Halves, x: &[f32], bias: &[f32], after: After, out: &mut [f32]) {
        // SAFETY: 使う命令がこの CPU にあることは、`find` で確かめてある
        unsafe { multiply(weight, x, bias, after, out) }
    }

    /// [`Avx512::attend`] と同じ。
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
}

/// 上位 16 ビットに丸めたものと、残りを丸めたもの。どちらも 32 ビットのレーンの下半分に入れる。
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx512bf16")]
fn split(x: __m512) -> (__m512i, __m512i) {
    let narrow = |x: __m512| {
        // SAFETY: どちらも 256 ビットの値で、どんなビットの並びでもよい
        _mm512_cvtepu16_epi32(unsafe { std::mem::transmute::<__m256bh, __m256i>(_mm512_cvtneps_pbh(x)) })
    };
    let high = narrow(x);
    (high, narrow(_mm512_sub_ps(x, _mm512_castsi512_ps(_mm512_slli_epi32::<16>(high)))))
}

/// 行を分けて、2 つの列に書く。
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx512bf16")]
fn split_row(x: &[f32], high: &mut [u8], low: &mut [u8]) {
    for (i, (high, low)) in high.as_chunks_mut().0.iter_mut().zip(low.as_chunks_mut().0).enumerate() {
        if i * 16 < x.len() {
            let (h, l) = split(load_part(&x[i * 16..]));
            store_narrow(high, h);
            store_narrow(low, l);
        }
    }
}

/// 各レーンの下位 16 ビットを書く。
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx512bf16")]
fn store_narrow(to: &mut [u8; 32], v: __m512i) {
    // SAFETY: 32 バイトあることは型で決まっている
    unsafe { _mm256_storeu_si256(to.as_mut_ptr().cast(), _mm512_cvtepi32_epi16(v)) }
}

/// 1 つの出力の値を分けて、帯の `column` 列目に入れる。
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx512bf16")]
fn pack_column(x: &[f32], high: &mut [Group], low: &mut [Group], column: usize) {
    for (i, (high, low)) in high.as_chunks_mut::<8>().0.iter_mut().zip(low.as_chunks_mut::<8>().0).enumerate()
    {
        if i * 16 < x.len() {
            let (h, l) = split(load_part(&x[i * 16..]));
            for (groups, half) in [(high, h), (low, l)] {
                let mut bytes = [0u8; 32];
                store_narrow(&mut bytes, half);
                for (group, bytes) in groups.iter_mut().zip(bytes.as_chunks().0) {
                    group.0[column] = bytes.map(u8::cast_signed);
                }
            }
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx512bf16")]
fn multiply(w: &Halves, x: &[f32], bias: &[f32], after: After, out: &mut [f32]) {
    let (rows, stride) = (x.len() / w.inputs, w.groups * 4);
    assert!(x.len() == rows * w.inputs && out.len() == rows * w.outputs && bias.len() == w.outputs);
    let tiles = amx::Tiles::new();
    let mut bytes = Vec::new();
    let (high, low) = aligned(&mut bytes, 2 * ROWS * stride).split_at_mut(ROWS * stride);
    let mut sums: Sums = Aligned([[0.0; WIDE]; ROWS]);
    for (x, out) in x.chunks(ROWS * w.inputs).zip(out.chunks_mut(ROWS * w.outputs)) {
        let rows = x.len() / w.inputs;
        let halves = high.chunks_exact_mut(stride).zip(low.chunks_exact_mut(stride));
        for (x, (high, low)) in x.chunks_exact(w.inputs).zip(halves) {
            split_row(x, high, low);
        }
        let panels = w.high.chunks_exact(w.groups).zip(w.low.chunks_exact(w.groups));
        for (p, panel) in panels.enumerate() {
            tiles.dot_halves((high, low), rows, panel, &mut sums.0);
            for at in (p * WIDE..w.outputs.min((p + 1) * WIDE)).step_by(16) {
                let bias = load_part(&bias[at..]);
                for (sums, out) in sums.0.iter().zip(out.chunks_exact_mut(w.outputs)) {
                    let v = _mm512_add_ps(load(&sums.as_chunks().0[at % WIDE / 16]), bias);
                    let out = &mut out[at..];
                    if let Some(out) = out.first_chunk_mut() {
                        finish(after, v, out);
                    } else {
                        let mut whole = [0f32; 16];
                        whole[..out.len()].copy_from_slice(out);
                        finish(after, v, &mut whole);
                        out.copy_from_slice(&whole[..out.len()]);
                    }
                }
            }
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx512bf16")]
fn attend(q: &[f32], kv: &[f32], channels: usize, width: usize, turns: Option<&Turns>) -> Vec<f32> {
    let (rows, count) = (q.len() / channels, kv.len() / (2 * channels));
    let scale = 1.0 / (width as f32).sqrt();
    // 1 行に並べる点数の数と、k と v の帯 1 つの組の数
    let wide = count.next_multiple_of(WIDE);
    let (key_groups, value_groups) = (width.next_multiple_of(32) / 2, wide / 2);
    let mut mixed = vec![0f32; rows * channels];
    let blank = Group([[0; 4]; WIDE]);
    let mut keys = [(); 2].map(|()| vec![blank; wide / WIDE * key_groups]);
    let mut values = [(); 2].map(|()| vec![blank; width.div_ceil(WIDE) * value_groups]);
    let (mut scores, mut queries, mut shares) = (Vec::new(), Vec::new(), Vec::new());
    let scores = aligned(&mut scores, ROWS * wide);
    let queries = aligned(&mut queries, 2 * ROWS * key_groups * 4).split_at_mut(ROWS * key_groups * 4);
    let shares = aligned(&mut shares, 2 * ROWS * value_groups * 4).split_at_mut(ROWS * value_groups * 4);
    let mut sums: Sums = Aligned([[0.0; WIDE]; ROWS]);
    let mut row = [0f32; 64];
    let row = &mut row[..width];
    let tiles = amx::Tiles::new();
    for first in (0..channels).step_by(width) {
        let [high, low] = &mut keys;
        for (t, kv) in kv.chunks_exact(2 * channels).enumerate() {
            turn(&kv[first..][..width], turns, t, row);
            let panel = t / WIDE * key_groups..(t / WIDE + 1) * key_groups;
            pack_column(row, &mut high[panel.clone()], &mut low[panel], t % WIDE);
        }
        let [high, low] = &mut values;
        for at in (0..width).step_by(16) {
            let panel = at / WIDE * value_groups..(at / WIDE + 1) * value_groups;
            let v = &kv[channels + first + at..];
            split_values(v, 2 * channels, &mut high[panel.clone()], &mut low[panel], at % WIDE / 16);
        }
        for (s, q) in q.chunks(ROWS * channels).enumerate() {
            let rows = q.len() / channels;
            let stride = key_groups * 4;
            let halves = queries.0.chunks_exact_mut(stride).zip(queries.1.chunks_exact_mut(stride));
            for (r, (q, (high, low))) in q.chunks_exact(channels).zip(halves).enumerate() {
                turn(&q[first..][..width], turns, s * ROWS + r, row);
                split_row(row, high, low);
            }
            let panels = keys[0].chunks_exact(key_groups).zip(keys[1].chunks_exact(key_groups));
            for (p, panel) in panels.enumerate() {
                tiles.dot_halves((queries.0, queries.1), rows, panel, &mut sums.0);
                for (sums, scores) in sums.0.iter().zip(scores.chunks_exact_mut(wide)).take(rows) {
                    scores[p * WIDE..][..WIDE].copy_from_slice(sums);
                }
            }
            let stride = value_groups * 4;
            let halves = shares.0.chunks_exact_mut(stride).zip(shares.1.chunks_exact_mut(stride));
            for (scores, (high, low)) in scores.chunks_exact_mut(wide).zip(halves).take(rows) {
                // ない行の割合は、ほとんど 0 になる。掛ける値も 0 なので、結果には出ない
                scores[count..].fill(f32::NEG_INFINITY);
                split_shares(scores, scale, high, low);
            }
            let panels = values[0].chunks_exact(value_groups).zip(values[1].chunks_exact(value_groups));
            for (p, panel) in panels.enumerate() {
                tiles.dot_halves((shares.0, shares.1), rows, panel, &mut sums.0);
                let columns = p * WIDE..width.min((p + 1) * WIDE);
                for (r, sums) in sums.0.iter().enumerate().take(rows) {
                    let to = &mut mixed[(s * ROWS + r) * channels + first..][columns.clone()];
                    to.copy_from_slice(&sums[..to.len()]);
                }
            }
        }
    }
    mixed
}

/// `v` の先頭から `stride` おきにある行の 16 列を分けて、帯の前半か後半に入れる。
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx512bf16")]
fn split_values(v: &[f32], stride: usize, high: &mut [Group], low: &mut [Group], half: usize) {
    let zero = _mm512_setzero_ps();
    for (v, (high, low)) in v.chunks(2 * stride).zip(high.iter_mut().zip(low)) {
        let (h0, l0) = split(load(v.first_chunk().unwrap()));
        let (h1, l1) = split(v.get(stride..).map_or(zero, |v| load(v.first_chunk().unwrap())));
        for (group, first, second) in [(high, h0, h1), (low, l0, l1)] {
            let pair = _mm512_or_si512(first, _mm512_slli_epi32::<16>(second));
            super::store_groups(&mut group.0.as_chunks_mut().0[half], pair);
        }
    }
}

/// `scores * scale` のソフトマックスを分けて書く。`scores` は壊れる。
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx512bf16")]
fn split_shares(scores: &mut [f32], scale: f32, high: &mut [u8], low: &mut [u8]) {
    let scores = scores.as_chunks_mut::<16>().0;
    let mut top = splat(f32::NEG_INFINITY);
    for v in &*scores {
        top = _mm512_max_ps(top, load(v));
    }
    let top = splat(_mm512_reduce_max_ps(top));
    let mut total = _mm512_setzero_ps();
    for v in &mut *scores {
        let share = exp(_mm512_mul_ps(_mm512_sub_ps(load(v), top), splat(scale)));
        total = _mm512_add_ps(total, share);
        store(v, share);
    }
    let inverse = splat(1.0 / _mm512_reduce_add_ps(total));
    for (v, (high, low)) in scores.iter().zip(high.as_chunks_mut().0.iter_mut().zip(low.as_chunks_mut().0)) {
        let (h, l) = split(_mm512_mul_ps(load(v), inverse));
        store_narrow(high, h);
        store_narrow(low, l);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::{Packed, Precision, noise};

    fn assert_close(got: &[f32], want: &[f32], what: &str) {
        assert_eq!(got.len(), want.len());
        let largest = want.iter().fold(0f32, |a, b| a.max(b.abs()));
        for (i, (got, want)) in got.iter().zip(want).enumerate() {
            // 2 つに分けると仮数は約 17 ビットで、ずれは 2^-16 くらいまで。1 つだけだと 2^-8 くらいずれる
            assert!((got - want).abs() <= 2e-5 * largest, "{what} {i}: {got} {want}");
        }
    }

    #[test]
    fn multiplying_is_almost_as_exact_as_32_bits() {
        let Some(cpu) = Bf16::find() else { return };
        for (rows, inputs, outputs) in [(1, 1, 1), (17, 37, 70), (33, 64, 96), (70, 100, 17)] {
            let (x, w) = (noise(rows * inputs, 1), noise(inputs * outputs, 2));
            let bias = noise(outputs, 3);
            let fill = |o: usize, column: &mut [f32]| column.copy_from_slice(&w[o * inputs..][..inputs]);
            let mut want = vec![0f32; rows * outputs];
            Packed::new(inputs, outputs, Precision::Exact, fill).multiply(&x, &mut want);
            for (i, v) in want.iter_mut().enumerate() {
                *v += bias[i % outputs] + 0.5;
            }
            let mut got = vec![0.5f32; rows * outputs];
            cpu.multiply(&cpu.pack(inputs, outputs, fill), &x, &bias, After::Add, &mut got);
            assert_close(&got, &want, &format!("{rows}x{inputs}x{outputs}"));
        }
    }

    #[test]
    fn attention_is_almost_as_exact_as_32_bits() {
        let Some(cpu) = Bf16::find() else { return };
        for (rows, count, heads) in [(1, 1, 1), (17, 31, 2), (70, 65, 4)] {
            let channels = 64;
            let (q, kv) = (noise(rows * channels, 1), noise(count * 2 * channels, 2));
            let turns = Turns::new(rows.max(count), channels / heads);
            for turns in [None, Some(&turns)] {
                let want = crate::nn::attend(&q, &kv, channels, heads, turns, Precision::Exact);
                let got = cpu.attend(&q, &kv, channels, heads, turns).unwrap();
                assert_close(&got, &want, &format!("{rows}x{count} head {heads}"));
            }
        }
    }
}
