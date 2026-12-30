//! 重みの行列と、それに掛ける入力。8 ビットに丸める計算と、丸めない計算を同じ形で扱う。

use std::ops::Range;

use crate::buffer::{Buffer, Shared};
use crate::kernels::{Format, GROUP, PANEL, Segment, Session, Sums, tile_groups};
use crate::math::{self, After, Lanes, Sink, Table, lanes};
use crate::pool::Pool;

/// 1 つのスレッドに一度に渡す重みの量。
const JOB_BYTES: usize = 160 << 10;

/// `outputs × inputs` の行列。ずらした入力に `taps` 枚を掛けて足し合わせると、畳み込みになる。
pub struct Weights {
    format: Format,
    pub inputs: usize,
    pub outputs: usize,
    taps: usize,
    /// タイル 1 枚に入る入力の組の数と、入力全体の組の数。
    tile: usize,
    groups: usize,
    data: Buffer<u32>,
    /// 出力ごとの目盛り(8 ビットのときだけ 1 以外)。
    scale: Vec<f32>,
    /// 入力に足した 128 の影響を消す値。
    offset: Vec<i32>,
    bias: Vec<f32>,
}

impl Weights {
    /// `fill(tap, output, row)` が、その出力に掛ける重みを `row` に書く。
    pub fn new(
        pool: &Pool,
        format: Format,
        [taps, outputs, inputs]: [usize; 3],
        bias: Option<Vec<f32>>,
        fill: impl Fn(usize, usize, &mut [f32]) + Sync,
    ) -> Self {
        let (tile, groups) = tile_groups(inputs * format.bytes());
        let (panels, width) = (outputs.div_ceil(PANEL), outputs.next_multiple_of(PANEL));
        let size = taps * groups * PANEL;
        let mut data = Buffer::<u32>::new(panels * size);
        let mut bias = bias.unwrap_or_default();
        bias.resize(width, 0.0);
        let (mut scale, mut offset) = (vec![1.0; width], vec![0; width]);
        {
            let (data, scale, offset) =
                (Shared::new(&mut data), Shared::new(&mut scale), Shared::new(&mut offset));
            pool.each(panels, |p| {
                // SAFETY: 帯ごとに別の場所を触る
                let (data, scale, offset) = unsafe {
                    (
                        data.slice(p * size, size),
                        scale.slice(p * PANEL, PANEL),
                        offset.slice(p * PANEL, PANEL),
                    )
                };
                let (mut row, mut words) = (vec![0.0; taps * inputs], vec![0; PANEL * taps * groups]);
                for (lane, words) in words.chunks_exact_mut(taps * groups).enumerate() {
                    if p * PANEL + lane >= outputs {
                        break;
                    }
                    for (tap, row) in row.chunks_exact_mut(inputs).enumerate() {
                        fill(tap, p * PANEL + lane, row);
                    }
                    let unit = math::unit(math::largest(&row));
                    let mut sum = 0;
                    for (row, words) in row.chunks_exact(inputs).zip(words.chunks_exact_mut(groups)) {
                        sum += math::weight_words(format, row, 1.0 / unit, words);
                    }
                    if format == Format::Int8 {
                        (scale[lane], offset[lane]) = (unit, -128 * sum);
                    }
                }
                math::pack_columns(&words, taps * groups, data);
            });
        }
        Weights { format, inputs, outputs, taps, tile, groups, data, scale, offset, bias }
    }

    fn panel_bytes(&self) -> usize {
        self.taps * self.groups * GROUP
    }

    /// `x` の `first` 行目から `rows` 行に掛け、`panels` の範囲の出力だけを `out` に書く。`k` 枚目の重みは、
    /// `k * dilation` 行あとの入力に掛ける。
    ///
    /// # Safety
    /// `out` の、この範囲の出力の場所に、ほかのスレッドが触れないこと。
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn apply(
        &self,
        x: &Rows,
        first: usize,
        dilation: usize,
        rows: usize,
        panels: Range<usize>,
        after: After,
        out: Table,
    ) {
        assert!(x.format == self.format && x.groups == self.groups);
        assert!(first + (self.taps - 1) * dilation + rows <= x.rows);
        let mut session = Session::new(self.format, rows, self.tile);
        let stride = 4 * self.groups;
        for p in panels {
            let empty = Segment { rows: std::ptr::null(), weights: std::ptr::null(), groups: self.groups };
            let mut segments = [empty; 7];
            let segments = &mut segments[..self.taps];
            for (k, s) in segments.iter_mut().enumerate() {
                s.rows = x.data[(first + k * dilation) * stride..].as_ptr();
                s.weights = self.data[(p * self.taps + k) * self.groups * PANEL..].as_ptr().cast();
            }
            let at = p * PANEL;
            let (scale, offset, bias) =
                (lanes(&self.scale, at), lanes(&self.offset, at), lanes(&self.bias, at));
            let finish = |r: usize, sums: &[Sums]| {
                // SAFETY: 帯と行ごとに別の場所を書く。ほかのスレッドのことは、呼び出し側が守る
                let sink = unsafe { Sink::new(out, r, at, after) };
                match self.format {
                    Format::Int8 => {
                        math::finish_int8(sums, offset, scale, bias, &x.scale[first + r..], &sink);
                    }
                    _ => math::finish_float(sums, bias, &sink),
                }
            };
            // SAFETY: Rows は末尾に余分な行を持ち、重みは帯 1 本ぶんある
            unsafe { session.panel(segments, stride, finish) };
        }
    }
}

/// 掛け算の入力。行ごとに目盛りを決めて 8 ビットに丸めるか、そのまま持つ。
pub struct Rows {
    format: Format,
    groups: usize,
    rows: usize,
    data: Buffer<u8>,
    scale: Buffer<f32>,
}

impl Default for Rows {
    fn default() -> Self {
        Rows { format: Format::F32, groups: 0, rows: 0, data: Buffer::default(), scale: Buffer::default() }
    }
}

impl Rows {
    /// `weights` に掛ける `rows` 行ぶんの場所を用意する。
    pub fn reset(&mut self, weights: &Weights, rows: usize) {
        (self.format, self.groups, self.rows) = (weights.format, weights.groups, rows);
        // AMX は、最後の半端な行のあとも 15 行まで読む
        self.data.resize((rows + 15) * 4 * weights.groups);
        self.scale.resize(rows);
    }

    pub fn writer(&mut self) -> RowsWriter<'_> {
        RowsWriter {
            format: self.format,
            stride: 4 * self.groups,
            data: Shared::new(&mut self.data),
            scale: Shared::new(&mut self.scale),
        }
    }
}

/// [`Rows`] の別々の行を、複数のスレッドから書くための窓口。
#[derive(Clone, Copy)]
pub struct RowsWriter<'a> {
    format: Format,
    stride: usize,
    data: Shared<'a, u8>,
    scale: Shared<'a, f32>,
}

impl RowsWriter<'_> {
    /// `x` を `r` 行目にする。
    ///
    /// # Safety
    /// 同じ行を、ほかのスレッドが同時に触らないこと。
    pub unsafe fn put(&self, r: usize, x: &[f32]) {
        let most = if self.format == Format::Int8 { math::largest(x) } else { 0.0 };
        // SAFETY: 呼び出し側が守る
        unsafe { self.put_within(r, x, most) }
    }

    /// 絶対値の最大を `most` とみなして丸める。畳み込みでは、足し合わせる行の目盛りを揃える。
    ///
    /// # Safety
    /// [`put`](Self::put) と同じ。
    pub unsafe fn put_within(&self, r: usize, x: &[f32], most: f32) {
        // SAFETY: 呼び出し側が守る
        unsafe { self.put_rows(r, x, x.len(), most) }
    }

    /// `r` 行目から、`width` 個ずつの行を続けて入れる。
    ///
    /// # Safety
    /// [`put`](Self::put) と同じ。
    pub unsafe fn put_rows(&self, r: usize, x: &[f32], width: usize, most: f32) {
        let count = x.len() / width;
        // SAFETY: 呼び出し側が守る
        let (data, scale) =
            unsafe { (self.data.slice(r * self.stride, count * self.stride), self.scale.slice(r, count)) };
        match self.format {
            Format::Int8 => {
                let unit = math::unit(most);
                scale.fill(unit);
                math::quantize_rows(x, width, 1.0 / unit, data, self.stride);
            }
            Format::F32 => {
                // SAFETY: data は 64 バイトに揃えてあり、stride は 4 の倍数
                let (_, data, _) = unsafe { data.align_to_mut::<f32>() };
                for (x, data) in x.chunks_exact(width).zip(data.chunks_mut(self.stride / 4)) {
                    data[..width].copy_from_slice(x);
                }
            }
            Format::Bf16 => unreachable!("BF16 の入力は注意機構が自分で作る"),
        }
    }
}

impl RowsWriter<'_> {
    /// `r` 行目から、行ごとに目盛りを決めて続けて入れる。`lanes` は行ごとの絶対値の最大([`After::Snake`])。
    ///
    /// # Safety
    /// [`put`](Self::put) と同じ。
    pub unsafe fn put_each(&self, r: usize, x: &[f32], lanes: &[Lanes]) {
        let width = x.len() / lanes.len();
        if self.format != Format::Int8 {
            // SAFETY: 呼び出し側が守る
            return unsafe { self.put_rows(r, x, width, 0.0) };
        }
        // SAFETY: 呼び出し側が守る
        let (data, scale) = unsafe {
            (self.data.slice(r * self.stride, lanes.len() * self.stride), self.scale.slice(r, lanes.len()))
        };
        math::quantize_each(x, width, lanes, scale, data, self.stride);
    }
}

/// 同じ入力に、いくつかの行列を掛ける。
pub fn multiply(pool: &Pool, x: &Rows, rows: usize, products: &mut [(&Weights, &mut [f32])]) {
    if rows == 0 {
        return;
    }
    let mut jobs = Vec::new();
    for (i, (w, out)) in products.iter().enumerate() {
        assert!(w.taps == 1 && out.len() == rows * w.outputs);
        let (panels, step) = (w.outputs.div_ceil(PANEL), (JOB_BYTES / w.panel_bytes()).max(1));
        jobs.extend((0..panels).step_by(step).map(|p| (i, p..(p + step).min(panels))));
    }
    let products: Vec<_> = products.iter_mut().map(|(w, out)| (*w, Table::all(out, w.outputs))).collect();
    pool.each(jobs.len(), |j| {
        let (i, panels) = &jobs[j];
        let (w, out) = &products[*i];
        // SAFETY: 仕事ごとに出力の範囲が違う
        unsafe { w.apply(x, 0, 0, rows, panels.clone(), After::Nothing, *out) };
    });
}

/// 同じ入力に `gate` と `up` を掛け、`gate` の結果を活性化関数(`after`)に通して、`up` の結果に掛ける。
pub fn multiply_gated(
    pool: &Pool,
    x: &Rows,
    rows: usize,
    [gate, up]: [&Weights; 2],
    after: After<'static>,
    out: &mut [f32],
) {
    assert!(out.len() == rows * gate.outputs && gate.outputs == up.outputs);
    let step = (JOB_BYTES / (2 * gate.panel_bytes())).max(1);
    let out = Table::all(out, gate.outputs);
    pool.ranges(gate.outputs.div_ceil(PANEL), step, |panels| {
        // SAFETY: 仕事ごとに出力の範囲が違う
        unsafe {
            gate.apply(x, 0, 0, rows, panels.clone(), After::Nothing, out);
            up.apply(x, 0, 0, rows, panels, after, out);
        }
    });
}

/// 行ごとの配列 `x` に行列を 1 つ掛ける。速さがいらないところで使う。
pub fn apply(pool: &Pool, w: &Weights, x: &[f32]) -> Vec<f32> {
    let rows = x.len() / w.inputs;
    let (mut input, mut out) = (Rows::default(), vec![0.0; rows * w.outputs]);
    input.reset(w, rows);
    let writer = input.writer();
    for (r, x) in x.chunks_exact(w.inputs).enumerate() {
        // SAFETY: 1 つのスレッドだけで書く
        unsafe { writer.put(r, x) };
    }
    multiply(pool, &input, rows, &mut [(w, &mut out)]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{Cpu, limit_cpu};

    fn value(i: usize) -> f32 {
        ((i * 7919 + 13) % 1009) as f32 / 504.5 - 1.0
    }

    /// 半端な大きさでも、どの命令でも、定義どおりの積和になる。8 ビットは、命令が違っても 1 ビットも変わらない。
    #[test]
    fn products_match_the_definition_on_every_cpu() {
        let pool = Pool::new(2);
        for [taps, outputs, inputs, rows] in
            [[1, 70, 130, 37], [1, 1, 5, 1], [7, 96, 96, 33], [3, 33, 200, 16]]
        {
            let w = |k: usize, o: usize, i: usize| value(k * 31 + o * 1777 + i * 3);
            let x: Vec<f32> = (0..(rows + 2 * (taps - 1)) * inputs).map(|i| value(i * 5 + 1)).collect();
            let bias: Vec<f32> = (0..outputs).map(value).collect();
            let want: Vec<f32> = (0..rows * outputs)
                .map(|at| {
                    let (r, o) = (at / outputs, at % outputs);
                    let tap = |k: usize| {
                        let row = &x[(r + 2 * k) * inputs..][..inputs];
                        row.iter().enumerate().map(|(i, x)| x * w(k, o, i)).sum::<f32>()
                    };
                    bias[o] + (0..taps).map(tap).sum::<f32>()
                })
                .collect();
            for (format, limit) in [(Format::F32, 1e-4), (Format::Int8, 0.02)] {
                let mut first: Option<Vec<f32>> = None;
                for cpu in [Cpu::Portable, Cpu::Avx2, Cpu::Avx512, Cpu::Amx] {
                    limit_cpu(cpu);
                    let weights = Weights::new(
                        &pool,
                        format,
                        [taps, outputs, inputs],
                        Some(bias.clone()),
                        |k, o, row| {
                            row.iter_mut().enumerate().for_each(|(i, v)| *v = w(k, o, i));
                        },
                    );
                    let mut input = Rows::default();
                    input.reset(&weights, x.len() / inputs);
                    for (r, x) in x.chunks_exact(inputs).enumerate() {
                        // SAFETY: 1 つのスレッドだけで書く
                        unsafe { input.writer().put_within(r, x, 1.0) };
                    }
                    let mut got = vec![0.0; rows * outputs];
                    // SAFETY: 1 つのスレッドだけで書く
                    unsafe {
                        weights.apply(
                            &input,
                            0,
                            2,
                            rows,
                            0..outputs.div_ceil(PANEL),
                            After::Nothing,
                            Table::all(&mut got, outputs),
                        )
                    };
                    let size = (taps * inputs) as f32;
                    for (g, w) in got.iter().zip(&want) {
                        assert!((g - w).abs() < limit * size.sqrt(), "{format:?} {cpu:?} {g} {w}");
                    }
                    if format == Format::Int8 {
                        assert_eq!(first.get_or_insert_with(|| got.clone()), &got);
                    }
                }
            }
            limit_cpu(Cpu::Amx);
        }
    }
}
