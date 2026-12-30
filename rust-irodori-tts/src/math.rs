//! 値を 1 つずつ計算する部分。普通の繰り返しで書き、AVX-512 がある CPU では、その命令でも作っておいて選ぶ。

use crate::buffer::Shared;
#[cfg(target_arch = "x86_64")]
use crate::kernels::{Cpu, cpu};
use crate::kernels::{Format, PANEL, Sums};

/// 同じ中身の関数を、AVX-512 を使う版と使わない版の 2 つ作る。
macro_rules! wide {
    ($($(#[$meta:meta])* pub fn $name:ident($($arg:ident: $type:ty),* $(,)?) $(-> $out:ty)? $body:block)*) => {$(
        $(#[$meta])*
        #[inline]
        pub fn $name($($arg: $type),*) $(-> $out)? {
            #[inline(always)]
            fn body($($arg: $type),*) $(-> $out)? $body
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
                fn wide($($arg: $type),*) $(-> $out)? { body($($arg),*) }
                if cpu() >= Cpu::Avx512 {
                    // SAFETY: CPU にこれらの命令があることを cpu が確かめている
                    return unsafe { wide($($arg),*) };
                }
            }
            body($($arg),*)
        }
    )*};
}
pub(crate) use wide;

/// e^x。SIMD にできるように分岐なしで書く。
#[inline(always)]
pub fn exp(x: f32) -> f32 {
    // これより外は 0 か無限大に近い
    let x = if x > 88.0 { 88.0 } else { x };
    let x = if x < -87.0 { -87.0 } else { x };
    let n = (x * std::f32::consts::LOG2_E).round_ties_even();
    // ln 2 を、上の桁と残りに分けて引く
    let r = n.mul_add(-0.693_359_4, x);
    let r = n.mul_add(2.121_944_4e-4, r);
    let p = 1.987_569_1e-4_f32;
    let p = p.mul_add(r, 1.398_199_9e-3);
    let p = p.mul_add(r, 8.333_452e-3);
    let p = p.mul_add(r, 4.166_579_6e-2);
    let p = p.mul_add(r, 1.666_666_5e-1);
    let p = p.mul_add(r, 0.5);
    let p = (p * r).mul_add(r, r) + 1.0;
    // SAFETY: n は -126 から 127 まで
    let n = unsafe { n.to_int_unchecked::<i32>() };
    p * f32::from_bits(((n + 127) << 23).cast_unsigned())
}

#[inline(always)]
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp(-x))
}

/// 誤差関数。Abramowitz と Stegun の 7.1.26 で、誤差は 1.5e-7 以下。
#[inline(always)]
fn erf(x: f32) -> f32 {
    let a = x.abs();
    let t = 1.0 / 0.327_591_1_f32.mul_add(a, 1.0);
    let p = 1.061_405_4_f32;
    let p = p.mul_add(t, -1.453_152);
    let p = p.mul_add(t, 1.421_413_7);
    let p = p.mul_add(t, -0.284_496_74);
    let p = p.mul_add(t, 0.254_829_6);
    (p * t).mul_add(-exp(-a * a), 1.0).copysign(x)
}

#[inline(always)]
fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + erf(x * std::f32::consts::FRAC_1_SQRT_2))
}

/// 32 ビット小数を、上位 16 ビットに丸める。
#[inline(always)]
pub fn bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    ((bits + 0x7fff + (bits >> 16 & 1)) >> 16) as u16
}

/// 足し算の順を変えてよい和。`f` の結果を 32 個並べて足す。
#[inline(always)]
fn sum(x: &[f32], f: impl Fn(f32) -> f32) -> f32 {
    let mut lanes = [0f32; 32];
    let (chunks, rest) = x.as_chunks::<32>();
    for c in chunks {
        for (l, x) in lanes.iter_mut().zip(c) {
            *l += f(*x);
        }
    }
    reduce(&lanes, |a, b| a + b) + rest.iter().map(|x| f(*x)).sum::<f32>()
}

/// 32 個を 1 つにまとめる。端から 1 つずつまとめると SIMD にならず、ここだけで何倍も遅くなるので、半分ずつ重ねる。
#[inline(always)]
fn reduce(x: &Lanes, f: impl Fn(f32, f32) -> f32) -> f32 {
    let x: [f32; 16] = std::array::from_fn(|i| f(x[i], x[i + 16]));
    let x: [f32; 8] = std::array::from_fn(|i| f(x[i], x[i + 8]));
    let x: [f32; 4] = std::array::from_fn(|i| f(x[i], x[i + 4]));
    f(f(x[0], x[2]), f(x[1], x[3]))
}

/// 大きいほう。`f32::max` は NaN の扱いのぶん命令が増える。
#[inline(always)]
fn more(a: f32, b: f32) -> f32 {
    if b > a { b } else { a }
}

wide! {
    /// 絶対値の最大。
    pub fn largest(x: &[f32]) -> f32 {
        largest_inline(x)
    }

    /// 重み 1 行を 4 バイト 1 組にする。8 ビットのときは `inverse` を掛けて丸め、その和を返す。
    pub fn weight_words(format: Format, x: &[f32], inverse: f32, out: &mut [u32]) -> i32 {
        if format != Format::Int8 {
            to_words(format == Format::Bf16, x, out);
            return 0;
        }
        let mut total = 0;
        let (fours, rest) = x.as_chunks::<4>();
        let mut last = [0.0; 4];
        last[..rest.len()].copy_from_slice(rest);
        let word = |x: &[f32; 4]| x.map(|x| (x * inverse).round_ties_even() as i8);
        for (o, x) in out.iter_mut().zip(fours.iter().chain((!rest.is_empty()).then_some(&last))) {
            let q = word(x);
            total += q.iter().map(|q| i32::from(*q)).sum::<i32>();
            *o = u32::from_ne_bytes(q.map(i8::cast_unsigned));
        }
        total
    }

    /// `width` 個ずつの行に `inverse` を掛けて丸め、128 を足した 8 ビットにして、`stride` おきに書く。
    pub fn quantize_rows(x: &[f32], width: usize, inverse: f32, out: &mut [u8], stride: usize) {
        for (x, out) in x.chunks_exact(width).zip(out.chunks_mut(stride)) {
            quantize(x, inverse, out);
        }
    }

    /// [`quantize_rows`] を、行ごとに目盛りを決めて行い、目盛りを `scale` に書く。
    pub fn quantize_each(
        x: &[f32], width: usize, lanes: &[Lanes], scale: &mut [f32], out: &mut [u8], stride: usize,
    ) {
        for (((x, lanes), scale), out) in
            x.chunks_exact(width).zip(lanes).zip(scale).zip(out.chunks_mut(stride))
        {
            *scale = unit(reduce(lanes, more));
            quantize(x, 1.0 / *scale, out);
        }
    }

    /// 8 ビットの積和を小数に戻して書く。`rows` は行ごとの入力の目盛り。
    pub fn finish_int8(
        sums: &[Sums], offset: &[i32; PANEL], scale: &[f32; PANEL], bias: &[f32; PANEL], rows: &[f32],
        sink: &Sink,
    ) {
        for (r, (sums, row)) in sums.iter().zip(rows).enumerate() {
            let value = |i: usize| ((sums[i].cast_signed() + offset[i]) as f32 * row).mul_add(scale[i], bias[i]);
            sink.write(r, value);
        }
    }

    /// 小数の積和に `bias` を足して書く。
    pub fn finish_float(sums: &[Sums], bias: &[f32; PANEL], sink: &Sink) {
        for (r, sums) in sums.iter().enumerate() {
            sink.write(r, |i| f32::from_bits(sums[i]) + bias[i]);
        }
    }

    /// 二乗平均が 1 になるように割り、`weight` を掛ける。
    pub fn rms_norm(x: &mut [f32], weight: &[f32], eps: f32) {
        rms_norm_inline(x, weight, eps);
    }

    /// 二乗平均が 1 になるように割ってから、`1 + scale` を掛けて `shift` を足す。
    pub fn modulate(x: &[f32], scale: &[f32], shift: &[f32], eps: f32, out: &mut [f32]) {
        let mean = sum(x, |x| x * x) / x.len() as f32;
        let unit = 1.0 / (mean + eps).sqrt();
        for (((o, x), scale), shift) in out.iter_mut().zip(x).zip(scale).zip(shift) {
            *o = (x * unit).mul_add(1.0 + scale, *shift);
        }
    }

    /// 平均を 0、分散を 1 にして、`weight` を掛ける。
    pub fn layer_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
        let mean = sum(x, |x| x) / x.len() as f32;
        let variance = sum(x, |x| (x - mean) * (x - mean)) / x.len() as f32;
        let unit = 1.0 / (variance + eps).sqrt();
        for ((o, x), w) in out.iter_mut().zip(x).zip(weight) {
            *o = (x - mean) * unit * w;
        }
    }

    pub fn add(x: &mut [f32], y: &[f32]) {
        for (x, y) in x.iter_mut().zip(y) {
            *x += y;
        }
    }

    pub fn add_scaled(x: &mut [f32], y: &[f32], scale: &[f32]) {
        for ((x, y), s) in x.iter_mut().zip(y).zip(scale) {
            *x = y.mul_add(*s, *x);
        }
    }

    pub fn scale(x: &mut [f32], by: f32) {
        for x in x {
            *x *= by;
        }
    }

    /// `x = silu(x) * y`
    pub fn swiglu(x: &mut [f32], y: &[f32]) {
        for (x, y) in x.iter_mut().zip(y) {
            *x = silu(*x) * y;
        }
    }

    pub fn silu_all(x: &mut [f32]) {
        for x in x {
            *x = silu(*x);
        }
    }

    /// 合計 1 の重みにして、掛け算の入力の形で書く。
    pub fn softmax(half: bool, x: &mut [f32], out: &mut [u32]) {
        let mut most = [f32::NEG_INFINITY; PANEL];
        let (rows, _) = x.as_chunks::<PANEL>();
        for row in rows {
            for (m, x) in most.iter_mut().zip(row) {
                *m = more(*m, *x);
            }
        }
        let most = reduce(&most, more);
        for x in &mut *x {
            // とても小さい重みは 0 にする。残すと、桁が足りない数の計算になって急に遅くなる
            let y = *x - most;
            *x = if y > -60.0 { exp(y) } else { 0.0 };
        }
        let scale = 1.0 / sum(x, |x| x);
        for x in &mut *x {
            *x *= scale;
        }
        to_words(half, x, out);
    }

    /// 1 行が `words` 組の `x` を、32 行ずつの帯にして、行と列を入れ替える。足りない行は 0 にする。
    pub fn pack_columns(x: &[u32], words: usize, out: &mut [u32]) {
        for (x, out) in x.chunks(PANEL * words).zip(out.chunks_exact_mut(PANEL * words)) {
            for top in (0..PANEL).step_by(16) {
                for left in (0..words).step_by(16) {
                    let mut block = [[0u32; 16]; 16];
                    let count = (words - left).min(16);
                    for (r, row) in block.iter_mut().enumerate() {
                        let at = (top + r) * words + left;
                        if let Some(x) = x.get(at..at + count) {
                            row[..count].copy_from_slice(x);
                        }
                    }
                    transpose(&mut block);
                    for (r, row) in block[..count].iter().enumerate() {
                        out[(left + r) * PANEL + top..][..16].copy_from_slice(row);
                    }
                }
            }
        }
    }

    /// 1 行 `width` 個の値の行を、列 32 個ずつの帯に分ける。BF16 は、続く 2 行を 1 組にする。
    pub fn pack_values(half: bool, x: &[f32], width: usize, out: &mut [u32]) {
        let size = out.len() / (width / PANEL);
        for (p, out) in out.chunks_exact_mut(size.max(1)).enumerate() {
            let row = |r: usize| {
                let at = r * width + p * PANEL;
                x.get(at..at + PANEL).map_or([0.0; PANEL], |x| *lanes(x, 0))
            };
            let (out, _) = out.as_chunks_mut::<PANEL>();
            for (g, out) in out.iter_mut().enumerate() {
                if half {
                    let (a, b) = (row(2 * g), row(2 * g + 1));
                    for ((o, a), b) in out.iter_mut().zip(a).zip(b) {
                        *o = u32::from(bf16(a)) | u32::from(bf16(b)) << 16;
                    }
                } else {
                    *out = row(g).map(f32::to_bits);
                }
            }
        }
    }

    /// 活性化関数 [`Snake`] を行ごとに掛け、`most` に行ごとの絶対値の最大を書く。
    pub fn snake(x: &[f32], snake: &Snake, out: &mut [f32], most: &mut [f32]) {
        let width = snake.turn.len();
        for ((x, out), most) in x.chunks_exact(width).zip(out.chunks_exact_mut(width)).zip(most) {
            for (((o, x), turn), inverse) in out.iter_mut().zip(x).zip(&snake.turn).zip(&snake.inverse) {
                *o = snake_inline(*x, *turn, *inverse);
            }
            *most = largest_inline(out);
        }
    }

    pub fn dot(x: &[f32], y: &[f32]) -> f32 {
        let mut lanes = [0f32; 32];
        let ((xs, x), (ys, y)) = (x.as_chunks::<32>(), y.as_chunks::<32>());
        for (x, y) in xs.iter().zip(ys) {
            for ((l, x), y) in lanes.iter_mut().zip(x).zip(y) {
                *l = x.mul_add(*y, *l);
            }
        }
        reduce(&lanes, |a, b| a + b) + x.iter().zip(y).map(|(x, y)| x * y).sum::<f32>()
    }

    pub fn tanh_all(x: &mut [f32]) {
        for x in x {
            // e^2x の差が消えないように、小さい値は級数で求める
            let e = exp(2.0 * *x);
            let q = *x * *x;
            let small = *x * (1.0 - q * (1.0 / 3.0 - q * (2.0 / 15.0 - q * 17.0 / 315.0)));
            let large = (e - 1.0) / (e + 1.0);
            *x = if x.abs() < 0.1 { small } else { large };
        }
    }
}

#[inline(always)]
pub fn rms_norm_inline(x: &mut [f32], weight: &[f32], eps: f32) {
    let mean = sum(x, |x| x * x) / x.len() as f32;
    let scale = 1.0 / (mean + eps).sqrt();
    for (x, w) in x.iter_mut().zip(weight) {
        *x *= scale * w;
    }
}

/// 値を、4 バイト 1 組の掛け算の入力にする。
#[inline(always)]
pub fn to_words(half: bool, x: &[f32], out: &mut [u32]) {
    if half {
        for (o, x) in out.iter_mut().zip(x.as_chunks::<2>().0) {
            *o = u32::from(bf16(x[0])) | u32::from(bf16(x[1])) << 16;
        }
    } else {
        for (o, x) in out.iter_mut().zip(x) {
            *o = x.to_bits();
        }
    }
}

/// 行と列を入れ替える。8 行離れた 2 行を 1 つずつ交互に並べることを 4 回くり返すと、入れ替わる。
#[inline(always)]
fn transpose(x: &mut [[u32; 16]; 16]) {
    for _ in 0..4 {
        let old = *x;
        for i in 0..8 {
            let (a, b) = (&old[i], &old[i + 8]);
            x[2 * i] = std::array::from_fn(|j| if j % 2 == 0 { a[j / 2] } else { b[j / 2] });
            x[2 * i + 1] = std::array::from_fn(|j| if j % 2 == 0 { a[8 + j / 2] } else { b[8 + j / 2] });
        }
    }
}

/// 絶対値の最大が `most` の値を、-127 から 127 で表すときの目盛り。
#[inline(always)]
pub fn unit(most: f32) -> f32 {
    if most > 0.0 { most / 127.0 } else { 1.0 }
}

#[inline(always)]
fn quantize(x: &[f32], inverse: f32, out: &mut [u8]) {
    for (o, x) in out.iter_mut().zip(x) {
        // SAFETY: inverse は最大の値を 127 にする。NaN になる入力は、読み込みと検査で除いてある
        let q = unsafe { (x * inverse).round_ties_even().to_int_unchecked::<i32>() };
        *o = (q + 128) as u8;
    }
}

/// 周期のある活性化関数 x + sin²(αx) / α の、チャンネルごとの値。
pub struct Snake {
    /// α / π
    pub turn: Vec<f32>,
    /// 1 / α
    pub inverse: Vec<f32>,
}

impl Snake {
    pub fn new(alpha: Vec<f32>, inverse: Vec<f32>) -> Self {
        Snake { turn: alpha.iter().map(|a| a * std::f32::consts::FRAC_1_PI).collect(), inverse }
    }

    pub fn channels(&self) -> usize {
        self.turn.len()
    }
}

#[inline(always)]
fn snake_inline(x: f32, turn: f32, inverse: f32) -> f32 {
    let t = turn * x;
    // sin² の周期は π なので、整数を引いて -1/2 から 1/2 に入れ、sin²(πt) を t² の多項式で求める(誤差は 5e-7 以下)
    let t = t - t.round_ties_even();
    let q = t * t;
    let p = 10.581_456_f32;
    let p = p.mul_add(q, -29.426_361);
    let p = p.mul_add(q, 42.643_444);
    let p = p.mul_add(q, -32.465_14);
    let p = p.mul_add(q, 9.869_525);
    (p * q).mul_add(inverse, x)
}

/// 32 個ずつ並べて求めた最大値。全体の最大は [`largest`] で求める。
pub type Lanes = [f32; PANEL];

/// 行列の掛け算の結果を書く前に、続けてする計算。
#[derive(Clone, Copy)]
pub enum After<'a> {
    Nothing,
    /// 出力と同じ形の値を足す。
    Add(&'a [f32]),
    /// 結果をシグモイドに通した門を、書く場所にある値に掛ける。
    Gate,
    /// 書く場所にある値を SiLU か GELU に通し、結果を掛ける。
    Silu,
    Gelu,
    /// 活性化関数を掛け、行ごとの絶対値の最大を残す。
    Snake(&'a Snake, Shared<'a, Lanes>),
}

/// 掛け算の結果を書く表。
#[derive(Clone, Copy)]
pub struct Table<'a> {
    pub data: Shared<'a, f32>,
    /// 1 行の値の数。
    pub width: usize,
    /// 行列の何番目の出力を、行の先頭に書くか。
    pub from: usize,
}

impl<'a> Table<'a> {
    /// 出力をすべて書く表。
    pub fn all(data: &'a mut [f32], width: usize) -> Self {
        Table { data: Shared::new(data), width, from: 0 }
    }
}

/// 掛け算の結果のうち、`first` 行目からの、`output` 番目から始まる 32 個の出力を書く場所。
pub struct Sink<'a> {
    table: Table<'a>,
    first: usize,
    output: usize,
    after: After<'a>,
}

impl<'a> Sink<'a> {
    /// # Safety
    /// これを使い終わるまで、`table` のこの列と、`after` が書くこの行に、ほかの場所から触れないこと。
    pub unsafe fn new(table: Table<'a>, first: usize, output: usize, after: After<'a>) -> Self {
        Sink { table, first, output, after }
    }

    /// `r` 行目に、`i` 番目が `value(i)` の 32 個を書く。
    #[inline(always)]
    fn write(&self, r: usize, value: impl Fn(usize) -> f32) {
        let Table { data, width, from } = self.table;
        let (row, column) = (self.first + r, self.output - from);
        let at = row * width + column;
        let count = PANEL.min(width - column);
        // SAFETY: new の約束による
        let out = unsafe { data.slice(at, count) };
        match out.as_mut_array() {
            Some(out) => self.finish(row, at, value, out),
            None => {
                // 列が 32 個に足りない
                let mut all = [0.0; PANEL];
                all[..count].copy_from_slice(out);
                self.finish(row, at, value, &mut all);
                out.copy_from_slice(&all[..count]);
            }
        }
    }

    #[inline(always)]
    fn finish(&self, row: usize, at: usize, value: impl Fn(usize) -> f32, out: &mut Lanes) {
        match self.after {
            After::Nothing => {
                for (i, out) in out.iter_mut().enumerate() {
                    *out = value(i);
                }
            }
            After::Add(x) => {
                for ((i, out), x) in out.iter_mut().enumerate().zip(lanes(x, at)) {
                    *out = value(i) + x;
                }
            }
            After::Gate => {
                for (i, out) in out.iter_mut().enumerate() {
                    *out *= sigmoid(value(i));
                }
            }
            After::Silu => {
                for (i, out) in out.iter_mut().enumerate() {
                    *out = silu(*out) * value(i);
                }
            }
            After::Gelu => {
                for (i, out) in out.iter_mut().enumerate() {
                    *out = gelu(*out) * value(i);
                }
            }
            After::Snake(snake, most) => {
                let (turn, inverse) = (lanes(&snake.turn, self.output), lanes(&snake.inverse, self.output));
                // SAFETY: new の約束による
                let most = unsafe { &mut most.slice(row, 1)[0] };
                for i in 0..PANEL {
                    let y = snake_inline(value(i), turn[i], inverse[i]);
                    out[i] = y;
                    most[i] = more(most[i], y.abs());
                }
            }
        }
    }
}

/// `at` から続く 32 個。
#[inline(always)]
pub fn lanes<T>(x: &[T], at: usize) -> &[T; PANEL] {
    x[at..at + PANEL].as_array().expect("32 個ある")
}

#[inline(always)]
fn largest_inline(x: &[f32]) -> f32 {
    let mut lanes = [0f32; 32];
    let (chunks, rest) = x.as_chunks::<32>();
    for c in chunks {
        for (l, x) in lanes.iter_mut().zip(c) {
            *l = more(*l, x.abs());
        }
    }
    rest.iter().fold(reduce(&lanes, more), |m, x| more(m, x.abs()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(got: f32, want: f64, limit: f64) {
        assert!((f64::from(got) - want).abs() <= limit * want.abs().max(1.0), "{got} {want}");
    }

    #[test]
    fn functions_match_the_standard_library() {
        let xs: Vec<f32> = (-2000..2000).map(|i| i as f32 * 0.01).collect();
        let on = |f: fn(&mut [f32])| {
            let mut y = xs.clone();
            f(&mut y);
            y
        };
        let gated: Vec<f32> = xs.iter().map(|x| gelu(*x)).collect();
        for (i, &x) in xs.iter().enumerate() {
            let d = f64::from(x);
            close(exp(x) / d.exp() as f32, 1.0, 3e-7);
            close(on(silu_all)[i], d / (1.0 + (-d).exp()), 5e-7);
            close(on(tanh_all)[i], d.tanh(), 5e-7);
            // 標準ライブラリーに誤差関数はないので、両端と 0 の近くだけ見る
            if d.abs() > 6.0 {
                close(gated[i], d.max(0.0), 1e-6);
            }
        }
        close(gated[2100], 0.841_344_746_068_543, 1e-6);
    }

    #[test]
    fn snake_matches_the_definition() {
        let xs: Vec<f32> = (-500..500).map(|i| i as f32 * 0.037).collect();
        let layer = Snake::new(vec![3.7; xs.len()], vec![1.0 / 3.7; xs.len()]);
        let (mut out, mut most) = (vec![0.0; xs.len()], [0.0]);
        snake(&xs, &layer, &mut out, &mut most);
        assert_eq!(most[0], largest(&out));
        for (x, got) in xs.iter().zip(out) {
            let (x, a) = (f64::from(*x), f64::from(3.7f32));
            close(got, x + (a * x).sin().powi(2) / a, 1e-6);
        }
    }

    #[test]
    fn halves_round_to_even() {
        assert_eq!(bf16(1.0), 0x3f80);
        assert_eq!(bf16(f32::from_bits(0x3f80_8000)), 0x3f80);
        assert_eq!(bf16(f32::from_bits(0x3f81_8000)), 0x3f82);
    }
}
