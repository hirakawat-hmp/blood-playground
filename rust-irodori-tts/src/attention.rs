//! 注意機構。鍵と値を行列の掛け算と同じ並びに詰め直し、同じ計算部分で掛ける。

use std::cell::RefCell;

use crate::buffer::{Buffer, Shared};
use crate::kernels::{Cpu, Format, PANEL, Segment, Session, Sums, cpu};
use crate::linear::{Rows, Weights};
use crate::math::{self, After, Sink, Table, wide};
use crate::pool::Pool;

/// 1 ヘッドの幅。Irodori-TTS の Transformer は、どれも 64。
pub const HEAD: usize = 64;

/// 位置ごとの回転(RoPE)。
pub struct Rope {
    /// 位置ごとの、cos と sin。
    turns: Vec<[[f32; HEAD / 2]; 2]>,
    /// 組にする値。隣どうしか、前半と後半か。
    halves: bool,
    /// 回すヘッドの数。残りのヘッドは位置を見ない。
    heads: usize,
}

impl Rope {
    pub fn new(positions: impl Iterator<Item = usize>, theta: f32, halves: bool, heads: usize) -> Self {
        let angle = |p: usize, j: usize| p as f32 * theta.powf(-2.0 * j as f32 / HEAD as f32);
        let turn = |p: usize| {
            [std::array::from_fn(|j| angle(p, j).cos()), std::array::from_fn(|j| angle(p, j).sin())]
        };
        Rope { turns: positions.map(turn).collect(), halves, heads }
    }

    /// 位置ごとに、cos と sin を 1 つずつ交互に並べた値。
    pub fn values(&self) -> Vec<f32> {
        self.turns.iter().flat_map(|[cos, sin]| cos.iter().zip(sin).flat_map(|(c, s)| [*c, *s])).collect()
    }

    /// `position` 行目の、`head` 番目のヘッドの値を回す。
    #[inline(always)]
    pub fn turn(&self, x: &mut [f32; HEAD], position: usize, head: usize) {
        if head >= self.heads {
            return;
        }
        let [cos, sin] = &self.turns[position];
        let old = *x;
        let (first, second) = if self.halves { (1, HEAD / 2) } else { (2, 1) };
        for j in 0..HEAD / 2 {
            let (a, b) = (old[first * j], old[first * j + second]);
            x[first * j] = a * cos[j] - b * sin[j];
            x[first * j + second] = a * sin[j] + b * cos[j];
        }
    }
}

wide! {
    /// `head` 番目のヘッドの問いか鍵を正規化し、回し、`scale` を掛けて、掛け算の入力にする。
    pub fn ready(
        x: &[f32], head: usize, norm: Option<(&[f32], f32)>, rope: &Rope, scale: f32, half: bool,
        out: &mut [u32],
    ) {
        let words = if half { HEAD / 2 } else { HEAD };
        for (r, (x, out)) in x.as_chunks::<HEAD>().0.iter().zip(out.chunks_exact_mut(words)).enumerate() {
            let mut one = *x;
            if let Some((weight, eps)) = norm {
                // 幅が定数だとわかると、和が 1 つずつの足し算に展開されて遅くなる
                let width = std::hint::black_box(HEAD);
                math::rms_norm_inline(&mut one[..width], &weight[head * HEAD..][..width], eps);
            }
            rope.turn(&mut one, r, head);
            one.iter_mut().for_each(|x| *x *= scale);
            math::to_words(half, &one, out);
        }
    }
}

/// 丸めないときと、AMX がない CPU では、32 ビット小数で計算する。
fn format(exact: bool) -> Format {
    if !exact && cpu() == Cpu::Amx { Format::Bf16 } else { Format::F32 }
}

/// 詰め直した鍵と値。ヘッドごとに分かれ、どちらも 4 バイト 1 組。
pub struct Keys {
    format: Format,
    count: usize,
    /// 鍵 32 個ずつの帯。鍵は掛け算の出力の側になる。
    keys: Buffer<u32>,
    /// `HEAD` を 32 個ずつに分けた帯。鍵の数は掛け算の入力の側になる。
    values: Buffer<u32>,
}

/// `count` 個の鍵か値の、1 ヘッドぶんの大きさ。
fn size(format: Format, count: usize) -> usize {
    count.next_multiple_of(PANEL) * HEAD * format.bytes() / 4
}

/// 1 ヘッドぶんの鍵(4 バイト 1 組にしたもの)と値を詰める。
fn pack(format: Format, k: &[u32], v: &[f32], keys: &mut [u32], values: &mut [u32]) {
    math::pack_columns(k, HEAD * format.bytes() / 4, keys);
    math::pack_values(format == Format::Bf16, v, HEAD, values);
}

impl Keys {
    /// 正規化と回転を済ませた `鍵 × (heads * HEAD)` の鍵と値をつなげて作る。
    pub fn pack(pool: &Pool, exact: bool, heads: usize, parts: &[(&[f32], &[f32])]) -> Self {
        let (width, format) = (heads * HEAD, format(exact));
        let count = parts.iter().map(|(k, _)| k.len() / width).sum();
        let size = size(format, count);
        let mut out =
            Keys { format, count, keys: Buffer::new(heads * size), values: Buffer::new(heads * size) };
        let (keys, values) = (Shared::new(&mut out.keys), Shared::new(&mut out.values));
        pool.each(heads, |h| {
            // SAFETY: ヘッドごとに別の場所を書く
            let (keys, values) = unsafe { (keys.slice(h * size, size), values.slice(h * size, size)) };
            let head = |x: &[f32]| -> Vec<f32> {
                x.chunks_exact(width).flat_map(|x| &x[h * HEAD..][..HEAD]).copied().collect()
            };
            let k: Vec<f32> = parts.iter().flat_map(|(k, _)| head(k)).collect();
            let v: Vec<f32> = parts.iter().flat_map(|(_, v)| head(v)).collect();
            let mut words = vec![0; k.len() * format.bytes() / 4];
            math::to_words(format == Format::Bf16, &k, &mut words);
            pack(format, &words, &v, keys, values);
        });
        out
    }

    fn head(&self, h: usize) -> (&[u32], &[u32]) {
        let size = size(self.format, self.count);
        (&self.keys[h * size..][..size], &self.values[h * size..][..size])
    }
}

/// 注意機構の層。どの行列も、出力は `heads * HEAD` 個。
pub struct Attention<'a> {
    pub heads: usize,
    pub q: &'a Weights,
    pub k: &'a Weights,
    pub v: &'a Weights,
    /// 出力に掛ける門。
    pub gate: Option<&'a Weights>,
    /// ヘッドごとの正規化の重み(q、k)と、割り算で 0 を避ける値。
    pub norms: Option<(&'a [f32], &'a [f32], f32)>,
    pub rope: &'a Rope,
    /// これより遠い行は見ない。
    pub window: usize,
    /// 自分のほかに見る鍵と値。
    pub context: Option<&'a Keys>,
    /// 丸めずに計算する。
    pub exact: bool,
}

#[derive(Default)]
struct Scratch {
    /// 行列を掛けた直後の、1 ヘッドぶんの q、k、v。
    parts: [Buffer<f32>; 3],
    q: Buffer<u32>,
    k: Buffer<u32>,
    keys: Buffer<u32>,
    values: Buffer<u32>,
    scores: Buffer<f32>,
    weights: Buffer<u32>,
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::default();
}

impl Attention<'_> {
    /// `rows` 行の入力 `x` から、`rows × (heads * HEAD)` の出力を作る。
    pub fn run(&self, pool: &Pool, x: &Rows, rows: usize, out: &mut [f32]) {
        let width = self.heads * HEAD;
        assert!(out.len() == rows * width && [self.q, self.k, self.v].iter().all(|w| w.outputs == width));
        let out = Table::all(out, width);
        pool.each(self.heads, |h| {
            SCRATCH.with_borrow_mut(|scratch| {
                // SAFETY: ヘッドごとに別の列を書く
                unsafe { self.head(h, x, rows, scratch, out) }
            });
        });
    }

    /// 1 つのヘッドを、行列の掛け算から出力まで続けて計算する。途中の値はキャッシュに収まる。
    ///
    /// # Safety
    /// `out` のヘッド `h` の列に、ほかのスレッドが触れないこと。
    unsafe fn head(&self, h: usize, x: &Rows, rows: usize, s: &mut Scratch, out: Table) {
        let panels = h * HEAD / PANEL..(h + 1) * HEAD / PANEL;
        for (part, weights) in s.parts.iter_mut().zip([self.q, self.k, self.v]) {
            part.resize(rows * HEAD);
            let part = Table { data: Shared::new(part), width: HEAD, from: h * HEAD };
            // SAFETY: このスレッドだけの場所
            unsafe { weights.apply(x, 0, 0, rows, panels.clone(), After::Nothing, part) };
        }
        let format = format(self.exact);
        let half = format == Format::Bf16;
        let own = rows.next_multiple_of(PANEL);
        let context = self.context.map_or(0, |c| c.count);
        let total = own + context.next_multiple_of(PANEL);
        // 1 行の、4 バイト 1 組にした数
        let (query, weight) = (HEAD * format.bytes() / 4, total * format.bytes() / 4);
        // 入力の側は、AMX が最後の行のあとも読む
        s.q.resize((rows + 15) * query);
        s.k.resize(rows * query);
        s.keys.resize(size(format, rows));
        s.values.resize(size(format, rows));
        s.scores.resize(rows * total);
        s.weights.resize((rows + 15) * weight);

        let [q, k, v] = &s.parts;
        let (q_norm, k_norm) = (self.norms.map(|n| (n.0, n.2)), self.norms.map(|n| (n.1, n.2)));
        // 内積を √HEAD で割る代わりに、先に掛けておく
        ready(q, h, q_norm, self.rope, 1.0 / 8.0, half, &mut s.q);
        ready(k, h, k_norm, self.rope, 1.0, half, &mut s.k);
        pack(format, &s.k, v, &mut s.keys, &mut s.values);

        // 鍵との内積
        let zero = &[0.0; PANEL];
        {
            let mut session = Session::new(format, rows, 16);
            let context_keys = self.context.map(|c| c.head(h).0).unwrap_or_default();
            let panel = PANEL * query;
            let scores = Table::all(&mut s.scores, total);
            for (p, keys) in s.keys.chunks_exact(panel).chain(context_keys.chunks_exact(panel)).enumerate() {
                let one =
                    [Segment { rows: s.q.as_ptr().cast(), weights: keys.as_ptr().cast(), groups: query }];
                let done = |from: usize, sums: &[Sums]| {
                    // SAFETY: このスレッドだけの場所
                    let sink = unsafe { Sink::new(scores, from, p * PANEL, After::Nothing) };
                    math::finish_float(sums, zero, &sink);
                };
                // SAFETY: q は余分な 15 行を持ち、鍵の帯は HEAD 個ぶんある
                unsafe { session.panel(&one, 4 * query, done) };
            }
        }

        // 合計 1 の重みにする。見ない鍵の重みは 0(に近い値)になる
        for (r, scores) in s.scores.chunks_exact_mut(total).enumerate() {
            scores[..r.saturating_sub(self.window)].fill(f32::NEG_INFINITY);
            scores[(r + self.window + 1).min(rows)..own].fill(f32::NEG_INFINITY);
            scores[own + context..].fill(f32::NEG_INFINITY);
            math::softmax(half, scores, &mut s.weights[r * weight..][..weight]);
        }

        // 値を混ぜる
        let mut session = Session::new(format, rows, 16);
        for p in 0..HEAD / PANEL {
            let segment = |from: usize, count: usize, values: &[u32]| Segment {
                rows: s.weights[from * format.bytes() / 4..].as_ptr().cast(),
                weights: values[p * values.len() / (HEAD / PANEL)..].as_ptr().cast(),
                groups: count * format.bytes() / 4,
            };
            let mut segments = [segment(0, own, &s.values); 2];
            if let Some(c) = self.context.filter(|c| c.count > 0) {
                segments[1] = segment(own, total - own, c.head(h).1);
            }
            let done = |from: usize, sums: &[Sums]| {
                // SAFETY: このヘッドの列だけを書く
                let sink = unsafe { Sink::new(out, from, h * HEAD + p * PANEL, After::Nothing) };
                math::finish_float(sums, zero, &sink);
            };
            // SAFETY: weights は余分な 15 行を持ち、値は鍵の数だけある
            unsafe { session.panel(&segments[..1 + usize::from(context > 0)], 4 * weight, done) };
        }
        drop(session);
        if let Some(gate) = self.gate {
            // SAFETY: このヘッドの列だけを書く
            unsafe { gate.apply(x, 0, 0, rows, panels, After::Gate, out) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values(seed: usize, count: usize) -> Vec<f32> {
        (0..count).map(|i| (((i + seed) * 7919) % 1013) as f32 / 506.0 - 1.0).collect()
    }

    /// 定義どおりに計算した結果と比べる。自分だけのときも、ほかの鍵があるときも、窓があるときも。
    #[test]
    fn matches_the_definition() {
        let pool = Pool::new(2);
        let heads = 3;
        let width = heads * HEAD;
        for (rows, context, window) in [(37, 0, 5), (20, 41, 1000), (1, 1, 1000)] {
            let [q, k, v, gate] = [1, 2, 3, 4].map(|s| values(s, rows * width));
            let (ck, cv) = (values(5, context * width), values(6, context * width));
            let rope = Rope::new(0..rows, 10_000.0, false, 2);
            let mut want = vec![0f64; rows * width];
            for h in 0..heads {
                let turned = |x: &[f32], r: usize| {
                    let mut x: [f32; HEAD] = x[r * width + h * HEAD..][..HEAD].try_into().unwrap();
                    rope.turn(&mut x, r, h);
                    x
                };
                for r in 0..rows {
                    let q = turned(&q, r);
                    let score = |k: &[f32]| (q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() / 8.0).exp();
                    let near = (0..rows).filter(|t| t.abs_diff(r) <= window);
                    let own = near.map(|t| (score(&turned(&k, t)), &v[t * width + h * HEAD..][..HEAD]));
                    let other = (0..context).map(|t| {
                        let at = t * width + h * HEAD;
                        (score(&ck[at..][..HEAD]), &cv[at..][..HEAD])
                    });
                    let all: Vec<_> = own.chain(other).collect();
                    let sum: f32 = all.iter().map(|a| a.0).sum();
                    for i in 0..HEAD {
                        let at = r * width + h * HEAD + i;
                        let mixed: f32 = all.iter().map(|(w, v)| w / sum * v[i]).sum();
                        want[at] = f64::from(mixed) / (1.0 + f64::from(-gate[at]).exp());
                    }
                }
            }
            // 入力に q、k、v、門の値を並べ、行列はそれぞれを取り出すだけにする
            let part = |at: usize| {
                Weights::new(&pool, Format::F32, [1, width, 4 * width], None, |_, o, row| {
                    row.fill(0.0);
                    row[at * width + o] = 1.0;
                })
            };
            let [qw, kw, vw, gw] = [0, 1, 2, 3].map(part);
            let mut x = Rows::default();
            x.reset(&qw, rows);
            for r in 0..rows {
                let row: Vec<f32> =
                    [&q, &k, &v, &gate].iter().flat_map(|x| &x[r * width..][..width]).copied().collect();
                // SAFETY: 1 つのスレッドだけで書く
                unsafe { x.writer().put(r, &row) };
            }
            for (exact, limit) in [(true, 1e-5), (false, 6e-3)] {
                let keys = Keys::pack(&pool, exact, heads, &[(&ck, &cv)]);
                let mut out = vec![0.0; rows * width];
                let context = Some(&keys);
                let (q, k, v, gate) = (&qw, &kw, &vw, Some(&gw));
                Attention { heads, q, k, v, norms: None, rope: &rope, gate, window, context, exact }
                    .run(&pool, &x, rows, &mut out);
                for (got, want) in out.iter().zip(&want) {
                    assert!((f64::from(*got) - want).abs() < limit, "{exact} {got} {want}");
                }
            }
        }
    }
}
