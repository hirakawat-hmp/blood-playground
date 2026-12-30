//! 音声と、1 秒 25 フレームの潜在表現を行き来する DACVAE。
//!
//! 復号は、時間が粗い前半を全体でまとめて、細かい後半を短い区間ずつ流しながら計算する。後半は 1 フレームが
//! 数 MB になるので、キャッシュに収まる長さで最後の層まで進める。

use std::cell::RefCell;

use crate::Error;
use crate::buffer::{Buffer, Shared};
use crate::gpu::Gpu;
use crate::gpu::codec as gpu;
use crate::kernels::PANEL;
use crate::linear::{Rows, Weights, apply, multiply};
use crate::load::Loader;
use crate::math::{self, After, Lanes, Snake, Table};
use crate::pool::Pool;

/// 1 フレームのサンプル数。
pub const HOP: usize = 1920;
/// 潜在表現の幅。
pub const LATENT: usize = 32;
/// 残差の層が片側に見る行数の最大(幅 7、間隔 9)。
const REACH: usize = 27;
/// 一度に流す音声の長さ。後半の層の入力が L2 キャッシュに収まる。
const CHUNK: usize = 960;
/// これだけ余分に復号すれば、その前の音声は変わらない。
pub const DECODE_REACH: usize = 8;
/// 符号化の、1 回の長さと、前後に余分に見る長さ。
const ENCODE_FRAMES: usize = 96;
const ENCODE_REACH: usize = 6;

/// 幅 7 の畳み込みと、行ごとの行列を、入力に足す層。
struct Unit {
    channels: usize,
    dilation: usize,
    first: Weights,
    second: Weights,
    snakes: [Snake; 2],
}

/// 細かい時間にする層。続く 2 行から `stride` 行を作る。
struct Up {
    channels: usize,
    out: usize,
    stride: usize,
    snake: Snake,
    weights: Weights,
}

struct Stage {
    up: Up,
    units: Vec<Unit>,
}

/// 音声にするところ。
pub enum Decoder {
    Cpu(CpuDecoder),
    Gpu(gpu::Decoder),
}

pub struct CpuDecoder {
    in_proj: Weights,
    conv_in: Weights,
    stages: Vec<Stage>,
    snake: Snake,
    /// 幅 7 の最後の畳み込み。続く 7 行をつなげて掛ける。
    out: Vec<f32>,
    out_bias: f32,
}

#[derive(Default)]
struct Scratch {
    active: Buffer<f32>,
    most: Vec<f32>,
    rows: Rows,
    lanes: Vec<Lanes>,
    second: Rows,
    flows: Vec<Flow>,
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::default();
}

fn units(l: &Loader, name: &str, channels: usize) -> Result<Vec<Unit>, Error> {
    [1, 3, 9]
        .into_iter()
        .enumerate()
        .map(|(j, dilation)| {
            let name = format!("{name}.res.{j}");
            Ok(Unit {
                channels,
                dilation,
                first: l.convolution(&format!("{name}.conv1"), 7, channels)?,
                second: l.convolution(&format!("{name}.conv2"), 1, channels)?,
                snakes: [
                    l.snake(&format!("{name}.snake1"), channels)?,
                    l.snake(&format!("{name}.snake2"), channels)?,
                ],
            })
        })
        .collect()
}

impl Unit {
    /// 前後に `3 * dilation` 行ずつ余分に付けた `x` から、間の行を計算する。`block` 行ごとに目盛りを決めて丸める。
    fn run(&self, x: &[f32], block: usize, s: &mut Scratch, out: &mut [f32]) {
        let (c, reach) = (self.channels, 3 * self.dilation);
        let n = out.len() / c;
        assert_eq!(x.len(), (n + 2 * reach) * c);
        s.active.resize(x.len());
        s.most.resize(n + 2 * reach, 0.0);
        math::snake(x, &self.snakes[0], &mut s.active, &mut s.most);
        let (blocks, tall) = (n.div_ceil(block), block + 2 * reach);
        s.rows.reset(&self.first, blocks * tall);
        let writer = s.rows.writer();
        for b in 0..blocks {
            let from = b * block;
            let to = (from + tall).min(n + 2 * reach);
            // SAFETY: このスレッドだけの場所
            unsafe {
                writer.put_rows(b * tall, &s.active[from * c..to * c], c, math::largest(&s.most[from..to]))
            };
        }
        s.active.resize(n * c);
        s.lanes.clear();
        s.lanes.resize(n, [0.0; PANEL]);
        let panels = c.div_ceil(PANEL);
        // 区間が多いときは、重みをキャッシュに置いたまま、入力の側を替える
        let step = if blocks == 1 { panels } else { 1 };
        for p in (0..panels).step_by(step) {
            for (b, (y, lanes)) in s.active.chunks_mut(block * c).zip(s.lanes.chunks_mut(block)).enumerate() {
                let after = After::Snake(&self.snakes[1], Shared::new(lanes));
                let (rows, y) = (y.len() / c, Table::all(y, c));
                // SAFETY: このスレッドだけの場所
                unsafe { self.first.apply(&s.rows, b * tall, self.dilation, rows, p..p + step, after, y) };
            }
        }
        s.second.reset(&self.second, n);
        // SAFETY: このスレッドだけの場所
        unsafe { s.second.writer().put_each(0, &s.active, &s.lanes) };
        let after = After::Add(&x[reach * c..][..n * c]);
        // SAFETY: このスレッドだけの場所
        unsafe { self.second.apply(&s.second, 0, 0, n, 0..panels, after, Table::all(out, c)) };
    }
}

/// 時間全体の値。前後に、0 の行を `REACH` 行ずつ持つ。
struct Track {
    channels: usize,
    rows: usize,
    data: Buffer<f32>,
}

impl Track {
    fn new(channels: usize, rows: usize) -> Self {
        Track { channels, rows, data: Buffer::new((rows + 2 * REACH) * channels) }
    }

    /// `from` 行目から `count` 行。0 より前や最後より後ろは 0 の行になる。
    fn rows(&self, from: isize, count: usize) -> &[f32] {
        let from = from.checked_add_unsigned(REACH).expect("行数は小さい").cast_unsigned();
        &self.data[from * self.channels..][..count * self.channels]
    }

    fn clear_ends(&mut self) {
        let (end, inside) = (REACH * self.channels, self.rows * self.channels);
        self.data[..end].fill(0.0);
        self.data[end + inside..].fill(0.0);
    }

    fn body(&mut self) -> &mut [f32] {
        let from = REACH * self.channels;
        &mut self.data[from..][..self.rows * self.channels]
    }

    /// 層を `chunk` 行ずつ、スレッドに分けて計算する。
    fn unit(&mut self, pool: &Pool, unit: &Unit, chunk: usize, block: usize, spare: &mut Track) {
        let (c, reach) = (self.channels, 3 * unit.dilation);
        {
            let out = Shared::new(spare.body());
            pool.ranges(self.rows, chunk, |r| {
                let x = self.rows(r.start.cast_signed() - reach.cast_signed(), r.len() + 2 * reach);
                // SAFETY: 行の範囲ごとに別の場所を書く
                let out = unsafe { out.slice(r.start * c, r.len() * c) };
                SCRATCH.with_borrow_mut(|s| unit.run(x, block, s, out));
            });
        }
        std::mem::swap(&mut self.data, &mut spare.data);
    }

    fn units(&mut self, pool: &Pool, units: &[Unit], chunk: usize, block: usize) {
        let mut spare = Track::new(self.channels, self.rows);
        for unit in units {
            self.unit(pool, unit, chunk, block, &mut spare);
        }
    }

    /// 活性化関数を通した値と、行ごとの絶対値の最大。
    fn activate(&self, pool: &Pool, snake: &Snake) -> (Track, Vec<f32>) {
        let c = self.channels;
        let mut out = Track::new(c, self.rows);
        let mut most = vec![0.0; self.rows + 2 * REACH];
        {
            let (all, most) = (Shared::new(out.body()), Shared::new(&mut most[REACH..]));
            pool.ranges(self.rows, 64, |r| {
                // SAFETY: 行の範囲ごとに別の場所を書く
                let (y, most) =
                    unsafe { (all.slice(r.start * c, r.len() * c), most.slice(r.start, r.len())) };
                math::snake(self.rows(r.start.cast_signed(), r.len()), snake, y, most);
            });
        }
        (out, most)
    }

    /// `step` 行おきに、`offset` 行目から続く `width` 行をつなげて行列を掛ける。
    #[allow(clippy::too_many_arguments)]
    fn convolve(
        &self,
        pool: &Pool,
        most: Option<&[f32]>,
        weights: &Weights,
        [step, width]: [usize; 2],
        offset: isize,
        count: usize,
        out: &mut [f32],
    ) {
        let mut rows = Rows::default();
        rows.reset(weights, count);
        let writer = rows.writer();
        pool.ranges(count, 32, |r| {
            for n in r {
                let from = (n * step).cast_signed() + offset;
                let x = self.rows(from, width);
                // SAFETY: 行ごとに別の場所を書く
                unsafe {
                    match most {
                        None => writer.put(n, x),
                        Some(most) => {
                            let from =
                                from.checked_add_unsigned(REACH).expect("行数は小さい").cast_unsigned();
                            let most = most[from..][..width].iter().fold(0.0, |a: f32, b| a.max(*b));
                            writer.put_within(n, x, most);
                        }
                    }
                }
            }
        });
        multiply(pool, &rows, count, &mut [(weights, out)]);
    }
}

impl Up {
    fn load(l: &Loader, name: &str, [channels, out, stride]: [usize; 3]) -> Result<Self, Error> {
        let (weight, bias) = (format!("{name}.up.weight"), format!("{name}.up.bias"));
        let tensor = l.file.tensor(&weight, &[2 * stride, out, channels])?;
        let bias = l.floats(&bias, &[out])?;
        // 出力 stride 行ぶんを 1 行とみなす。前の行には重みの後半、今の行には前半が掛かる
        let fill = |_: usize, o: usize, row: &mut [f32]| {
            let (before, now) = row.split_at_mut(channels);
            tensor.row(stride * out + o, before);
            tensor.row(o, now);
        };
        let shape = [1, stride * out, 2 * channels];
        let weights = Weights::new(l.pool, l.format(), shape, Some(bias.repeat(stride)), fill);
        Ok(Up { channels, out, stride, snake: l.snake(&format!("{name}.snake"), channels)?, weights })
    }

    fn run(&self, pool: &Pool, x: &Track) -> Track {
        let (active, most) = x.activate(pool, &self.snake);
        let mut out = Track::new(self.out, x.rows * self.stride);
        let from = (REACH - self.stride / 2) * self.out;
        let count = x.rows + 1;
        let body = &mut out.data[from..][..count * self.stride * self.out];
        active.convolve(pool, Some(&most), &self.weights, [1, 2], -1, count, body);
        out.clear_ends();
        out
    }
}

/// 流しながら計算する値の、いま手元にある行。
#[derive(Default)]
struct Flow {
    channels: usize,
    data: Buffer<f32>,
    /// 手元にある最初の行と、次に作る行。
    from: isize,
    to: isize,
}

impl Flow {
    fn start(&mut self, channels: usize, at: isize) {
        (self.channels, self.from, self.to) = (channels, at, at);
    }

    /// `to` 行目の手前までの場所を作る。中身は決まっていないので、呼び出し側がすべて書く。
    fn push(&mut self, to: isize) -> &mut [f32] {
        let old = (self.to - self.from).cast_unsigned() * self.channels;
        self.to = self.to.max(to);
        let new = (self.to - self.from).cast_unsigned() * self.channels;
        self.data.resize(new);
        &mut self.data[old..]
    }

    fn rows(&self, from: isize, to: isize) -> &[f32] {
        let at = |row: isize| (row - self.from).cast_unsigned() * self.channels;
        &self.data[at(from)..at(to)]
    }

    /// `before` より前の行を捨てる。
    fn drop_before(&mut self, before: isize) {
        let before = before.clamp(self.from, self.to);
        let count = (before - self.from).cast_unsigned() * self.channels;
        self.data.copy_within(count.., 0);
        self.from = before;
    }
}

/// 流しながら計算する層。
enum Step<'a> {
    Up(&'a Up),
    Unit(&'a Unit),
}

/// 後半の層のつながり。`steps[k]` は `flows[k - 1]`(0 番目は `input`)を読み、`flows[k]` を作る。
struct Stream<'a> {
    input: &'a Track,
    steps: Vec<Step<'a>>,
    /// 層ごとの、全体の行数。
    totals: Vec<isize>,
}

impl Step<'_> {
    /// 出力の `at` 行目を作るのに要る、最初の入力の行。
    fn first(&self, at: isize) -> isize {
        match self {
            Step::Up(up) => (at + up.half()).div_euclid(up.stride.cast_signed()) - 1,
            Step::Unit(unit) => at - 3 * unit.dilation.cast_signed(),
        }
    }

    /// 作り始める行。細かくする層は、まとめて作る行の先頭に揃える。
    fn align(&self, at: isize) -> isize {
        match self {
            Step::Up(up) => {
                let stride = up.stride.cast_signed();
                (at + up.half()).div_euclid(stride) * stride - up.half()
            }
            Step::Unit(_) => at,
        }
    }
}

impl Up {
    /// 出力の前後を切り落とす行数。
    fn half(&self) -> isize {
        (self.stride / 2).cast_signed()
    }
}

impl<'a> Stream<'a> {
    fn new(input: &'a Track, stages: &'a [Stage]) -> Self {
        let (mut steps, mut totals) = (Vec::new(), Vec::new());
        let mut total = input.rows;
        for stage in stages {
            total *= stage.up.stride;
            steps.push(Step::Up(&stage.up));
            steps.extend(stage.units.iter().map(Step::Unit));
            totals.resize(steps.len(), total.cast_signed());
        }
        Stream { input, steps, totals }
    }

    /// 最後の層を `at` 行目から読めるように、それぞれの層の始まりを決める。
    fn start(&self, at: isize, s: &mut Scratch) {
        s.flows.resize_with(self.steps.len(), Flow::default);
        let mut at = at;
        for (step, flow) in self.steps.iter().zip(&mut s.flows).rev() {
            let channels = match step {
                Step::Up(up) => up.out,
                Step::Unit(unit) => unit.channels,
            };
            at = step.align(at);
            flow.start(channels, at);
            at = step.first(at);
        }
    }

    /// 層 `k` の出力を `to` 行目の手前まで作る。
    fn fill(&self, k: usize, to: isize, s: &mut Scratch) {
        let step = &self.steps[k];
        let total = self.totals[k];
        let mut flow = std::mem::take(&mut s.flows[k]);
        while flow.to < to {
            let (from, c) = (flow.to, flow.channels);
            if from < 0 && matches!(step, Step::Unit(_)) || from >= total {
                // 音声の外は 0
                flow.push(if from < 0 { to.min(0) } else { to }).fill(0.0);
                continue;
            }
            match step {
                Step::Unit(unit) => {
                    let (to, reach) = (to.min(total), 3 * unit.dilation.cast_signed());
                    self.fill(k - 1, to + reach, s);
                    let before = std::mem::take(&mut s.flows[k - 1]);
                    let block = (to - from).cast_unsigned();
                    unit.run(before.rows(from - reach, to + reach), block, s, flow.push(to));
                    s.flows[k - 1] = before;
                    s.flows[k - 1].drop_before(to - reach);
                }
                Step::Up(up) => {
                    let stride = up.stride.cast_signed();
                    let first = (from + up.half()) / stride;
                    let last = (to + up.half() + stride - 1).div_euclid(stride);
                    let count = (last - first).cast_unsigned();
                    if k > 0 {
                        self.fill(k - 1, last, s);
                    }
                    let before = (k > 0).then(|| std::mem::take(&mut s.flows[k - 1]));
                    let x = match &before {
                        None => self.input.rows(first - 1, count + 1),
                        Some(flow) => flow.rows(first - 1, last),
                    };
                    up.chunk(x, s, flow.push(last * stride - up.half()));
                    if let Some(before) = before {
                        s.flows[k - 1] = before;
                        s.flows[k - 1].drop_before(last - 1);
                    }
                    let (start, end) = (flow.from, flow.to);
                    let row = |r: isize| (r.clamp(start, end) - start).cast_unsigned() * c;
                    flow.data[..row(0)].fill(0.0);
                    flow.data[row(total)..].fill(0.0);
                }
            }
        }
        s.flows[k] = flow;
    }
}

impl Up {
    /// 1 行前から始まる `x` を、1 つのスレッドで細かくする。
    fn chunk(&self, x: &[f32], s: &mut Scratch, out: &mut [f32]) {
        let c = self.channels;
        let count = x.len() / c - 1;
        s.active.resize(x.len());
        s.most.resize(count + 1, 0.0);
        math::snake(x, &self.snake, &mut s.active, &mut s.most);
        s.rows.reset(&self.weights, count);
        let writer = s.rows.writer();
        for n in 0..count {
            let most = s.most[n].max(s.most[n + 1]);
            // SAFETY: このスレッドだけの場所
            unsafe { writer.put_within(n, &s.active[n * c..][..2 * c], most) };
        }
        let (panels, out) = (self.weights.outputs.div_ceil(PANEL), Table::all(out, self.weights.outputs));
        // SAFETY: このスレッドだけの場所
        unsafe { self.weights.apply(&s.rows, 0, 0, count, 0..panels, After::Nothing, out) };
    }
}

impl Decoder {
    /// `gpu` があれば、そこで計算する。
    pub fn load(l: &Loader, gpu: Option<&Gpu>) -> Result<Self, Error> {
        const RATES: [usize; 4] = [12, 10, 8, 2];
        let rates = l.file.numbers("irodori-tts.codec.decoder_rates")?;
        if rates != RATES.map(|r| r as f64) || l.file.size("irodori-tts.codec.hop_length")? != HOP {
            return Err(Error::Model("対応していない形の音声の復号器です".into()));
        }
        Ok(match gpu {
            Some(gpu) => Decoder::Gpu(gpu::Decoder::load(l, gpu, &RATES)?),
            None => Decoder::Cpu(CpuDecoder::load(l, &RATES)?),
        })
    }

    /// 潜在表現(`フレーム × LATENT`)の `from` から `to` フレームまでを、48 kHz の音声にする。
    pub fn run(
        &self,
        pool: &Pool,
        gpu: Option<&Gpu>,
        latent: &[f32],
        from: usize,
        to: usize,
    ) -> Result<Vec<f32>, Error> {
        match (self, gpu) {
            (Decoder::Cpu(own), _) => Ok(own.run(pool, latent, from, to)),
            (Decoder::Gpu(own), Some(gpu)) => own.run(gpu, latent, from, to),
            (Decoder::Gpu(_), None) => unreachable!("GPU で読み込んだものは、GPU で動かす"),
        }
    }
}

impl CpuDecoder {
    fn load(l: &Loader, rates: &[usize]) -> Result<Self, Error> {
        let mut channels = 1536;
        let mut stages = Vec::new();
        for (b, rate) in rates.iter().enumerate() {
            let name = format!("codec.dec.blk.{b}");
            stages.push(Stage {
                up: Up::load(l, &name, [channels, channels / 2, *rate])?,
                units: units(l, &name, channels / 2)?,
            });
            channels /= 2;
        }
        Ok(CpuDecoder {
            in_proj: l.exact().wide_convolution("codec.dec.in_proj", 1, LATENT, 1024)?,
            conv_in: l.wide_convolution("codec.dec.conv_in", 7, 1024, 1536)?,
            stages,
            snake: l.snake("codec.dec.out_snake", channels)?,
            out: l.floats("codec.dec.conv_out.weight", &[7, 1, channels])?,
            out_bias: l.floats("codec.dec.conv_out.bias", &[1])?[0],
        })
    }

    fn run(&self, pool: &Pool, latent: &[f32], from: usize, to: usize) -> Vec<f32> {
        // 前後の、音声に影響するところだけを計算する
        let first = from.saturating_sub(DECODE_REACH);
        let last = (to + DECODE_REACH).min(latent.len() / LATENT);
        let latent = &latent[first * LATENT..last * LATENT];
        let (from, to) = (from - first, to - first);
        let frames = last - first;

        let mut x = Track::new(1024, frames);
        x.body().copy_from_slice(&apply(pool, &self.in_proj, latent));
        let mut y = Track::new(1536, frames);
        x.convolve(pool, None, &self.conv_in, [1, 7], -3, frames, y.body());
        let (coarse, fine) = self.stages.split_at(2);
        for (stage, (chunk, block)) in coarse.iter().zip([(128, 32), (256, 64)]) {
            y = stage.up.run(pool, &y);
            y.units(pool, &stage.units, chunk, block);
        }

        let stream = Stream::new(&y, fine);
        let mut audio = vec![0.0; (to - from) * HOP];
        // 区間の始めは余分な計算が要るので、細かく分けすぎない
        let size = (to - from).div_ceil(4 * pool.threads()).max(3) * HOP;
        {
            let audio = Shared::new(&mut audio);
            let all = (to - from) * HOP;
            pool.ranges(all, size, |r| {
                // SAFETY: 区間ごとに別の場所を書く
                let out = unsafe { audio.slice(r.start, r.len()) };
                SCRATCH.with_borrow_mut(|s| self.finish(&stream, from * HOP + r.start, s, out));
            });
        }
        audio
    }

    /// 後半の層を流して、`at` サンプル目から `out` を埋める。
    fn finish(&self, stream: &Stream, at: usize, s: &mut Scratch, out: &mut [f32]) {
        const SIDE: isize = 3;
        let c = self.snake.channels();
        let last = stream.steps.len() - 1;
        stream.start(at.cast_signed() - SIDE, s);
        for (i, out) in out.chunks_mut(CHUNK).enumerate() {
            let from = (at + i * CHUNK).cast_signed();
            let to = from + out.len().cast_signed();
            stream.fill(last, to + SIDE, s);
            let x = s.flows[last].rows(from - SIDE, to + SIDE);
            s.active.resize(x.len());
            s.most.resize(x.len() / c, 0.0);
            math::snake(x, &self.snake, &mut s.active, &mut s.most);
            for (t, o) in out.iter_mut().enumerate() {
                *o = self.out_bias + math::dot(&s.active[t * c..][..7 * c], &self.out);
            }
            math::tanh_all(out);
            s.flows[last].drop_before(to - SIDE);
        }
    }
}

/// 粗い時間にする層。`stride` 行おきに、続く `2 * stride` 行から 1 行を作る。
struct Down {
    stride: usize,
    snake: Snake,
    weights: Weights,
}

/// 音声を潜在表現にするところ。
pub enum Encoder {
    Cpu(Box<CpuEncoder>),
    Gpu(gpu::Encoder),
}

pub struct CpuEncoder {
    conv_in: Weights,
    stages: Vec<(Vec<Unit>, Down)>,
    snake: Snake,
    conv_out: Weights,
    mean: Weights,
}

impl Encoder {
    /// `gpu` があれば、そこで計算する。
    pub fn load(l: &Loader, gpu: Option<&Gpu>) -> Result<Self, Error> {
        const RATES: [usize; 4] = [2, 8, 10, 12];
        if l.file.numbers("irodori-tts.codec.encoder_rates")? != RATES.map(|r| r as f64) {
            return Err(Error::Model("対応していない形の音声の符号化器です".into()));
        }
        Ok(match gpu {
            Some(gpu) => Encoder::Gpu(gpu::Encoder::load(l, gpu, &RATES)?),
            None => Encoder::Cpu(Box::new(CpuEncoder::load(l, &RATES)?)),
        })
    }

    /// 48 kHz の音声を潜在表現にする。半端な長さは、終わりを折り返して 1 フレームにする。
    pub fn run(&self, pool: &Pool, gpu: Option<&Gpu>, audio: &[f32]) -> Result<Vec<f32>, Error> {
        let missing = audio.len().next_multiple_of(HOP) - audio.len();
        if audio.is_empty() || missing >= audio.len() {
            return Err(Error::Input("参照の音声が短すぎます".into()));
        }
        let mut audio = audio.to_vec();
        let last = audio.len() - 1;
        audio.extend_from_within(last - missing..last);
        audio[last + 1..].reverse();
        let frames = audio.len() / HOP;
        let mut out = Vec::with_capacity(frames * LATENT);
        for from in (0..frames).step_by(ENCODE_FRAMES) {
            let to = (from + ENCODE_FRAMES).min(frames);
            let (first, last) = (from.saturating_sub(ENCODE_REACH), (to + ENCODE_REACH).min(frames));
            let audio = &audio[first * HOP..last * HOP];
            let latent = match (self, gpu) {
                (Encoder::Cpu(own), _) => own.window(pool, audio),
                (Encoder::Gpu(own), Some(gpu)) => own.window(gpu, audio)?,
                (Encoder::Gpu(_), None) => unreachable!("GPU で読み込んだものは、GPU で動かす"),
            };
            out.extend_from_slice(&latent[(from - first) * LATENT..(to - first) * LATENT]);
        }
        Ok(out)
    }
}

impl CpuEncoder {
    fn load(l: &Loader, rates: &[usize]) -> Result<Self, Error> {
        let mut channels = 64;
        let mut stages = Vec::new();
        for (b, rate) in rates.iter().enumerate() {
            let (name, stride, out) = (format!("codec.enc.blk.{b}"), *rate, 2 * channels);
            let inputs = stride * channels;
            let half = |part: &str| l.file.tensor(&format!("{name}.down.{part}"), &[out, inputs]);
            let (first, second) = (half("first")?, half("second")?);
            let fill = |_: usize, o: usize, row: &mut [f32]| {
                let (a, b) = row.split_at_mut(inputs);
                first.row(o, a);
                second.row(o, b);
            };
            let bias = l.floats(&format!("{name}.down.bias"), &[out])?;
            let weights = Weights::new(l.pool, l.format(), [1, out, 2 * inputs], Some(bias), fill);
            let snake = l.snake(&format!("{name}.snake"), channels)?;
            // 波形に近い最初の段を 8 ビットに丸めると、声がずれて、その声で読む音声が 3% ほど短くなる
            let precise = if b == 0 { l.exact() } else { *l };
            stages.push((units(&precise, &name, channels)?, Down { stride, snake, weights }));
            channels = out;
        }
        Ok(CpuEncoder {
            conv_in: l.exact().wide_convolution("codec.enc.conv_in", 7, 1, 64)?,
            stages,
            snake: l.snake("codec.enc.snake", channels)?,
            conv_out: l.wide_convolution("codec.enc.conv_out", 3, channels, 1024)?,
            mean: l.exact().linear("codec.bottleneck.mean", 1024, LATENT)?,
        })
    }

    fn window(&self, pool: &Pool, audio: &[f32]) -> Vec<f32> {
        let mut x = Track::new(1, audio.len());
        x.body().copy_from_slice(audio);
        let mut y = Track::new(64, audio.len());
        x.convolve(pool, None, &self.conv_in, [1, 7], -3, audio.len(), y.body());
        for (units, down) in &self.stages {
            y.units(pool, units, CHUNK, 64);
            let (active, most) = y.activate(pool, &down.snake);
            let (rows, stride) = (y.rows / down.stride, down.stride);
            y = Track::new(down.weights.outputs, rows);
            let offset = -(stride / 2).cast_signed();
            active.convolve(pool, Some(&most), &down.weights, [stride, 2 * stride], offset, rows, y.body());
        }
        let (active, most) = y.activate(pool, &self.snake);
        let mut out = vec![0.0; y.rows * 1024];
        active.convolve(pool, Some(&most), &self.conv_out, [1, 3], -1, y.rows, &mut out);
        apply(pool, &self.mean, &out)
    }
}
