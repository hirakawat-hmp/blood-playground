//! 音声と潜在表現の変換を GPU で計算する。層の並びは CPU 版の `codec` と同じ。

use wgpu::Buffer;

use super::{After, Gpu, Matrix, SNAKE, Tape, Walk};
use crate::Error;
use crate::codec::{DECODE_REACH, HOP, LATENT};
use crate::load::Loader;

/// 値の前後に置く、0 の行の数。残差の層は、片側に 27 行まで見る。
const PAD: usize = 32;
/// 1 回に復号するフレーム。長いほど余分な計算が減り、メモリが増える。
const FRAMES: usize = 112;

struct Unit {
    dilation: usize,
    first: Matrix,
    second: Matrix,
    snakes: [[Buffer; 2]; 2],
}

/// 時間を細かくするか、粗くする層。
struct Change {
    stride: usize,
    snake: [Buffer; 2],
    matrix: Matrix,
}

pub struct Decoder {
    in_proj: Matrix,
    conv_in: Matrix,
    stages: Vec<(Change, Vec<Unit>)>,
    snake: [Buffer; 2],
    /// 最後の畳み込みの重みと、足す値。
    out: Buffer,
    bias: f32,
}

pub struct Encoder {
    /// 最初の畳み込みの重みと、足す値。
    conv_in: [Buffer; 2],
    stages: Vec<(Vec<Unit>, Change)>,
    snake: [Buffer; 2],
    conv_out: Matrix,
    mean: Matrix,
}

fn convolution(l: &Loader, gpu: &Gpu, name: &str, shape: [usize; 3]) -> Result<Matrix, Error> {
    let bias = l.floats(&format!("{name}.bias"), &[shape[1]])?;
    let tensor = l.file.tensor(&format!("{name}.weight"), &shape)?;
    Ok(Matrix::new(gpu, shape, Some(&bias), |t, o, row| tensor.row(t * shape[1] + o, row)))
}

fn units(l: &Loader, gpu: &Gpu, name: &str, channels: usize) -> Result<Vec<Unit>, Error> {
    let unit = |(j, dilation)| {
        let name = format!("{name}.res.{j}");
        let snake = |which: &str| Ok::<_, Error>(gpu.snake(&l.snake(&format!("{name}.{which}"), channels)?));
        Ok(Unit {
            dilation,
            first: convolution(l, gpu, &format!("{name}.conv1"), [7, channels, channels])?,
            second: convolution(l, gpu, &format!("{name}.conv2"), [1, channels, channels])?,
            snakes: [snake("snake1")?, snake("snake2")?],
        })
    };
    [1, 3, 9].into_iter().enumerate().map(unit).collect()
}

/// 時間全体の値。
struct Track {
    channels: usize,
    rows: usize,
    data: Buffer,
}

impl Track {
    fn new(gpu: &Gpu, channels: usize, rows: usize) -> Self {
        Track { channels, rows, data: gpu.empty((rows + 2 * PAD) * channels) }
    }

    fn activate(&self, tape: &mut Tape, snake: &[Buffer; 2], out: &Track) {
        let n = self.channels / 4;
        let params = [self.rows, n, PAD].map(|x| x as u32);
        let shader = format!("{ACTIVATE}{SNAKE}");
        let buffers = [&self.data, &snake[0], &snake[1], &out.data];
        tape.run(&shader, &params, &buffers, [n.div_ceil(8), self.rows.div_ceil(8)]);
    }

    fn units(&mut self, gpu: &Gpu, tape: &mut Tape, units: &[Unit]) {
        let [active, middle, mut spare] = [(); 3].map(|()| Track::new(gpu, self.channels, self.rows));
        let to = PAD * self.channels;
        for unit in units {
            self.activate(tape, &unit.snakes[0], &active);
            let from = PAD - 3 * unit.dilation;
            let walk = Walk { from, to, dilation: unit.dilation, ..Walk::all(self.rows) };
            unit.first.run(tape, &active.data, walk, &After::Snake(&unit.snakes[1]), &middle.data);
            let walk = Walk { from: PAD, to, ..Walk::all(self.rows) };
            unit.second.run(tape, &middle.data, walk, &After::Add(&self.data), &spare.data);
            std::mem::swap(self, &mut spare);
        }
    }

    fn finer(&self, gpu: &Gpu, tape: &mut Tape, up: &Change) -> Track {
        let active = Track::new(gpu, self.channels, self.rows);
        self.activate(tape, &up.snake, &active);
        let channels = up.matrix.outputs / up.stride;
        let out = Track::new(gpu, channels, self.rows * up.stride);
        let walk = Walk { from: PAD - 1, to: (PAD - up.stride / 2) * channels, ..Walk::all(self.rows + 1) };
        up.matrix.run(tape, &active.data, walk, &After::Nothing, &out.data);
        // 音声の外にはみ出した行を 0 に戻す
        tape.clear(&out.data, 0, PAD * channels);
        tape.clear(&out.data, (PAD + out.rows) * channels, PAD * channels);
        out
    }

    fn coarser(&self, gpu: &Gpu, tape: &mut Tape, down: &Change) -> Track {
        let active = Track::new(gpu, self.channels, self.rows);
        self.activate(tape, &down.snake, &active);
        let out = Track::new(gpu, down.matrix.outputs, self.rows / down.stride);
        let walk = Walk {
            from: PAD - down.stride / 2,
            to: PAD * out.channels,
            step: down.stride,
            ..Walk::all(out.rows)
        };
        down.matrix.run(tape, &active.data, walk, &After::Nothing, &out.data);
        out
    }
}

impl Decoder {
    pub fn load(l: &Loader, gpu: &Gpu, rates: &[usize]) -> Result<Self, Error> {
        let mut channels = 1536;
        let mut stages = Vec::new();
        for (b, &stride) in rates.iter().enumerate() {
            let (name, out) = (format!("codec.dec.blk.{b}"), channels / 2);
            let tensor = l.file.tensor(&format!("{name}.up.weight"), &[2 * stride, out, channels])?;
            let bias = l.floats(&format!("{name}.up.bias"), &[out])?.repeat(stride);
            // 出力 stride 行ぶんを 1 行とみなす。前の行には重みの後半、今の行には前半が掛かる
            let fill = |t: usize, o: usize, row: &mut [f32]| tensor.row((1 - t) * stride * out + o, row);
            let matrix = Matrix::new(gpu, [2, stride * out, channels], Some(&bias), fill);
            let snake = gpu.snake(&l.snake(&format!("{name}.snake"), channels)?);
            stages.push((Change { stride, snake, matrix }, units(l, gpu, &name, out)?));
            channels = out;
        }
        Ok(Decoder {
            in_proj: convolution(l, gpu, "codec.dec.in_proj", [1, 1024, LATENT])?,
            conv_in: convolution(l, gpu, "codec.dec.conv_in", [7, 1536, 1024])?,
            stages,
            snake: gpu.snake(&l.snake("codec.dec.out_snake", channels)?),
            out: gpu.upload(&l.floats("codec.dec.conv_out.weight", &[7, 1, channels])?),
            bias: l.floats("codec.dec.conv_out.bias", &[1])?[0],
        })
    }

    /// 潜在表現の `from` から `to` フレームまでを、48 kHz の音声にする。
    pub fn run(&self, gpu: &Gpu, latent: &[f32], from: usize, to: usize) -> Result<Vec<f32>, Error> {
        let mut audio = Vec::with_capacity((to - from) * HOP);
        for from in (from..to).step_by(FRAMES) {
            let to = to.min(from + FRAMES);
            // 前後の、音声に影響するところも計算する
            let first = from.saturating_sub(DECODE_REACH);
            let last = (to + DECODE_REACH).min(latent.len() / LATENT);
            let latent = &latent[first * LATENT..last * LATENT];
            audio.extend(self.window(gpu, latent, (from - first) * HOP, (to - from) * HOP)?);
        }
        Ok(audio)
    }

    fn window(&self, gpu: &Gpu, latent: &[f32], from: usize, count: usize) -> Result<Vec<f32>, Error> {
        let frames = latent.len() / LATENT;
        let mut tape = gpu.tape();
        let x = Track::new(gpu, 1024, frames);
        let walk = Walk { to: PAD * 1024, ..Walk::all(frames) };
        self.in_proj.run(&mut tape, &gpu.upload(latent), walk, &After::Nothing, &x.data);
        let mut y = Track::new(gpu, 1536, frames);
        let walk = Walk { from: PAD - 3, to: PAD * 1536, ..Walk::all(frames) };
        self.conv_in.run(&mut tape, &x.data, walk, &After::Nothing, &y.data);
        for (up, units) in &self.stages {
            y = y.finer(gpu, &mut tape, up);
            y.units(gpu, &mut tape, units);
        }
        let active = Track::new(gpu, y.channels, y.rows);
        y.activate(&mut tape, &self.snake, &active);
        let audio = gpu.empty(y.rows);
        let params = [y.rows as u32, y.channels as u32 / 4, PAD as u32 - 3, self.bias.to_bits()];
        tape.run(LAST, &params, &[&active.data, &self.out, &audio], [y.rows.div_ceil(64), 1]);
        tape.read(&audio, from, count)
    }
}

impl Encoder {
    pub fn load(l: &Loader, gpu: &Gpu, rates: &[usize]) -> Result<Self, Error> {
        let mut channels = 64;
        let mut stages = Vec::new();
        for (b, &stride) in rates.iter().enumerate() {
            let (name, out) = (format!("codec.enc.blk.{b}"), 2 * channels);
            let half = |part: &str| l.file.tensor(&format!("{name}.down.{part}"), &[out, stride * channels]);
            let halves = [half("first")?, half("second")?];
            let fill = |t: usize, o: usize, row: &mut [f32]| {
                let mut wide = vec![0.0; stride * channels];
                halves[t / stride].row(o, &mut wide);
                row.copy_from_slice(&wide[t % stride * channels..][..channels]);
            };
            let bias = l.floats(&format!("{name}.down.bias"), &[out])?;
            let matrix = Matrix::new(gpu, [2 * stride, out, channels], Some(&bias), fill);
            let snake = gpu.snake(&l.snake(&format!("{name}.snake"), channels)?);
            stages.push((units(l, gpu, &name, channels)?, Change { stride, snake, matrix }));
            channels = out;
        }
        let mean = "codec.bottleneck.mean";
        let tensor = l.file.tensor(&format!("{mean}.weight"), &[LATENT, 1024])?;
        let bias = l.floats(&format!("{mean}.bias"), &[LATENT])?;
        Ok(Encoder {
            conv_in: [
                gpu.upload(&l.floats("codec.enc.conv_in.weight", &[7, 64, 1])?),
                gpu.upload(&l.floats("codec.enc.conv_in.bias", &[64])?),
            ],
            stages,
            snake: gpu.snake(&l.snake("codec.enc.snake", channels)?),
            conv_out: convolution(l, gpu, "codec.enc.conv_out", [3, 1024, channels])?,
            mean: Matrix::new(gpu, [1, LATENT, 1024], Some(&bias), |_, o, row| tensor.row(o, row)),
        })
    }

    /// 長さが `HOP` の倍数の音声を、潜在表現にする。
    pub fn window(&self, gpu: &Gpu, audio: &[f32]) -> Result<Vec<f32>, Error> {
        let mut tape = gpu.tape();
        let mut y = Track::new(gpu, 64, audio.len());
        let mut padded = vec![0.0; 3];
        padded.extend_from_slice(audio);
        padded.extend([0.0; 3]);
        let params = [audio.len(), PAD].map(|x| x as u32);
        let buffers = [&gpu.upload(&padded), &self.conv_in[0], &self.conv_in[1], &y.data];
        tape.run(FIRST, &params, &buffers, [2, audio.len().div_ceil(8)]);
        for (units, down) in &self.stages {
            y.units(gpu, &mut tape, units);
            y = y.coarser(gpu, &mut tape, down);
        }
        let active = Track::new(gpu, y.channels, y.rows);
        y.activate(&mut tape, &self.snake, &active);
        let [wide, out] = [1024, LATENT].map(|width| gpu.empty(y.rows * width));
        let walk = Walk { from: PAD - 1, ..Walk::all(y.rows) };
        self.conv_out.run(&mut tape, &active.data, walk, &After::Nothing, &wide);
        self.mean.run(&mut tape, &wide, Walk::all(y.rows), &After::Nothing, &out);
        tape.read(&out, 0, y.rows * LATENT)
    }
}

const ACTIVATE: &str = "
struct P { rows: u32, n: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> turn: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> inverse: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> y: array<vec4<f32>>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
if (id.x >= p.n || id.y >= p.rows) { return; }
let at = (p.pad + id.y) * p.n + id.x;
y[at] = snake(x[at], turn[id.x], inverse[id.x]);
}";

/// 音声(1 列)から 64 列を作る、幅 7 の畳み込み。
const FIRST: &str = "
struct P { rows: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> bias: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> y: array<vec4<f32>>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
if (id.y >= p.rows) { return; }
var c = bias[id.x];
for (var t = 0u; t < 7u; t++) { c += w[t * 16u + id.x] * x[id.y + t]; }
y[(p.pad + id.y) * 16u + id.x] = c;
}";

/// 音声 1 サンプルを作る、幅 7 の畳み込み。
const LAST: &str = "
struct P { rows: u32, n: u32, start: u32, bias: f32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
if (id.x >= p.rows) { return; }
var c = p.bias; let base = (p.start + id.x) * p.n;
for (var i = 0u; i < 7u * p.n; i++) { c += dot(w[i], x[base + i]); }
y[id.x] = tanh(c);
}";
