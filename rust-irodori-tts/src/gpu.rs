//! wgpu で GPU を使う計算。時間のかかる本体(DiT)と、波形の変換だけを受け持つ。
//!
//! 重みは 16 ビット小数で GPU に置き、計算は 32 ビット小数でする。特別な機能は使わないので、Metal、Vulkan、
//! DirectX 12 のどれでも動く。

pub mod codec;
pub mod dit;

use std::collections::HashMap;
use std::sync::Mutex;

use wgpu::util::DeviceExt;
use wgpu::{Buffer, BufferUsages};

use crate::Error;
use crate::math::Snake;

/// 行列の掛け算で、1 つの計算単位が受け持つ行と出力の数。
const TILE: [usize; 2] = [4, 8];

pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    /// 使う GPU の名前。
    pub name: String,
    /// 計算の内容ごとに、一度だけコンパイルする。
    pipelines: Mutex<HashMap<String, wgpu::ComputePipeline>>,
}

fn failed(what: &str) -> impl Fn(&dyn std::fmt::Display) -> Error {
    move |why| Error::Gpu(format!("{what}: {why}"))
}

fn bytes(x: &[f32]) -> Vec<u8> {
    x.iter().flat_map(|x| x.to_le_bytes()).collect()
}

impl Gpu {
    pub fn open() -> Result<Self, Error> {
        let instance = wgpu::Instance::default();
        let options = wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        };
        let adapter = pollster::block_on(instance.request_adapter(&options))
            .map_err(|e| failed("使える GPU がありません")(&e))?;
        let info = adapter.get_info();
        let descriptor =
            wgpu::DeviceDescriptor { required_limits: adapter.limits(), ..wgpu::DeviceDescriptor::default() };
        let (device, queue) = pollster::block_on(adapter.request_device(&descriptor))
            .map_err(|e| failed("GPU を開けません")(&e))?;
        let name = format!("{}、{:?}", info.name, info.backend);
        Ok(Gpu { device, queue, name, pipelines: Mutex::default() })
    }

    /// 中身を決めて作る。
    fn upload(&self, x: &[f32]) -> Buffer {
        self.filled(&bytes(x), BufferUsages::STORAGE)
    }

    fn filled(&self, contents: &[u8], usage: BufferUsages) -> Buffer {
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents, usage })
    }

    /// 32 ビット小数 `count` 個の場所。中身は 0。
    fn empty(&self, count: usize) -> Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 4 * count as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn snake(&self, snake: &Snake) -> [Buffer; 2] {
        [self.upload(&snake.turn), self.upload(&snake.inverse)]
    }

    fn tape(&self) -> Tape<'_> {
        Tape { gpu: self, encoder: self.device.create_command_encoder(&Default::default()), pass: None }
    }
}

/// GPU にさせる計算の列。
struct Tape<'a> {
    gpu: &'a Gpu,
    encoder: wgpu::CommandEncoder,
    pass: Option<wgpu::ComputePass<'static>>,
}

impl Tape<'_> {
    /// `shader` を `groups` 個の組で動かす。0 番に `params`、1 番から `buffers` を渡す。
    fn run(&mut self, shader: &str, params: &[u32], buffers: &[&Buffer], groups: [usize; 2]) {
        let device = &self.gpu.device;
        let mut pipelines = self.gpu.pipelines.lock().expect("ほかのスレッドは失敗していない");
        let pipeline = pipelines.entry(shader.to_owned()).or_insert_with(|| {
            let source = wgpu::ShaderSource::Wgsl(shader.into());
            let source = wgpu::ShaderModuleDescriptor { label: None, source };
            // SAFETY: どの計算も、渡した場所の中だけを読み書きし、決まった回数で終わる
            let module = unsafe {
                device.create_shader_module_trusted(source, wgpu::ShaderRuntimeChecks::unchecked())
            };
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None,
                layout: None,
                module: &module,
                entry_point: None,
                compilation_options: Default::default(),
                cache: None,
            })
        });
        let mut params: Vec<u8> = params.iter().flat_map(|x| x.to_le_bytes()).collect();
        params.resize(params.len().next_multiple_of(16), 0);
        let params = self.gpu.filled(&params, BufferUsages::UNIFORM);
        let entries: Vec<_> = std::iter::once(&params)
            .chain(buffers.iter().copied())
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() })
            .collect();
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let pass = self
            .pass
            .get_or_insert_with(|| self.encoder.begin_compute_pass(&Default::default()).forget_lifetime());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(groups[0] as u32, groups[1] as u32, 1);
    }

    /// 値 `from` 個目から `count` 個を 0 にする。
    fn clear(&mut self, buffer: &Buffer, from: usize, count: usize) {
        self.pass = None;
        self.encoder.clear_buffer(buffer, 4 * from as u64, Some(4 * count as u64));
    }

    /// 終わるまで待って、`buffer` の `from` 個目から `count` 個を読む。
    fn read(mut self, buffer: &Buffer, from: usize, count: usize) -> Result<Vec<f32>, Error> {
        self.pass = None;
        let gpu = self.gpu;
        let size = 4 * count as u64;
        let back = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.encoder.copy_buffer_to_buffer(buffer, 4 * from as u64, &back, 0, size);
        gpu.queue.submit([self.encoder.finish()]);
        let (sender, receiver) = std::sync::mpsc::channel();
        // 受け取る側は、下で必ず待っている
        back.slice(..).map_async(wgpu::MapMode::Read, move |result| drop(sender.send(result)));
        let what = "GPU の計算に失敗しました";
        gpu.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| failed(what)(&e))?;
        receiver.recv().map_err(|e| failed(what)(&e))?.map_err(|e| failed(what)(&e))?;
        let data = back.slice(..).get_mapped_range().map_err(|e| failed(what)(&e))?;
        Ok(data.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
    }
}

/// 16 ビット小数にする。いちばん近い値、同じ近さなら偶数の側。
fn half(x: f32) -> u16 {
    let sign = (x.to_bits() >> 16 & 0x8000) as u16;
    let x = x.abs();
    // 2^-14 より小さい値は、2^-24 の何倍かで表す
    if x < 6.103_515_6e-5 {
        return sign | (x * 16_777_216.0).round_ties_even() as u16;
    }
    let bits = x.to_bits() - (112 << 23);
    let kept = bits >> 13;
    let rest = bits & 0x1fff;
    let up = rest > 0x1000 || rest == 0x1000 && kept & 1 == 1;
    sign | (kept + u32::from(up)).min(0x7c00) as u16
}

/// GPU に置いた行列。畳み込みは、ずらした行ごとの行列(`taps` 枚)にする。
struct Matrix {
    weights: Buffer,
    bias: Option<Buffer>,
    taps: usize,
    outputs: usize,
    inputs: usize,
}

/// 掛け算の結果に、続けてする計算。
enum After<'a> {
    Nothing,
    Snake(&'a [Buffer; 2]),
    /// 同じ形の値の、同じ行を足す。
    Add(&'a Buffer),
}

/// 掛け算で読み書きする行。
#[derive(Clone, Copy)]
struct Walk {
    rows: usize,
    /// 出力 1 行ごとに進む入力の行と、`taps` ごとに進む行。
    step: usize,
    dilation: usize,
    /// 最初に読む行。
    from: usize,
    /// 最初に書く場所(値の番号)。
    to: usize,
}

impl Walk {
    fn all(rows: usize) -> Self {
        Walk { rows, step: 1, dilation: 1, from: 0, to: 0 }
    }
}

impl Matrix {
    /// `fill(tap, output, row)` で 1 行ずつ受け取って並べる。
    fn new(
        gpu: &Gpu,
        [taps, outputs, inputs]: [usize; 3],
        bias: Option<&[f32]>,
        fill: impl Fn(usize, usize, &mut [f32]),
    ) -> Self {
        let wide = TILE[1];
        assert!(outputs.is_multiple_of(wide) && inputs.is_multiple_of(4));
        let mut words = vec![0; taps * outputs * inputs * 2];
        let mut row = vec![0.0; inputs];
        for (at, out) in words.chunks_exact_mut(2 * wide * inputs).enumerate() {
            let (tap, first) = (at / (outputs / wide), at % (outputs / wide) * wide);
            for o in 0..wide {
                fill(tap, first + o, &mut row);
                // 入力 4 個 x 出力 4 個の組を、出力の組、入力の組の順に並べる
                for (i, x) in row.iter().enumerate() {
                    let place = (i / 4 * wide + o / 4 * 4) * 4 + i % 4 * 4 + o % 4;
                    out[2 * place..][..2].copy_from_slice(&half(*x).to_le_bytes());
                }
            }
        }
        let weights = gpu.filled(&words, BufferUsages::STORAGE);
        Matrix { weights, bias: bias.map(|b| gpu.upload(b)), taps, outputs, inputs }
    }

    fn run(&self, tape: &mut Tape, x: &Buffer, walk: Walk, after: &After, y: &Buffer) {
        let mut buffers = vec![&self.weights, x, y];
        let mut extra = String::new();
        let mut value = "c".to_owned();
        let mut add = |buffer, name: &str, change: &str| {
            buffers.push(buffer);
            extra += &format!(
                "@group(0) @binding({}) var<storage, read> {name}: array<vec4<f32>>;\n",
                buffers.len()
            );
            value = change.replace('$', &value);
        };
        if let Some(bias) = &self.bias {
            add(bias, "bias", "($ + bias[at])");
        }
        match after {
            After::Nothing => {}
            After::Snake([turn, inverse]) => {
                add(turn, "turn", "$");
                add(inverse, "inverse", "snake($, turn[at], inverse[at])");
            }
            After::Add(z) => add(z, "z", "($ + z[to + at])"),
        }
        let [r, o] = TILE;
        let q = o / 4;
        let each = |f: &dyn Fn(usize, usize) -> String| -> String {
            (0..r).flat_map(|a| (0..q).map(move |b| (a, b))).map(|(a, b)| f(a, b)).collect()
        };
        let declare = each(&|a, b| format!("var c{a}{b} = vec4<f32>();\n"));
        let load: String = (0..q)
            .map(|b| {
                format!(
                    "let u{b} = w[wi + {}u]; let v{b} = w[wi + {}u];\nlet m{b} = mat4x4<f32>(\
                     vec4(unpack2x16float(u{b}.x), unpack2x16float(u{b}.y)), \
                     vec4(unpack2x16float(u{b}.z), unpack2x16float(u{b}.w)), \
                     vec4(unpack2x16float(v{b}.x), unpack2x16float(v{b}.y)), \
                     vec4(unpack2x16float(v{b}.z), unpack2x16float(v{b}.w)));\n",
                    2 * b,
                    2 * b + 1
                )
            })
            .collect();
        let rows: String = (0..r).map(|a| format!("let x{a} = x[xi + {a}u * p.step * n + k];\n")).collect();
        let sum = each(&|a, b| format!("c{a}{b} += m{b} * x{a};\n"));
        let store: String = (0..r)
            .map(|a| {
                let line = |b: usize| format!("store(to, column + {b}u, c{a}{b});\n");
                let lines: String = (0..q).map(line).collect();
                format!("if (row + {a}u < p.rows) {{ let to = p.to + (row + {a}u) * m;\n{lines}}}\n")
            })
            .collect();
        let shader = format!(
            "struct P {{ inputs: u32, outputs: u32, taps: u32, rows: u32, step: u32, dilation: u32, \
             start: u32, to: u32 }}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> y: array<vec4<f32>>;
{extra}{SNAKE}
fn store(to: u32, at: u32, c: vec4<f32>) {{ y[to + at] = {value}; }}
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
let row = id.y * {r}u; let out = id.x; let n = p.inputs / 4u; let m = p.outputs / 4u;
let column = out * {q}u;
if (row >= p.rows || out * {o}u >= p.outputs) {{ return; }}
{declare}for (var t = 0u; t < p.taps; t++) {{
var wi = (t * (p.outputs / {o}u) + out) * n * {}u;
let xi = (p.start + row * p.step + t * p.dilation) * n;
for (var k = 0u; k < n; k++) {{
{load}{rows}{sum}wi += {}u;
}} }}
{store}}}
",
            2 * q,
            2 * q
        );
        assert!(walk.to.is_multiple_of(4));
        let params = [
            self.inputs,
            self.outputs,
            self.taps,
            walk.rows,
            walk.step,
            walk.dilation,
            walk.from,
            walk.to / 4,
        ];
        let groups = [(self.outputs / o).div_ceil(8), walk.rows.div_ceil(8 * r)];
        tape.run(&shader, &params.map(|x| x as u32), &buffers, groups);
    }
}

/// CPU 版の `math::snake` と同じ計算。
const SNAKE: &str = "
fn snake(x: vec4<f32>, turn: vec4<f32>, inverse: vec4<f32>) -> vec4<f32> {
let a = turn * x; let t = a - round(a); let q = t * t;
let s = ((((10.581456 * q - 29.426361) * q + 42.643444) * q - 32.46514) * q + 9.869525) * q;
return s * inverse + x;
}";

#[cfg(test)]
mod tests {
    use super::*;

    /// GPU がない環境では、確かめずに終わる。
    fn gpu() -> Option<Gpu> {
        Gpu::open().map_err(|e| eprintln!("GPU の計算は確かめていません: {e}")).ok()
    }

    #[test]
    fn half_rounds_to_the_nearest() {
        for (x, want) in [
            (0.0, 0),
            (1.0, 0x3c00),
            (-2.0, 0xc000),
            (1.0 + 1.0 / 2048.0, 0x3c00),
            (1.0 + 3.0 / 2048.0, 0x3c02),
            (2f32.powi(-24), 1),
            (2f32.powi(-14), 0x0400),
            (65504.0, 0x7bff),
            (1e9, 0x7c00),
        ] {
            assert_eq!(half(x), want, "{x}");
        }
    }

    #[test]
    fn products_match_the_definition() {
        let Some(gpu) = gpu() else { return };
        let weight = |t: usize, o: usize, i: usize| ((t * 31 + o * 17 + i * 7) % 23) as f32 / 64.0 - 0.25;
        let x: Vec<f32> = (0..60 * 12).map(|i| (i * 13 % 19) as f32 / 16.0 - 0.5).collect();
        let [taps, outputs, inputs] = [3, 24, 12];
        let bias: Vec<f32> = (0..outputs).map(|o| o as f32 / 8.0).collect();
        let fill = |t: usize, o: usize, row: &mut [f32]| {
            row.iter_mut().enumerate().for_each(|(i, x)| *x = weight(t, o, i));
        };
        let matrix = Matrix::new(&gpu, [taps, outputs, inputs], Some(&bias), fill);
        for (rows, step, dilation) in [(1, 1, 1), (33, 1, 9), (9, 5, 2)] {
            let z: Vec<f32> = (0..(rows + 1) * outputs).map(|i| (i % 7) as f32).collect();
            let y = gpu.empty((rows + 1) * outputs);
            let mut tape = gpu.tape();
            let walk = Walk { rows, step, dilation, from: 2, to: outputs };
            matrix.run(&mut tape, &gpu.upload(&x), walk, &After::Add(&gpu.upload(&z)), &y);
            let got = tape.read(&y, 0, (rows + 1) * outputs).unwrap();
            assert_eq!(got[..outputs], vec![0.0; outputs]);
            for r in 0..rows {
                for (o, bias) in bias.iter().enumerate() {
                    let line = |t: usize| &x[(2 + r * step + t * dilation) * inputs..][..inputs];
                    let part = |t: usize| -> f32 {
                        line(t).iter().enumerate().map(|(i, x)| x * weight(t, o, i)).sum()
                    };
                    let at = (r + 1) * outputs + o;
                    let want = (0..taps).map(part).sum::<f32>() + bias + z[at];
                    assert!((got[at] - want).abs() < 1e-4, "{rows} {r} {o}: {} {want}", got[at]);
                }
            }
        }
    }
}
