//! 本体(DiT)の層を GPU で計算する。流れは CPU 版の `Dit::velocity` と同じ。

use wgpu::Buffer;

use super::{After, Gpu, Matrix, Tape, Walk};
use crate::Error;
use crate::attention::{HEAD, Rope};
use crate::codec::LATENT;
use crate::load::Loader;

struct Block {
    /// 問い、鍵、値、門を 1 つにまとめた行列。
    parts: Matrix,
    norms: Buffer,
    out: Matrix,
    /// 活性化関数を通す側と、通さない側をまとめた行列。
    wide: Matrix,
    down: Matrix,
}

pub struct Layers {
    in_proj: Matrix,
    blocks: Vec<Block>,
    out_norm: Buffer,
    out_proj: Matrix,
    width: usize,
    eps: f32,
}

/// 条件の鍵と値。
pub struct Keys {
    count: usize,
    layers: Vec<[Buffer; 2]>,
}

/// 1 回の合成のあいだ使う場所。
pub struct Space {
    rows: usize,
    rope: Buffer,
    x: Buffer,
    y: Buffer,
    h: Buffer,
    parts: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    wide: Buffer,
    act: Buffer,
}

/// `names` の行列を、出力の側でつなげる。
fn join(l: &Loader, gpu: &Gpu, names: &[String], inputs: usize, outputs: usize) -> Result<Matrix, Error> {
    let tensors: Vec<_> =
        names.iter().map(|name| l.file.tensor(name, &[outputs, inputs])).collect::<Result<_, _>>()?;
    let fill = |_: usize, o: usize, row: &mut [f32]| tensors[o / outputs].row(o % outputs, row);
    Ok(Matrix::new(gpu, [1, names.len() * outputs, inputs], None, fill))
}

fn linear(l: &Loader, gpu: &Gpu, name: &str, inputs: usize, outputs: usize) -> Result<Matrix, Error> {
    let bias = l.floats(&format!("{name}.bias"), &[outputs])?;
    let tensor = l.file.tensor(&format!("{name}.weight"), &[outputs, inputs])?;
    Ok(Matrix::new(gpu, [1, outputs, inputs], Some(&bias), |_, o, row| tensor.row(o, row)))
}

impl Layers {
    pub fn load(l: &Loader, gpu: &Gpu, width: usize, count: usize, eps: f32) -> Result<Self, Error> {
        let inner = l.file.shape("dit.blk.0.ffn_gate")?[0];
        let block = |i: usize| {
            let part = |part: &str| format!("dit.blk.{i}.{part}");
            let norm = |p: &str| l.floats(&part(p), &[width / HEAD, HEAD]);
            let mut norms = norm("q_norm")?;
            norms.extend(norm("k_norm")?);
            Ok(Block {
                parts: join(l, gpu, &["attn_q", "attn_k", "attn_v", "attn_gate"].map(part), width, width)?,
                norms: gpu.upload(&norms),
                out: join(l, gpu, &[part("attn_o")], width, width)?,
                wide: join(l, gpu, &["ffn_gate", "ffn_up"].map(part), width, inner)?,
                down: join(l, gpu, &[part("ffn_down")], inner, width)?,
            })
        };
        Ok(Layers {
            in_proj: linear(l, gpu, "dit.in_proj", LATENT, width)?,
            blocks: (0..count).map(block).collect::<Result<_, Error>>()?,
            out_norm: gpu.upload(&l.floats("dit.out_norm", &[width])?),
            out_proj: linear(l, gpu, "dit.out_proj", width, LATENT)?,
            width,
            eps,
        })
    }

    /// 層ごとの、条件ごとの鍵と値(`鍵 × width`)をつなげて GPU に置く。
    pub fn pack(&self, gpu: &Gpu, layers: &[Vec<(&[f32], &[f32])>]) -> Keys {
        let heads = self.width / HEAD;
        // ヘッドごとに続けて読めるように並べ直す
        let place = |parts: &mut dyn Iterator<Item = &[f32]>| {
            let parts: Vec<&[f32]> = parts.collect();
            let mut out = Vec::with_capacity(parts.iter().map(|x| x.len()).sum());
            for h in 0..heads {
                for x in parts.iter().flat_map(|x| x.chunks_exact(self.width)) {
                    out.extend_from_slice(&x[h * HEAD..][..HEAD]);
                }
            }
            gpu.upload(&out)
        };
        let count = layers[0].iter().map(|(k, _)| k.len() / self.width).sum();
        let layer = |parts: &Vec<(&[f32], &[f32])>| {
            [place(&mut parts.iter().map(|p| p.0)), place(&mut parts.iter().map(|p| p.1))]
        };
        Keys { count, layers: layers.iter().map(layer).collect() }
    }

    pub fn space(&self, gpu: &Gpu, rows: usize, rope: &Rope) -> Space {
        let square = || gpu.empty(rows * self.width);
        let wide = self.blocks[0].wide.outputs;
        Space {
            rows,
            rope: gpu.upload(&rope.values()),
            x: square(),
            y: square(),
            h: square(),
            parts: gpu.empty(4 * rows * self.width),
            q: square(),
            k: square(),
            v: square(),
            wide: gpu.empty(rows * wide),
            act: gpu.empty(rows * wide / 2),
        }
    }

    /// `changes` は、層ごとに、注意機構と全結合層の「ずらす量、広げる量、門」を並べたもの。
    pub fn changes(gpu: &Gpu, changes: &[f32]) -> Buffer {
        gpu.upload(changes)
    }

    pub fn velocity(
        &self,
        gpu: &Gpu,
        x: &[f32],
        s: &Space,
        keys: &Keys,
        changes: &Buffer,
    ) -> Result<Vec<f32>, Error> {
        let (n, width, heads) = (s.rows, self.width, self.width / HEAD);
        let rows = Walk::all(n);
        let no = After::Nothing;
        let mut tape = gpu.tape();
        self.in_proj.run(&mut tape, &gpu.upload(x), rows, &no, &s.x);
        for (i, (block, [ck, cv])) in self.blocks.iter().zip(&keys.layers).enumerate() {
            self.enter(&mut tape, s, changes, 2 * i);
            block.parts.run(&mut tape, &s.h, rows, &no, &s.parts);
            let params = [n, heads, 0, 0].map(|x| x as u32);
            let params = [params[0], params[1], self.eps.to_bits(), 0];
            tape.run(
                HEADS,
                &params,
                &[&s.parts, &block.norms, &s.rope, &s.q, &s.k, &s.v],
                [heads.div_ceil(4), n.div_ceil(16)],
            );
            let params = [n, heads, keys.count].map(|x| x as u32);
            tape.run(
                ATTEND,
                &params,
                &[&s.q, &s.k, &s.v, ck, cv, &s.parts, &s.h],
                [heads.div_ceil(4), n.div_ceil(16)],
            );
            block.out.run(&mut tape, &s.h, rows, &no, &s.y);

            self.enter(&mut tape, s, changes, 2 * i + 1);
            block.wide.run(&mut tape, &s.h, rows, &no, &s.wide);
            let inner = block.down.inputs;
            let params = [n, inner / 4].map(|x| x as u32);
            tape.run(SWIGLU, &params, &[&s.wide, &s.act], [(inner / 4).div_ceil(8), n.div_ceil(8)]);
            block.down.run(&mut tape, &s.act, rows, &no, &s.y);
        }
        let gate = (6 * self.blocks.len() - 1) * width / 4;
        let params = [n as u32, width as u32 / 4, gate as u32, self.eps.to_bits()];
        tape.run(LEAVE, &params, &[&s.x, &s.y, changes, &self.out_norm, &s.h], [n.div_ceil(16), 1]);
        let out = gpu.empty(n * LATENT);
        self.out_proj.run(&mut tape, &s.h, rows, &no, &out);
        tape.read(&out, 0, n * LATENT)
    }

    /// 前の結果に門を掛けて足し、正規化して、`at` 番目の計算の入力にする。
    fn enter(&self, tape: &mut Tape, s: &Space, changes: &Buffer, at: usize) {
        let params = [s.rows as u32, self.width as u32 / 4, at as u32, self.eps.to_bits()];
        tape.run(ENTER, &params, &[&s.x, &s.y, changes, &s.h], [s.rows.div_ceil(16), 1]);
    }
}

const ENTER: &str = "
struct P { rows: u32, n: u32, at: u32, eps: f32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> y: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> change: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> h: array<vec4<f32>>;
@compute @workgroup_size(16) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
if (id.x >= p.rows) { return; }
let row = id.x * p.n; let shift = 3u * p.at * p.n; let scale = shift + p.n; let gate = shift - p.n;
var sum = 0.0;
for (var i = 0u; i < p.n; i++) {
var v = x[row + i];
if (p.at > 0u) { v += y[row + i] * change[gate + i]; x[row + i] = v; }
sum += dot(v, v);
}
let unit = inverseSqrt(sum / f32(4u * p.n) + p.eps);
for (var i = 0u; i < p.n; i++) {
h[row + i] = x[row + i] * unit * (1.0 + change[scale + i]) + change[shift + i];
}
}";

const LEAVE: &str = "
struct P { rows: u32, n: u32, gate: u32, eps: f32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> y: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> change: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> norm: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> h: array<vec4<f32>>;
@compute @workgroup_size(16) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
if (id.x >= p.rows) { return; }
let row = id.x * p.n;
var sum = 0.0;
for (var i = 0u; i < p.n; i++) {
let v = x[row + i] + y[row + i] * change[p.gate + i];
x[row + i] = v;
sum += dot(v, v);
}
let unit = inverseSqrt(sum / f32(4u * p.n) + p.eps);
for (var i = 0u; i < p.n; i++) { h[row + i] = x[row + i] * unit * norm[i]; }
}";

/// 問いと鍵をヘッドごとに正規化し、前半のヘッドだけ回して、ヘッドごとに並べる。
const HEADS: &str = "
struct P { rows: u32, heads: u32, eps: f32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> parts: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> norm: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> rope: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> q: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> k: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> v: array<vec4<f32>>;
fn turn(x: vec4<f32>, angle: vec4<f32>) -> vec4<f32> {
return x * angle.xxzz + x.yxwz * vec4(-angle.y, angle.y, -angle.w, angle.w);
}
@compute @workgroup_size(4, 16) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
let head = id.x; let row = id.y;
if (row >= p.rows || head >= p.heads) { return; }
let width = p.heads * 16u; let base = row * 4u * width + head * 16u; let to = (head * p.rows + row) * 16u;
var qs = 0.0; var ks = 0.0;
for (var i = 0u; i < 16u; i++) {
let a = parts[base + i]; let b = parts[base + width + i];
qs += dot(a, a); ks += dot(b, b);
}
let qu = inverseSqrt(qs / 64.0 + p.eps); let ku = inverseSqrt(ks / 64.0 + p.eps);
for (var i = 0u; i < 16u; i++) {
var a = parts[base + i] * qu * norm[head * 16u + i];
var b = parts[base + width + i] * ku * norm[width + head * 16u + i];
if (2u * head < p.heads) { let angle = rope[row * 16u + i]; a = turn(a, angle); b = turn(b, angle); }
q[to + i] = a / 8.0; k[to + i] = b; v[to + i] = parts[base + 2u * width + i];
}
}";

/// 1 行 1 ヘッドずつ、鍵を順に見ながら softmax の重みで値を足す。点の最大が変わるたびに、それまでの和を縮める。
/// 鍵の数だけの表が要らないので、長くてもメモリが増えない。
const ATTEND: &str = "
struct P { rows: u32, heads: u32, others: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> k: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> v: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> ck: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> cv: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> parts: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> y: array<vec4<f32>>;
@compute @workgroup_size(4, 16) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
let head = id.x; let row = id.y;
if (row >= p.rows || head >= p.heads) { return; }
var a: array<vec4<f32>, 16>; var sums: array<vec4<f32>, 16>;
let own = head * p.rows * 16u; let other = head * p.others * 16u;
for (var i = 0u; i < 16u; i++) { a[i] = q[own + row * 16u + i]; }
var most = -1e30; var total = 0.0;
for (var t = 0u; t < p.rows; t++) {
let at = own + t * 16u;
var s = 0.0;
for (var i = 0u; i < 16u; i++) { s += dot(a[i], k[at + i]); }
let now = max(most, s); let keep = exp(max(most - now, -80.0)); let weight = exp(max(s - now, -80.0));
most = now; total = total * keep + weight;
for (var i = 0u; i < 16u; i++) { sums[i] = sums[i] * keep + v[at + i] * weight; }
}
for (var t = 0u; t < p.others; t++) {
let at = other + t * 16u;
var s = 0.0;
for (var i = 0u; i < 16u; i++) { s += dot(a[i], ck[at + i]); }
let now = max(most, s); let keep = exp(max(most - now, -80.0)); let weight = exp(max(s - now, -80.0));
most = now; total = total * keep + weight;
for (var i = 0u; i < 16u; i++) { sums[i] = sums[i] * keep + cv[at + i] * weight; }
}
let width = p.heads * 16u; let to = row * width + head * 16u; let gate = (4u * row + 3u) * width + head * 16u;
for (var i = 0u; i < 16u; i++) { y[to + i] = sums[i] / total / (1.0 + exp(-parts[gate + i])); }
}";

const SWIGLU: &str = "
struct P { rows: u32, n: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> y: array<vec4<f32>>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
if (id.x >= p.n || id.y >= p.rows) { return; }
let a = x[2u * id.y * p.n + id.x]; let b = x[(2u * id.y + 1u) * p.n + id.x];
y[id.y * p.n + id.x] = a / (1.0 + exp(-a)) * b;
}";
