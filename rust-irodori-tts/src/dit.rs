//! 雑音から音声の潜在表現を作る、本体のモデル(DiT)。MeanFlow で学習したものは 4 回の計算で済む。

use std::collections::HashMap;

use crate::Error;
use crate::attention::{Attention, HEAD, Keys, Rope};
use crate::buffer::{Buffer, Shared};
use crate::codec::LATENT;
use crate::gpu::Gpu;
use crate::gpu::dit as gpu;
use crate::linear::{Rows, Weights, apply, multiply, multiply_gated};
use crate::load::Loader;
use crate::math::{self, After};
use crate::pool::Pool;

/// 1 つの仕事で処理する行の数。
const ROWS: usize = 8;

struct Block {
    q: Weights,
    k: Weights,
    v: Weights,
    gate: Weights,
    out: Weights,
    q_norm: Vec<f32>,
    act: Weights,
    up: Weights,
    down: Weights,
}

/// 層を計算するところ。
enum Layers {
    Cpu { in_proj: Weights, blocks: Vec<Block>, out_norm: Vec<f32>, out_proj: Weights },
    Gpu(gpu::Layers),
}

/// 計算するところに合わせて詰めた、条件の鍵と値。
pub enum Packed {
    Cpu(Vec<Keys>),
    Gpu(gpu::Keys),
}

/// 1 つの層の、ずらす量、広げる量、門。
#[derive(Clone, Default)]
struct Change {
    shift: Vec<f32>,
    scale: Vec<f32>,
    gate: Vec<f32>,
}

/// 条件から鍵と値を作る行列。層ごとに 1 組ある。
pub struct ContextWeights {
    layers: Vec<(Weights, Weights)>,
}

/// 条件の鍵と値。層ごとに分かれる。話者のものは、同じ声なら使い回せる。
pub struct Context {
    layers: Vec<(Vec<f32>, Vec<f32>)>,
}

#[derive(Default)]
struct Buffers {
    rows: Rows,
    out: Buffer<f32>,
    wide: Buffer<f32>,
}

pub struct Dit {
    layers: Layers,
    /// 層ごとの、鍵の正規化の重み。
    k_norms: Vec<Vec<f32>>,
    width: usize,
    time_width: usize,
    eps: f32,
    theta: f32,
    exact: bool,
    /// 時刻と進む幅ごとの、層への条件。値は時刻だけで決まるので、一度計算したら使い回す。
    changes: HashMap<(u32, u32), Vec<[Change; 2]>>,
    /// `changes` を GPU に置いたもの。
    gpu_changes: HashMap<(u32, u32), wgpu::Buffer>,
    buffers: Buffers,
}

impl ContextWeights {
    /// `name` は `text`、`speaker`、`style`、`prefix` のどれか。
    pub fn load(l: &Loader, name: &str) -> Result<Self, Error> {
        let width = l.file.size("irodori-tts.dit.dim")?;
        let layer = |i: usize| {
            let k = format!("dit.blk.{i}.attn_k_{name}");
            let inputs = l.file.shape(&k)?[1];
            let v = format!("dit.blk.{i}.attn_v_{name}");
            Ok((l.matrix(&k, inputs, width)?, l.matrix(&v, inputs, width)?))
        };
        let count = l.file.size("irodori-tts.dit.num_layers")?;
        Ok(ContextWeights { layers: (0..count).map(layer).collect::<Result<_, Error>>()? })
    }
}

impl Dit {
    /// `gpu` があれば、層の計算はそこでする。
    pub fn load(l: &Loader, gpu: Option<&Gpu>) -> Result<Self, Error> {
        let file = l.file;
        file.require("irodori-tts.flow", "meanflow")?;
        let width = file.size("irodori-tts.dit.dim")?;
        if file.size("irodori-tts.dit.num_heads")? * HEAD != width {
            return Err(Error::Model("本体のモデルのヘッドの幅が 64 ではありません".into()));
        }
        let inner = file.shape("dit.blk.0.ffn_gate")?[0];
        let block = |i: usize| {
            let part = |part: &str| format!("dit.blk.{i}.{part}");
            let square = |p: &str| l.matrix(&part(p), width, width);
            Ok(Block {
                q: square("attn_q")?,
                k: square("attn_k")?,
                v: square("attn_v")?,
                gate: square("attn_gate")?,
                out: square("attn_o")?,
                q_norm: l.floats(&part("q_norm"), &[width / HEAD, HEAD])?,
                act: l.matrix(&part("ffn_gate"), width, inner)?,
                up: l.matrix(&part("ffn_up"), width, inner)?,
                down: l.matrix(&part("ffn_down"), inner, width)?,
            })
        };
        let count = file.size("irodori-tts.dit.num_layers")?;
        let eps = file.number("irodori-tts.norm_eps")? as f32;
        let layers = match gpu {
            Some(gpu) => Layers::Gpu(gpu::Layers::load(l, gpu, width, count, eps)?),
            None => Layers::Cpu {
                in_proj: l.exact().linear("dit.in_proj", LATENT, width)?,
                blocks: (0..count).map(block).collect::<Result<_, Error>>()?,
                out_norm: l.floats("dit.out_norm", &[width])?,
                out_proj: l.exact().linear("dit.out_proj", width, LATENT)?,
            },
        };
        let k_norm = |i: usize| l.floats(&format!("dit.blk.{i}.k_norm"), &[width / HEAD, HEAD]);
        Ok(Dit {
            layers,
            k_norms: (0..count).map(k_norm).collect::<Result<_, Error>>()?,
            width,
            time_width: file.size("irodori-tts.dit.timestep_dim")?,
            eps,
            theta: file.number("irodori-tts.rope_theta")? as f32,
            exact: l.exact,
            changes: HashMap::new(),
            gpu_changes: HashMap::new(),
            buffers: Buffers::default(),
        })
    }

    /// 条件 1 種類(行ごとの特徴)の鍵と値を作る。前の音声の鍵だけは、`rope` で位置を付ける。
    pub fn context(&self, pool: &Pool, weights: &ContextWeights, x: &[f32], rope: Option<&Rope>) -> Context {
        let layer = |(k_norm, (kw, vw)): (&Vec<f32>, &(Weights, Weights))| {
            let n = x.len() / kw.inputs;
            let mut rows = Rows::default();
            rows.reset(kw, n);
            let writer = rows.writer();
            for (r, x) in x.chunks_exact(kw.inputs).enumerate() {
                // SAFETY: 1 つのスレッドだけで書く
                unsafe { writer.put(r, x) };
            }
            let (mut k, mut v) = (vec![0.0; n * self.width], vec![0.0; n * self.width]);
            multiply(pool, &rows, n, &mut [(kw, &mut k), (vw, &mut v)]);
            for (at, k) in k.as_chunks_mut::<HEAD>().0.iter_mut().enumerate() {
                let h = at % (self.width / HEAD);
                math::rms_norm(k, &k_norm[h * HEAD..][..HEAD], self.eps);
                if let Some(rope) = rope {
                    rope.turn(k, at * HEAD / self.width, h);
                }
            }
            (k, v)
        };
        Context { layers: self.k_norms.iter().zip(&weights.layers).map(layer).collect() }
    }

    /// 前の音声の、`positions` フレーム目から始まる特徴の位置。
    pub fn rope(&self, positions: impl Iterator<Item = usize>) -> Rope {
        // 位置を見るのは、前半のヘッドだけ
        Rope::new(positions, self.theta, false, self.width / HEAD / 2)
    }

    /// 層ごとに、条件をつなげて注意機構の形に詰める。
    pub fn pack(&self, pool: &Pool, gpu: Option<&Gpu>, contexts: &[&Context]) -> Packed {
        let layer = |i: usize| -> Vec<(&[f32], &[f32])> {
            contexts.iter().map(|c| (&c.layers[i].0[..], &c.layers[i].1[..])).collect()
        };
        let layers = (0..self.k_norms.len()).map(layer);
        match (&self.layers, gpu) {
            (Layers::Gpu(own), Some(gpu)) => Packed::Gpu(own.pack(gpu, &layers.collect::<Vec<_>>())),
            _ => {
                let pack = |parts: Vec<_>| Keys::pack(pool, self.exact, self.width / HEAD, &parts);
                Packed::Cpu(layers.map(pack).collect())
            }
        }
    }

    /// `noise`(`フレーム × LATENT`)から、時刻 1 から 0 まで `steps` 回で潜在表現を作る。`start` は最初のフレームの
    /// 位置。`step` には、1 回ごとの入力と速度を渡す。
    #[allow(clippy::too_many_arguments)]
    pub fn sample(
        &mut self,
        l: &Loader,
        gpu: Option<&Gpu>,
        noise: Vec<f32>,
        start: usize,
        keys: &Packed,
        steps: usize,
        mut step: impl FnMut(&[f32], &[f32]),
    ) -> Result<Vec<f32>, Error> {
        let time = |i: usize| 1.0 - i as f32 / steps as f32;
        let times: Vec<_> = (0..steps).map(|i| (time(i), time(i) - time(i + 1))).collect();
        self.prepare(l, &times)?;
        let rows = noise.len() / LATENT;
        let rope = self.rope(start..start + rows);
        let space = match (&self.layers, gpu) {
            (Layers::Gpu(own), Some(gpu)) => Some((own, gpu, own.space(gpu, rows, &rope))),
            _ => None,
        };
        let mut buffers = std::mem::take(&mut self.buffers);
        let mut x = noise;
        for (now, width) in times {
            let key = (now.to_bits(), width.to_bits());
            let changes = &self.changes[&key];
            let v = match (&space, keys) {
                (Some((own, gpu, space)), Packed::Gpu(keys)) => {
                    let changes = self.gpu_changes.entry(key).or_insert_with(|| {
                        let parts = changes.iter().flatten().flat_map(|c| [&c.shift, &c.scale, &c.gate]);
                        gpu::Layers::changes(gpu, &parts.flatten().copied().collect::<Vec<_>>())
                    });
                    own.velocity(gpu, &x, space, keys, changes)?
                }
                (None, Packed::Cpu(keys)) => self.velocity(l.pool, &x, &rope, keys, changes, &mut buffers),
                _ => unreachable!("鍵と値は、同じところで計算する形に詰めてある"),
            };
            step(&x, &v);
            for (x, v) in x.iter_mut().zip(v) {
                *x -= v * width;
            }
        }
        self.buffers = buffers;
        Ok(x)
    }

    /// まだ計算していない時刻について、層への条件を作る。使う行列は、ここでだけ読んで捨てる。
    fn prepare(&mut self, l: &Loader, times: &[(f32, f32)]) -> Result<(), Error> {
        let key = |t: &(f32, f32)| (t.0.to_bits(), t.1.to_bits());
        let times: Vec<_> = times.iter().filter(|t| !self.changes.contains_key(&key(t))).collect();
        if times.is_empty() {
            return Ok(());
        }
        let l = &l.exact();
        let width = self.width;
        let mlp = |name: &str, pick: fn(&(f32, f32)) -> f32| {
            let mut x: Vec<f32> = times.iter().flat_map(|t| embed(pick(t), self.time_width)).collect();
            for (i, out) in [width, width, 3 * width].into_iter().enumerate() {
                if i > 0 {
                    math::silu_all(&mut x);
                }
                let inputs = if i == 0 { self.time_width } else { width };
                x = apply(l.pool, &l.matrix(&format!("dit.{name}.{i}"), inputs, out)?, &x);
            }
            Ok::<_, Error>(x)
        };
        let mut base = mlp("cond", |t| t.0)?;
        math::add(&mut base, &mlp("delta_cond", |t| t.1)?);
        let rank = l.file.shape("dit.blk.0.attn_ada.shift.down")?[0];
        let part = |name: &str, k: usize| {
            let base: Vec<f32> =
                base.chunks_exact(3 * width).flat_map(|x| &x[k * width..][..width]).copied().collect();
            let mut x = base.clone();
            math::silu_all(&mut x);
            let x = apply(l.pool, &l.matrix(&format!("{name}.down"), width, rank)?, &x);
            let mut x = apply(l.pool, &l.linear(&format!("{name}.up"), rank, width)?, &x);
            math::add(&mut x, &base);
            Ok::<_, Error>(x)
        };
        let mut all = vec![Vec::new(); times.len()];
        for i in 0..self.k_norms.len() {
            let layer = |which: &str| {
                let name = format!("dit.blk.{i}.{which}_ada");
                let [shift, scale] =
                    [("shift", 0), ("scale", 1)].map(|(n, k)| part(&format!("{name}.{n}"), k));
                let mut gate = part(&format!("{name}.gate"), 2)?;
                gate.iter_mut().for_each(|g| *g = g.tanh());
                let row = |x: &[f32], t: usize| x[t * width..][..width].to_vec();
                let (shift, scale) = (shift?, scale?);
                let one = |t| Change { shift: row(&shift, t), scale: row(&scale, t), gate: row(&gate, t) };
                Ok::<Vec<Change>, Error>((0..times.len()).map(one).collect())
            };
            for ((all, attn), ffn) in all.iter_mut().zip(layer("attn")?).zip(layer("ffn")?) {
                all.push([attn, ffn]);
            }
        }
        self.changes.extend(times.iter().map(|t| key(t)).zip(all));
        Ok(())
    }

    /// 時刻 `changes` での、潜在表現 `x` の速度。
    fn velocity(
        &self,
        pool: &Pool,
        x: &[f32],
        rope: &Rope,
        keys: &[Keys],
        changes: &[[Change; 2]],
        b: &mut Buffers,
    ) -> Vec<f32> {
        let Layers::Cpu { in_proj, blocks, out_norm, out_proj } = &self.layers else {
            unreachable!("GPU の層は sample が計算する");
        };
        let width = self.width;
        let n = x.len() / LATENT;
        let mut x = apply(pool, in_proj, x);
        b.out.resize(n * width);
        let y = &mut b.out;
        let mut before: Option<&[f32]> = None;
        for (i, block) in blocks.iter().enumerate() {
            let [attn, ffn] = &changes[i];
            self.enter(pool, &mut x, before.map(|gate| (&**y, gate)), attn, &block.q, &mut b.rows);
            let attention = Attention {
                heads: width / HEAD,
                q: &block.q,
                k: &block.k,
                v: &block.v,
                gate: Some(&block.gate),
                norms: Some((&block.q_norm, &self.k_norms[i], self.eps)),
                rope,
                window: n,
                context: Some(&keys[i]),
                exact: self.exact,
            };
            attention.run(pool, &b.rows, n, y);
            b.rows.reset(&block.out, n);
            let writer = b.rows.writer();
            pool.ranges(n, ROWS, |range| {
                for r in range {
                    // SAFETY: 行ごとに別の場所を書く
                    unsafe { writer.put(r, &y[r * width..][..width]) };
                }
            });
            multiply(pool, &b.rows, n, &mut [(&block.out, y)]);

            self.enter(pool, &mut x, Some((y, &attn.gate)), ffn, &block.act, &mut b.rows);
            let inner = block.act.outputs;
            b.wide.resize(n * inner);
            let wide = &mut b.wide;
            multiply_gated(pool, &b.rows, n, [&block.act, &block.up], After::Silu, wide);
            b.rows.reset(&block.down, n);
            let writer = b.rows.writer();
            pool.ranges(n, ROWS, |range| {
                for r in range {
                    // SAFETY: 行ごとに別の場所を書く
                    unsafe { writer.put(r, &wide[r * inner..][..inner]) };
                }
            });
            multiply(pool, &b.rows, n, &mut [(&block.down, y)]);
            before = Some(&ffn.gate);
        }
        for (x, y) in x.chunks_exact_mut(width).zip(y.chunks_exact(width)) {
            math::add_scaled(x, y, before.expect("層は 1 つ以上ある"));
            math::rms_norm(x, out_norm, self.eps);
        }
        apply(pool, out_proj, &x)
    }

    /// 前の層の結果に門を掛けて足し、正規化して、次の行列の入力にする。
    fn enter(
        &self,
        pool: &Pool,
        x: &mut [f32],
        before: Option<(&[f32], &[f32])>,
        change: &Change,
        to: &Weights,
        rows: &mut Rows,
    ) {
        let (width, n) = (self.width, x.len() / self.width);
        rows.reset(to, n);
        let (writer, x) = (rows.writer(), Shared::new(x));
        pool.ranges(n, ROWS, |range| {
            let mut y = vec![0.0; width];
            for r in range {
                // SAFETY: 行ごとに別の場所を書く
                unsafe {
                    let x = x.slice(r * width, width);
                    if let Some((add, gate)) = before {
                        math::add_scaled(x, &add[r * width..][..width], gate);
                    }
                    math::modulate(x, &change.scale, &change.shift, self.eps, &mut y);
                    writer.put(r, &y);
                }
            }
        });
    }
}

/// 時刻を、いろいろな速さの cos と sin にする。
fn embed(t: f32, width: usize) -> Vec<f32> {
    let half = width / 2;
    let angle = |i: usize| t * 1000.0 * (-(10_000f32.ln()) * i as f32 / half as f32).exp();
    (0..half).map(|i| angle(i).cos()).chain((0..half).map(|i| angle(i).sin())).collect()
}
