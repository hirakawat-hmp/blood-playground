//! 参照の音声や、続きを作る前の音声の、潜在表現を読むモデル。

use crate::Error;
use crate::attention::{Attention, HEAD, Rope};
use crate::codec::LATENT;
use crate::linear::{Rows, Weights, apply, multiply_gated};
use crate::load::Loader;
use crate::math::{self, After};
use crate::pool::Pool;

struct Layer {
    attn_norm: Vec<f32>,
    q: Weights,
    k: Weights,
    v: Weights,
    gate: Weights,
    out: Weights,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    act: Weights,
    up: Weights,
    down: Weights,
}

pub struct LatentEncoder {
    in_proj: Weights,
    layers: Vec<Layer>,
    norm: Vec<f32>,
    /// 1 つにまとめるフレームの数。
    pub patch: usize,
    eps: f32,
    theta: f32,
    exact: bool,
}

impl LatentEncoder {
    pub fn load(l: &Loader, name: &str) -> Result<Self, Error> {
        let size = |key: &str| l.file.size(&format!("irodori-tts.{name}.{key}"));
        let (width, patch) = (size("dim")?, size("patch_size")?);
        if size("num_heads")? * HEAD != width {
            return Err(Error::Model(format!("{name} のヘッドの幅が 64 ではありません")));
        }
        let inner = l.file.shape(&format!("{name}.blk.0.ffn_gate"))?[0];
        let layer = |i: usize| {
            let part = |part: &str| format!("{name}.blk.{i}.{part}");
            let square = |p: &str| l.matrix(&part(p), width, width);
            let norm = |p: &str, shape: &[usize]| l.floats(&part(p), shape);
            Ok(Layer {
                attn_norm: norm("attn_norm", &[width])?,
                q: square("attn_q")?,
                k: square("attn_k")?,
                v: square("attn_v")?,
                gate: square("attn_gate")?,
                out: square("attn_o")?,
                q_norm: norm("q_norm", &[width / HEAD, HEAD])?,
                k_norm: norm("k_norm", &[width / HEAD, HEAD])?,
                ffn_norm: norm("ffn_norm", &[width])?,
                act: l.matrix(&part("ffn_gate"), width, inner)?,
                up: l.matrix(&part("ffn_up"), width, inner)?,
                down: l.matrix(&part("ffn_down"), inner, width)?,
            })
        };
        Ok(LatentEncoder {
            in_proj: l.linear(&format!("{name}.in_proj"), patch * LATENT, width)?,
            layers: (0..size("num_layers")?).map(layer).collect::<Result<_, Error>>()?,
            norm: l.floats(&format!("{name}.norm"), &[width])?,
            patch,
            eps: l.file.number("irodori-tts.norm_eps")? as f32,
            theta: l.file.number("irodori-tts.rope_theta")? as f32,
            exact: l.exact,
        })
    }

    /// `patch` フレームごとに 1 行の特徴を作る。半端な終わりは 0 で埋める。
    pub fn run(&self, pool: &Pool, latent: &[f32]) -> Vec<f32> {
        let mut latent = latent.to_vec();
        latent.resize(latent.len().next_multiple_of(self.patch * LATENT), 0.0);
        let width = self.norm.len();
        let mut x = apply(pool, &self.in_proj, &latent);
        math::scale(&mut x, 1.0 / 6.0);
        let n = x.len() / width;
        let heads = width / HEAD;
        let rope = Rope::new(0..n, self.theta, false, heads);
        let mut rows = Rows::default();
        let mut y = vec![0.0; n * width];
        for layer in &self.layers {
            self.put(&x, &layer.attn_norm, &layer.q, &mut rows);
            let attention = Attention {
                heads,
                q: &layer.q,
                k: &layer.k,
                v: &layer.v,
                gate: Some(&layer.gate),
                norms: Some((&layer.q_norm, &layer.k_norm, self.eps)),
                rope: &rope,
                window: n,
                context: None,
                exact: self.exact,
            };
            attention.run(pool, &rows, n, &mut y);
            math::add(&mut x, &apply(pool, &layer.out, &y));

            self.put(&x, &layer.ffn_norm, &layer.act, &mut rows);
            let mut act = vec![0.0; n * layer.act.outputs];
            multiply_gated(pool, &rows, n, [&layer.act, &layer.up], After::Silu, &mut act);
            math::add(&mut x, &apply(pool, &layer.down, &act));
        }
        for x in x.chunks_exact_mut(width) {
            math::rms_norm(x, &self.norm, self.eps);
        }
        x
    }

    /// 全体の平均を先頭に足した、話者の特徴。
    pub fn with_mean(&self, pool: &Pool, latent: &[f32]) -> Vec<f32> {
        let x = self.run(pool, latent);
        let width = self.norm.len();
        let mut out = mean(&x, width);
        out.extend(x);
        out
    }

    fn put(&self, x: &[f32], norm: &[f32], to: &Weights, rows: &mut Rows) {
        let width = norm.len();
        rows.reset(to, x.len() / width);
        let writer = rows.writer();
        let mut y = vec![0.0; width];
        for (r, x) in x.chunks_exact(width).enumerate() {
            y.copy_from_slice(x);
            math::rms_norm(&mut y, norm, self.eps);
            // SAFETY: 1 つのスレッドだけで書く
            unsafe { writer.put(r, &y) };
        }
    }
}

/// 行の平均。
pub fn mean(x: &[f32], width: usize) -> Vec<f32> {
    let mut out = vec![0.0; width];
    for x in x.chunks_exact(width) {
        math::add(&mut out, x);
    }
    math::scale(&mut out, width as f32 / x.len() as f32);
    out
}
