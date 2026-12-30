//! 文章や話し方の説明を読むモデル(ModernBERT)。

use crate::Error;
use crate::attention::{Attention, HEAD, Rope};
use crate::linear::{Rows, Weights, apply, multiply, multiply_gated};
use crate::load::Loader;
use crate::math::{self, After};
use crate::pool::Pool;

struct Layer {
    /// 最初の層にはない。
    attn_norm: Option<Vec<f32>>,
    q: Weights,
    k: Weights,
    v: Weights,
    out: Weights,
    ffn_norm: Vec<f32>,
    act: Weights,
    gate: Weights,
    down: Weights,
    /// 離れた文字も見る層。
    global: bool,
}

/// 文章用(`text`)か、説明用(`caption`)の本体。
pub struct Backbone {
    embedding: String,
    embedding_norm: Vec<f32>,
    layers: Vec<Layer>,
    final_norm: Vec<f32>,
    width: usize,
    window: usize,
    eps: f32,
    /// 離れた文字も見る層と、近くだけを見る層の、回転の速さ。
    thetas: [f32; 2],
    exact: bool,
}

/// 本体の出力を、音声のモデルが読む幅にする。
pub struct Projector {
    proj: Weights,
    res_norm: Vec<f32>,
    res_up: Weights,
    res_down: Weights,
    norm: Vec<f32>,
    eps: f32,
}

impl Backbone {
    pub fn load(l: &Loader, name: &str) -> Result<Self, Error> {
        let file = l.file;
        let width = file.size("irodori-tts.text.hidden_size")?;
        if file.size("irodori-tts.text.num_heads")? * HEAD != width {
            return Err(Error::Model("文章のモデルのヘッドの幅が 64 ではありません".into()));
        }
        let global = file.numbers("irodori-tts.text.layer_global")?;
        let inner = file.shape(&format!("{name}.blk.0.ffn_act"))?[0];
        let layer = |(i, global): (usize, &f64)| {
            let part = |part: &str| format!("{name}.blk.{i}.{part}");
            let square = |p: &str| l.matrix(&part(p), width, width);
            Ok(Layer {
                attn_norm: (i > 0).then(|| l.floats(&part("attn_norm"), &[width])).transpose()?,
                q: square("attn_q")?,
                k: square("attn_k")?,
                v: square("attn_v")?,
                out: square("attn_out")?,
                ffn_norm: l.floats(&part("ffn_norm"), &[width])?,
                act: l.matrix(&part("ffn_act"), width, inner)?,
                gate: l.matrix(&part("ffn_gate"), width, inner)?,
                down: l.matrix(&part("ffn_down"), inner, width)?,
                global: *global != 0.0,
            })
        };
        let theta = |which: &str| file.number(&format!("irodori-tts.text.rope_theta_{which}"));
        Ok(Backbone {
            embedding: format!("{name}.embd"),
            embedding_norm: l.floats(&format!("{name}.embd_norm"), &[width])?,
            layers: global.iter().enumerate().map(layer).collect::<Result<_, Error>>()?,
            final_norm: l.floats(&format!("{name}.final_norm"), &[width])?,
            width,
            window: file.size("irodori-tts.text.window")?,
            eps: file.number("irodori-tts.text.norm_eps")? as f32,
            thetas: [theta("global")? as f32, theta("local")? as f32],
            exact: l.exact,
        })
    }

    pub fn run(&self, l: &Loader, ids: &[usize]) -> Result<Vec<f32>, Error> {
        let (pool, width, n) = (l.pool, self.width, ids.len());
        let mut x = vec![0.0; n * width];
        let mut row = vec![0.0; width];
        for (id, x) in ids.iter().zip(x.chunks_exact_mut(width)) {
            l.file.rows(&self.embedding, *id, 1)?.row(0, &mut row);
            math::layer_norm(&row, &self.embedding_norm, self.eps, x);
        }
        let heads = width / HEAD;
        let ropes = self.thetas.map(|theta| Rope::new(0..n, theta, true, heads));
        let mut rows = Rows::default();
        let mut y = vec![0.0; n * width];
        let inner = self.layers.first().map_or(0, |l| l.act.outputs);
        let mut wide = vec![0.0; n * inner];
        for layer in &self.layers {
            self.put(pool, &x, layer.attn_norm.as_deref(), &layer.q, &mut rows);
            let attention = Attention {
                heads,
                q: &layer.q,
                k: &layer.k,
                v: &layer.v,
                norms: None,
                rope: &ropes[usize::from(!layer.global)],
                gate: None,
                window: if layer.global { n } else { self.window },
                context: None,
                exact: self.exact,
            };
            attention.run(pool, &rows, n, &mut y);
            self.put(pool, &y, None, &layer.out, &mut rows);
            multiply(pool, &rows, n, &mut [(&layer.out, &mut y)]);
            math::add(&mut x, &y);

            self.put(pool, &x, Some(&layer.ffn_norm), &layer.act, &mut rows);
            multiply_gated(pool, &rows, n, [&layer.act, &layer.gate], After::Gelu, &mut wide);
            rows.reset(&layer.down, n);
            let writer = rows.writer();
            pool.ranges(n, 8, |range| {
                for r in range {
                    // SAFETY: 行ごとに別の場所を書く
                    unsafe { writer.put(r, &wide[r * inner..][..inner]) };
                }
            });
            multiply(pool, &rows, n, &mut [(&layer.down, &mut y)]);
            math::add(&mut x, &y);
        }
        for (x, y) in x.chunks_exact(width).zip(y.chunks_exact_mut(width)) {
            math::layer_norm(x, &self.final_norm, self.eps, y);
        }
        Ok(y)
    }

    fn put(&self, pool: &Pool, x: &[f32], norm: Option<&[f32]>, to: &Weights, rows: &mut Rows) {
        rows.reset(to, x.len() / self.width);
        let writer = rows.writer();
        pool.ranges(x.len() / self.width, 8, |range| {
            let mut y = vec![0.0; self.width];
            for r in range {
                let x = &x[r * self.width..][..self.width];
                // SAFETY: 行ごとに別の場所を書く
                unsafe {
                    match norm {
                        None => writer.put(r, x),
                        Some(norm) => {
                            math::layer_norm(x, norm, self.eps, &mut y);
                            writer.put(r, &y);
                        }
                    }
                }
            }
        });
    }
}

impl Projector {
    pub fn load(l: &Loader, name: &str) -> Result<Self, Error> {
        let width = l.file.size("irodori-tts.text.hidden_size")?;
        let out = l.file.size("irodori-tts.text.dim")?;
        let inner = l.file.shape(&format!("{name}.proj.res_up.bias"))?[0];
        Ok(Projector {
            proj: l.linear(&format!("{name}.proj"), width, out)?,
            res_norm: l.floats(&format!("{name}.proj.res_norm"), &[width])?,
            res_up: l.linear(&format!("{name}.proj.res_up"), width, inner)?,
            res_down: l.linear(&format!("{name}.proj.res_down"), inner, out)?,
            norm: l.floats(&format!("{name}.norm"), &[out])?,
            eps: l.file.number("irodori-tts.norm_eps")? as f32,
        })
    }

    pub fn run(&self, pool: &Pool, mut x: Vec<f32>) -> Vec<f32> {
        let mut out = apply(pool, &self.proj, &x);
        for x in x.chunks_exact_mut(self.res_norm.len()) {
            math::rms_norm(x, &self.res_norm, self.eps);
        }
        let mut inner = apply(pool, &self.res_up, &x);
        math::silu_all(&mut inner);
        math::add(&mut out, &apply(pool, &self.res_down, &inner));
        for x in out.chunks_exact_mut(self.norm.len()) {
            math::rms_norm(x, &self.norm, self.eps);
        }
        out
    }
}
