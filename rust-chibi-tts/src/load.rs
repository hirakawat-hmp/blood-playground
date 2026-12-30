//! ファイルの重みから、モデルの部品を作る。

use crate::matrix::Packed;
use crate::nn::{Attention, LayerNorm, Linear};
use crate::{Error, gguf::Gguf};

/// 読み込み中のファイルと、部品の作り方。
pub struct Loader<'a>(pub &'a Gguf<'a>);

impl Loader<'_> {
    pub fn table(&self, name: &str, rows: usize, width: usize) -> Result<Vec<f32>, Error> {
        self.0.tensor(&format!("{name}.weight"), &[rows, width])
    }

    pub fn linear(&self, name: &str, inputs: usize, outputs: usize) -> Result<Linear, Error> {
        let weight = self.table(name, outputs, inputs)?;
        let bias = self.0.tensor(&format!("{name}.bias"), &[outputs])?;
        Ok(Linear { weight: Packed::new(inputs, outputs, |i, o| weight[o * inputs + i]), bias })
    }

    /// q、k、v を作る行列は、`weight` と `bias` に縦に並んでいる。
    pub fn attention(
        &self,
        [weight, bias, out]: [String; 3],
        width: usize,
        heads: usize,
    ) -> Result<Attention, Error> {
        let weight = self.0.tensor(&weight, &[3 * width, width])?;
        let bias = self.0.tensor(&bias, &[3 * width])?;
        let part = |outputs: std::ops::Range<usize>| Linear {
            weight: Packed::new(width, outputs.len(), |i, o| weight[(outputs.start + o) * width + i]),
            bias: bias[outputs].to_vec(),
        };
        let (q, kv) = (part(0..width), part(width..3 * width));
        Ok(Attention { q, kv, out: self.linear(&out, width, width)?, heads })
    }

    pub fn norm(&self, name: &str, width: usize) -> Result<LayerNorm, Error> {
        let tensor = |part: &str| self.0.tensor(&format!("{name}.{part}"), &[width]);
        Ok(LayerNorm { weight: tensor("weight")?, bias: tensor("bias")? })
    }
}
