//! ファイルの重みから、モデルの部品を作る。

use crate::matrix::{Packed, Precision};
use crate::nn::{Attention, LayerNorm, Linear};
use crate::{Error, gguf::Gguf};

/// 読み込み中のファイルと、部品の作り方。
pub struct Loader<'a> {
    pub file: &'a Gguf<'a>,
    pub precision: Precision,
}

impl Loader<'_> {
    /// 数の少ない入口と出口の行列は、丸めても速くならないので、そのまま計算する。
    fn kind(&self, inputs: usize, outputs: usize) -> Precision {
        if inputs.is_multiple_of(4) && outputs.is_multiple_of(32) { self.precision } else { Precision::Exact }
    }

    pub fn table(&self, name: &str, rows: usize, width: usize) -> Result<Vec<f32>, Error> {
        self.file.tensor(&format!("{name}.weight"), &[rows, width])
    }

    pub fn linear(&self, name: &str, inputs: usize, outputs: usize) -> Result<Linear, Error> {
        let weight = self.table(name, outputs, inputs)?;
        let bias = self.file.tensor(&format!("{name}.bias"), &[outputs])?;
        Ok(Linear {
            weight: Packed::new(inputs, outputs, self.kind(inputs, outputs), |o, column| {
                column.copy_from_slice(&weight[o * inputs..][..inputs]);
            }),
            bias,
        })
    }

    /// q、k、v を作る行列は、`weight` と `bias` に縦に並んでいる。
    pub fn attention(
        &self,
        [weight, bias, out]: [String; 3],
        width: usize,
        heads: usize,
    ) -> Result<Attention, Error> {
        let weight = self.file.tensor(&weight, &[3 * width, width])?;
        let bias = self.file.tensor(&bias, &[3 * width])?;
        let part = |outputs: std::ops::Range<usize>| Linear {
            weight: Packed::new(width, outputs.len(), self.kind(width, outputs.len()), |o, column| {
                column.copy_from_slice(&weight[(outputs.start + o) * width..][..width]);
            }),
            bias: bias[outputs].to_vec(),
        };
        let (q, kv) = (part(0..width), part(width..3 * width));
        Ok(Attention { q, kv, out: self.linear(&out, width, width)?, precision: self.precision, heads })
    }

    pub fn norm(&self, name: &str, width: usize) -> Result<LayerNorm, Error> {
        let tensor = |part: &str| self.file.tensor(&format!("{name}.{part}"), &[width]);
        Ok(LayerNorm { weight: tensor("weight")?, bias: tensor("bias")? })
    }
}
