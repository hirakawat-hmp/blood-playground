//! ファイルの重みから、モデルの部品を作る。

use crate::Error;
use crate::gguf::Gguf;
use crate::kernels::Format;
use crate::linear::Weights;
use crate::math::Snake;
use crate::pool::Pool;

/// 読み込み中のファイルと、部品の作り方。
#[derive(Clone, Copy)]
pub struct Loader<'a> {
    pub file: &'a Gguf,
    pub pool: &'a Pool,
    /// 8 ビットに丸めず、32 ビット小数で計算する。
    pub exact: bool,
}

impl Loader<'_> {
    pub fn exact(self) -> Self {
        Loader { exact: true, ..self }
    }

    pub fn format(&self) -> Format {
        if self.exact { Format::F32 } else { Format::Int8 }
    }

    pub fn floats(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, Error> {
        self.file.floats(name, shape)
    }

    /// 足す値のない行列。
    pub fn matrix(&self, name: &str, inputs: usize, outputs: usize) -> Result<Weights, Error> {
        self.weights(name, None, inputs, outputs)
    }

    /// `name.weight` を掛けて `name.bias` を足す。
    pub fn linear(&self, name: &str, inputs: usize, outputs: usize) -> Result<Weights, Error> {
        let bias = self.floats(&format!("{name}.bias"), &[outputs])?;
        self.weights(&format!("{name}.weight"), Some(bias), inputs, outputs)
    }

    pub fn weights(
        &self,
        name: &str,
        bias: Option<Vec<f32>>,
        inputs: usize,
        outputs: usize,
    ) -> Result<Weights, Error> {
        let tensor = self.file.tensor(name, &[outputs, inputs])?;
        let fill = |_: usize, o: usize, row: &mut [f32]| tensor.row(o, row);
        Ok(Weights::new(self.pool, self.format(), [1, outputs, inputs], bias, fill))
    }

    /// 幅 `width` の畳み込み。ずらした入力に 1 枚ずつ掛ける。
    pub fn convolution(&self, name: &str, width: usize, channels: usize) -> Result<Weights, Error> {
        let bias = self.floats(&format!("{name}.bias"), &[channels])?;
        let tensor = self.file.tensor(&format!("{name}.weight"), &[width, channels, channels])?;
        let fill = |tap: usize, o: usize, row: &mut [f32]| tensor.row(tap * channels + o, row);
        Ok(Weights::new(self.pool, self.format(), [width, channels, channels], Some(bias), fill))
    }

    /// 幅 `width` の畳み込みを、続く `width` 行をつなげた入力に掛ける 1 枚の行列にする。
    pub fn wide_convolution(
        &self,
        name: &str,
        width: usize,
        inputs: usize,
        outputs: usize,
    ) -> Result<Weights, Error> {
        let bias = self.floats(&format!("{name}.bias"), &[outputs])?;
        let tensor = self.file.tensor(&format!("{name}.weight"), &[width, outputs, inputs])?;
        let fill = |_: usize, o: usize, row: &mut [f32]| {
            for (tap, row) in row.chunks_exact_mut(inputs).enumerate() {
                tensor.row(tap * outputs + o, row);
            }
        };
        Ok(Weights::new(self.pool, self.format(), [1, outputs, width * inputs], Some(bias), fill))
    }

    pub fn snake(&self, name: &str, channels: usize) -> Result<Snake, Error> {
        let load = |part: &str| self.floats(&format!("{name}.{part}"), &[channels]);
        Ok(Snake::new(load("alpha")?, load("inv_alpha")?))
    }
}
