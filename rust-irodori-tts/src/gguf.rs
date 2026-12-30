//! GGUF ファイルの読み込み。重みは使うときに、そのぶんだけファイルから読む。

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Mutex;

use crate::Error;

const MAGIC: u32 = u32::from_le_bytes(*b"GGUF");
/// Q8_0 は、32 個ごとに目盛り(16 ビット小数)を 1 つ持つ。
const BLOCK: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    F32,
    F16,
    Q8,
}

#[derive(Debug)]
enum Value {
    /// 整数、小数、真偽値。
    Number(f64),
    Text(String),
    Numbers(Vec<f64>),
    Texts(Vec<String>),
}

#[derive(Debug)]
struct Info {
    /// PyTorch と同じ順(外側の次元が先)。
    shape: Vec<usize>,
    kind: u32,
    offset: u64,
}

pub struct Gguf {
    file: Mutex<File>,
    start: u64,
    size: u64,
    values: HashMap<String, Value>,
    tensors: HashMap<String, Info>,
}

/// ファイルから読んだ重み。値はまだ展開していない。
pub struct Tensor {
    kind: Kind,
    width: usize,
    bytes: Vec<u8>,
}

fn bad(why: impl Into<String>) -> Error {
    Error::Model(why.into())
}

struct Header<R> {
    from: R,
    at: u64,
    size: u64,
}

impl<R: Read> Header<R> {
    fn take(&mut self, count: u64) -> Result<Vec<u8>, Error> {
        // 長さの欄が壊れていても、ファイルより大きなメモリは確保しない
        if count > self.size - self.at {
            return Err(bad("ファイルが途中で切れています"));
        }
        let mut bytes = vec![0; count as usize];
        self.from.read_exact(&mut bytes).map_err(|e| bad(e.to_string()))?;
        self.at += count;
        Ok(bytes)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], Error> {
        Ok(self.take(N as u64)?.try_into().expect("take は指定した長さを返す"))
    }

    fn u32(&mut self) -> Result<u32, Error> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn u64(&mut self) -> Result<u64, Error> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    fn string(&mut self) -> Result<String, Error> {
        let length = self.u64()?;
        String::from_utf8(self.take(length)?).map_err(|_| bad("UTF-8 でない文字列があります"))
    }

    fn number(&mut self, kind: u32) -> Result<f64, Error> {
        Ok(match kind {
            0 | 7 => f64::from(self.array::<1>()?[0]),
            1 => f64::from(i8::from_le_bytes(self.array()?)),
            2 => f64::from(u16::from_le_bytes(self.array()?)),
            3 => f64::from(i16::from_le_bytes(self.array()?)),
            4 => f64::from(self.u32()?),
            5 => f64::from(i32::from_le_bytes(self.array()?)),
            6 => f64::from(f32::from_le_bytes(self.array()?)),
            10 => self.u64()? as f64,
            11 => i64::from_le_bytes(self.array()?) as f64,
            12 => f64::from_le_bytes(self.array()?),
            _ => return Err(bad(format!("知らない型の値があります({kind})"))),
        })
    }

    fn value(&mut self) -> Result<Value, Error> {
        match self.u32()? {
            8 => Ok(Value::Text(self.string()?)),
            9 => {
                let (inner, count) = (self.u32()?, self.u64()?);
                match inner {
                    8 => Ok(Value::Texts((0..count).map(|_| self.string()).collect::<Result<_, _>>()?)),
                    _ => {
                        Ok(Value::Numbers((0..count).map(|_| self.number(inner)).collect::<Result<_, _>>()?))
                    }
                }
            }
            kind => Ok(Value::Number(self.number(kind)?)),
        }
    }
}

impl Gguf {
    pub fn open(path: &Path) -> Result<Self, Error> {
        let io = |e: std::io::Error| bad(e.to_string());
        let file = File::open(path).map_err(io)?;
        let size = file.metadata().map_err(io)?.len();
        let mut r = Header { from: BufReader::with_capacity(1 << 20, file), at: 0, size };
        if r.u32()? != MAGIC {
            return Err(bad("GGUF ファイルではありません"));
        }
        let version = r.u32()?;
        if !(2..=3).contains(&version) {
            return Err(bad(format!("GGUF の版 {version} には対応していません")));
        }
        let (tensor_count, value_count) = (r.u64()?, r.u64()?);
        let mut values = HashMap::new();
        for _ in 0..value_count {
            values.insert(r.string()?, r.value()?);
        }
        let mut tensors = HashMap::new();
        for _ in 0..tensor_count {
            let name = r.string()?;
            let dims = r.u32()?;
            let mut shape = (0..dims).map(|_| Ok(r.u64()? as usize)).collect::<Result<Vec<_>, Error>>()?;
            shape.reverse();
            tensors.insert(name, Info { shape, kind: r.u32()?, offset: r.u64()? });
        }
        let alignment = match values.get("general.alignment") {
            Some(Value::Number(a)) if *a >= 1.0 => *a as u64,
            Some(_) => return Err(bad("general.alignment が正しくありません")),
            None => 32,
        };
        let start = r.at.next_multiple_of(alignment);
        Ok(Gguf { file: Mutex::new(r.from.into_inner()), start, size, values, tensors })
    }

    fn get<'a, T>(&'a self, key: &str, pick: impl Fn(&'a Value) -> Option<T>) -> Result<T, Error> {
        let value = self.values.get(key).ok_or_else(|| bad(format!("{key} がありません")))?;
        pick(value).ok_or_else(|| bad(format!("{key} の型が違います")))
    }

    pub fn number(&self, key: &str) -> Result<f64, Error> {
        self.get(key, |v| if let Value::Number(x) = v { Some(*x) } else { None })
    }

    pub fn size(&self, key: &str) -> Result<usize, Error> {
        let x = self.number(key)?;
        if (1.0..1e9).contains(&x) && x.fract() == 0.0 {
            Ok(x as usize)
        } else {
            Err(bad(format!("{key} が正しくありません({x})")))
        }
    }

    /// 書いてなければ偽とみなす。
    pub fn flag(&self, key: &str) -> bool {
        self.number(key).is_ok_and(|x| x != 0.0)
    }

    pub fn text(&self, key: &str) -> Result<&str, Error> {
        self.get(key, |v| if let Value::Text(x) = v { Some(x.as_str()) } else { None })
    }

    pub fn numbers(&self, key: &str) -> Result<&[f64], Error> {
        self.get(key, |v| if let Value::Numbers(x) = v { Some(x.as_slice()) } else { None })
    }

    pub fn texts(&self, key: &str) -> Result<&[String], Error> {
        self.get(key, |v| if let Value::Texts(x) = v { Some(x.as_slice()) } else { None })
    }

    pub fn require(&self, key: &str, want: &str) -> Result<(), Error> {
        let got = self.text(key)?;
        if got == want {
            Ok(())
        } else {
            Err(bad(format!("{key} が {got} です(対応しているのは {want})")))
        }
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn shape(&self, name: &str) -> Result<&[usize], Error> {
        self.tensors.get(name).map(|t| t.shape.as_slice()).ok_or_else(|| bad(format!("{name} がありません")))
    }

    /// 重み全体を読む。形が `shape` と違えばエラーにする。
    pub fn tensor(&self, name: &str, shape: &[usize]) -> Result<Tensor, Error> {
        let got = self.shape(name)?;
        if got != shape {
            return Err(bad(format!("{name} の形が {got:?} です({shape:?} のはず)")));
        }
        self.rows(name, 0, shape[..shape.len() - 1].iter().product())
    }

    /// 全部を 32 ビット小数にして読む。
    pub fn floats(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, Error> {
        let tensor = self.tensor(name, shape)?;
        let mut out = vec![0.0; shape.iter().product()];
        for (r, out) in out.chunks_exact_mut(tensor.width).enumerate() {
            tensor.row(r, out);
        }
        Ok(out)
    }

    /// 一番内側の次元を 1 行とみなし、`first` 行目から `count` 行を読む。
    pub fn rows(&self, name: &str, first: usize, count: usize) -> Result<Tensor, Error> {
        let info = self.tensors.get(name).ok_or_else(|| bad(format!("{name} がありません")))?;
        let width = info.shape.last().copied().unwrap_or(0);
        let total: usize = info.shape[..info.shape.len().max(1) - 1].iter().product();
        let kind = match info.kind {
            0 => Kind::F32,
            1 => Kind::F16,
            8 if width.is_multiple_of(BLOCK) => Kind::Q8,
            kind => return Err(bad(format!("{name} の型 {kind} には対応していません"))),
        };
        if width == 0 || first + count > total {
            return Err(bad(format!("{name} に {first} 行目から {count} 行はありません")));
        }
        let row = row_bytes(kind, width);
        let offset = self.start.checked_add(info.offset).and_then(|o| o.checked_add((first * row) as u64));
        let length = count * row;
        let offset = offset
            .filter(|o| o.checked_add(length as u64).is_some_and(|end| end <= self.size))
            .ok_or_else(|| bad(format!("{name} の途中でファイルが切れています")))?;
        let mut bytes = vec![0; length];
        let mut file = self.file.lock().unwrap_or_else(|e| e.into_inner());
        file.seek(SeekFrom::Start(offset))
            .and_then(|_| file.read_exact(&mut bytes))
            .map_err(|e| bad(format!("{name}: {e}")))?;
        Ok(Tensor { kind, width, bytes })
    }
}

fn row_bytes(kind: Kind, width: usize) -> usize {
    match kind {
        Kind::F32 => 4 * width,
        Kind::F16 => 2 * width,
        Kind::Q8 => width / BLOCK * (2 + BLOCK),
    }
}

impl Tensor {
    /// `r` 行目を 32 ビット小数にして書く。
    pub fn row(&self, r: usize, out: &mut [f32]) {
        let size = row_bytes(self.kind, self.width);
        let bytes = &self.bytes[r * size..][..size];
        assert_eq!(out.len(), self.width);
        match self.kind {
            Kind::F32 => {
                for (o, b) in out.iter_mut().zip(bytes.as_chunks::<4>().0) {
                    *o = f32::from_le_bytes(*b);
                }
            }
            Kind::F16 => {
                for (o, b) in out.iter_mut().zip(bytes.as_chunks::<2>().0) {
                    *o = half(*b);
                }
            }
            Kind::Q8 => {
                let blocks = bytes.as_chunks::<{ 2 + BLOCK }>().0;
                for (o, b) in out.as_chunks_mut::<BLOCK>().0.iter_mut().zip(blocks) {
                    let scale = half([b[0], b[1]]);
                    for (o, q) in o.iter_mut().zip(&b[2..]) {
                        *o = f32::from(q.cast_signed()) * scale;
                    }
                }
            }
        }
    }
}

/// 16 ビット小数。
fn half(bytes: [u8; 2]) -> f32 {
    let bits = u32::from(u16::from_le_bytes(bytes));
    let (sign, exponent, fraction) = (bits >> 15 << 31, bits >> 10 & 31, bits & 1023);
    let magnitude = match exponent {
        // 2^-24 の倍数
        0 => (fraction as f32 / 16_777_216.0).to_bits(),
        31 => 0x7f80_0000 | fraction << 13,
        _ => (exponent + 112) << 23 | fraction << 13,
    };
    f32::from_bits(sign | magnitude)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(kind: u32, shape: &[u64], data: &[u8]) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend(1u64.to_le_bytes());
        out.extend(1u64.to_le_bytes());
        let text = |out: &mut Vec<u8>, s: &str| {
            out.extend((s.len() as u64).to_le_bytes());
            out.extend(s.as_bytes());
        };
        text(&mut out, "list");
        out.extend(9u32.to_le_bytes());
        out.extend(5u32.to_le_bytes());
        out.extend(2u64.to_le_bytes());
        out.extend((-7i32).to_le_bytes());
        out.extend(8i32.to_le_bytes());
        text(&mut out, "w");
        out.extend((shape.len() as u32).to_le_bytes());
        shape.iter().rev().for_each(|d| out.extend(d.to_le_bytes()));
        out.extend(kind.to_le_bytes());
        out.extend(0u64.to_le_bytes());
        out.resize(out.len().next_multiple_of(32), 0);
        out.extend(data);
        out
    }

    fn open(bytes: &[u8]) -> Result<Gguf, Error> {
        static COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("rust-irodori-tts-{}-{n}.gguf", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let got = Gguf::open(&path);
        std::fs::remove_file(path).unwrap();
        got
    }

    #[test]
    fn half_floats() {
        let value = |bits: u16| half(bits.to_le_bytes());
        assert_eq!(value(0x3c00), 1.0);
        assert_eq!(value(0xc000), -2.0);
        assert_eq!(value(0x3555), 0.333_251_95);
        assert_eq!(value(0x0001), 5.960_464_5e-8);
        assert_eq!(value(0x7c00), f32::INFINITY);
    }

    #[test]
    fn reads_rows_of_each_kind() {
        let mut block = vec![0x00, 0x38, 1, 0xff, 127, 0x81];
        block.resize(34, 0);
        let got = open(&file(8, &[1, 32], &block)).unwrap();
        assert_eq!(got.numbers("list").unwrap(), [-7.0, 8.0]);
        assert_eq!(got.floats("w", &[1, 32]).unwrap()[..5], [0.5, -0.5, 63.5, -63.5, 0.0]);

        let floats: Vec<u8> = [1f32, 2.0, 3.0, 4.0].iter().flat_map(|x| x.to_le_bytes()).collect();
        let got = open(&file(0, &[2, 2], &floats)).unwrap();
        let mut row = [0.0; 2];
        got.rows("w", 1, 1).unwrap().row(0, &mut row);
        assert_eq!(row, [3.0, 4.0]);
        assert!(got.rows("w", 1, 2).is_err());
        assert!(got.floats("w", &[4]).is_err());
    }

    #[test]
    fn broken_files_are_errors() {
        let bytes = file(0, &[2], &[0; 8]);
        assert!(open(&bytes).unwrap().floats("w", &[2]).is_ok());
        assert!(open(&bytes[..bytes.len() - 1]).unwrap().floats("w", &[2]).is_err());
        assert!(open(b"GGUF").is_err());
        assert!(open(b"RIFF1234").is_err());
        let mut huge = bytes.clone();
        huge[24..32].fill(0xff);
        assert!(open(&huge).is_err());
    }
}
