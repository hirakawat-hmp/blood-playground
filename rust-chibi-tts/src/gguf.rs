//! GGUF ファイルの読み込み。chibi-tts が使う型だけに対応する。

use crate::simd::wide;
use std::collections::HashMap;

use crate::Error;

const MAGIC: u32 = u32::from_le_bytes(*b"GGUF");
const BLOCK: usize = 32;

const F32: u32 = 0;
const F16: u32 = 1;
const Q4_1: u32 = 3;
const Q8_0: u32 = 8;

#[derive(Clone, Debug, PartialEq)]
enum Value {
    U32(u32),
    F32(f32),
    Str(String),
    Array(Vec<Value>),
    /// chibi-tts が使わない型。読み飛ばすためだけにある。
    Other,
}

struct Info {
    /// PyTorch と同じ順(外側の次元が先)。
    shape: Vec<usize>,
    kind: u32,
    offset: usize,
}

pub struct Gguf<'a> {
    data: &'a [u8],
    values: HashMap<String, Value>,
    tensors: HashMap<String, Info>,
}

fn bad(why: impl Into<String>) -> Error {
    Error::Model(why.into())
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, count: usize) -> Result<&'a [u8], Error> {
        let end = self.at.checked_add(count);
        let piece = end.and_then(|end| self.bytes.get(self.at..end));
        let piece = piece.ok_or_else(|| bad("ファイルが途中で切れています"))?;
        self.at += count;
        Ok(piece)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], Error> {
        Ok(self.take(N)?.try_into().expect("take は指定した長さを返す"))
    }

    fn u32(&mut self) -> Result<u32, Error> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn size(&mut self) -> Result<usize, Error> {
        usize::try_from(u64::from_le_bytes(self.array()?)).map_err(|_| bad("大きすぎる値があります"))
    }

    fn string(&mut self) -> Result<String, Error> {
        let length = self.size()?;
        let bytes = self.take(length)?.to_vec();
        String::from_utf8(bytes).map_err(|_| bad("UTF-8 でない文字列があります"))
    }

    fn value(&mut self, kind: u32) -> Result<Value, Error> {
        let skip = match kind {
            4 => return Ok(Value::U32(self.u32()?)),
            6 => return Ok(Value::F32(f32::from_le_bytes(self.array()?))),
            8 => return Ok(Value::Str(self.string()?)),
            9 => {
                let (inner, count) = (self.u32()?, self.size()?);
                if inner == 9 {
                    return Err(bad("入れ子の配列には対応していません"));
                }
                let items = (0..count).map(|_| self.value(inner));
                return Ok(Value::Array(items.collect::<Result<_, _>>()?));
            }
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            5 => 4,
            10..=12 => 8,
            _ => return Err(bad(format!("知らない型の値があります({kind})"))),
        };
        self.take(skip)?;
        Ok(Value::Other)
    }
}

impl<'a> Gguf<'a> {
    pub fn read(bytes: &'a [u8]) -> Result<Self, Error> {
        let mut r = Reader { bytes, at: 0 };
        if r.u32()? != MAGIC {
            return Err(bad("GGUF ファイルではありません"));
        }
        let version = r.u32()?;
        if !(2..=3).contains(&version) {
            return Err(bad(format!("GGUF の版 {version} には対応していません")));
        }
        let (tensor_count, value_count) = (r.size()?, r.size()?);
        let mut values = HashMap::new();
        for _ in 0..value_count {
            let key = r.string()?;
            let kind = r.u32()?;
            values.insert(key, r.value(kind)?);
        }
        let mut tensors = HashMap::new();
        for _ in 0..tensor_count {
            let name = r.string()?;
            let dims = r.u32()?;
            let mut shape = (0..dims).map(|_| r.size()).collect::<Result<Vec<_>, _>>()?;
            shape.reverse();
            let (kind, offset) = (r.u32()?, r.size()?);
            tensors.insert(name, Info { shape, kind, offset });
        }
        let alignment = match values.get("general.alignment") {
            Some(Value::U32(a)) if *a > 0 => *a as usize,
            Some(_) => return Err(bad("general.alignment が正しくありません")),
            None => 32,
        };
        let data = bytes.get(r.at.next_multiple_of(alignment)..).unwrap_or_default();
        Ok(Gguf { data, values, tensors })
    }

    fn get<T>(&self, key: &str, pick: impl Fn(&Value) -> Option<T>) -> Result<T, Error> {
        let value = self.values.get(key).ok_or_else(|| bad(format!("{key} がありません")))?;
        pick(value).ok_or_else(|| bad(format!("{key} の型が違います")))
    }

    pub fn u32(&self, key: &str) -> Result<u32, Error> {
        self.get(key, |v| if let Value::U32(x) = v { Some(*x) } else { None })
    }

    pub fn f32(&self, key: &str) -> Result<f32, Error> {
        self.get(key, |v| if let Value::F32(x) = v { Some(*x) } else { None })
    }

    pub fn string(&self, key: &str) -> Result<String, Error> {
        self.get(key, |v| if let Value::Str(x) = v { Some(x.clone()) } else { None })
    }

    pub fn strings(&self, key: &str) -> Result<Vec<String>, Error> {
        self.get(key, |v| {
            let Value::Array(items) = v else { return None };
            items.iter().map(|v| if let Value::Str(x) = v { Some(x.clone()) } else { None }).collect()
        })
    }

    pub fn f32s(&self, key: &str) -> Result<Vec<f32>, Error> {
        self.get(key, |v| {
            let Value::Array(items) = v else { return None };
            items.iter().map(|v| if let Value::F32(x) = v { Some(*x) } else { None }).collect()
        })
    }

    pub fn require(&self, key: &str, want: &str) -> Result<(), Error> {
        let got = self.string(key)?;
        if got == want { Ok(()) } else { Err(bad(format!("{key} が {got} です({want} のはず)"))) }
    }

    /// chibi-runtime 用に変換された、`name` のモデルのファイルか。
    pub fn require_model(&self, name: &str) -> Result<(), Error> {
        self.require("general.architecture", name)?;
        match self.u32("chibi.layout")? {
            2 => Ok(()),
            layout => Err(bad(format!("レイアウト {layout} には対応していません(2 だけ)"))),
        }
    }

    /// 重みを 32 ビット小数に展開して返す。形が `shape` と違えばエラーにする。
    pub fn tensor(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, Error> {
        let info = self.tensors.get(name).ok_or_else(|| bad(format!("{name} がありません")))?;
        if info.shape != shape {
            return Err(bad(format!("{name} の形が {:?} です({shape:?} のはず)", info.shape)));
        }
        let count: usize = shape.iter().product();
        // 1 かたまりのバイト数と、そこに入る値の数
        let (bytes, values) = match info.kind {
            F32 => (4, 1),
            F16 => (2, 1),
            Q8_0 => (2 + BLOCK, BLOCK),
            Q4_1 => (4 + BLOCK / 2, BLOCK),
            kind => return Err(bad(format!("{name} の型 {kind} には対応していません"))),
        };
        if !count.is_multiple_of(values) {
            return Err(bad(format!("{name} の大きさが {values} の倍数ではありません")));
        }
        let end = info.offset.checked_add(count / values * bytes);
        let raw = end.and_then(|end| self.data.get(info.offset..end));
        let raw = raw.ok_or_else(|| bad(format!("{name} の途中でファイルが切れています")))?;
        if info.kind == Q4_1 {
            return Ok(wide(|| nibbles(raw, count)));
        }
        let mut out = Vec::with_capacity(count);
        for block in raw.chunks_exact(bytes) {
            match info.kind {
                F32 => out.push(f32::from_le_bytes([block[0], block[1], block[2], block[3]])),
                F16 => out.push(half(block, 0)),
                _ => {
                    let scale = half(block, 0);
                    out.extend(block[2..].iter().map(|q| f32::from(q.cast_signed()) * scale));
                }
            }
        }
        Ok(out)
    }
}

/// 4 ビットの値を小数にする。かたまりごとに、前半 16 個が下位 4 ビット、後半 16 個が上位 4 ビットに入っている。
#[inline(always)]
fn nibbles(raw: &[u8], count: usize) -> Vec<f32> {
    let mut out = vec![0f32; count];
    let blocks = raw.as_chunks::<{ 4 + BLOCK / 2 }>().0;
    for (block, out) in blocks.iter().zip(out.as_chunks_mut::<BLOCK>().0) {
        let (scale, low) = (half(block, 0), half(block, 2));
        let (front, back) = out.split_at_mut(BLOCK / 2);
        for ((front, back), q) in front.iter_mut().zip(back).zip(&block[4..]) {
            *front = f32::from(q & 15) * scale + low;
            *back = f32::from(q >> 4) * scale + low;
        }
    }
    out
}

/// `bytes[at..]` の 16 ビット小数。
fn half(bytes: &[u8], at: usize) -> f32 {
    let bits = u32::from(u16::from_le_bytes([bytes[at], bytes[at + 1]]));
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

    fn file(kind: u32, count: u64, data: &[u8]) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend(1u64.to_le_bytes());
        out.extend(0u64.to_le_bytes());
        out.extend(1u64.to_le_bytes());
        out.push(b'w');
        out.extend(1u32.to_le_bytes());
        out.extend(count.to_le_bytes());
        out.extend(kind.to_le_bytes());
        out.extend(0u64.to_le_bytes());
        out.resize(out.len().next_multiple_of(32), 0);
        out.extend(data);
        out
    }

    #[test]
    fn half_floats() {
        let value = |bits: u16| half(&bits.to_le_bytes(), 0);
        assert_eq!(value(0x3c00), 1.0);
        assert_eq!(value(0xc000), -2.0);
        assert_eq!(value(0x3555), 0.333_251_95);
        assert_eq!(value(0x0001), 5.960_464_5e-8);
        assert_eq!(value(0x7c00), f32::INFINITY);
        assert_eq!(value(0x8000).to_bits(), (-0f32).to_bits());
    }

    #[test]
    fn q4_blocks() {
        // 刻み 0.25、最小値 -1。下位 4 ビットに 0..16、上位に 15..0 を入れる
        let mut data = vec![0x00, 0x34, 0x00, 0xbc];
        data.extend((0..16u8).map(|j| j | (15 - j) << 4));
        let bytes = file(Q4_1, 32, &data);
        let got = Gguf::read(&bytes).unwrap().tensor("w", &[32]).unwrap();
        let ramp = (0..16).chain((0..16).rev());
        assert_eq!(got, ramp.map(|j| j as f32 * 0.25 - 1.0).collect::<Vec<_>>());
    }

    #[test]
    fn q8_blocks() {
        let mut data = vec![0x00, 0x38, 1, 0xff, 127, 0x81];
        data.resize(34, 0);
        let bytes = file(Q8_0, 32, &data);
        let got = Gguf::read(&bytes).unwrap().tensor("w", &[32]).unwrap();
        assert_eq!(got[..5], [0.5, -0.5, 63.5, -63.5, 0.0]);
    }

    #[test]
    fn broken_files_are_errors() {
        let bytes = file(F32, 2, &[0; 8]);
        assert!(Gguf::read(&bytes).unwrap().tensor("w", &[2]).is_ok());
        assert!(Gguf::read(&bytes).unwrap().tensor("w", &[3]).is_err());
        assert!(Gguf::read(&bytes[..bytes.len() - 1]).unwrap().tensor("w", &[2]).is_err());
        assert!(Gguf::read(b"GGUF").is_err());
        assert!(Gguf::read(b"RIFF1234").is_err());
        // 長さの欄が壊れていても、メモリを確保しようとせずエラーになる
        let mut huge = bytes.clone();
        huge[16..24].fill(0xff);
        assert!(Gguf::read(&huge).is_err());
    }
}
