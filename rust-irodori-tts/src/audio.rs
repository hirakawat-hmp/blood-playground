//! WAV ファイルの読み書き、サンプリング周波数の変換、音量の調整。

use crate::Error;

/// モノラルの音声。
#[derive(Clone, Debug, PartialEq)]
pub struct Audio {
    pub samples: Vec<f32>,
    pub rate: u32,
}

impl Audio {
    /// WAV ファイルの中身を読む。8、16、24、32 ビットの整数と、32、64 ビットの小数に対応する。
    /// 複数のチャンネルは平均する。
    pub fn from_wav(bytes: &[u8]) -> Result<Self, Error> {
        let bad = |why: &str| Error::Input(format!("WAV ファイルを読めません({why})"));
        if bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
            return Err(bad("WAV ではない"));
        }
        let mut format = None;
        let mut at = 12;
        while let Some(head) = bytes.get(at..at + 8) {
            let size = u32::from_le_bytes([head[4], head[5], head[6], head[7]]) as usize;
            let body = &bytes[at + 8..];
            // 長さを書かずに流したファイルもあるので、終わりまでとみなす
            let body = &body[..size.min(body.len())];
            match &head[..4] {
                b"fmt " if body.len() >= 16 => {
                    let u16_at = |i: usize| u16::from_le_bytes([body[i], body[i + 1]]);
                    let rate = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
                    // 0xfffe は、本当の種類を後ろに書く形
                    let kind = if u16_at(0) == 0xfffe && body.len() >= 26 { u16_at(24) } else { u16_at(0) };
                    format = Some((kind, usize::from(u16_at(2)), rate, usize::from(u16_at(14))));
                }
                b"data" => {
                    let (kind, channels, rate, bits) = format.ok_or_else(|| bad("形式の説明がない"))?;
                    let value: fn(&[u8]) -> f64 = match (kind, bits) {
                        (1, 8) => |b| (f64::from(b[0]) - 128.0) / 128.0,
                        (1, 16) => |b| f64::from(i16::from_le_bytes([b[0], b[1]])) / 32_768.0,
                        (1, 24) => |b| f64::from(i32::from_le_bytes([0, b[0], b[1], b[2]])) / 2_147_483_648.0,
                        (1, 32) => {
                            |b| f64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]])) / 2_147_483_648.0
                        }
                        (3, 32) => |b| f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
                        (3, 64) => |b| f64::from_le_bytes(b.try_into().expect("8 バイトずつ渡す")),
                        _ => return Err(bad("対応していない形式")),
                    };
                    if channels == 0 || rate == 0 {
                        return Err(bad("チャンネルか周波数が 0"));
                    }
                    let mix =
                        |frame: &[u8]| frame.chunks_exact(bits / 8).map(value).sum::<f64>() / channels as f64;
                    let samples: Vec<f32> =
                        body.chunks_exact(channels * bits / 8).map(|f| mix(f) as f32).collect();
                    if samples.iter().any(|x| !x.is_finite()) {
                        return Err(bad("数でない値がある"));
                    }
                    return Ok(Audio { samples, rate });
                }
                _ => {}
            }
            at = at.saturating_add(8 + size.next_multiple_of(2));
        }
        Err(bad("音声がない"))
    }

    /// 32 ビット小数の WAV ファイルの中身にする。
    pub fn to_wav(&self) -> Vec<u8> {
        let data = 4 * self.samples.len() as u32;
        let mut out = Vec::with_capacity(58 + data as usize);
        out.extend(b"RIFF");
        out.extend((50 + data).to_le_bytes());
        out.extend(b"WAVEfmt ");
        out.extend(18u32.to_le_bytes());
        // 形式 3 は小数
        out.extend(3u16.to_le_bytes());
        out.extend(1u16.to_le_bytes());
        out.extend(self.rate.to_le_bytes());
        out.extend((4 * self.rate).to_le_bytes());
        out.extend(4u16.to_le_bytes());
        out.extend(32u16.to_le_bytes());
        out.extend(0u16.to_le_bytes());
        // 小数の形式では、サンプル数を fact に書く決まり
        out.extend(b"fact");
        out.extend(4u32.to_le_bytes());
        out.extend((self.samples.len() as u32).to_le_bytes());
        out.extend(b"data");
        out.extend(data.to_le_bytes());
        out.extend(self.samples.iter().flat_map(|v| v.to_le_bytes()));
        out
    }

    /// `rate` Hz にする。torchaudio の `resample` の既定と同じ計算。
    pub fn resample(&self, rate: u32) -> Audio {
        const ZEROS: f64 = 6.0;
        const ROLLOFF: f64 = 0.99;
        let gcd = {
            let (mut a, mut b) = (self.rate, rate);
            while b > 0 {
                (a, b) = (b, a % b);
            }
            a
        };
        let (from, to) = ((self.rate / gcd) as usize, (rate / gcd) as usize);
        if from == to {
            return self.clone();
        }
        let base = from.min(to) as f64 * ROLLOFF;
        let width = (ZEROS * from as f64 / base).ceil() as isize;
        let x = &self.samples;
        let count = (x.len() * to).div_ceil(from);
        // 出力の位置は to 通りにずれるので、そのぶんの係数を先に作る
        let taps = 2 * width.cast_unsigned() + from;
        let kernel = |phase: usize| {
            (0..taps).map(move |k| {
                let t = (k as f64 - width as f64) / from as f64 - phase as f64 / to as f64;
                let t = (t * base).clamp(-ZEROS, ZEROS);
                let window = (t * std::f64::consts::PI / ZEROS / 2.0).cos().powi(2);
                let t = t * std::f64::consts::PI;
                let sinc = if t == 0.0 { 1.0 } else { t.sin() / t };
                sinc * window * base / from as f64
            })
        };
        let kernels: Vec<Vec<f64>> = (0..to.min(count)).map(|p| kernel(p).collect()).collect();
        let sample = |m: usize| {
            let start = (m / to * from).cast_signed() - width;
            let skip = start.min(0).unsigned_abs();
            let x = &x[start.max(0).cast_unsigned().min(x.len())..];
            kernels[m % to][skip..].iter().zip(x).map(|(k, x)| k * f64::from(*x)).sum::<f64>() as f32
        };
        Audio { samples: (0..count).map(sample).collect(), rate }
    }

    /// 聞こえる大きさ(LUFS、ITU-R BS.1770)。短い音声は、0.5 秒まで無音を足して測る。
    fn loudness(&self) -> f64 {
        let rate = f64::from(self.rate);
        let mut x: Vec<f64> = self.samples.iter().map(|x| f64::from(*x)).collect();
        x.resize(x.len().max((0.5 * rate) as usize), 0.0);
        let filter = |x: &mut [f64], b: [f64; 3], a: [f64; 3]| {
            let (mut x1, mut x2, mut y1, mut y2) = (0.0, 0.0, 0.0, 0.0);
            for v in x {
                let y = (b[0] * *v + b[1] * x1 + b[2] * x2 - a[1] * y1 - a[2] * y2) / a[0];
                (x2, x1, y2, y1) = (x1, *v, y1, y);
                *v = y;
            }
        };
        // 高い音を 4 dB 上げる
        let gain = 10f64.powf(4.0 / 40.0);
        let w = 2.0 * std::f64::consts::PI * 1500.0 / rate;
        let (sin, cos) = w.sin_cos();
        let s = 2.0 * gain.sqrt() * sin / 2f64.sqrt();
        let (up, down) = (gain + 1.0, gain - 1.0);
        let b = [gain * (up + down * cos + s), -2.0 * gain * (down + up * cos), gain * (up + down * cos - s)];
        filter(&mut x, b, [up - down * cos + s, 2.0 * (down - up * cos), up - down * cos - s]);
        // 低い音を削る
        let (sin, cos) = (2.0 * std::f64::consts::PI * 38.0 / rate).sin_cos();
        let b = [(1.0 + cos) / 2.0, -(1.0 + cos), (1.0 + cos) / 2.0];
        filter(&mut x, b, [1.0 + sin, -2.0 * cos, 1.0 - sin]);

        // 0.4 秒ずつ、4 分の 3 を重ねて測り、小さすぎるところを除いて平均する
        let (block, step) = ((0.4 * rate) as usize, (0.1 * rate) as usize);
        let count = (x.len().max(block) - block).div_ceil(step) + 1;
        x.resize((count - 1) * step + block, 0.0);
        let powers: Vec<f64> = (0..count)
            .map(|i| x[i * step..][..block].iter().map(|x| x * x).sum::<f64>() / (0.4 * rate))
            .collect();
        let level = |power: f64| -0.691 + 10.0 * power.log10();
        let mean = |over: f64| {
            let loud: Vec<f64> = powers.iter().copied().filter(|p| level(*p) > over).collect();
            if loud.is_empty() { 0.0 } else { loud.iter().sum::<f64>() / loud.len() as f64 }
        };
        let found = level(mean((level(mean(-70.0)) - 10.0).max(-70.0)));
        if found.is_finite() { found.max(-70.0) } else { -70.0 }
    }

    /// 聞こえる大きさを `target` LUFS にする。最大が 1 を超えるときは、1 に収まるまで下げる。
    pub fn normalize(&mut self, target: f64) {
        let gain = 10f64.powf((target - self.loudness()) / 20.0) as f32;
        self.samples.iter_mut().for_each(|x| *x *= gain);
        self.limit();
    }

    /// 最大が 1 を超えるときだけ、全体を下げる。
    pub fn limit(&mut self) {
        let most = crate::math::largest(&self.samples);
        if most > 1.0 {
            self.samples.iter_mut().for_each(|x| *x /= most);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(rate: u32, seconds: f64, hz: f64) -> Audio {
        let count = (f64::from(rate) * seconds) as usize;
        let sample =
            |i: usize| (0.5 * (i as f64 * hz * 2.0 * std::f64::consts::PI / f64::from(rate)).sin()) as f32;
        Audio { samples: (0..count).map(sample).collect(), rate }
    }

    #[test]
    fn wav_round_trip() {
        let audio = tone(48_000, 0.01, 440.0);
        assert_eq!(Audio::from_wav(&audio.to_wav()).unwrap(), audio);
        assert!(Audio::from_wav(b"RIFF").is_err());
        assert!(Audio::from_wav(&audio.to_wav()[..40]).is_err());
    }

    #[test]
    fn stereo_integers_are_averaged() {
        let mut bytes = b"RIFF\0\0\0\0WAVEfmt \x10\0\0\0\x01\0\x02\0".to_vec();
        bytes.extend(16_000u32.to_le_bytes());
        bytes.extend([0; 6]);
        bytes.extend(16u16.to_le_bytes());
        bytes.extend(b"data\x04\0\0\0");
        bytes.extend(16_384i16.to_le_bytes());
        bytes.extend((-8_192i16).to_le_bytes());
        assert_eq!(Audio::from_wav(&bytes).unwrap(), Audio { samples: vec![0.125], rate: 16_000 });
    }

    #[test]
    fn resampling_keeps_the_tone() {
        for rate in [16_000, 44_100, 24_000] {
            let (got, want) = (tone(rate, 0.2, 440.0).resample(48_000), tone(48_000, 0.2, 440.0));
            assert_eq!(got.samples.len(), want.samples.len());
            for (g, w) in got.samples.iter().zip(&want.samples).skip(500).take(8_000) {
                assert!((g - w).abs() < 2e-3, "{rate} {g} {w}");
            }
        }
    }

    #[test]
    fn loudness_of_a_known_tone() {
        // 997 Hz の、最大が 1 の正弦波は -3.01 LUFS(BS.1770 の基準)。半分の大きさなら -9.03
        let mut audio = tone(48_000, 2.0, 997.0);
        assert!((audio.loudness() + 9.03).abs() < 0.1, "{}", audio.loudness());
        audio.normalize(-16.0);
        assert!((audio.loudness() + 16.0).abs() < 1e-3);
    }
}
