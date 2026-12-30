//! WAV ファイルの書き出し。

/// 1 チャンネルの音声を、32 ビット小数の WAV ファイルの中身にする。
pub fn encode(audio: &[f32], sample_rate: u32) -> Vec<u8> {
    let data = 4 * audio.len() as u32;
    let mut out = Vec::with_capacity(58 + data as usize);
    out.extend(b"RIFF");
    out.extend((50 + data).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(18u32.to_le_bytes());
    // 形式 3 は小数
    out.extend(3u16.to_le_bytes());
    out.extend(1u16.to_le_bytes());
    out.extend(sample_rate.to_le_bytes());
    out.extend((4 * sample_rate).to_le_bytes());
    out.extend(4u16.to_le_bytes());
    out.extend(32u16.to_le_bytes());
    out.extend(0u16.to_le_bytes());
    // 小数の形式では、サンプル数を fact に書く決まり
    out.extend(b"fact");
    out.extend(4u32.to_le_bytes());
    out.extend((audio.len() as u32).to_le_bytes());
    out.extend(b"data");
    out.extend(data.to_le_bytes());
    out.extend(audio.iter().flat_map(|v| v.to_le_bytes()));
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn sizes_match_the_file() {
        let bytes = super::encode(&[0.5, -1.0], 24_000);
        let u32_at = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
        assert_eq!(u32_at(4), bytes.len() - 8);
        assert_eq!(u32_at(54), 8);
        assert_eq!(bytes[58..62], 0.5f32.to_le_bytes());
    }
}
