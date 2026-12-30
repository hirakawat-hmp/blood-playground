//! 雑音。PyTorch の CPU 版の `torch.randn` と同じ乱数を使うので、同じ seed なら公式の実装と同じ音声になる。

const SIZE: usize = 624;

struct Mersenne {
    state: [u32; SIZE],
    at: usize,
}

impl Mersenne {
    fn new(seed: u32) -> Self {
        let mut state = [seed; SIZE];
        for i in 1..SIZE {
            let before = state[i - 1];
            state[i] = 1_812_433_253u32.wrapping_mul(before ^ before >> 30).wrapping_add(i as u32);
        }
        Mersenne { state, at: SIZE }
    }

    fn next(&mut self) -> u32 {
        if self.at == SIZE {
            for i in 0..SIZE {
                let y = self.state[i] & 0x8000_0000 | self.state[(i + 1) % SIZE] & 0x7fff_ffff;
                let twist = if y & 1 == 1 { 0x9908_b0df } else { 0 };
                self.state[i] = self.state[(i + 397) % SIZE] ^ y >> 1 ^ twist;
            }
            self.at = 0;
        }
        let y = self.state[self.at];
        self.at += 1;
        let y = y ^ y >> 11;
        let y = y ^ y << 7 & 0x9d2c_5680;
        let y = y ^ y << 15 & 0xefc6_0000;
        y ^ y >> 18
    }

    /// 0 以上 1 未満。
    fn uniform(&mut self) -> f32 {
        (self.next() & 0xff_ffff) as f32 / 16_777_216.0
    }
}

/// 平均 0、分散 1 の乱数を `count` 個。
pub fn normal(seed: u64, count: usize) -> Vec<f32> {
    // PyTorch も、seed の下位 32 ビットだけを使う
    let mut from = Mersenne::new(seed as u32);
    let mut out: Vec<f32> = (0..count.max(16)).map(|_| from.uniform()).collect();
    // 16 個ごとに、8 組の一様な乱数を 16 個の正規乱数に変える
    fn convert(x: &mut [f32]) {
        for j in 0..8 {
            let radius = (-2.0 * (1.0 - x[j]).ln()).sqrt();
            let angle = 2.0 * std::f32::consts::PI * x[j + 8];
            (x[j], x[j + 8]) = (radius * angle.cos(), radius * angle.sin());
        }
    }
    let end = out.len() / 16 * 16;
    out[..end].as_chunks_mut::<16>().0.iter_mut().for_each(|x| convert(x));
    if end < out.len() {
        // 端数があるときは、最後の 16 個を作り直す
        let from_last = out.len() - 16;
        out[from_last..].iter_mut().for_each(|x| *x = from.uniform());
        convert(&mut out[from_last..]);
    }
    out.truncate(count);
    out
}
