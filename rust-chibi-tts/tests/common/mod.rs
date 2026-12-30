//! 公開モデルがなくても計算を確かめられるように、同じ形式で中身が乱数のモデルを作る。

pub struct Shape {
    pub channels: usize,
    pub heads: usize,
    pub feedforward: usize,
    pub predictor: usize,
    /// encoder、prosody_stack、acoustic_stack の層の数。
    pub layers: [usize; 3],
}

/// CI で毎回動かす小さなモデル。
pub const SMALL: Shape = Shape { channels: 32, heads: 2, feedforward: 64, predictor: 32, layers: [2, 1, 2] };

const SYMBOLS: &str = "<pad> <bos> <eos> <sp> <unk> _ ? ! a i u e o A I U E O k g s z t d n h b p m y r w f j v N cl \
                       sh ch ts ky gy hy by py my ny ry fy ty dy kw gw";

#[derive(Default)]
struct Writer {
    keys: Vec<u8>,
    key_count: u64,
    infos: Vec<u8>,
    data: Vec<u8>,
    tensor_count: u64,
    random: u64,
}

fn string(out: &mut Vec<u8>, text: &str) {
    out.extend((text.len() as u64).to_le_bytes());
    out.extend(text.as_bytes());
}

impl Writer {
    fn key(&mut self, name: &str, kind: u32) -> &mut Vec<u8> {
        self.key_count += 1;
        string(&mut self.keys, name);
        self.keys.extend(kind.to_le_bytes());
        &mut self.keys
    }

    fn u32(&mut self, name: &str, value: usize) {
        self.key(name, 4).extend((value as u32).to_le_bytes());
    }

    fn f32(&mut self, name: &str, value: f32) {
        self.key(name, 6).extend(value.to_le_bytes());
    }

    fn str(&mut self, name: &str, value: &str) {
        string(self.key(name, 8), value);
    }

    fn array(&mut self, name: &str, kind: u32, count: usize) -> &mut Vec<u8> {
        let out = self.key(name, 9);
        out.extend(kind.to_le_bytes());
        out.extend((count as u64).to_le_bytes());
        out
    }

    fn strings(&mut self, name: &str, values: &[&str]) {
        let out = self.array(name, 8, values.len());
        for value in values {
            string(out, value);
        }
    }

    fn info(&mut self, name: &str, shape: &[usize], kind: u32) {
        self.data.resize(self.data.len().next_multiple_of(32), 0);
        self.tensor_count += 1;
        string(&mut self.infos, name);
        self.infos.extend((shape.len() as u32).to_le_bytes());
        for size in shape.iter().rev() {
            self.infos.extend((*size as u64).to_le_bytes());
        }
        self.infos.extend(kind.to_le_bytes());
        self.infos.extend((self.data.len() as u64).to_le_bytes());
    }

    fn next(&mut self) -> u64 {
        // splitmix64
        self.random = self.random.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.random;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// `center` を中心に、±`spread` の範囲の乱数。
    fn floats(&mut self, name: &str, shape: &[usize], center: f32, spread: f32) {
        self.info(name, shape, 0);
        for _ in 0..shape.iter().product() {
            let unit = (self.next() >> 40) as f32 / (1u64 << 24) as f32;
            self.data.extend((center + spread * (2.0 * unit - 1.0)).to_le_bytes());
        }
    }

    /// ±`spread` くらいの範囲の、4 ビット(Q4_1)の乱数。
    fn q4(&mut self, name: &str, shape: &[usize], spread: f32) {
        self.info(name, shape, 3);
        for _ in 0..shape.iter().product::<usize>() / 32 {
            self.data.extend(half(spread / 7.5).to_le_bytes());
            self.data.extend(half(-spread).to_le_bytes());
            for _ in 0..2 {
                let bytes = self.next().to_le_bytes();
                self.data.extend(bytes);
            }
        }
    }

    fn norm(&mut self, name: &str, width: usize) {
        self.floats(&format!("{name}.weight"), &[width], 1.0, 0.3);
        self.floats(&format!("{name}.bias"), &[width], 0.0, 0.3);
    }

    fn matrix(&mut self, name: &str, inputs: usize, outputs: usize) {
        self.q4(&format!("{name}.weight"), &[outputs, inputs], (3.0 / inputs as f32).sqrt());
        self.floats(&format!("{name}.bias"), &[outputs], 0.0, 0.1);
    }

    /// 4 ビットにしない行列。
    fn small(&mut self, name: &str, inputs: usize, outputs: usize, spread: f32) {
        self.floats(&format!("{name}.weight"), &[outputs, inputs], 0.0, spread);
        self.floats(&format!("{name}.bias"), &[outputs], 0.0, spread);
    }

    fn finish(self) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend(self.tensor_count.to_le_bytes());
        out.extend(self.key_count.to_le_bytes());
        out.extend(self.keys);
        out.extend(self.infos);
        out.resize(out.len().next_multiple_of(32), 0);
        out.extend(self.data);
        out
    }
}

/// 32 ビット小数を 16 ビット小数にする(細かい桁は切り捨てる)。
fn half(value: f32) -> u16 {
    let bits = value.to_bits();
    let exponent = (bits >> 23 & 255) as i32 - 112;
    assert!((1..31).contains(&exponent));
    (bits >> 16 & 0x8000) as u16 | (exponent as u16) << 10 | (bits >> 13 & 1023) as u16
}

pub fn model(s: &Shape) -> Vec<u8> {
    let mut w = Writer::default();
    w.str("general.architecture", "chibi-tts");
    w.u32("chibi.layout", 2);
    w.str("chibi-tts.input.layout", "ja-l1-1");
    w.str("chibi-tts.input.devoice", "devoice-v2");
    w.strings("chibi-tts.input.symbols", &SYMBOLS.split(' ').collect::<Vec<_>>());
    w.strings("chibi-tts.voices", &["swaying", "steady"]);
    let sway = w.array("chibi-tts.phase_noise", 6, 2);
    sway.extend(0.6f32.to_le_bytes());
    sway.extend(0f32.to_le_bytes());
    let ints = [
        ("input.pitch_values", 4),
        ("sample_rate", 24_000),
        ("hop", 256),
        ("channels", s.channels),
        ("heads", s.heads),
        ("feedforward", s.feedforward),
        ("kernel", 7),
        ("encoder_layers", s.layers[0]),
        ("prosody_layers", s.layers[1]),
        ("acoustic_layers", s.layers[2]),
        ("predictor_channels", s.predictor),
        ("synth_fft", 512),
        ("synth_hop", 128),
        ("noise_fft", 256),
        ("noise_hop", 64),
        ("cep_causal", 80),
        ("cep_anti", 16),
        ("noise_cep", 32),
        ("phase_noise_smooth", 2),
        ("max_tokens", 512),
        ("max_frames", 3000),
    ];
    for (name, value) in ints {
        w.u32(&format!("chibi-tts.{name}"), value);
    }
    let floats = [
        ("f0_min", 50.0),
        ("f0_max", 1100.0),
        ("pitch_reference_hz", 200.0),
        ("harmonic_limit", 0.47),
        ("phase_noise_start", 500.0),
        ("phase_noise_full", 2000.0),
    ];
    for (name, value) in floats {
        w.f32(&format!("chibi-tts.{name}"), value);
    }

    let (c, p) = (s.channels, s.predictor);
    w.q4("tokens.weight", &[53, c], 1.0);
    for (name, rows) in [("stress", 4), ("voices", 2), ("frame_voices", 2)] {
        w.floats(&format!("{name}.weight"), &[rows, c], 0.0, 1.0);
    }
    for (name, layers) in ["encoder", "prosody_stack", "acoustic_stack"].iter().zip(s.layers) {
        for k in 0..layers {
            let at = format!("{name}.blocks.{k}");
            w.norm(&format!("{at}.norm1"), c);
            w.matrix(&format!("{at}.attention.qkv"), c, 3 * c);
            w.matrix(&format!("{at}.attention.out"), c, c);
            w.norm(&format!("{at}.norm2"), c);
            w.floats(&format!("{at}.depthwise.weight"), &[c, 7], 0.0, 0.6);
            w.floats(&format!("{at}.depthwise.bias"), &[c], 0.0, 0.1);
            w.matrix(&format!("{at}.expand"), c, s.feedforward);
            w.matrix(&format!("{at}.project"), s.feedforward, c);
        }
        w.norm(&format!("{name}.norm"), c);
    }
    w.matrix("duration.conv1", 3 * c, p);
    w.norm("duration.norm1", p);
    w.matrix("duration.conv2", 3 * p, p);
    w.norm("duration.norm2", p);
    // 1 つの記号が 6 フレームくらいになるようにする
    w.floats("duration.out.weight", &[2, p], 0.0, 0.1);
    w.floats("duration.out.bias", &[2], 2.0, 0.0);
    w.small("frame_position", 3, c, 1.0);
    w.small("prosody_head", c, 3, 1.0);
    w.small("prosody_projection", 3, c, 1.0);
    w.small("vocoder.harmonic", c, 98, 0.4);
    w.small("vocoder.noise", c, 36, 0.4);
    w.finish()
}

/// 英単語の辞書。
pub const WORDS: &str = "chibi-yomi-words 2\ncool\tクール\n";

/// 読みのモデル。読みはでたらめになる。
pub fn yomi() -> Vec<u8> {
    const D: usize = 32;
    let chars = ["<unk>", "今", "日", "は", "雨", "で", "す", "。", "、", "?", "ア", "イ"];
    let kana = ["<blank>", "ア", "イ", "ウ", "エ", "オ", "カ", "キョ", "コ", "シ", "ス", "ン", "ッ"];
    let moras = ["<unk>", "ア", "イ", "ウ", "エ", "オ", "カ", "キョ", "コ", "シ", "ス", "ン"];
    let mut w = Writer { random: 6, ..Default::default() };
    w.str("general.architecture", "chibi-yomi");
    w.u32("chibi.layout", 2);
    w.str("chibi-yomi.layout", "ja-l1-1");
    w.str("chibi-yomi.activation", "relu");
    w.f32("chibi-yomi.layer_norm_eps", 1e-5);
    let ints = [
        ("d", D),
        ("emb", D),
        ("heads", 2),
        ("k", 3),
        ("ff", 64),
        ("layers", 2),
        ("slot_layers", 1),
        ("accent_layers", 2),
        ("accent_ff", 32),
        ("max_chars", 24),
        ("accent_max_moras", 72),
    ];
    for (name, value) in ints {
        w.u32(&format!("chibi-yomi.{name}"), value);
    }
    w.strings("chibi-yomi.chars", &chars);
    w.strings("chibi-yomi.tokens", &kana);
    w.strings("chibi-yomi.moras", &moras);
    w.strings("chibi-yomi.boundaries", &["", "/", "_"]);

    let tables = [
        ("embed.0", chars.len()),
        ("embed.1", D),
        ("pos", 24),
        ("slot", 3),
        ("accent.embed", moras.len()),
        ("accent.pos", 72),
    ];
    for (name, rows) in tables {
        w.q4(&format!("{name}.weight"), &[rows, D], 1.0);
    }
    for (name, layers, ff) in [("encoder", 2, 64), ("slot_encoder", 1, 64), ("accent.decoder", 2, 32)] {
        for k in 0..layers {
            let at = format!("{name}.layers.{k}");
            let decoder = name == "accent.decoder";
            for attention in ["self_attn", "multihead_attn"].iter().take(1 + usize::from(decoder)) {
                w.q4(&format!("{at}.{attention}.in_proj_weight"), &[3 * D, D], 0.3);
                w.floats(&format!("{at}.{attention}.in_proj_bias"), &[3 * D], 0.0, 0.1);
                w.matrix(&format!("{at}.{attention}.out_proj"), D, D);
            }
            w.matrix(&format!("{at}.linear1"), D, ff);
            w.matrix(&format!("{at}.linear2"), ff, D);
            for norm in ["norm1", "norm2", "norm3"].iter().take(2 + usize::from(decoder)) {
                w.norm(&format!("{at}.{norm}"), D);
            }
        }
    }
    w.matrix("expand", D, 3 * D);
    w.norm("norm", D);
    w.small("out", D, kana.len(), 1.0);
    w.norm("accent.norm", D);
    w.small("accent.fall", D, 2, 1.0);
    w.small("accent.boundary", D, 3, 1.0);
    w.small("accent.long", D, 2, 1.0);
    w.finish()
}
