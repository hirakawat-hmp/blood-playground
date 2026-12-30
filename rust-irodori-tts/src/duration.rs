//! 音声の長さ(フレームの数)を、文章の特徴から決めるモデル。

use crate::Error;
use crate::latent::mean;
use crate::linear::{Weights, apply};
use crate::load::Loader;
use crate::math;
use crate::pool::Pool;

struct Layer {
    norm: Vec<f32>,
    /// 話者、声の説明、話し方の説明から、ずらす量、広げる量、門を作る。
    speaker: Weights,
    caption: Option<Weights>,
    style: Option<Weights>,
    act: Weights,
    up: Weights,
    down: Weights,
}

/// 正規化してから 1 つの値を出す。
struct Output {
    norm: Vec<f32>,
    proj: Weights,
}

/// `<fast>` のような、範囲を示すタグの組。
struct Scopes {
    pairs: Vec<(usize, usize)>,
    limit: f32,
    output: Output,
}

pub struct Duration {
    in_proj: Weights,
    layers: Vec<Layer>,
    output: Output,
    scopes: Option<Scopes>,
    /// `[ため息]` のような、まとめて長さを決める説明。
    brackets: Option<Output>,
    null_speaker: Vec<f32>,
    eps: f32,
}

/// 角括弧を含む記号の種類。
#[derive(Clone, Copy, Default)]
struct Brackets {
    any: bool,
    open: bool,
    /// 最初の括弧が `]`。
    closes_first: bool,
    /// 最後の括弧が `[`。
    left_open: bool,
    /// `[` のあとに `]` がある。
    closed: bool,
}

impl Brackets {
    fn of(token: &str) -> Self {
        let list: Vec<char> = token.chars().filter(|c| matches!(c, '[' | ']')).collect();
        let open = list.iter().position(|c| *c == '[');
        Brackets {
            any: !list.is_empty(),
            open: open.is_some(),
            closes_first: list.first() == Some(&']'),
            left_open: list.last() == Some(&'['),
            closed: open.is_some_and(|at| list[at..].contains(&']')),
        }
    }
}

/// 閉じた `[...]` ごとの、記号の範囲。
fn bracket_units(tokens: &[&str]) -> Vec<std::ops::Range<usize>> {
    let codes: Vec<Brackets> = tokens.iter().map(|t| Brackets::of(t)).collect();
    let mut units: Vec<std::ops::Range<usize>> = Vec::new();
    // 直前までの括弧が開いたままか、最後に開いた括弧が閉じるか
    let (mut inside, mut closed) = (false, false);
    for (i, code) in codes.iter().enumerate() {
        if code.open {
            let next = codes[i + 1..].iter().find(|c| c.any);
            closed = if code.left_open { next.is_some_and(|c| c.closes_first) } else { code.closed };
        }
        if (inside || code.open) && closed {
            match units.last_mut() {
                Some(unit) if !code.open => unit.end = i + 1,
                _ => units.push(i..i + 1),
            }
        }
        if code.any {
            inside = code.left_open;
        }
    }
    units
}

impl Output {
    fn load(l: &Loader, name: &str, width: usize) -> Result<Self, Error> {
        Ok(Output {
            norm: l.floats(&format!("duration.{name}_norm"), &[width])?,
            proj: l.exact().linear(&format!("duration.{name}_proj"), width, 1)?,
        })
    }

    fn run(&self, pool: &Pool, x: &[f32], eps: f32) -> Vec<f32> {
        let mut x = x.to_vec();
        for x in x.chunks_exact_mut(self.norm.len()) {
            math::rms_norm(x, &self.norm, eps);
        }
        apply(pool, &self.proj, &x)
    }
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

impl Duration {
    pub fn load(l: &Loader) -> Result<Self, Error> {
        let file = l.file;
        let text = file.size("irodori-tts.text.dim")?;
        let width = file.shape("duration.in_proj.bias")?[0];
        let speaker = file.shape("duration.null_speaker")?[0];
        let layer = |i: usize| {
            let part = |part: &str| format!("duration.blk.{i}.{part}");
            let square = |p: &str| l.matrix(&part(p), width, width);
            let optional = |p: &str| {
                let name = part(p);
                file.has(&name).then(|| l.matrix(&name, text, 3 * width)).transpose()
            };
            Ok(Layer {
                norm: l.floats(&part("norm"), &[width])?,
                speaker: l.linear(&part("mod"), speaker, 3 * width)?,
                caption: optional("caption_mod.weight")?,
                style: optional("style_mod.weight")?,
                act: square("ffn_gate")?,
                up: square("ffn_up")?,
                down: square("ffn_down")?,
            })
        };
        let ids = |which: &str| {
            let ids = file.numbers(&format!("irodori-tts.duration.scope_{which}_ids"));
            ids.map(|ids| ids.iter().map(|x| *x as usize).collect::<Vec<_>>())
        };
        let pairs: Vec<_> = ids("open")?.into_iter().zip(ids("close")?).collect();
        let scopes = match pairs.is_empty() {
            true => None,
            false => Some(Scopes {
                pairs,
                limit: file.number("irodori-tts.duration.max_log_rate")? as f32,
                output: Output::load(l, "scope", width)?,
            }),
        };
        let brackets = file.flag("irodori-tts.duration.bracket_units");
        Ok(Duration {
            in_proj: l.linear("duration.in_proj", text, width)?,
            layers: (0..file.size("irodori-tts.duration.num_layers")?)
                .map(layer)
                .collect::<Result<_, Error>>()?,
            output: Output::load(l, "out", width)?,
            scopes,
            brackets: brackets.then(|| Output::load(l, "unit", width)).transpose()?,
            null_speaker: l.floats("duration.null_speaker", &[speaker])?,
            eps: file.number("irodori-tts.norm_eps")? as f32,
        })
    }

    /// `text` は記号ごとの文章の特徴。話者は先頭の行(全体の平均)だけを使う。
    #[allow(clippy::too_many_arguments)]
    pub fn frames(
        &self,
        pool: &Pool,
        ids: &[usize],
        tokens: &[&str],
        text: &[f32],
        speaker: Option<&[f32]>,
        caption: Option<&[f32]>,
        style: Option<&[f32]>,
    ) -> f32 {
        let mut speaker = speaker.map_or_else(|| self.null_speaker.clone(), <[f32]>::to_vec);
        math::silu_all(&mut speaker);
        let [caption, style] = [caption, style].map(|x| {
            x.map(|x| {
                let mut x = mean(x, self.in_proj.inputs);
                math::silu_all(&mut x);
                x
            })
        });
        let width = self.in_proj.outputs;
        let mut h = apply(pool, &self.in_proj, text);
        let mut x = vec![0.0; h.len()];
        for layer in &self.layers {
            let mut change = apply(pool, &layer.speaker, &speaker);
            for (weights, x) in [(&layer.caption, &caption), (&layer.style, &style)] {
                if let (Some(weights), Some(x)) = (weights, x) {
                    math::add(&mut change, &apply(pool, weights, x));
                }
            }
            let (shift, change) = change.split_at_mut(width);
            let (scale, gate) = change.split_at_mut(width);
            gate.iter_mut().for_each(|g| *g = g.tanh());
            for (h, x) in h.chunks_exact(width).zip(x.chunks_exact_mut(width)) {
                x.copy_from_slice(h);
                math::rms_norm(x, &layer.norm, self.eps);
                for ((x, scale), shift) in x.iter_mut().zip(&*scale).zip(&*shift) {
                    *x = *x * (1.0 + scale) + shift;
                }
            }
            let mut act = apply(pool, &layer.act, &x);
            math::swiglu(&mut act, &apply(pool, &layer.up, &x));
            let y = apply(pool, &layer.down, &act);
            for (h, y) in h.chunks_exact_mut(width).zip(y.chunks_exact(width)) {
                math::add_scaled(h, y, gate);
            }
        }
        self.total(pool, ids, tokens, &h)
    }

    /// 記号ごとの長さを足す。タグは音にならず、範囲の中の速さを変える。説明は、まとめて 1 つの長さになる。
    fn total(&self, pool: &Pool, ids: &[usize], tokens: &[&str], h: &[f32]) -> f32 {
        let width = self.in_proj.outputs;
        let mut frames: Vec<f32> = self.output.run(pool, h, self.eps).into_iter().map(softplus).collect();
        let mut silent = vec![false; ids.len()];
        if let Some(scopes) = &self.scopes {
            let rates = scopes.output.run(pool, h, self.eps);
            let mut change = vec![0.0; ids.len()];
            for (open, close) in &scopes.pairs {
                let mut stack = Vec::new();
                for (i, id) in ids.iter().enumerate() {
                    if id == open {
                        silent[i] = true;
                        stack.push(rates[i]);
                    } else if id == close {
                        silent[i] = true;
                        stack.pop();
                    } else if let Some(rate) = stack.last() {
                        change[i] += rate;
                    }
                }
            }
            for (frames, change) in frames.iter_mut().zip(change) {
                *frames *= change.clamp(-scopes.limit, scopes.limit).exp();
            }
        }
        let mut extra = 0.0;
        if let Some(output) = &self.brackets {
            let units = bracket_units(tokens);
            let means: Vec<f32> =
                units.iter().flat_map(|u| mean(&h[u.start * width..u.end * width], width)).collect();
            if !units.is_empty() {
                extra = output.run(pool, &means, self.eps).into_iter().map(softplus).sum();
            }
            units.into_iter().flatten().for_each(|i| silent[i] = true);
        }
        frames.iter().zip(silent).map(|(f, silent)| if silent { 0.0 } else { *f }).sum::<f32>() + extra
    }
}

#[cfg(test)]
mod tests {
    use super::bracket_units;

    #[test]
    fn closed_brackets_become_units() {
        assert_eq!(bracket_units(&["<s>", "[", "ため", "息", "]", "はあ"]), vec![1..5]);
        assert_eq!(bracket_units(&["[笑", "い]", "[", "咳", "][", "息", "]"]), [0..2, 2..4, 4..7]);
        assert_eq!(bracket_units(&["[笑]", "a"]), vec![0..1]);
        // 閉じていないものは、普通の文字として読む
        assert_eq!(bracket_units(&["[", "a", "b"]), []);
        assert_eq!(bracket_units(&["a", "]", "b"]), []);
    }
}
