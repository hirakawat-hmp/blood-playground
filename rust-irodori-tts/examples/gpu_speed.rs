//! 行列の掛け算を GPU 向けに何通りか書き、速さと正しさを比べる試作。
//!
//! 使い方: cargo run --release --features gpu --example gpu_speed

use std::fmt::Write;
use std::time::Instant;

use wgpu::util::DeviceExt;

/// 掛け算の書き方。
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    /// 重みを 16 ビット小数で置き、32 ビット小数で計算する。どの GPU でも動く。
    Unpack,
    /// 重みを 8 ビット整数で置き、32 ビット小数で計算する。
    Bytes,
    /// 16 ビット小数の型で掛け、32 ビット小数で足す。
    Half,
    /// GPU の行列命令。32 ビット小数か 16 ビット小数。
    Cooperative(bool),
}

struct Case {
    name: &'static str,
    inputs: usize,
    outputs: usize,
    taps: usize,
    rows: usize,
}

const CASES: [Case; 3] = [
    Case { name: "本体 1280x1280", inputs: 1280, outputs: 1280, taps: 1, rows: 192 },
    Case { name: "波形 192x192 幅7", inputs: 192, outputs: 192, taps: 7, rows: 4096 },
    Case { name: "波形 96x96 幅7", inputs: 96, outputs: 96, taps: 7, rows: 16384 },
];

fn weight(t: usize, o: usize, i: usize) -> f32 {
    ((t * 31 + o * 17 + i * 7) % 23) as f32 / 64.0 - 0.17
}

fn value(r: usize, i: usize) -> f32 {
    ((r * 13 + i * 5) % 19) as f32 / 16.0 - 0.5
}

/// 16 ビット小数。ここで使う大きさの値だけを正しく変換する。
fn half(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = (bits >> 16 & 0x8000) as u16;
    let exponent = (bits >> 23 & 0xff) as i32 - 112;
    if exponent <= 0 { sign } else { sign | ((exponent as u32) << 10 | (bits >> 13 & 0x3ff)) as u16 }
}

fn shader(kind: Kind, r: usize, o: usize, group: [usize; 2]) -> String {
    let mut s = String::new();
    if matches!(kind, Kind::Half | Kind::Cooperative(true)) {
        s += "enable f16;\n";
    }
    if let Kind::Cooperative(_) = kind {
        s += "enable wgpu_cooperative_matrix;\n";
    }
    let (w, x, y) = match kind {
        Kind::Unpack | Kind::Bytes => ("vec4<u32>", "vec4<f32>", "vec4<f32>"),
        Kind::Half => ("mat4x4<f16>", "vec4<f32>", "vec4<f32>"),
        Kind::Cooperative(false) => ("f32", "f32", "f32"),
        Kind::Cooperative(true) => ("f16", "f16", "f16"),
    };
    write!(
        s,
        "struct P {{ inputs: u32, outputs: u32, taps: u32, rows: u32 }}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> w: array<{w}>;
@group(0) @binding(2) var<storage, read> x: array<{x}>;
@group(0) @binding(3) var<storage, read_write> y: array<{y}>;
"
    )
    .unwrap();
    if let Kind::Cooperative(f16) = kind {
        // 1 つのワークグループが、r 行 x o 個を 8x8 ずつ計算する。o 個の出力を 1 組にして重みを並べてある
        let t = if f16 { "f16" } else { "f32" };
        let (rn, on) = (r / 8, o / 8);
        write!(
            s,
            "@compute @workgroup_size(32) fn main(@builtin(workgroup_id) id: vec3<u32>) {{
let row = id.y * {r}u; let out = id.x * {o}u;
"
        )
        .unwrap();
        for a in 0..rn {
            for b in 0..on {
                writeln!(s, "var c{a}{b}: coop_mat8x8<{t}, C>;").unwrap();
            }
        }
        write!(
            s,
            "for (var t = 0u; t < p.taps; t++) {{
let wb = (t * p.outputs + out) * p.inputs; let xb = (row + t) * p.inputs;
for (var k = 0u; k < p.inputs; k += 8u) {{\n"
        )
        .unwrap();
        for a in 0..rn {
            writeln!(
                s,
                "let a{a} = coopLoadT<coop_mat8x8<{t}, A>>(&x[xb + {}u * p.inputs + k], p.inputs);",
                a * 8
            )
            .unwrap();
        }
        for b in 0..on {
            writeln!(s, "let b{b} = coopLoadT<coop_mat8x8<{t}, B>>(&w[wb + k * {o}u + {}u], {o}u);", b * 8)
                .unwrap();
        }
        for a in 0..rn {
            for b in 0..on {
                writeln!(s, "c{a}{b} = coopMultiplyAdd(a{a}, b{b}, c{a}{b});").unwrap();
            }
        }
        s += "}}\n";
        for a in 0..rn {
            for b in 0..on {
                writeln!(
                    s,
                    "coopStoreT(c{a}{b}, &y[(row + {}u) * p.outputs + out + {}u], p.outputs);",
                    a * 8,
                    b * 8
                )
                .unwrap();
            }
        }
        s += "}\n";
        return s;
    }
    let q = o / 4;
    write!(
        s,
        "@compute @workgroup_size({}, {}) fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
let row = id.y * {r}u; let out = id.x; let n = p.inputs / 4u; let m = p.outputs / 4u;
if (row >= p.rows || out * {o}u >= p.outputs) {{ return; }}
",
        group[0], group[1]
    )
    .unwrap();
    for a in 0..r {
        for b in 0..q {
            writeln!(s, "var c{a}{b} = vec4<f32>();").unwrap();
        }
    }
    let size = if kind == Kind::Unpack { 2 * q } else { q };
    writeln!(
        s,
        "for (var t = 0u; t < p.taps; t++) {{
var wi = (t * (p.outputs / {o}u) + out) * n * {size}u; let xb = (row + t) * n;
for (var k = 0u; k < n; k++) {{"
    )
    .unwrap();
    for b in 0..q {
        match kind {
            Kind::Unpack => {
                writeln!(s, "let u{b} = w[wi + {}u]; let v{b} = w[wi + {}u];", 2 * b, 2 * b + 1).unwrap();
                let f = |v: &str, c: &str| format!("unpack2x16float({v}{b}.{c})");
                writeln!(
                    s,
                    "let m{b} = mat4x4<f32>(vec4({}, {}), vec4({}, {}), vec4({}, {}), vec4({}, {}));",
                    f("u", "x"),
                    f("u", "y"),
                    f("u", "z"),
                    f("u", "w"),
                    f("v", "x"),
                    f("v", "y"),
                    f("v", "z"),
                    f("v", "w")
                )
                .unwrap();
            }
            Kind::Bytes => {
                writeln!(s, "let u{b} = w[wi + {b}u];").unwrap();
                let f = |c: &str| format!("unpack4x8snorm(u{b}.{c})");
                writeln!(s, "let m{b} = mat4x4<f32>({}, {}, {}, {});", f("x"), f("y"), f("z"), f("w"))
                    .unwrap();
            }
            _ => writeln!(s, "let m{b} = w[wi + {b}u];").unwrap(),
        }
    }
    for a in 0..r {
        writeln!(
            s,
            "let x{a} = {}(x[xb + {a}u * n + k]);",
            if kind == Kind::Half { "vec4<f16>" } else { "" }
        )
        .unwrap();
        for b in 0..q {
            writeln!(s, "c{a}{b} += {}(m{b} * x{a});", if kind == Kind::Half { "vec4<f32>" } else { "" })
                .unwrap();
        }
    }
    writeln!(s, "wi += {size}u; }} }}").unwrap();
    for a in 0..r {
        for b in 0..q {
            writeln!(s, "y[(row + {a}u) * m + out * {q}u + {b}u] = c{a}{b};").unwrap();
        }
    }
    s += "}\n";
    s
}

fn weights(kind: Kind, c: &Case, o: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for t in 0..c.taps {
        for g in (0..c.outputs).step_by(o) {
            if let Kind::Cooperative(f16) = kind {
                for i in 0..c.inputs {
                    for o in g..g + o {
                        let x = weight(t, o, i);
                        if f16 { out.extend(half(x).to_le_bytes()) } else { out.extend(x.to_le_bytes()) }
                    }
                }
                continue;
            }
            for k in (0..c.inputs).step_by(4) {
                for g in (g..g + o).step_by(4) {
                    for i in k..k + 4 {
                        for o in g..g + 4 {
                            let x = weight(t, o, i);
                            match kind {
                                Kind::Bytes => out.push((x * 127.0).round() as i8 as u8),
                                _ => out.extend(half(x).to_le_bytes()),
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

fn main() {
    if std::env::args().nth(1).as_deref() == Some("--shader") {
        println!(
            "{}",
            shader(Kind::Cooperative(std::env::args().nth(2).as_deref() == Some("f16")), 16, 32, [32, 1])
        );
        return;
    }
    let instance = wgpu::Instance::default();
    let options = wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    };
    let adapter = pollster::block_on(instance.request_adapter(&options)).expect("GPU が見つかりません");
    let info = adapter.get_info();
    println!("{}({:?}、{:?})", info.name, info.backend, info.device_type);
    let wanted = wgpu::Features::SHADER_F16
        | wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX
        | wgpu::Features::SUBGROUP;
    let features = adapter.features() & wanted;
    println!("使える機能: {features:?}");
    for p in adapter.cooperative_matrix_properties() {
        println!("  {p:?}");
    }
    let limits = adapter.limits();
    println!("バッファの上限: {} MB", limits.max_storage_buffer_binding_size >> 20);
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: features,
        required_limits: limits,
        // SAFETY: 行列命令は試すだけで、対応している大きさだけを使う
        experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
        ..Default::default()
    }))
    .expect("GPU を開けません");

    let f16 = features.contains(wgpu::Features::SHADER_F16);
    let cooperative = features.contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX);
    let mut kinds: Vec<(&str, Kind, usize, usize, [usize; 2])> = Vec::new();
    for (r, o) in [(4, 4), (4, 8), (8, 4), (8, 8), (4, 16)] {
        kinds.push(("f16 重み", Kind::Unpack, r, o, [8, 8]));
        kinds.push(("i8 重み", Kind::Bytes, r, o, [8, 8]));
        if f16 {
            kinds.push(("f16 計算", Kind::Half, r, o, [8, 8]));
        }
    }
    kinds.push(("f16 重み(32,1)", Kind::Unpack, 4, 8, [32, 1]));
    kinds.push(("f16 重み(4,4)", Kind::Unpack, 4, 8, [4, 4]));
    if cooperative {
        for (r, o) in [(8, 8), (16, 16), (16, 32), (32, 16)] {
            kinds.push(("行列命令 f32", Kind::Cooperative(false), r, o, [32, 1]));
            if f16 {
                kinds.push(("行列命令 f16", Kind::Cooperative(true), r, o, [32, 1]));
            }
        }
    }
    for c in &CASES {
        println!("\n{}、{} 行", c.name, c.rows);
        for (name, kind, r, o, group) in &kinds {
            let line = run(&device, &queue, c, *kind, *r, *o, *group);
            println!("  {name} {r}x{o}: {line}");
        }
    }
}

fn run(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    c: &Case,
    kind: Kind,
    r: usize,
    o: usize,
    group: [usize; 2],
) -> String {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let source = wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(shader(kind, r, o, group).into()),
    };
    // SAFETY: 下で確保する大きさの中だけを読み書きし、ループはどれも終わる
    let module =
        unsafe { device.create_shader_module_trusted(source, wgpu::ShaderRuntimeChecks::unchecked()) };
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: None,
        compilation_options: Default::default(),
        cache: None,
    });
    if let Some(e) = pollster::block_on(scope.pop()) {
        return format!("使えません: {}", e.to_string().lines().take(12).collect::<Vec<_>>().join(" / "));
    }
    let buffer = |contents: &[u8], usage| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents, usage })
    };
    let halves = kind == Kind::Cooperative(true);
    let x: Vec<u8> = (0..c.rows + c.taps - 1)
        .flat_map(|r| (0..c.inputs).map(move |i| value(r, i)))
        .flat_map(|x| if halves { half(x).to_le_bytes().to_vec() } else { x.to_le_bytes().to_vec() })
        .collect();
    let x = buffer(&x, wgpu::BufferUsages::STORAGE);
    // キャッシュに残った重みを使い回さないように、同じ重みをいくつも置いて順に使う
    let bytes = weights(kind, c, o);
    let copies = (64usize << 20).div_ceil(bytes.len()).min(16);
    let ws: Vec<_> = (0..copies).map(|_| buffer(&bytes, wgpu::BufferUsages::STORAGE)).collect();
    let p: Vec<u8> =
        [c.inputs, c.outputs, c.taps, c.rows].iter().flat_map(|x| (*x as u32).to_le_bytes()).collect();
    let p = buffer(&p, wgpu::BufferUsages::UNIFORM);
    let size = (c.rows * c.outputs * if halves { 2 } else { 4 }) as u64;
    let make = |usage| {
        device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false })
    };
    let y = make(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let back = make(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    let groups: Vec<_> = ws
        .iter()
        .map(|w| {
            let entries: Vec<_> = [&p, w, &x, &y]
                .iter()
                .enumerate()
                .map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            })
        })
        .collect();
    let [gx, gy] = match kind {
        Kind::Cooperative(_) => [c.outputs / o, c.rows / r],
        _ => [(c.outputs / o).div_ceil(group[0]), (c.rows / r).div_ceil(group[1])],
    };
    let cost = c.inputs * c.outputs * c.taps * c.rows;
    let submit = |times: usize| {
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            for i in 0..times {
                pass.set_bind_group(0, &groups[i % groups.len()], &[]);
                pass.dispatch_workgroups(gx as u32, gy as u32, 1);
            }
        }
        encoder.copy_buffer_to_buffer(&y, 0, &back, 0, size);
        let start = Instant::now();
        queue.submit([encoder.finish()]);
        device.poll(wgpu::PollType::wait_indefinitely()).expect("GPU の計算が終わりません");
        start.elapsed().as_secs_f64()
    };
    // 1 回の計測が 0.1 秒ほどになる回数を、軽い計測で決める
    submit(1);
    let once = submit(4) / 4.0;
    let times = ((0.1 / once) as usize).clamp(1, 400);
    let best = (0..3).map(|_| submit(times)).fold(f64::INFINITY, f64::min) / times as f64;

    back.slice(..).map_async(wgpu::MapMode::Read, |r| r.expect("結果を読めません"));
    device.poll(wgpu::PollType::wait_indefinitely()).expect("GPU の計算が終わりません");
    let data = back.slice(..).get_mapped_range().expect("結果を読めません");
    let got = |at: usize| {
        if halves {
            let h = u32::from(u16::from_le_bytes([data[at * 2], data[at * 2 + 1]]));
            f32::from_bits(
                (h & 0x8000) << 16 | if h & 0x7fff == 0 { 0 } else { ((h & 0x7fff) << 13) + (112 << 23) },
            )
        } else {
            f32::from_le_bytes(data[at * 4..at * 4 + 4].try_into().unwrap())
        }
    };
    let mut worst = 0.0_f64;
    for row in (0..c.rows).step_by(c.rows / 7) {
        for o in (0..c.outputs).step_by(5) {
            let part = |t: usize, i: usize| f64::from(weight(t, o, i)) * f64::from(value(row + t, i));
            let want: f64 = (0..c.taps).flat_map(|t| (0..c.inputs).map(move |i| part(t, i))).sum();
            worst = worst.max((f64::from(got(row * c.outputs + o)) - want).abs());
        }
    }
    format!("{:.0} GMAC/秒、差の最大 {worst:.1e}", cost as f64 / best / 1e9)
}
