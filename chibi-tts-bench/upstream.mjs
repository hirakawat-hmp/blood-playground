// 本家 chibi-runtime(WebAssembly)の速さを、声と読みのモデルそれぞれで測る。1 スレッド
//   node upstream.mjs <tools/build.mjs でビルドした chibi-runtime> <make.sh の出力先> [both|tts|yomi] [relaxed|simd]
// relaxed は 8 ビットに丸める整数計算、simd は 32 ビット小数
import { readFileSync } from "node:fs";
import { resolve } from "node:path";

const [runtime, data, which = "both", build = "relaxed"] = process.argv.slice(2);

async function load(name) {
  const dist = resolve(runtime, `dist/${name}/web/${build}`);
  const module = await import(`${dist}/chibi_${name}.js`);
  await module.default({ module_or_path: readFileSync(`${dist}/chibi_${name}_bg.wasm`) });
  const model = readFileSync(`${data}/models/chibi-${name}-int4.gguf`);
  const at = module.reserve(model.length);
  new Uint8Array(module.wasm_memory().buffer, at, model.length).set(model);
  return module;
}

function measure(name, work) {
  const times = [];
  for (let run = 0; run <= 5; run++) {
    const start = performance.now();
    work();
    if (run) times.push(performance.now() - start); // 1 回目は準備運動
  }
  times.sort((a, b) => a - b);
  console.log(`${name}: median ${times[times.length >> 1].toFixed(1)} ms (${times.map((t) => t.toFixed(0)).join(" ")})`);
}

const numbers = (field) => Uint32Array.from(field.split(" "), Number);
const inputs = readFileSync(`${data}/bench.tsv`, "utf8").trim().split("\n").map((line) => line.split("\t"))
  .map(([text, ids, stress]) => ({ text, ids: numbers(ids), stress: numbers(stress) }));

console.log(`memory before loading: ${(process.resourceUsage().maxRSS / 1024).toFixed(0)} MiB`);
if (which !== "yomi") {
  const speaker = (await load("tts")).Synthesizer.from_reserved();
  const none = new Float32Array();
  let samples = 0;
  measure("tts", () => {
    samples = 0;
    inputs.forEach(({ ids, stress }, seed) => {
      samples += speaker.synthesize(ids, stress, 0, 1, 0, 1, seed, none, none, undefined).length;
    });
  });
  console.log(`audio ${(samples / 24000).toFixed(2)} s`);
}

if (which !== "tts") {
  const reader = (await load("yomi")).Reader.from_reserved();
  reader.set_dictionary(readFileSync(`${data}/models/words.tsv`, "utf8"));
  measure("yomi", () => inputs.forEach(({ text }) => reader.read_layer1(text)));
}
