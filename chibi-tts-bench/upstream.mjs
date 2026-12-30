// 本家 chibi-runtime(WebAssembly、relaxed SIMD)の速さを測る。声のモデルだけで、1 スレッド
//   node upstream.mjs <tools/build.mjs でビルドした chibi-runtime> <make.sh の出力先> [測る回数]
import { readFileSync } from "node:fs";
import { resolve } from "node:path";

const [runtime, data, runs = "5"] = process.argv.slice(2);
const dist = resolve(runtime, "dist/tts/web/relaxed");
const tts = await import(`${dist}/chibi_tts.js`);
await tts.default({ module_or_path: readFileSync(`${dist}/chibi_tts_bg.wasm`) });

const model = readFileSync(`${data}/models/chibi-tts-int4.gguf`);
const at = tts.reserve(model.length);
new Uint8Array(tts.wasm_memory().buffer, at, model.length).set(model);
const speaker = tts.Synthesizer.from_reserved();

const numbers = (field) => Uint32Array.from(field.split(" "), Number);
const inputs = readFileSync(`${data}/bench.tsv`, "utf8").trim().split("\n").map((line) => line.split("\t"))
  .map(([, ids, stress]) => [numbers(ids), numbers(stress)]);
const none = new Float32Array();
const times = [];
for (let run = 0; run <= Number(runs); run++) {
  let samples = 0;
  const start = performance.now();
  inputs.forEach(([ids, stress], seed) => {
    samples += speaker.synthesize(ids, stress, 0, 1, 0, 1, seed, none, none, undefined).length;
  });
  const ms = performance.now() - start;
  if (run) times.push(ms); // 1 回目は準備運動
  else console.log(`audio ${(samples / 24000).toFixed(2)} s`);
}
times.sort((a, b) => a - b);
const median = times[times.length >> 1];
console.log(`median ${median.toFixed(1)} ms (${times.map((t) => t.toFixed(0)).join(" ")})`);
