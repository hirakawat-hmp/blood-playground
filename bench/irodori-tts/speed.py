"""rust-irodori-tts と irodori-cpu に同じ 15 文を交互に読ませ、時間と最大メモリを比べる。Linux だけ。

    python3 speed.py <モデル.gguf> <参照の WAV> <irodori-cpu の実行ファイル> <スレッド数> [回数]

時間は、それぞれのプログラムが 1 文ごとに報告する、計算だけの時間の合計。
"""

import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

here = Path(__file__).resolve().parent
model, clip, other = (str(Path(path).resolve()) for path in sys.argv[1:4])
threads, rounds = sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 5
mine = here.parent.parent / "rust-irodori-tts/target/release/rust-irodori-tts"
texts = (here / "sentences.txt").read_text(encoding="utf-8").split()


def finish(process):
    """終わるのを待ち、最大メモリ(MiB)を返す。"""
    _, status, usage = os.wait4(process.pid, 0)
    process.returncode = os.waitstatus_to_exitcode(status)
    if process.returncode:
        sys.exit(f"{process.args[0]} が失敗しました")
    return usage.ru_maxrss / 1024


def run_rust(folder):
    command = [mine, "--model", model, "--voice", clip, "--lines", "--threads", threads, "--output", f"{folder}/a.wav"]
    with open(here / "sentences.txt", encoding="utf-8") as lines:
        process = subprocess.Popen(command, stdin=lines, stdout=subprocess.PIPE, text=True)
        report = process.stdout.read()
    done = re.findall(r"([\d.]+) 秒の音声を (\d+) ms で作成", report)
    return sum(float(s) for s, _ in done), sum(int(ms) for _, ms in done) / 1000, finish(process)


def run_other(folder):
    voice = f"{folder}/voice.gguf"
    if not Path(voice).exists():
        subprocess.run([other, "voice", clip, voice], check=True, capture_output=True)
    command = [other, "worker", model, "--add-voice", f"v={voice}", "--threads", threads]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    ready = json.loads(process.stdout.readline())
    samples, took = 0, 0.0
    for n, text in enumerate(texts):
        request = {"type": "synthesize", "id": str(n), "text": text, "voice": "v", "seed": n}
        print(json.dumps(request, ensure_ascii=False), file=process.stdin, flush=True)
        while (answer := json.loads(process.stdout.readline()))["type"] != "end":
            if answer["type"] == "chunk":
                samples += len(answer["pcm"]) * 3 // 4 // 2  # 16 ビットを base64 にしたもの
            elif answer["type"] != "progress":
                sys.exit(f"irodori-cpu: {answer}")
        took += sum(seconds for seconds, _ in answer["stages"].values())
    process.stdin.close()
    return samples / ready["model"]["sample_rate"], took, finish(process)


results = {"rust-irodori-tts": [], "irodori-cpu": []}
with tempfile.TemporaryDirectory() as folder:
    for _ in range(rounds):
        results["rust-irodori-tts"].append(run_rust(folder))
        results["irodori-cpu"].append(run_other(folder))
print(f"{threads} スレッド、{rounds} 回の中央値(かっこは最小と最大)")
for name, runs in results.items():
    times = [took for _, took, _ in runs]
    middle = statistics.median(times)
    print(f"{name}: {runs[0][0]:.1f} 秒の音声を {middle:.2f} 秒({min(times):.2f}〜{max(times):.2f})で作成、"
          f"{runs[0][0] / middle:.1f} 倍速、最大メモリ {max(peak for *_, peak in runs):.0f} MiB")
