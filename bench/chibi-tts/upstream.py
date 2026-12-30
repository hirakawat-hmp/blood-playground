"""本家の PyTorch 版の速さを、声か読みのモデルで測る。1 スレッド。

    chibi-runtime の reference/tts/.venv/bin/python upstream.py <model.safetensors と config.json のフォルダ> <make.sh の出力先> tts|yomi
"""
import statistics
import sys
import time

import torch

checkpoint, data, which = sys.argv[1:]
torch.set_num_threads(1)
lines = [line.split("\t") for line in open(f"{data}/bench.tsv", encoding="utf-8").read().splitlines()]


def before_loading():
    memory = next(line for line in open("/proc/self/status") if line.startswith("VmHWM"))
    print(f"memory before loading: {int(memory.split()[1]) / 1024:.0f} MiB")


if which == "tts":
    from chibi_tts.infer import load, utterance
    before_loading()
    model = load(checkpoint)
    inputs = [([int(n) for n in ids.split()], [int(n) for n in stress.split()]) for _, ids, stress in lines]

    def work():
        return sum(len(utterance(model, ids, stress, "yamato", seed=n)[0]) for n, (ids, stress) in enumerate(inputs))
else:
    from chibi_tts.text import read, reader
    import chibi_yomi  # noqa: F401  メモリの「読み込む前」に、部品の分も入れる
    before_loading()
    model = reader(checkpoint, f"{data}/models/words.tsv")

    def work():
        for text, _, _ in lines:
            read(model, text)

times = []
for run in range(6):
    start = time.perf_counter()
    result = work()
    if run:  # 1 回目は準備運動
        times.append((time.perf_counter() - start) * 1e3)
print(f"{which}: median {statistics.median(times):.1f} ms ({' '.join(f'{t:.0f}' for t in times)})")
if which == "tts":
    print(f"audio {result / 24000:.2f} s")
