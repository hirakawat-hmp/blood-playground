"""計測用の文を本家の chibi-yomi で読んで声のモデルの入力を書き出し、本家の PyTorch 版の速さを測る。make.sh が呼ぶ。"""
import statistics
import sys
import time

import torch
from chibi_tts.infer import load, utterance
from chibi_tts.text import finished, model_input, read, reader, sentences

source, tts, yomi, words, target = sys.argv[1:]
yomi = reader(yomi, words)
inputs = []
with open(target, "w", encoding="utf-8") as out:
    for sentence in sentences(open(source, encoding="utf-8").read()):
        _, ids, stress = model_input(*read(yomi, finished(sentence)))
        inputs.append((list(ids), list(stress)))
        print(sentence, " ".join(map(str, ids)), " ".join(map(str, stress)), sep="\t", file=out)

torch.set_num_threads(1)
model = load(tts)
times = []
for run in range(4):
    start = time.perf_counter()
    samples = sum(len(utterance(model, ids, stress, "yamato", seed=n)[0]) for n, (ids, stress) in enumerate(inputs))
    if run:  # 1 回目は準備運動
        times.append(time.perf_counter() - start)
seconds = samples / 24000
print(f"PyTorch: {seconds:.2f} s of audio, median {statistics.median(times) * 1e3:.0f} ms")
