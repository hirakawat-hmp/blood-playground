"""公式の PyTorch 版を CPU で動かし、答え合わせ用の途中の値を npy に書き出すか、速さを測る。

公式のコミット ee0d11b で確かめた。Irodori-TTS の uv 環境で動かす。

    python dump.py <Irodori-TTS のフォルダ> <model.safetensors> <weights.pth> <参照の WAV> <出力先>
    python dump.py <Irodori-TTS のフォルダ> <model.safetensors> <weights.pth> <参照の WAV> --time [スレッド数]
"""

import resource
import sys
import time
from pathlib import Path

repo, checkpoint, codec, clip, out = sys.argv[1:6]
sys.path.insert(0, repo)

import irodori_tts.inference_runtime as inference  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torchaudio  # noqa: E402
from irodori_tts.request import SamplingRequest  # noqa: E402

TEXT = "本日は晴天なり。"
CASES = {
    "plain": dict(text="こんにちは。今日はとても良い天気ですね。"),
    "ref": dict(text="明日の会議は、午後三時から第二会議室で行います。", ref_wav=clip),
    "style": dict(
        text="え、本当に合格したの?おめでとう!",
        ref_wav=clip,
        style_caption="とても嬉しそうに、弾んだ声で話している。",
    ),
    "tags": dict(
        text="<whisper>ここだけの話なんだけど、</whisper>[ため息]実は<fast>もう全部食べちゃったんだ。</fast>",
        ref_wav=clip,
    ),
    "cont": dict(text="それでは、次のニュースです。", ref_wav=clip, continuation_wav=clip, original_text=TEXT),
}


class NoWatermark:
    """電子透かしを入れない。rust-irodori-tts にはないので、あると音声を比べられない。"""

    ready = False

    def __init__(self, *args, **kwargs):
        pass


def fail(*args, **kwargs):
    raise RuntimeError("soundfile で読ませる")


# torchcodec と FFmpeg がなくても動くように、公式の予備の読み方(soundfile)を使わせる
torchaudio.load = fail
inference.SilentCipherWatermarker = NoWatermark


def dump(runtime):
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    model = runtime.model
    case, step = "", 0

    def save(name, tensor):
        array = tensor.detach().cpu().numpy()
        kind = np.int32 if array.dtype.kind in "ib" else np.float32
        np.save(folder / f"{case}.{name}.npy", np.ascontiguousarray(array.astype(kind)))

    def after(owner, name, keep):
        """owner.name を呼ぶたびに、結果と引数を keep に渡す。"""
        original = getattr(owner, name)

        def call(*args, **kwargs):
            result = original(*args, **kwargs)
            keep(result, *args)
            return result

        setattr(owner, name, call)

    def conditions(result, batch):
        save("text_ids", batch["text_ids"][0])
        save("text", result.text[0])
        for name in ("speaker", "voice", "style"):
            mask = getattr(result, name + "_mask")[0]
            if mask.any():
                save(name, getattr(result, name)[0][mask])
        if batch["ref_mask"].any():
            save("ref_latent", batch["ref_latent"][0])

    def prefix(result, history, mask):
        if mask.any():
            save("history", history[0])
            save("prefix", result[0][0])

    def velocity(result, x, *_):
        nonlocal step
        save(f"x{step}", x[0])
        save(f"v{step}", result[0])
        step += 1

    after(model, "encode_conditions", conditions)
    after(model, "duration_log_frames", lambda result, *_: save("log_frames", result))
    after(model, "encode_prefix", prefix)
    after(model, "velocity", velocity)
    after(runtime.codec, "decode_latent", lambda _, latent: save("latent", latent[0]))
    for case, request in CASES.items():
        step = 0
        result = runtime.synthesize(SamplingRequest(seed=1, **request))
        save("final", result.audio[0])
        print(case, f"{result.audio.shape[-1] / 48_000:.2f} 秒", flush=True)


def measure(runtime):
    texts = Path(__file__).with_name("sentences.txt").read_text(encoding="utf-8").split()
    runtime.synthesize(SamplingRequest(text=texts[0], seed=1, ref_wav=clip))
    start, seconds = time.perf_counter(), 0.0
    for text in texts:
        seconds += runtime.synthesize(SamplingRequest(text=text, seed=1, ref_wav=clip)).audio.shape[-1] / 48_000
    took = time.perf_counter() - start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"{torch.get_num_threads()} スレッド: {seconds:.1f} 秒の音声を {took:.1f} 秒で作成"
          f"({seconds / took:.2f} 倍速)、最大メモリ {peak:.0f} MiB")


if out == "--time" and len(sys.argv) > 6:
    torch.set_num_threads(int(sys.argv[6]))
key = inference.RuntimeKey(checkpoint=checkpoint, model_device="cpu", codec_repo=codec)
runtime = inference.InferenceRuntime.from_key(key)
measure(runtime) if out == "--time" else dump(runtime)
