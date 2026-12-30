# bench/irodori-tts

`rust-irodori-tts` を、公式の PyTorch 版と照合し、C++ の実装 [irodori-cpu](https://github.com/nyosegawa/irodori-cpu) と速さを比べるための道具。

| ファイル | 内容 |
| --- | --- |
| `dump.py` | 公式の PyTorch 版を CPU で動かし、途中の値を `.npy` に書き出す。`--time` を付けると速さを測る |
| `speed.py` | `rust-irodori-tts` と `irodori-cpu` を交互に動かし、時間と最大メモリを比べる(Linux だけ) |
| `sentences.txt` | 計測用の 15 文 |

参照の音声は何でもよい。README の値は、参照なしで作った 7 秒の音声を使った。

```sh
cd ../../rust-irodori-tts
./fetch-model.sh && ./fetch-model.sh f16
cargo run --release -- --seed 3 --output ref.wav "はじめまして。今日は少し長めの文章を、落ち着いた声で読んでみたいと思います。"
```

## 照合

公式のリポジトリを clone してコミット `ee0d11b` にし、その README のとおり CPU 用の環境を作る。モデルは Hugging Face の `Aratako/Irodori-TTS-v5-Small-MF` の `model.safetensors`(4.8 GB)と、`Aratako/Semantic-DACVAE-Japanese-32dim` の `weights.pth`。

```sh
python dump.py <Irodori-TTS> model.safetensors weights.pth ref.wav dump    # 3 分ほど
cd ../../rust-irodori-tts
cargo run --release --example reference -- models/irodori-tts-v5-small-mf-f16.gguf <dump> ref.wav --exact
cargo run --release --example reference -- models/irodori-tts-v5-small-mf-q8.gguf <dump> ref.wav --same-length
```

- 雑音は公式と同じ数を作るので、そのまま比べられる。irodori-cpu は雑音が違うので、波形どうしは比べられない。
- 32 ビット小数の計算では、長さの差が 0.1 フレーム以下、音声の SN 比が 25 dB 以上を合格の目安にする。
- 8 ビットの計算は長さが少し変わるので、`--same-length` で公式の長さに合わせて音声を比べる。長さの差は、これを付けずに見る。

## 計測

```sh
python3 speed.py <モデル.gguf> ref.wav <irodori-cpu の実行ファイル> 4       # 4 スレッドで 5 回ずつ
python dump.py <Irodori-TTS> model.safetensors weights.pth ref.wav --time 4  # 公式
```

- 15 文を続けて読む時間の合計で、モデルと参照の音声の読み込み、WAV の書き出しは含めない。
- 同じマシンでも速さは時間とともに変わるので、必ず交互に動かし、中央値を比べる。
- 「何倍速か」は、できた音声の長さをかかった時間で割った値。
- irodori-cpu は、コミット `a267361` を CMake の Release でビルドしたもの。
