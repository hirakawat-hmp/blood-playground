"""コマンドを動かし、最後に最大メモリ(RSS の最大値)を表示する。Linux だけ。

    python3 peak.py <コマンド> [引数...]
"""
import subprocess
import sys
import time

process = subprocess.Popen(sys.argv[1:])
peak = 0
while process.poll() is None:
    # 終わったあとでは読めず、getrusage は起動した側のメモリも数えるので、動いているあいだに何度も読む。
    # VmHWM は最大値なので、取りこぼすのは終わる直前に増えた分だけ
    with open(f"/proc/{process.pid}/status") as status:
        peak = max([peak] + [int(line.split()[1]) for line in status if line.startswith("VmHWM")])
    time.sleep(0.01)
print(f"peak memory: {peak / 1024:.1f} MiB")
sys.exit(process.returncode)
