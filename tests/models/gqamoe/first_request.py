"""A short first request returns. A kernel loads at its first launch, and a launch that loads one while the stream waits for the
host (the experts' join word) never returns. Each case is its own process with a time limit, over a pack of 352 experts
whose card slots miss: experts in RAM and in the file, and all in RAM; the head has a kernel no other layer uses.

    python3 first_request.py BUILD/gqamoe_logits --lib libggml-base.so
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import tiny_gguf

CASES = {"RAM and file": ["--expert-vram", "15", "--expert-ram", "175"], "RAM": ["--expert-vram", "15", "--expert-ram", "352"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("logits")
    ap.add_argument("--lib", required=True)
    ap.add_argument("--seconds", type=float, default=60.0)
    a = ap.parse_args()
    root = tiny_gguf.ROOT
    env = dict(os.environ, PYTHONPATH=f"{root}:{root}/tools:{root}/tools/convert")
    failed = 0
    with tempfile.TemporaryDirectory() as d:
        gguf, pack, ids = Path(d, "m.gguf"), Path(d, "m.basalt"), Path(d, "p.ids")
        tiny_gguf.write(gguf, tiny_gguf.options(
            layers="SSSFSSSF", dense_layers=3, head=192, heads_full=64, heads_sliding=8, kv_heads=4, window=512,
            experts_n=352, experts_used=8, rope_full=1e7, context=8192, dense="Q8_0", output="BF16", indexer=1,
            rope_dims=64), tiny_gguf.Ggml(a.lib))
        subprocess.run([sys.executable, str(root / "tools/convert/convert.py"), "--gguf", str(gguf), "--out", str(pack)],
                       check=True, env=env, stdout=subprocess.DEVNULL)
        for rows in (1, 4, 24):
            ids.write_text(" ".join(str(t * 7 % 500) for t in range(rows)))
            for name, flags in CASES.items():
                cmd = [a.logits, str(pack), str(ids), str(Path(d, "out.f32")), "whole", "--context", "8192", *flags]
                try:
                    r = subprocess.run(cmd, capture_output=True, text=True, timeout=a.seconds)
                    result = "ok" if r.returncode == 0 else f"FAIL (exit {r.returncode}): {r.stderr[-400:]}"
                except subprocess.TimeoutExpired:
                    result = f"FAIL (no result in {a.seconds:.0f} s)"
                failed += result != "ok"
                print(f"{rows} tokens, experts in {name}: {result}", flush=True)
    print("FAILED" if failed else "PASSED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
