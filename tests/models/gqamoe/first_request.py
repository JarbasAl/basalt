"""A short first request returns. A kernel loads at its first launch, and a launch that loads one while the stream waits for the
host (the experts' join word) never returns. Each case is its own process with a time limit, over Step 3.7's and Ergo's tiny packs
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

SHAPES = {
    "step35": dict(layers="SSSFSSSF", dense_layers=3, heads_full=4, heads_sliding=6, kv_heads=2, window=512, experts_n=352,
                   experts_used=8, context=8192, dense="Q8_0", output="BF16"),
    "ergo": dict(layers="SSSFSSSF", dense_layers=1, heads_sliding=8, kv_heads=2, window=512, experts_n=256, experts_used=3,
                 context=8192, dense="Q8_0", output="BF16"),
}
CASES = {"RAM and file": "120", "RAM": "352"}   # experts a layer holds in RAM
SLOTS = {"step35": "8", "ergo": "3"}            # on the card: the fewest each takes


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("logits")
    ap.add_argument("--lib", required=True)
    ap.add_argument("--seconds", type=float, default=60.0)
    a = ap.parse_args()
    root = tiny_gguf.ROOT
    env = dict(os.environ, PYTHONPATH=f"{root}:{root}/tools:{root}/tools/convert")
    failed = 0
    for arch in SHAPES:
        failed += run(a, arch, env)
    print("FAILED" if failed else "PASSED")
    return 1 if failed else 0


def run(a, arch, env) -> int:
    root, failed = tiny_gguf.ROOT, 0
    with tempfile.TemporaryDirectory() as d:
        gguf, pack, ids = Path(d, "m.gguf"), Path(d, "m.basalt"), Path(d, "p.ids")
        tiny_gguf.write(gguf, tiny_gguf.options(arch=arch, **SHAPES[arch]), tiny_gguf.Ggml(a.lib))
        subprocess.run([sys.executable, str(root / "tools/convert/convert.py"), "--gguf", str(gguf), "--out", str(pack)],
                       check=True, env=env, stdout=subprocess.DEVNULL)
        for rows in (1, 4, 24):
            ids.write_text(" ".join(str(t * 7 % 500) for t in range(rows)))
            for name, ram in CASES.items():
                cmd = [a.logits, str(pack), str(ids), str(Path(d, "out.f32")), "whole", "--context", "8192", "--expert-vram", SLOTS[arch],
                       "--expert-ram", ram]
                try:
                    r = subprocess.run(cmd, capture_output=True, text=True, timeout=a.seconds)
                    result = "ok" if r.returncode == 0 else f"FAIL (exit {r.returncode}): {r.stderr[-400:]}"
                except subprocess.TimeoutExpired:
                    result = f"FAIL (no result in {a.seconds:.0f} s)"
                failed += result != "ok"
                print(f"{arch}, {rows} tokens, experts in {name}: {result}", flush=True)
    return failed


if __name__ == "__main__":
    sys.exit(main())
