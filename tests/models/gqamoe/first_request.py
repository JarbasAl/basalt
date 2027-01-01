"""A short first request returns. A kernel loads at its first launch, and a launch that loads one while the stream waits for the
host (the experts' join word) never returns. Each case is its own process with a time limit, over Step 3.7's and Ergo's tiny packs
whose card slots miss: experts in RAM and in the file, and all in RAM; the head has a kernel no other layer uses. Then a
resume over sliding cells a longer read overwrote is refused. BF16 dense weights run with head counts of whole 16s, and a
BF16 head gate of 4 rows is refused at load (the converter's own refusal switched off to make that pack).

    python3 first_request.py BUILD/gqamoe_logits
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import tiny_gguf
except ImportError as e:
    print(f"skipped: {e}")
    sys.exit(77)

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
    ap.add_argument("--lib", help="llama.cpp's libggml-base, to quantize with it")
    ap.add_argument("--seconds", type=float, default=60.0)
    a = ap.parse_args()
    root = tiny_gguf.ROOT
    env = dict(os.environ, PYTHONPATH=f"{root}:{root}/tools:{root}/tools/convert")
    failed = 0
    for arch in SHAPES:
        failed += run(a, arch, env)
    failed += bf16(a, env)
    print("FAILED" if failed else "PASSED")
    return 1 if failed else 0

# the converter without its refusal of BF16 matrices that are not whole blocks of rows
UNCHECKED = ("import runpy, sys; sys.argv = sys.argv[1:]; from arch import gqamoe; gqamoe.BLOCK_ROWS.clear(); "
             "runpy.run_path(sys.argv[0], run_name='__main__')")


def bf16(a, env) -> int:
    root, failed = tiny_gguf.ROOT, 0
    for name, heads, refused in (("16 and 32 heads", (16, 32), False), ("4 and 6 heads", (4, 6), True)):
        with tempfile.TemporaryDirectory() as d:
            gguf, pack, ids = Path(d, "m.gguf"), Path(d, "m.basalt"), Path(d, "p.ids")
            shape = dict(SHAPES["step35"], dense="BF16", heads_full=heads[0], heads_sliding=heads[1])
            tiny_gguf.write(gguf, tiny_gguf.options(**shape), tiny_gguf.Ggml(a.lib) if a.lib else None)
            subprocess.run([sys.executable, "-c", UNCHECKED, str(root / "tools/convert/convert.py"), "--gguf", str(gguf),
                            "--out", str(pack)], check=True, env=env, stdout=subprocess.DEVNULL)
            ids.write_text("1 2 3 4")
            cmd = [a.logits, str(pack), str(ids), str(Path(d, "out.f32")), "whole", "--context", "8192"]
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=a.seconds)
                at_load = r.returncode != 0 and "start: " in r.stderr and "blk.0.attn_gate.weight is BF16 with 6 rows" in r.stderr
                ok = at_load if refused else r.returncode == 0
                result = "ok" if ok else f"FAIL (exit {r.returncode}): {r.stderr[-400:]}"
            except subprocess.TimeoutExpired:
                result = f"FAIL (no result in {a.seconds:.0f} s)"
            failed += result != "ok"
            print(f"BF16, {name}: {result}", flush=True)
    return failed


def run(a, arch, env) -> int:
    root, failed = tiny_gguf.ROOT, 0
    with tempfile.TemporaryDirectory() as d:
        gguf, pack, ids = Path(d, "m.gguf"), Path(d, "m.basalt"), Path(d, "p.ids")
        tiny_gguf.write(gguf, tiny_gguf.options(arch=arch, **SHAPES[arch]), tiny_gguf.Ggml(a.lib) if a.lib else None)
        subprocess.run([sys.executable, str(root / "tools/convert/convert.py"), "--gguf", str(gguf), "--out", str(pack)],
                       check=True, env=env, stdout=subprocess.DEVNULL)
        cases = [(rows, "whole", name, ram) for rows in (1, 4, 24) for name, ram in CASES.items()]
        for rows, mode, name, ram in cases + [(1500, "ring", "RAM", CASES["RAM"])]:
            ids.write_text(" ".join(str(t * 7 % 500) for t in range(rows)))
            cmd = [a.logits, str(pack), str(ids), str(Path(d, "out.f32")), mode, "--context", "8192", "--expert-vram",
                   SLOTS[arch], "--expert-ram", ram]
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=a.seconds)
                result = "ok" if r.returncode == 0 else f"FAIL (exit {r.returncode}): {r.stderr[-400:]}"
            except subprocess.TimeoutExpired:
                result = f"FAIL (no result in {a.seconds:.0f} s)"
            failed += result != "ok"
            print(f"{arch}, {mode} of {rows} tokens, experts in {name}: {result}", flush=True)
    return failed


if __name__ == "__main__":
    sys.exit(main())
