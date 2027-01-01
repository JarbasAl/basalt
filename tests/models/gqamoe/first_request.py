"""A short first request returns. A kernel loads at its first launch, and a launch that loads one while the stream waits for the
host (the experts' join word) never returns. Each case is its own process with a time limit, over tiny packs of Step 3.7,
Ergo, Step 5 and MiniMax M3 whose card slots miss: experts in RAM and in the file, and all in RAM; the head has a kernel no
other layer uses. Then a resume over sliding cells a longer read overwrote is refused. BF16 dense weights run with head
counts of whole 16s, and a BF16 head gate of 4 rows is refused at load (the converter's own refusal switched off to make
that pack).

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
    import tiny_minimax_gguf
except ImportError as e:
    print(f"skipped: {e}")
    sys.exit(77)

BASE = dict(layers="SSSFSSSF", window=512, context=8192, dense="Q8_0", output="BF16")
# the writer's options, the experts a layer holds in RAM beside the file, and the fewest card slots the model takes
SHAPES = {
    "step35": (tiny_gguf, dict(BASE, arch="step35", dense_layers=3, heads_full=4, heads_sliding=6, kv_heads=2, experts_n=352,
                               experts_used=8), 120, 8),
    "ergo": (tiny_gguf, dict(BASE, arch="ergo", dense_layers=1, heads_sliding=8, kv_heads=2, experts_n=256, experts_used=3),
             120, 3),
    "step5": (tiny_gguf, dict(BASE, dense_layers=3, head=192, heads_full=64, heads_sliding=8, kv_heads=4, experts_n=352,
                              experts_used=8, rope_full=1e7, indexer=1, rope_dims=64), 175, 15),
    "minimaxm3": (tiny_minimax_gguf, dict(layers=8, dense_layers=3, experts_n=352, experts_used=8, context=8192, dense="Q8_0",
                                          output="BF16"), 175, 15),
}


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
            shape = dict(SHAPES["step35"][1], dense="BF16", heads_full=heads[0], heads_sliding=heads[1])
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
    writer, options, ram, slots = SHAPES[arch]
    root, failed = tiny_gguf.ROOT, 0
    with tempfile.TemporaryDirectory() as d:
        gguf, pack, ids = Path(d, "m.gguf"), Path(d, "m.basalt"), Path(d, "p.ids")
        writer.write(gguf, writer.options(**options), tiny_gguf.Ggml(a.lib) if a.lib else None)
        subprocess.run([sys.executable, str(root / "tools/convert/convert.py"), "--gguf", str(gguf), "--out", str(pack)],
                       check=True, env=env, stdout=subprocess.DEVNULL)
        cases = [(rows, "whole", name, held) for rows in (1, 4, 24)
                 for name, held in (("RAM and file", ram), ("RAM", options["experts_n"]))]
        # MiniMax M3 has no sliding layer, so there is no ring for a long read to overwrite
        long_read = "whole" if arch == "minimaxm3" else "ring"
        for rows, mode, name, held in cases + [(1500, long_read, "RAM", options["experts_n"])]:
            ids.write_text(" ".join(str(t * 7 % 500) for t in range(rows)))
            cmd = [a.logits, str(pack), str(ids), str(Path(d, "out.f32")), mode, "--context", "8192",
                   "--expert-vram", str(slots), "--expert-ram", str(held)]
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
