"""Step 5's sparse path through the engine: a tiny pack and prompts past 4,104 tokens, the first length at which a row
drops blocks, read as a prompt and then decoded token by token, against reference.py's values. At 8,000 tokens a row
keeps half of its blocks, so the reference that attends everything (the dense control) is far from the reference that
selects: the engine's rows must be near the second and far from the first. A second case crosses 4,104 token by token.

    python3 sparse_request.py BUILD/gqamoe_logits
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import numpy as np

    import reference
    import tiny_gguf
    import tiny_minimax_gguf
except ImportError as e:
    print(f"skipped: {e}")
    sys.exit(77)

# every expert is used: a router that takes 3 of 16 flips on the engine's int8 rounding and hides what is measured
SHAPE = dict(layers="SSSFSSSF", dense_layers=3, dense_last=1, head=192, heads_full=32, heads_sliding=8, kv_heads=2,
             experts_n=8, experts_used=8, window=512, context=8192, rope_full=1e7, rope_dims=64, indexer=1, sharp=4.0,
             dense="Q8_0", output="BF16")
# (tokens read in one prompt, tokens decoded after them)
CASES = [(7940, 60), (4080, 60)]
NEAR = 0.06   # the median row's distance from the reference: the int8 rounding of weights and activations
WORST = 0.2   # any row's
# MiniMax M3: 4 blocks of 32 and the local one, so that a 600-token prompt leaves out most of its blocks.  There is no
# reference for it here: the prompt's last row is compared with the same tokens decoded one at a time.
MINIMAX = dict(layers=8, dense_layers=3, experts_n=8, experts_used=8, context=8192, dense="Q8_0", output="BF16")
MINIMAX_NEAR = 0.15   # the two paths pick blocks from rounded scores: 0.075 apart, and an unrelated row is 1.2 away


def minimax(a, d, env, root) -> int:
    gguf, pack = d / "mm.gguf", d / "mm.basalt"
    tiny_minimax_gguf.write(gguf, tiny_minimax_gguf.options(**MINIMAX))
    subprocess.run([sys.executable, str(root / "tools/convert/convert.py"), "--gguf", str(gguf), "--out", str(pack)],
                   check=True, env=env, stdout=subprocess.DEVNULL)
    (d / "a.ids").write_text(" ".join(map(str, np.random.default_rng(5).integers(0, 256, 600))))
    rows = {}
    for mode in ("tokens", "whole"):
        subprocess.run([a.logits, str(pack), str(d / "a.ids"), str(d / "o.f32"), mode, "--context", "8192"], check=True,
                       timeout=a.seconds, capture_output=True)
        rows[mode] = np.fromfile(d / "o.f32", np.float32).reshape(-1, tiny_gguf.N_VOCAB)
    last, other = rows["tokens"][-1], rows["tokens"][-2]
    near = np.linalg.norm(rows["whole"][-1] - last) / np.linalg.norm(last)
    far = np.linalg.norm(other - last) / np.linalg.norm(last)
    ok = near < MINIMAX_NEAR and far > 3 * near
    print(f"MiniMax, 600 tokens: prompt from decode {near:.4f}, the row before {far:.4f}  {'ok' if ok else 'FAIL'}", flush=True)
    return not ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("logits")
    ap.add_argument("--seconds", type=float, default=300.0)
    a = ap.parse_args()
    root = tiny_gguf.ROOT
    env = dict(os.environ, PYTHONPATH=f"{root}:{root}/tools:{root}/tools/convert")
    ids = np.random.default_rng(5).integers(0, 256, max(n + m for n, m in CASES))

    def rel(x, y):
        return np.linalg.norm(x - y, axis=1) / np.linalg.norm(y, axis=1)

    failed = 0
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        gguf, pack = d / "m.gguf", d / "m.basalt"
        tiny_gguf.write(gguf, tiny_gguf.options(**SHAPE))
        subprocess.run([sys.executable, str(root / "tools/convert/convert.py"), "--gguf", str(gguf), "--out", str(pack)],
                       check=True, env=env, stdout=subprocess.DEVNULL)
        for read, then in CASES:
            (d / "a.ids").write_text(" ".join(map(str, ids[:read])))
            (d / "b.ids").write_text(" ".join(map(str, ids[read:read + then])))
            subprocess.run([a.logits, str(pack), str(d / "a.ids"), str(d / "o.f32"), "whole", "--context", "8192", "--then",
                            str(d / "b.ids")], check=True, timeout=a.seconds, capture_output=True)
            got = np.fromfile(d / "o.f32", np.float32).reshape(-1, tiny_gguf.N_VOCAB)
            ref = reference.forward(gguf, ids[:read + then])[read - 1:]
            near = rel(got, ref)
            ok = np.median(near) < NEAR and near.max() < WORST
            line = (f"{read} tokens read, {then} decoded: from the reference median {np.median(near):.4f}, "
                    f"prompt row {near[0]:.4f}, farthest {near.max():.4f}")
            if read > 4104:   # near 4104 too little is dropped to tell the two apart
                dense = reference.forward(gguf, ids[:read + then], dense_only=True)[read - 1:]
                far = rel(got, dense)
                ok = ok and np.median(far) > 2 * np.median(near) and far[0] > 2 * near[0]
                line += f"; from the dense control median {np.median(far):.4f}, prompt row {far[0]:.4f}"
            failed += not ok
            print(f"{line}  {'ok' if ok else 'FAIL'}", flush=True)
        failed += minimax(a, d, env, root)
    print("FAILED" if failed else "PASSED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
