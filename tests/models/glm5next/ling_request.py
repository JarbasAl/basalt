"""Ling through the engine over a tiny pack: a first request of 4 tokens, a prompt of 700 (the prompt path, which only 64
tokens or more take) with 20 tokens decoded after it, and the same 720 tokens decoded one at a time.  Past 36 tokens the
sparse MLA layers attend the 8 pools of 4 cells that their indexer picks, not the whole context.

The reference is ling_reference.py, a numpy forward written from the authors' modeling file, over the same GGUF.  The
engine's 8-bit products leave its rows about 0.05 from it.

    python3 ling_request.py BUILD/glm5next_logits
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "tools" / "convert"), str(ROOT / "tools"), str(Path(__file__).resolve().parent)]
try:
    import numpy as np

    import bailingmoe3_tiny_gguf as tiny
    import ling_reference
except ImportError as e:
    print(f"skipped: {e}")
    sys.exit(77)

ROWS = [3, 699, 700, 703, 707, 711, 715, 719]   # row of position p: the logits after the token at p
NEAR = 0.08   # the mean distance of the rows from the reference


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("logits")
    ap.add_argument("--seconds", type=float, default=300.0)
    ap.add_argument("--flags", default="", help="more flags for the engine, e.g. --flags='--expert-vram 8'")
    a = ap.parse_args()
    env = dict(os.environ, PYTHONPATH=f"{ROOT}:{ROOT}/tools:{ROOT}/tools/convert")
    ids = np.random.default_rng(5).integers(0, 256, 720)
    failed = 0
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        gguf, pack = d / "m.gguf", d / "m.basalt"
        tiny.build(gguf, None, experts="Q8_0", dense="F32")
        subprocess.run([sys.executable, str(ROOT / "tools/convert/convert.py"), "--gguf", str(gguf), "--out", str(pack)],
                       check=True, env=env, stdout=subprocess.DEVNULL)

        REF = dict(zip(ROWS, ling_reference.logits(gguf, ids, ROWS)))

        def engine(mode, read, then=()):
            (d / "a.ids").write_text(" ".join(map(str, read)))
            cmd = [a.logits, str(pack), str(d / "a.ids"), str(d / "o.f32"), mode, "--context", "4096", *a.flags.split()]
            if len(then):
                (d / "b.ids").write_text(" ".join(map(str, then)))
                cmd += ["--then", str(d / "b.ids")]
            subprocess.run(cmd, check=True, timeout=a.seconds, capture_output=True)
            return np.fromfile(d / "o.f32", np.float32).reshape(-1, tiny.VOCAB)

        late = [p for p in REF if p >= 699]
        decoded = engine("tokens", ids)
        prompt = engine("whole", ids[:700], ids[700:])
        cases = (("first request of 4 tokens", engine("whole", ids[:4]), [3]),
                 ("prompt of 700, then 20 decoded", prompt[[p - 699 for p in late]], late),
                 ("720 decoded one at a time", decoded[list(REF)], list(REF)))
        for name, rows, where in cases:
            far = np.abs(rows - np.array([REF[p] for p in where])).mean()
            ok = far < NEAR
            failed += not ok
            print(f"{name}: {len(where)} rows, {far:.4f} from the reference  {'ok' if ok else 'FAIL'}", flush=True)
    print("FAILED" if failed else "PASSED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
