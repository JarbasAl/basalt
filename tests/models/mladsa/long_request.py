"""The prompt path, which only a prompt of 64 tokens or more takes, against the same tokens decoded one at a time, over
a tiny pack: a prompt of 600 (two prompt chunks) and one read in pieces of 17 and 300.

    python3 long_request.py BUILD/mladsa_logits
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "tools" / "convert"), str(ROOT / "tools")]
try:
    import numpy as np

    import mladsa_tiny_gguf as tiny
except ImportError as e:
    print(f"skipped: {e}")
    sys.exit(77)

TOKENS = 600
NEAR = 0.1   # a row's distance from the decoded row: the two paths round apart


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("logits")
    ap.add_argument("--seconds", type=float, default=300.0)
    a = ap.parse_args()
    env = dict(os.environ, PYTHONPATH=f"{ROOT}:{ROOT}/tools:{ROOT}/tools/convert")
    ids = np.random.default_rng(5).integers(3, 900, TOKENS)
    failed = 0
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        gguf, pack = d / "m.gguf", d / "m.basalt"
        tiny.build(gguf)
        subprocess.run([sys.executable, str(ROOT / "tools/convert/convert.py"), "--gguf", str(gguf), "--out", str(pack)],
                       check=True, env=env, stdout=subprocess.DEVNULL)
        (d / "ids").write_text(" ".join(map(str, ids)))

        def engine(mode):
            subprocess.run([a.logits, str(pack), str(d / "ids"), str(d / "o.f32"), mode], check=True, timeout=a.seconds,
                           capture_output=True)
            return np.fromfile(d / "o.f32", np.float32).reshape(-1, tiny.VOCAB)

        decoded = engine("tokens")
        # `chunks` writes the row after each read
        ends, at = [], 0
        while at < TOKENS:
            at += min(300 if len(ends) % 2 else 17, TOKENS - at)
            ends.append(at - 1)
        for name, rows, where in (("one prompt", engine("whole"), [TOKENS - 1]), ("pieces", engine("chunks"), ends)):
            want = decoded[where]
            near = np.linalg.norm(rows - want, axis=1) / np.linalg.norm(want, axis=1)
            # a row of another position is the control: the distance of two unrelated rows
            other = np.linalg.norm(decoded[[p - 1 for p in where]] - want, axis=1) / np.linalg.norm(want, axis=1)
            ok = near.max() < NEAR and other.min() > 3 * near.max()
            failed += not ok
            print(f"{name}: {len(where)} rows, farthest from decode {near.max():.4f}, nearest other row {other.min():.4f}  "
                  f"{'ok' if ok else 'FAIL'}", flush=True)
    print("FAILED" if failed else "PASSED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
