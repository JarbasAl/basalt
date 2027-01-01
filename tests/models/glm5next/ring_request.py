"""A long prompt whose experts are partly in the file only: the prompt ring reads them around the mapping
(PromptMoe::copy_from_file).  Prompts of 1,500 and 2,100 tokens take the ring (from 1,024 on).  The last row of each is
compared between a run with every expert off the card in RAM and a run with most of them in the file: the same weights,
read another way, give the same row.  Only the prompt's row is compared: a decode after it computes the file's experts
by another path, which rounds differently.

    python3 ring_request.py BUILD/glm5next_logits
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "tools" / "convert"), str(ROOT / "tools")]
try:
    import numpy as np

    import test_convert_glm5next
except ImportError as e:
    print(f"skipped: {e}")
    sys.exit(77)

test_convert_glm5next.N_EXPERT = 64
import glm5next_tiny_pack  # noqa: E402

CARD = 8   # expert copies a layer on the card
IN_RAM = {"RAM": 64, "file": 4}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("logits")
    ap.add_argument("--seconds", type=float, default=300.0)
    a = ap.parse_args()
    vocab = test_convert_glm5next.VOCAB
    ids = np.random.default_rng(5).integers(0, vocab, 2100)
    rows = {}
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        pack = d / "m.basalt"
        glm5next_tiny_pack.build(pack, quant_dense=True)
        for n in (1500, 2100):
            (d / "a.ids").write_text(" ".join(map(str, ids[:n])))
            for name, held in IN_RAM.items():
                cmd = [a.logits, str(pack), str(d / "a.ids"), str(d / "o.f32"), "whole", "--context", "4096",
                       "--expert-vram", str(CARD), "--expert-ram", str(held)]
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=a.seconds)
                if r.returncode:
                    print(f"{n} tokens, experts in {name}: FAIL (exit {r.returncode}): {r.stderr[-600:]}")
                    return 1
                rows[n, name] = np.fromfile(d / "o.f32", np.float32)
    failed = 0
    for n in (1500, 2100):
        ram, file = rows[n, "RAM"], rows[n, "file"]
        far = float(np.abs(file - ram).max())
        spread = float(np.abs(ram - ram.mean()).max())
        ok = len(ram) == vocab and np.isfinite(ram).all() and spread > 1.0 and far < 1e-3
        failed += not ok
        print(f"{n} tokens, experts in the file against in RAM: max |dlogit| {far:.5f} (logits spread {spread:.2f})  "
              f"{'ok' if ok else 'FAIL'}")
    print("FAILED" if failed else "PASSED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
