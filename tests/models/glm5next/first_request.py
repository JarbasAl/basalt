"""A short first request returns. A kernel loads at its first launch, and a launch that loads one while the stream waits for
the host (the experts' join word) never returns. Each case is its own process with a time limit, over a tiny pack of 352
experts whose card slots miss, with half of the experts in the file.

    python3 first_request.py BUILD/bin/basalt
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
    import test_convert_glm5next
except ImportError as e:
    print(f"skipped: {e}")
    sys.exit(77)

test_convert_glm5next.N_EXPERT = 352
import glm5next_tiny_pack  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("basalt")
    ap.add_argument("--seconds", type=float, default=60.0)
    a = ap.parse_args()
    failed = 0
    with tempfile.TemporaryDirectory() as d:
        pack = Path(d, "m.basalt")
        glm5next_tiny_pack.build(pack, quant_dense=True)
        for rows in (1, 4, 8):
            ids = ",".join(str(t % test_convert_glm5next.VOCAB) for t in range(rows))
            cmd = [a.basalt, "--model", str(pack), "--tokens", ids, "--max-new", "4", "--greedy", "--diag-tier-vram", "2",
                   "--diag-tier-ram", "175"]
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=a.seconds)
                result = "ok" if r.returncode == 0 else f"FAIL (exit {r.returncode}): {r.stderr[-400:]}"
            except subprocess.TimeoutExpired:
                result = f"FAIL (no result in {a.seconds:.0f} s)"
            failed += result != "ok"
            print(f"{rows} tokens, experts in RAM and file: {result}", flush=True)
    print("FAILED" if failed else "PASSED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
