"""Equal requests give equal logits from one process to the next.

STATISTICAL: a pass means no run differed, not that none can. Each run is its own process (only a process's first
decoded token can hit a wrong start-up state), which reads one prompt and decodes six tokens while the CPU pool computes
the experts that miss the card. With the join word left unzeroed, more than one run in ten gave other logits.

Run it on a CUDA 13 Blackwell card, from the source tree, with numpy installed (it builds its own tiny pack):

    cmake --build BUILD --target glm5next_decode_logits
    python3 tests/models/glm5next/determinism.py BUILD/glm5next_decode_logits [--runs 400]

The pack is written beside the program, not in /tmp: from tmpfs the fault did not show.
"""
from __future__ import annotations

import argparse
import collections
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("program")
    ap.add_argument("--runs", type=int, default=400)
    ap.add_argument("--seconds", type=float, default=60.0, help="time limit of one run")
    a = ap.parse_args()
    program = Path(a.program).resolve()
    env = dict(os.environ, PYTHONPATH=f"{ROOT}:{ROOT}/tools:{ROOT}/tools/convert")
    with tempfile.TemporaryDirectory(dir=program.parent) as d:
        pack, prompt, then, out = (Path(d, n) for n in ("glm.basalt", "prompt.ids", "next.ids", "out.f32"))
        subprocess.run([sys.executable, str(ROOT / "tools/convert/glm5next_tiny_pack.py"), "--kpool", "4", "--top-k", "8",
                        str(pack)], check=True, env=env, stdout=subprocess.DEVNULL)
        rng = random.Random(5)
        prompt.write_text(" ".join(str(rng.randrange(3)) for _ in range(2100)))
        then.write_text("1 2 0 1 2 2")
        cmd = [str(program), str(pack), str(prompt), str(then), str(out)]
        seen: collections.Counter = collections.Counter()
        for run in range(a.runs):
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=a.seconds)
            except subprocess.TimeoutExpired:
                print(f"FAILED: run {run} gave no result in {a.seconds:.0f} s")
                return 1
            if r.returncode != 0:
                print(f"FAILED: run {run}, exit {r.returncode}: {r.stderr[-400:]}")
                return 1
            seen[out.read_bytes()] += 1
    others = a.runs - seen.most_common(1)[0][1]
    print(f"{a.runs} runs, {others} differ from the majority, {len(seen)} distinct outputs")
    print("FAILED" if others else "PASSED")
    return 1 if others else 0


if __name__ == "__main__":
    sys.exit(main())
