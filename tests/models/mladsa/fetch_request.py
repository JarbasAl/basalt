"""A miss that takes no card slot crosses the bus into the tier's scratch and computes on the card: over a tiny pack
with fewer card slots than experts, the logits are those of a run with every expert on the card, and under half of those
that cross the bus take a slot.

    python3 fetch_request.py BUILD/mladsa_logits
"""
from __future__ import annotations

import argparse
import os
import re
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

SLOTS = 10   # card slots a layer, of the tiny model's 32 experts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("logits")
    logits = ap.parse_args().logits
    env = dict(os.environ, PYTHONPATH=f"{ROOT}:{ROOT}/tools:{ROOT}/tools/convert")
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        gguf, pack = d / "m.gguf", d / "m.basalt"
        tiny.build(gguf)
        subprocess.run([sys.executable, str(ROOT / "tools/convert/convert.py"), "--gguf", str(gguf), "--out", str(pack)],
                       check=True, env=env, stdout=subprocess.DEVNULL)
        (d / "ids").write_text(" ".join(map(str, np.random.default_rng(5).integers(3, 900, 60))))

        def engine(slots):
            r = subprocess.run([logits, str(pack), str(d / "ids"), str(d / "o.f32"), "tokens", "--expert-vram", str(slots),
                                "--expert-ram", "32"], capture_output=True, text=True, timeout=300)
            if r.returncode and "not enough device memory for the expert tier" in r.stdout + r.stderr:
                print("skipped: the card has no room for the expert tier")
                sys.exit(77)
            report = re.search(r"TIER final: (\d+) lookups:.*?([\d.]+)% bus copy, ([\d.]+)% CPU.*?promoted (\d+)",
                               r.stdout + r.stderr)
            if r.returncode or not report:
                sys.exit(f"FAILED: exit {r.returncode}: {r.stderr[-600:]}")
            copies = round(int(report[1]) * float(report[2]) / 100)
            return np.fromfile(d / "o.f32", np.float32), copies, float(report[3]), int(report[4])

        want, _, _, _ = engine(32)
        got, copies, cpu, claimed = engine(SLOTS)
    same = want.size > 0 and np.array_equal(got, want)
    ok = same and copies > 0 and cpu == 0 and 2 * claimed < copies
    print(f"{SLOTS} slots: {copies} experts over the bus, {claimed} took a slot, {cpu}% on the CPU, logits "
          f"{'the same' if same else 'DIFFER'}  {'ok' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
