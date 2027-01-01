"""A qwen35moe pack with its routed experts off the card gives the logits it gives with all of them on it (src/dense/tiered.cpp),
a --kv-pool floor that cannot be held refuses the start, and a card that holds the experts but not the rest of the start
takes them off the card (--vram-reserve-mib sets the room; skipped when other programs move the card's free memory). The
pack's expert kernels are compared too (moe_parity_test.cpp).

    python3 tiered_test.py BUILD/qwen35_logits BUILD/qwen35_moe_parity_test
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import numpy as np
except ImportError as e:
    print(f"skipped: {e}")
    sys.exit(77)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
# each row's difference from the card's row, relative to it: the CPU rounds its experts differently (measured: up to 0.02)
WORST = 0.05
SAME_TOP = 0.95   # of the rows; random weights leave near-ties at the top


def run(*args, ok=True):
    p = subprocess.run([str(a) for a in args], capture_output=True, text=True, timeout=600,
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    if ok and p.returncode:
        sys.exit(f"FAILED: {args[:3]} exit {p.returncode}\n{(p.stdout + p.stderr)[-2000:]}")
    return p


def free_mib():
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    return int(run("nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", gpu).stdout)


def band(logits, d):
    """A card that holds the experts but not the whole start beside them takes them off the card: the start with the largest
    reserve that keeps them on the card is found, and the starts with a little more must start with them off it."""
    run(sys.executable, HERE / "tiny_moe_checkpoint.py", d / "big", "--experts", "256")   # some 1.6 GB of experts
    pack = d / "big.basalt"
    run(sys.executable, ROOT / "tools/convert/convert.py", "--checkpoint", d / "big", "--out", pack)

    def start(reserve):
        p = run(logits, pack, d / "ids", d / "band.f32", "whole", "--context", "1024", "--reserve-mib", str(reserve), ok=False)
        if p.returncode:
            return "refused", (p.stdout + p.stderr)[-600:]
        return ("off" if "routed experts off the card" in p.stdout + p.stderr else "card"), ""

    free = free_mib()
    low, high = 0, free   # the experts on the card with `low` MiB of reserve, not with `high`
    if start(low)[0] != "card":
        print("start in the band: skipped, the card is too busy")
        return None
    while high - low > 64:
        mid = (low + high) // 2
        if start(mid)[0] == "card":
            low = mid
        else:
            high = mid
    for reserve in (high, low + 256):   # the first start past the boundary, and one well inside the band
        state, said = start(reserve)
        if state != "off":
            break
    if abs(free_mib() - free) > 192:
        print("start in the band: skipped, the card's free memory changed during the test")
        return None
    print(f"start in the band: reserve {reserve} MiB of {free} free: {'experts off the card ok' if state == 'off' else 'FAILED, ' + state + ' ' + said}")
    return state == "off"


def main():
    logits = sys.argv[1]
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        run(sys.executable, HERE / "tiny_moe_checkpoint.py", d / "ck", "--context", "1048576")
        pack = d / "pack.basalt"
        run(sys.executable, ROOT / "tools/convert/convert.py", "--checkpoint", d / "ck", "--out", pack)
        run(sys.argv[2], pack)
        ids = np.random.default_rng(1).integers(1, 200, 600)
        (d / "ids").write_text(" ".join(map(str, ids)))
        failed = False
        width = 0
        for mode in ("whole", "chunks", "windows", "tokens"):
            rows = []
            for name, extra in (("card", []), ("off", ["--expert-cache", "48"])):
                out = d / f"{mode}-{name}.f32"
                run(logits, pack, d / "ids", out, mode, "--context", "1024", *extra)
                rows.append(np.fromfile(out, np.float32))
            width = width or len(rows[0])   # `whole` writes one row
            card, off = (r.reshape(-1, width) for r in rows)
            far = np.linalg.norm(card - off, axis=1) / np.linalg.norm(card, axis=1)
            same = (card.argmax(1) == off.argmax(1)).mean()
            ok = far.max() <= WORST and same >= SAME_TOP
            failed |= not ok
            print(f"{mode}: {len(card)} rows, same top token {same:.3f}, largest difference {far.max():.4f} "
                  f"{'ok' if ok else 'FAILED'}")
        # 64 slots of 1,048,576 tokens do not fit any card; the experts of this pack do
        for name, extra in (("experts on the card", []), ("experts off the card", ["--expert-cache", "48"])):
            p = run(logits, pack, d / "ids", d / "refused.f32", "whole", "--context", "1048576", "--slots", "64",
                    "--kv-pool", "full", *extra, ok=False)
            ok = p.returncode != 0 and "--kv-pool" in p.stdout + p.stderr
            failed |= not ok
            print(f"--kv-pool full, {name}: {'refused ok' if ok else 'FAILED, exit ' + str(p.returncode)}")
        in_band = band(logits, d)
        failed |= in_band is False
    sys.exit(failed)


if __name__ == "__main__":
    main()
