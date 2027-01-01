"""A window that counts penalties draws what the penalty rule over its history gives: greedy and seeded, every row and
the last alone, a row drawn again without its pick, and the same seeded draws one row at a time.

    python3 penalty_request.py BUILD/penalty_window [PACK]

PACK: a pack of another model; default, a tiny Nemotron pack made here. penalty_window.cpp runs the engine; the picks it
must give are computed here from the rows' logits.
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
    import tiny_gguf
except ImportError as e:
    print(f"skipped: {e}")
    sys.exit(77)

ROOT = Path(__file__).resolve().parents[3]
LAST_N, REPEAT, FREQ, PRESENT = 12, 2.0, 0.05, 0.1   # as penalty_window.cpp asks
COUNT_FREQ, COUNT_PRESENT = 0.2, 0.3                  # its pass without the repeat penalty
TOP_K = 8                                             # of its sampled draws


def penalised(row: np.ndarray, history: list[int], repeat: float = REPEAT, freq: float = FREQ,
              present: float = PRESENT) -> np.ndarray:
    """llama.cpp's repetition, frequency and presence penalties over the last LAST_N tokens."""
    count = np.bincount(history[-LAST_N:], minlength=len(row))[:len(row)]
    seen = np.where(row <= 0, row * repeat, row / repeat) - count * freq - present
    return np.where(count > 0, seen, row)


def check(window_bin: str, pack: Path, out: Path) -> int:
    r = subprocess.run([window_bin, str(pack), str(out)], capture_output=True, text=True, timeout=600)
    if r.returncode:
        print(f"FAILED: penalty_window exit {r.returncode}\n{(r.stdout + r.stderr)[-1500:]}")
        return 1
    said = {p[0]: [int(x) for x in p[1:]] for p in (l.split() for l in (out / "picks.txt").read_text().splitlines())}
    window, tail = said["window"], said["tail"]
    rows = np.fromfile(out / "rows.f32", np.float32).reshape(len(window), -1)
    scores = [penalised(rows[t], tail + window[:t + 1]) for t in range(len(window))]
    # a pass over many rows rounds differently from one over a single row: a pick within a hundredth of the row's spread
    # of the best score is the best
    near = [0.02 * float(rows[t].std()) for t in range(len(window))]
    moved = sum(int(scores[t].argmax()) != int(rows[t].argmax()) for t in range(len(window)))
    def off_rule(picks, want: list[np.ndarray]) -> list[int]:
        return [t for t, pick in enumerate(picks) if want[t][pick] < want[t].max() - near[t]]

    def counting(freq: float, present: float) -> list[np.ndarray]:
        return [penalised(rows[t], tail + window[:t + 1], 1.0, freq, present) for t in range(len(window))]

    counts = counting(COUNT_FREQ, COUNT_PRESENT)
    redrawn = scores[3].copy()
    redrawn[said["greedy"][3]] = -np.inf
    cases = {
        "the history is longer than the penalty window": len(tail) > LAST_N,
        "a token repeats in the window": len(set(window)) < len(window),
        "the penalties move the picks": moved >= 3,
        "greedy picks follow the rule": not off_rule(said["greedy"], scores),
        "the frequency penalty moves a pick": bool(off_rule([s.argmax() for s in counting(0.0, COUNT_PRESENT)], counts)),
        "the presence penalty moves a pick": bool(off_rule([s.argmax() for s in counting(COUNT_FREQ, 0.0)], counts)),
        "picks under the frequency and presence penalties follow the rule": not off_rule(said["counts"], counts),
        "a row drawn again follows the rule": said["redraw"][0] != said["greedy"][3]
        and scores[3][said["redraw"][0]] >= redrawn.max() - near[3],
        "sampled picks are among the penalised row's likeliest": all(
            (scores[t] > scores[t][p] + near[t]).sum() < TOP_K for t, p in enumerate(said["sampled"])),
        "the last row alone": said["greedy_last"] == said["greedy"][-1:] and said["sampled_last"] == said["sampled"][-1:],
        "seeded draws, a window and one row a pass": said["sampled"] == said["sampled_alone"],
        "no history is refused": said["bare"] == [1],
    }
    for name, ok in cases.items():
        print(f"{name}: {'ok' if ok else 'FAIL'}")
    if not all(cases.values()):
        print(said, f"moved {moved}", sep="\n")
    return 0 if all(cases.values()) else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("window_bin")
    ap.add_argument("pack", nargs="?", type=Path)
    a = ap.parse_args()
    env = dict(os.environ, PYTHONPATH=f"{ROOT}:{ROOT}/tools:{ROOT}/tools/convert")
    with tempfile.TemporaryDirectory() as d:
        pack = a.pack
        if pack is None:
            gguf, pack = Path(d, "m.gguf"), Path(d, "m.basalt")
            tiny_gguf.build(gguf)
            subprocess.run([sys.executable, str(ROOT / "tools/convert/convert.py"), "--gguf", str(gguf), "--out", str(pack)],
                           check=True, env=env, stdout=subprocess.DEVNULL)
        status = check(a.window_bin, pack, Path(d))
    print("FAILED" if status else "PASSED")
    return status


if __name__ == "__main__":
    sys.exit(main())
