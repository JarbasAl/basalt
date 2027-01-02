"""--bus-share reaches the expert tier, over a tiny Step 3.7 pack whose card slots miss: the TIER report names the share
that ran. Unset, Step takes 1; 0 leaves every miss to the CPU. With experts read from the file the misses RAM holds
still cross the bus, and the logits are those of the run with every expert in RAM.
Skipped (77) when the card has no room for the expert tier.

    python3 bus_share_request.py BUILD/gqamoe_logits
"""
from __future__ import annotations

import array
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import tiny_gguf
    from first_request import SHAPES
except ImportError as e:
    print(f"skipped: {e}")
    sys.exit(77)

# the options beside the pack, what the report's share reads, whether any expert crosses the bus
CASES = (("unset", [], "bus 100%/100%", True),
         ("0", ["--bus-share", "0"], "bus 0%/0%", False),
         ("unset, experts in the file", ["--expert-ram", "120"], "bus 100%/100%", True),
         ("0, experts in the file", ["--expert-ram", "120", "--bus-share", "0"], "bus 0%/0%", False))


def apart(a: array.array, b: array.array, rows: int) -> float:
    """The largest difference of two runs' logits, over its row's range."""
    n = len(a) // rows
    return max(max(abs(x - y) for x, y in zip(a[r:r + n], b[r:r + n])) / (max(b[r:r + n]) - min(b[r:r + n]))
               for r in range(0, len(a), n))


def main() -> int:
    logits = sys.argv[1]
    root = tiny_gguf.ROOT
    env = dict(os.environ, PYTHONPATH=f"{root}:{root}/tools:{root}/tools/convert")
    _, options, _, slots = SHAPES["step35"]
    failed = 0
    logits_of = {}
    with tempfile.TemporaryDirectory() as d:
        gguf, pack, ids = Path(d, "m.gguf"), Path(d, "m.basalt"), Path(d, "p.ids")
        tiny_gguf.write(gguf, tiny_gguf.options(**options), None)
        subprocess.run([sys.executable, str(root / "tools/convert/convert.py"), "--gguf", str(gguf), "--out", str(pack)],
                       check=True, env=env, stdout=subprocess.DEVNULL)
        ids.write_text(" ".join(str(t * 7 % 500) for t in range(200)))
        for name, extra, share, crosses in CASES:
            ram = [] if "--expert-ram" in extra else ["--expert-ram", str(options["experts_n"])]
            r = subprocess.run([logits, str(pack), str(ids), str(Path(d, "out.f32")), "tokens", "--context", "8192",
                                "--expert-vram", str(slots), *ram, *extra], capture_output=True, text=True, timeout=300)
            if r.returncode and "not enough device memory for the expert tier" in r.stdout + r.stderr:
                print("skipped: the card has no room for the expert tier")
                return 77
            report = re.search(r"TIER final: \d+ lookups:.*?([\d.]+)% bus copy.*?, (bus [^,]*), home", r.stdout + r.stderr)
            ok = (r.returncode == 0 and report is not None and report[2] == share
                  and (float(report[1]) > 0) == crosses)
            if ok:
                logits_of[name] = array.array("f", Path(d, "out.f32").read_bytes())
            failed += not ok
            print(f"--bus-share {name}: " + (f"{report[1]}% bus copy, {report[2]}" if report else
                  f"no TIER report (exit {r.returncode}): {r.stderr[-400:]}") + (" ok" if ok else " FAIL"), flush=True)
    if "unset" in logits_of and "unset, experts in the file" in logits_of:
        # the card's expert kernel and the CPU's differ far past 1e-3 on random weights; the card's runs do not
        diff = apart(logits_of["unset, experts in the file"], logits_of["unset"], 200)
        failed += diff > 1e-3
        print(f"experts in the file against in RAM: logits apart {diff:.1e} of the row's range" +
              (" ok" if diff <= 1e-3 else " FAIL"), flush=True)
    print("FAILED" if failed else "PASSED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
