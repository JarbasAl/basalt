"""--bus-share reaches the expert tier, over a tiny Step 3.7 pack whose card slots miss: the TIER report names the share
that ran. Unset, Step takes 1; 0 leaves every miss to the CPU; with experts read from the file the share does not act.
Skipped (77) when the card has no room for the expert tier.

    python3 bus_share_request.py BUILD/gqamoe_logits
"""
from __future__ import annotations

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
         ("unset, experts in the file", ["--expert-ram", "120"], "bus share not used", False))


def main() -> int:
    logits = sys.argv[1]
    root = tiny_gguf.ROOT
    env = dict(os.environ, PYTHONPATH=f"{root}:{root}/tools:{root}/tools/convert")
    _, options, _, slots = SHAPES["step35"]
    failed = 0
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
            failed += not ok
            print(f"--bus-share {name}: " + (f"{report[1]}% bus copy, {report[2]}" if report else
                  f"no TIER report (exit {r.returncode}): {r.stderr[-400:]}") + (" ok" if ok else " FAIL"), flush=True)
    print("FAILED" if failed else "PASSED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
