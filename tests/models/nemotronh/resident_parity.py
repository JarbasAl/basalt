"""With every expert on the card the card plans the experts' work (core::ResidentExperts). Its logits and greedy tokens
equal, bit for bit, those of the host-planned path, which runs when one expert a layer is left off the card
(--diag-tier-vram), over a tiny pack.

    python3 resident_parity.py BUILD/bin/basalt BUILD/penalty_window
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import tiny_gguf
except ImportError as e:
    print(f"skipped: {e}")
    sys.exit(77)

ROOT = Path(__file__).resolve().parents[3]
TAKEN = "the card plans the experts' work"
HOST_VRAM = "95"   # of tiny_gguf's 96 experts a layer


def run(cmd: list, host: bool) -> subprocess.CompletedProcess:
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, timeout=300)
    if r.returncode:
        sys.exit(f"FAILED: exit {r.returncode} (host plan: {host})\n{(r.stdout + r.stderr)[-1500:]}")
    if (TAKEN in r.stdout + r.stderr) == host:
        sys.exit(f"FAILED: the wrong path ran (host plan asked: {host})\n{(r.stdout + r.stderr)[-1500:]}")
    return r


def main() -> int:
    basalt, window = sys.argv[1:3]
    env = dict(os.environ, PYTHONPATH=f"{ROOT}:{ROOT}/tools:{ROOT}/tools/convert")
    with tempfile.TemporaryDirectory() as d:
        gguf, pack = Path(d, "m.gguf"), Path(d, "m.basalt")
        tiny_gguf.build(gguf)
        subprocess.run([sys.executable, str(ROOT / "tools/convert/convert.py"), "--gguf", str(gguf), "--out", str(pack)],
                       check=True, env=env, stdout=subprocess.DEVNULL)
        # windows of several rows: every row's logits
        out = {}
        for host in (True, False):
            out[host] = Path(d, "host" if host else "card")
            out[host].mkdir()
            run([window, pack, out[host]] + ([HOST_VRAM] if host else []), host)
        differ = [f for f in ("rows.f32", "picks.txt") if (out[True] / f).read_bytes() != (out[False] / f).read_bytes()]
        if differ:
            print(f"FAILED: {', '.join(differ)} differ")
            return 1
        print(f"windows: {(out[True] / 'rows.f32').stat().st_size} bytes of logits and the picks equal")
        # one token a window
        ids = ",".join(str(t * 7 % 97) for t in range(9))
        cmd = [basalt, "--model", pack, "--tokens", ids, "--max-new", "64", "--greedy"]
        said = {host: run(cmd + (["--diag-tier-vram", HOST_VRAM] if host else []), host).stdout for host in (True, False)}
        if said[True] != said[False]:
            print(f"FAILED: 64 greedy tokens differ\nhost: {said[True][-600:]}\ncard: {said[False][-600:]}")
            return 1
        print("64 greedy tokens equal")
    print("PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
