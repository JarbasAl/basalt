"""A request with a repetition penalty, which the session cannot apply, gets an ERR line, and the engine answers the next.

    python3 penalty_request.py BUILD/bin/basalt [PACK]

PACK: a pack of another model whose session refuses penalties too; default, a tiny Nemotron pack made here.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

try:
    import tiny_gguf
except ImportError as e:
    print(f"skipped: {e}")
    sys.exit(77)

ROOT = Path(__file__).resolve().parents[3]
REQUESTS = ("GEN 6 temperature=0.8 seed=1 penalty_repeat=1.1 penalty_last_n=64 1,2,3,4\n", "GEN 6 1,2,3,4\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("basalt")
    ap.add_argument("pack", nargs="?", type=Path)
    ap.add_argument("--seconds", type=float, default=120.0)
    a = ap.parse_args()
    env = dict(os.environ, PYTHONPATH=f"{ROOT}:{ROOT}/tools:{ROOT}/tools/convert")
    with tempfile.TemporaryDirectory() as d:
        pack = a.pack
        if pack is None:
            gguf, pack = Path(d, "m.gguf"), Path(d, "m.basalt")
            tiny_gguf.build(gguf)
            subprocess.run([sys.executable, str(ROOT / "tools/convert/convert.py"), "--gguf", str(gguf), "--out", str(pack)],
                           check=True, env=env, stdout=subprocess.DEVNULL)
        replies = serve(a.basalt, pack, a.seconds)
    if replies == ["ERR", "DONE"]:
        print("PASSED")
        return 0
    print(f"FAILED: replies {replies}")
    return 1


def serve(basalt: str, pack: Path, seconds: float) -> list[str]:
    """The last line of each request's reply, one request at a time over one engine: "ERR", "DONE" or "EOF"."""
    p = subprocess.Popen([basalt, "--model", str(pack), "--serve", "--prompt-cache", "0"], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    watchdog = threading.Timer(seconds, p.kill)
    watchdog.start()
    replies = []
    try:
        for request in REQUESTS:
            end = "EOF"
            try:
                p.stdin.write(request)
                p.stdin.flush()
            except BrokenPipeError:
                replies.append(end)
                continue
            for line in p.stdout:
                if line.split()[:1] in (["ERR"], ["DONE"]):
                    end = line.split()[0]
                    break
            replies.append(end)
    finally:
        watchdog.cancel()
        p.kill()
        p.wait()
    return replies

if __name__ == "__main__":
    sys.exit(main())
