"""A llama.cpp-style Q4_0 file through tools/convert/nemotronh_q4_gguf.py: it converts, loads, and a prompt read as one
span gives the logits of the same prompt read token by token.

    python3 q4_gguf.py BUILD/bin/basalt
"""
from __future__ import annotations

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
TOL = 0.25   # as prompt_path.py


def main() -> int:
    basalt = sys.argv[1]
    env = dict(os.environ, PYTHONPATH=f"{ROOT}:{ROOT}/tools:{ROOT}/tools/convert")
    with tempfile.TemporaryDirectory() as d:
        source, gguf, pack = Path(d, "q4.gguf"), Path(d, "m.gguf"), Path(d, "m.basalt")
        tiny_gguf.build(source, experts_n=tiny_gguf.USED, q4=True)
        subprocess.run([sys.executable, str(ROOT / "tools/convert/nemotronh_q4_gguf.py"), str(source), str(gguf)], check=True, env=env)
        subprocess.run([sys.executable, str(ROOT / "tools/convert/convert.py"), "--gguf", str(gguf), "--out", str(pack)],
                       check=True, env=env, stdout=subprocess.DEVNULL)
        ids = ",".join(str(t * 7 % 97) for t in range(200))
        rows = {}
        for name, flags in (("prompt", []), ("decode", ["--diag-serial-prompt"])):
            out = Path(d, f"{name}.f32")
            cmd = [basalt, "--model", str(pack), "--tokens", ids, "--max-new", "1", "--greedy", "--diag-logits", str(out)]
            r = subprocess.run(cmd + flags, capture_output=True, text=True, timeout=300)
            if r.returncode:
                sys.exit(f"FAILED: exit {r.returncode} ({name})\n{(r.stdout + r.stderr)[-1500:]}")
            rows[name] = np.fromfile(out, dtype="<f4").reshape(-1, tiny_gguf.V)[-1]
        err = float(np.abs(rows["prompt"] - rows["decode"]).max() / rows["decode"].std())
        ok = np.isfinite(err) and err < TOL
        print(f"max logit difference {err:.2e} of the logits' std  {'PASSED' if ok else 'FAILED'}")
        return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
