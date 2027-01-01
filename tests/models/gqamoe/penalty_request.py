"""nemotronh's penalty_request.py over a tiny step35 pack: a repetition penalty gets an ERR line, and the engine answers the
next request.

    python3 penalty_request.py BUILD/bin/basalt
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

ROOT = tiny_gguf.ROOT


def main() -> int:
    env = dict(os.environ, PYTHONPATH=f"{ROOT}:{ROOT}/tools:{ROOT}/tools/convert")
    with tempfile.TemporaryDirectory() as d:
        gguf, pack = Path(d, "m.gguf"), Path(d, "m.basalt")
        tiny_gguf.write(gguf, tiny_gguf.options(dense="Q8_0"))
        subprocess.run([sys.executable, str(ROOT / "tools/convert/convert.py"), "--gguf", str(gguf), "--out", str(pack)],
                       check=True, env=env, stdout=subprocess.DEVNULL)
        script = ROOT / "tests/models/nemotronh/penalty_request.py"
        return subprocess.run([sys.executable, str(script), sys.argv[1], str(pack)], env=env).returncode


if __name__ == "__main__":
    sys.exit(main())
