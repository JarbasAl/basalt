"""nemotronh's penalty_request.py over a tiny glm5next pack: a window that counts penalties draws what the rule gives.

    python3 penalty_request.py BUILD/penalty_window
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "tools" / "convert"), str(ROOT / "tools")]
try:
    import test_convert_glm5next
except ImportError as e:
    print(f"skipped: {e}")
    sys.exit(77)

# penalty_window's prompt uses token ids up to 102
test_convert_glm5next.VOCAB = 128
test_convert_glm5next.TOKENS = [f"t{i}" for i in range(128)]
import glm5next_tiny_pack  # noqa: E402


def main() -> int:
    env = dict(os.environ, PYTHONPATH=f"{ROOT}:{ROOT}/tools:{ROOT}/tools/convert")
    with tempfile.TemporaryDirectory() as d:
        pack = Path(d, "m.basalt")
        glm5next_tiny_pack.build(pack, quant_dense=True)
        script = ROOT / "tests/models/nemotronh/penalty_request.py"
        return subprocess.run([sys.executable, str(script), sys.argv[1], str(pack)], env=env).returncode


if __name__ == "__main__":
    sys.exit(main())
