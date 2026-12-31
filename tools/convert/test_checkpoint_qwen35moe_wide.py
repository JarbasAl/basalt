"""convert.py takes the tiny 64-value-head checkpoint of tests/models/qwen35 and refuses other head counts. Needs numpy."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
TINY = HERE.parents[1] / "tests" / "models" / "qwen35" / "tiny_moe_checkpoint.py"


def run(*args):
    return subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True)


class WideMoeTest(unittest.TestCase):
    def test_converts_64_value_heads_and_refuses_48(self):
        with tempfile.TemporaryDirectory() as tmp:
            ck, pack = Path(tmp) / "ck", Path(tmp) / "wide.basalt"
            made = run(TINY, ck, "--wide", "--experts", "8", "--layers", "gdn", "--no-mtp")
            self.assertEqual(made.returncode, 0, made.stderr)
            done = run(HERE / "convert.py", "--checkpoint", ck, "--out", pack)
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            self.assertTrue(pack.stat().st_size > 0)
            config = json.loads((ck / "config.json").read_text())
            config["text_config"]["linear_num_value_heads"] = 48
            (ck / "config.json").write_text(json.dumps(config))
            refused = run(HERE / "convert.py", "--checkpoint", ck, "--out", Path(tmp) / "no.basalt")
            self.assertNotEqual(refused.returncode, 0)
            self.assertIn("linear_num_value_heads 48", refused.stdout + refused.stderr)


if __name__ == "__main__":
    unittest.main()
