"""flash_node_pack.py against a local HTTP server that serves byte ranges: a synthetic mini release and a split GGUF of the same
model give a pack with the GGUF's expert bytes, the release's MTP experts and the release's settings; other GGUFs are refused."""
from __future__ import annotations

import http.server
import json
import pathlib
import re
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import flash_node_pack as F  # noqa: E402
import test_checkpoint_mistral5 as T  # noqa: E402
from model_file import ModelFile  # noqa: E402
from test_checkpoint import needs_regex  # noqa: E402

LATENT, HIDDEN, EXPERTS = 256, 512, 4
PARAMS = T.params()
PARAMS["moe"] |= {"expert_latent_dim": LATENT, "expert_hidden_dim": HIDDEN, "router_bias_space": "logit"}
PARAMS["gdp"]["decay"]["lower_bound"] = 0.25


class Ranges(http.server.BaseHTTPRequestHandler):
    root: pathlib.Path

    def log_message(self, *args):
        pass

    def do_GET(self):
        data = (self.root / self.path.lstrip("/")).read_bytes()
        m = re.match(r"bytes=(\d+)-(\d+)$", self.headers.get("Range", ""))
        self.send_response(206 if m else 200)
        data = data[int(m[1]):int(m[2]) + 1] if m else data
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def write_gguf(path: pathlib.Path, tensors: list[tuple[str, list[int], int, bytes]]) -> None:
    def text(s):
        return struct.pack("<Q", len(s)) + s.encode()
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 1) + text("general.name") + struct.pack("<I", 8) + text("mini")
    body = b""
    for name, dims, kind, data in tensors:
        body += bytes(-len(body) % 32)
        head += text(name) + struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, kind, len(body))
        body += data
    path.write_bytes(head + bytes(-len(head) % 32) + body)


class RowBytes(unittest.TestCase):
    def test_a_row_is_whole_blocks(self):
        for kind, cols, want in ((16, 1536, 396), (17, 7168, 2072), (18, 1536, 588), (39, 1536, 816)):
            self.assertEqual(F.row_bytes(kind, cols), want)
        with self.assertRaisesRegex(F.S.ConvertError, "whole blocks"):
            F.row_bytes(16, 1536 + 128)
        with self.assertRaisesRegex(F.S.ConvertError, "type 11"):
            F.row_bytes(11, 1536)


@needs_regex
class Pack(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.t = pathlib.Path(td.name)
        web = self.t / "web"
        rng = np.random.default_rng(3)
        with mock.patch.object(T, "params", lambda: PARAMS):
            T.make_release(web, rng)
        index = {}
        for f in web.glob("consolidated-*.safetensors"):
            raw = f.read_bytes()
            index |= {k: f.name for k in json.loads(raw[8:8 + struct.unpack("<Q", raw[:8])[0]])}
        (web / "consolidated.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
        # the pattern M*EME-: mixers 1 and 2 carry the experts; the second layer's matrices are of two types
        self.types = {1: (16, 16), 2: (39, 17)}
        self.experts = {}
        shards = []
        for b, (tu, td_) in self.types.items():
            up = rng.bytes(EXPERTS * HIDDEN * LATENT // F.GGML_BLOCK[tu][0] * F.GGML_BLOCK[tu][1])
            down = rng.bytes(EXPERTS * LATENT * HIDDEN // F.GGML_BLOCK[td_][0] * F.GGML_BLOCK[td_][1])
            self.experts[b] = (up, down)
            shards.append([(f"blk.{b}.ffn_up_exps.weight", [LATENT, HIDDEN, EXPERTS], tu, up),
                           (f"blk.{b}.ffn_down_exps.weight", [HIDDEN, LATENT, EXPERTS], td_, down)])
        for i, tensors in enumerate(shards):
            write_gguf(web / f"mini-{i + 1:05d}-of-00002.gguf", tensors)
        write_gguf(web / "other-00001-of-00001.gguf", shards[0])
        handler = type("Handler", (Ranges,), {"root": web})
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{server.server_address[1]}/"

    def run_tool(self, gguf: str, *extra: str):
        return subprocess.run([sys.executable, str(HERE / "flash_node_pack.py"), "--checkpoint", self.url, "--experts-gguf", self.url + gguf,
                               "--cache", str(self.t / "cache"), "--workers", "2", *extra], capture_output=True, text=True, check=False, timeout=120)

    def test_the_experts_are_the_ggufs_bytes(self):
        out = self.t / "mini.basalt"
        r = self.run_tool("mini-00001-of-00002.gguf", "--out", str(out))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        mf = ModelFile(str(out))
        want, lines = b"", []
        for layer, (b, (up, down)) in enumerate(self.experts.items()):
            u, d = len(up) // EXPERTS, len(down) // EXPERTS
            lines.append(f"{layer} {self.types[b][0]} {self.types[b][1]} {len(want)} {u + d}")
            want += b"".join(up[e * u:(e + 1) * u] + down[e * d:(e + 1) * d] for e in range(EXPERTS))
        mtp = 2 * HIDDEN * LATENT // 32 * 17
        lines.append(f"2 39 39 {len(want)} {mtp}")
        experts = mf.read("experts")
        self.assertEqual(experts[:len(want)], want)
        self.assertEqual(len(experts), len(want) + EXPERTS * mtp)
        self.assertEqual([l for l in mf.read("experts.layout").decode().splitlines() if not l.startswith("#")], lines)
        kv = json.loads(mf.read("meta"))["gguf_kv"]
        self.assertEqual((kv["mistral5.router_bias_space"], kv["mistral5.gdp.decay_lower_bound"]), ("logit", 0.25))
        for name in mf.names():
            self.assertTrue(mf.verify(name), name)

    def test_a_gguf_without_every_layer_is_refused(self):
        r = self.run_tool("other-00001-of-00001.gguf", "--plan")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("are not the release's MoE layers", r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
