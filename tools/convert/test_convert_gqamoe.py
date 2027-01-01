"""Tiny random step35 and ergo GGUFs converted end to end: the routed experts as [gate | up | down] blobs (Ergo's [up |
down]) that list only the MoE layers, the layer kinds and clamps in meta.geometry, the dropped MTP blocks, and what the
converter refuses."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests" / "models" / "gqamoe"))
import convert  # noqa: E402
import tiny_gguf  # noqa: E402
from gguf_reader import BLOCK_GEOMETRY  # noqa: E402
from model_file import ModelFile  # noqa: E402


def fake_blocks(arr, type_name):
    values, size = BLOCK_GEOMETRY[type_name]
    return np.random.default_rng(arr.size).bytes(arr.size // values * size)


class Step35GgufTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def convert(self, **over):
        o = tiny_gguf.options(**{"experts": "IQ2_XXS", "dense": "Q6_K", **over})
        src, out = self.t / "step.gguf", self.t / "step.basalt"
        stored = tiny_gguf.write(src, o, fake_blocks)
        args = dict(gguf=[str(src)], mmproj=None, out=str(out), mtp_source=None, mtp_dense=None, draft_vocab=None,
                    profile=None, profile_from=None, hc8=None, name="Tiny", compat_bf16=False, no_vision=False, force=True,
                    sections_from=None)
        convert.convert(type("A", (), args)())
        return o, stored, ModelFile(out)

    def test_pack(self):
        o, stored, f = self.convert()
        meta = json.loads(f.read("meta"))
        self.assertEqual(meta["arch"], "gqamoe")
        geo = meta["geometry"]
        self.assertEqual((geo["layer_kinds"], geo["block_count"], geo["dropped_mtp_layers"]), ("FSSSFS", 6, 0))
        self.assertEqual(geo["vocab_size"], tiny_gguf.N_VOCAB)
        self.assertEqual(geo["swiglu_clamp_exp"], [0.0, 0.0, 0.0, 0.0, 7.0, 7.0])
        lines = [l.split() for l in f.read("experts.layout").decode().splitlines() if not l.startswith("#")]
        self.assertEqual([int(l[0]) for l in lines], [2, 3, 4, 5])      # the two dense layers have no experts
        blob = int(lines[0][4])
        experts = f.read("experts")
        for k, line in enumerate(lines):
            l, off = int(line[0]), int(line[3])
            for e in range(o.experts_n):
                want = b"".join(stored[f"blk.{l}.ffn_{r}_exps.weight"][e * len(stored[f"blk.{l}.ffn_{r}_exps.weight"]) // o.experts_n:]
                                [:len(stored[f"blk.{l}.ffn_{r}_exps.weight"]) // o.experts_n] for r in ("gate", "up", "down"))
                self.assertEqual(experts[off + e * blob:off + (e + 1) * blob], want, f"layer {l} expert {e}")

    def test_mtp_blocks_are_left_out(self):
        _, _, f = self.convert(mtp=2)
        meta = json.loads(f.read("meta"))
        self.assertEqual((meta["geometry"]["block_count"], meta["geometry"]["dropped_mtp_layers"]), (6, 2))
        self.assertEqual(len(meta["geometry"]["attention.head_count"]), 6)
        self.assertFalse([n for n in meta["tensors"] if n.startswith(("blk.6.", "blk.7."))])

    def test_ergo(self):
        o, stored, f = self.convert(arch="ergo", layers="SSSFSS", dense_layers=1)
        geo = json.loads(f.read("meta"))["geometry"]
        self.assertEqual((geo["layer_kinds"], geo["attention.head_count"]), ("SSSFSS", o.heads_sliding))
        lines = [l.split() for l in f.read("experts.layout").decode().splitlines() if not l.startswith("#")]
        self.assertEqual([int(l[0]) for l in lines], [1, 2, 3, 4, 5])
        blob, off = int(lines[0][4]), int(lines[0][3])
        roles = [stored[f"blk.1.ffn_{r}_exps.weight"] for r in ("up", "down")]
        want = b"".join(t[len(t) // o.experts_n:2 * len(t) // o.experts_n] for t in roles)
        self.assertEqual(f.read("experts")[off + blob:off + 2 * blob], want)

    def test_sparse_indexer(self):
        over = dict(head=192, heads_full=32, rope_dims=64, indexer=1)
        o, stored, f = self.convert(**over)
        meta = json.loads(f.read("meta"))
        geo = meta["geometry"]
        self.assertEqual((geo["indexer.head_count"], geo["indexer.key_length"], geo["indexer.top_k"]), (16, 256, 512))
        self.assertEqual((geo["rope.dimension_count"], geo["rope.dimension_count_swa"]), (64, 192))
        for name in ("indexer.q_proj.weight", "indexer.proj.weight", "indexer.k_norm.bias"):
            self.assertIn("blk.0." + name, meta["tensors"])
        with self.assertRaisesRegex(SystemExit, "indexer.z_proj"):
            self.convert(drop=("blk.0.indexer.z_proj.weight",), **over)

    def test_a_step5_file_that_lost_its_indexer_is_refused(self):
        over = dict(head=192, heads_full=32, rope_dims=64, indexer=1, dense_last=1)
        parts = ("q_proj.weight", "k_proj.weight", "z_proj.weight", "proj.weight", "q_norm.weight", "k_norm.weight",
                 "k_norm.bias")
        full = tuple(f"blk.{l}.indexer.{s}" for l in (0, 4) for s in parts)
        with self.assertRaisesRegex(SystemExit, "lacks blk[.]0[.]indexer[.]q_proj"):
            self.convert(drop=full, **over)
        with self.assertRaisesRegex(SystemExit, "lacks blk[.]5[.]ffn_up[.]weight"):
            self.convert(drop=("blk.5.ffn_up.weight",), **over)

    def test_dense_last_layer(self):
        """Step 5: the layer after the experts' is dense, and no key says so."""
        _, _, f = self.convert(dense_last=1)
        lines = [l.split() for l in f.read("experts.layout").decode().splitlines() if not l.startswith("#")]
        self.assertEqual([int(l[0]) for l in lines], [2, 3, 4])
        self.assertIn("blk.5.ffn_up.weight", json.loads(f.read("meta"))["tensors"])

    def test_router_kind(self):
        """No expert_gating_func is sigmoid; another kind is refused."""
        self.convert(gating=0)
        with self.assertRaisesRegex(SystemExit, "sigmoid"):
            self.convert(gating=1)

    def test_a_tensor_of_another_width_than_the_metadata_is_refused(self):
        step5 = dict(head=192, heads_full=32, rope_dims=64, indexer=1)
        for over, name, shape in (({}, "blk.0.attn_q_norm.weight", (64,)), ({}, "blk.1.attn_k_norm.weight", (64,)),
                                  ({}, "blk.2.attn_k.weight", (128, 512)),
                                  (step5, "blk.0.indexer.k_norm.weight", (64,)),
                                  (step5, "blk.0.indexer.q_proj.weight", (256, 512)),
                                  ({"arch": "ergo", "layers": "SSSFSS", "dense_layers": 1}, "blk.0.attn_qkv.weight",
                                   (128, 512))):
            with self.subTest(name=name), self.assertRaisesRegex(SystemExit, name.replace(".", "[.]") + " has the shape"):
                self.convert(**over, reshape={name: shape})

    def test_refusals(self):
        for over, text in (({"drop": ("rope_freqs.weight",)}, "rope_freqs"),
                           ({"drop": ("blk.3.attn_gate.weight",)}, "attn_gate"),
                           ({"arch": "ergo", "drop": ("blk.3.ffn_post_exp_norm.weight",)}, "ffn_post_exp_norm")):
            with self.assertRaisesRegex(SystemExit, text):
                self.convert(**over)

    def test_a_truncated_gguf_is_refused_by_name(self):
        block = tuple(f"blk.3.{s}.weight" for s in (
            "attn_norm", "attn_q", "attn_k", "attn_v", "attn_q_norm", "attn_k_norm", "attn_gate", "attn_output",
            "ffn_norm", "ffn_gate_inp", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_gate_shexp",
            "ffn_up_shexp", "ffn_down_shexp")) + ("blk.3.exp_probs_b.bias",)
        for drop, name in ((("blk.3.ffn_up_exps.weight",), "blk.3.ffn_up_exps.weight"), (block, "blk.3.attn_norm.weight"),
                           (("output_norm.weight",), "output_norm.weight"),
                           (("blk.3.ffn_gate_inp.weight",), "blk.3.ffn_gate_inp.weight"),
                           (("blk.0.ffn_down.weight",), "blk.0.ffn_down.weight")):
            with self.assertRaisesRegex(SystemExit, "lacks " + name.replace(".", "[.]")):
                self.convert(drop=drop)
        with self.assertRaisesRegex(SystemExit, "blk[.]3[.]ffn_down_exps"):
            self.convert(arch="ergo", layers="SSSFSS", dense_layers=1, drop=("blk.3.ffn_down_exps.weight",))

    def test_bf16_head_gate_needs_blocks_of_16(self):
        with self.assertRaisesRegex(SystemExit, "blk[.]0[.]attn_gate.weight is BF16 with 4 rows"):
            self.convert(dense="BF16")


if __name__ == "__main__":
    unittest.main()
