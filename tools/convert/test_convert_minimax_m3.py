"""A tiny random minimax-m3 GGUF converted end to end: the routed experts as [gate | up | down] blobs, the block sparse
layer kinds and indexer geometry in meta.geometry, and what the converter refuses."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests" / "models" / "gqamoe"))
import convert  # noqa: E402
import tiny_minimax_gguf as tiny  # noqa: E402
from model_file import ModelFile  # noqa: E402
from test_convert_gqamoe import fake_blocks  # noqa: E402


class MiniMaxGgufTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def convert(self, **over):
        o = tiny.options(**{"experts": "IQ3_XXS,IQ2_XS", "experts_down": "IQ3_XXS,IQ4_XS", "dense": "Q6_K", **over})
        src, out = self.t / "mm.gguf", self.t / "mm.basalt"
        stored = tiny.write(src, o, fake_blocks)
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
        self.assertEqual((geo["layer_kinds"], geo["block_count"], geo["swiglu_oai"]), ("BBBB", 4, 1))
        self.assertEqual(geo["attention.head_count"], [8] * 4)
        self.assertEqual(geo["expert_shared_feed_forward_length"], o.ff_expert)
        self.assertEqual((geo["attention.indexer.block_size"], geo["attention.indexer.top_k"]), (32, 4))
        lines = [l.split() for l in f.read("experts.layout").decode().splitlines() if not l.startswith("#")]
        self.assertEqual([int(l[0]) for l in lines], [1, 2, 3])
        experts = f.read("experts")
        for line in lines:
            l, off, blob = int(line[0]), int(line[3]), int(line[4])
            want = b"".join(stored[f"blk.{l}.ffn_{r}_exps.weight"][:len(stored[f"blk.{l}.ffn_{r}_exps.weight"]) // o.experts_n]
                            for r in ("gate", "up", "down"))
            self.assertEqual(experts[off:off + blob][:len(want)], want, f"layer {l} expert 0")

    def test_a_file_without_any_router_is_refused_by_name(self):
        routers = tuple(f"blk.{l}.ffn_gate_inp.weight" for l in range(4))
        with self.assertRaisesRegex(SystemExit, "blk[.]1[.]ffn_gate_inp"):
            self.convert(drop=routers)

    def test_refusals(self):
        with self.assertRaisesRegex(SystemExit, "indexer.k_proj"):
            self.convert(drop=("blk.2.indexer.k_proj.weight",))
        for name in ("blk.2.ffn_up_exps.weight", "output_norm.weight"):
            with self.assertRaisesRegex(SystemExit, name.replace(".", "[.]")):
                self.convert(drop=(name,))

    def test_metadata_the_engine_does_not_compute_is_refused(self):
        for over, message in (({"gating": 1}, "expert_gating_func is not sigmoid"),
                              ({"weights_norm": False}, "expert_weights_norm is off"),
                              ({"drop_keys": ("attention.indexer.top_k",)}, "lacks minimax-m3.attention.indexer.top_k"),
                              ({"block": 0}, "block_size is 0"), ({"block": 48}, "block_size is 48")):
            with self.subTest(over=over), self.assertRaisesRegex(SystemExit, message):
                self.convert(**over)

    def test_a_tensor_of_another_width_than_the_metadata_is_refused(self):
        for name, shape in (("blk.1.attn_q_norm.weight", (64,)), ("blk.1.attn_k_norm.weight", (64,)),
                            ("blk.2.indexer.q_norm.weight", (64,)), ("blk.2.indexer.k_norm.weight", (64,)),
                            ("blk.0.attn_k.weight", (128, 512)), ("blk.3.indexer.q_proj.weight", (128, 512)),
                            ("blk.3.indexer.k_proj.weight", (64, 512))):
            with self.subTest(name=name), self.assertRaisesRegex(SystemExit, name.replace(".", "[.]") + " has the shape"):
                self.convert(reshape={name: shape})

    def test_bf16_products_need_blocks_of_16(self):
        with self.assertRaisesRegex(SystemExit, "is BF16 with .* rows"):
            self.convert(dense="BF16", ff=776)


if __name__ == "__main__":
    unittest.main()
