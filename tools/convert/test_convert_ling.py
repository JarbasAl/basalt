"""The `bailingmoe3` (Ling 3.3 Flash) form of the glm5next converter: its sections, its geometry and what it refuses.
The tensors are placeholders; only their names, types and shapes matter to the converter."""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import convert  # noqa: E402
import model_sections as S  # noqa: E402
from arch.glm5next import Ling  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import ModelFile  # noqa: E402

P = "bailingmoe3."
KINDS = [0, 0, 1]          # 1: sparse MLA
DENSE = 1
N_EXPERT = 32


def write(path, drop=(), meta_drop=()):
    g = GGUFWriter()
    rng = np.random.default_rng(1)

    def f32(name, shape):
        if name not in drop:
            g.add_f32(name, rng.standard_normal(shape).astype(np.float32))   # shape in GGUF order

    def experts(name, shape):   # one Q4_K block (256 values, 144 bytes) a row
        if name not in drop:
            g.add_raw(name, [*shape, N_EXPERT], "Q4_K", rng.bytes(math.prod(shape) * N_EXPERT // 256 * 144))

    g.add("general.architecture", "bailingmoe3")
    g.add("general.name", "Ling")
    for key, value in (("block_count", len(KINDS)), ("embedding_length", 256), ("vocab_size", 3),
                       ("attention.head_count", 8), ("kda.head_dim", 16), ("ssm.conv_kernel", 4),
                       ("expert_count", N_EXPERT), ("expert_used_count", 2), ("expert_group_count", 8),
                       ("expert_group_used_count", 4), ("leading_dense_block_count", DENSE),
                       ("attention.indexer.kpool", 2), ("rope.dimension_count", 64), ("expert_shared_count", 1)):
        if key not in meta_drop:
            g.add(P + key, value, "u32")
    g.add(P + "rope.freq_base", 2e7, "f32")
    g.add(P + "attention.head_count_kv", KINDS)
    g.add("tokenizer.ggml.tokens", ["a", "b", "c"])
    f32("token_embd.weight", [256, 3])
    f32("output.weight", [256, 3])
    f32("output_norm.weight", [256])
    for l, kind in enumerate(KINDS):
        b = f"blk.{l}."
        names = Ling.kda_tensors if kind == 0 else Ling.dsa_tensors
        for s in ("attn_norm.weight", "ffn_norm.weight", "attn_output.weight", *names):
            f32(b + s, [32])
        if l < DENSE:
            for s in ("ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"):
                f32(b + s, [256, 32])
        else:
            f32(b + "ffn_gate_inp.weight", [256, N_EXPERT])
            f32(b + "exp_probs_b.bias", [N_EXPERT])
            for s in ("ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"):
                f32(b + s, [256, 32])
            for r in ("gate", "up", "down"):
                experts(f"{b}ffn_{r}_exps.weight", [256, 256])
    g.write(Path(path))
    return path


class LingConvert(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)
        self._orig = convert.export_tokenizer

        def tokenizer_files(first, out_dir):
            d = Path(out_dir) / "tokenizer"
            d.mkdir(parents=True, exist_ok=True)
            (d / "tokenizer.json").write_text("{}")
            return [d / "tokenizer.json"]

        convert.export_tokenizer = tokenizer_files

    def tearDown(self):
        convert.export_tokenizer = self._orig
        self.tmp.cleanup()

    def run_convert(self, gguf, **kw):
        d = dict(gguf=[str(gguf)], mmproj=None, out=str(self.t / "out.basalt"), mtp_source=None, mtp_dense=None,
                 draft_vocab=None, profile=None, profile_from=None, hc8=None, name="Tiny", compat_bf16=False,
                 no_vision=False, force=True, sections_from=None)
        d.update(kw)
        convert.convert(type("A", (), d)())
        return ModelFile(d["out"])

    def test_sections_and_meta(self):
        m = self.run_convert(write(self.t / "a.gguf"))
        self.assertEqual(set(m.names()), {"tokenizer/tokenizer.json", "dense", "dense.index", "experts",
                                          "experts.layout", "gguf", "meta"})
        meta = json.loads(m.read("meta"))
        self.assertEqual((meta["arch"], meta["license"]["name"]), ("glm5next", "MIT"))
        g = meta["geometry"]
        self.assertEqual((g["expert_group_count"], g["expert_group_used_count"], g["rope.dimension_count"]), (8, 4, 64))
        rows = [l.split() for l in m.read("experts.layout").decode().splitlines() if not l.startswith("#")]
        self.assertEqual([int(c[0]) for c in rows], [1, 2])

    def test_what_is_refused(self):
        for kw, word in ((dict(drop=("blk.2.attn_gate.weight",)), "blk.2.attn_gate.weight"),
                         (dict(drop=("blk.0.ssm_f_a.weight",)), "blk.0.ssm_f_a.weight"),
                         (dict(meta_drop=("expert_group_count",)), "expert_group_count"),
                         *((dict(drop=(n,)), n) for n in ("blk.2.ffn_up_exps.weight", "blk.1.ffn_gate_inp.weight",
                                                          "blk.0.ffn_down.weight", "output.weight"))):
            with self.assertRaises(SystemExit) as cm:
                self.run_convert(write(self.t / "b.gguf", **kw))
            self.assertIn(word, str(cm.exception))

    def test_a_file_without_any_one_of_its_tensors_is_refused_by_name(self):
        whole = write(self.t / "whole.gguf")
        names = sorted(S.SourceModel([whole], frozenset(), size_of=lambda n, t: 0).where)
        self.assertGreater(len(names), 40)
        for name in names:
            with self.subTest(name):
                short = write(self.t / "short.gguf", drop=(name,))
                with self.assertRaises(SystemExit) as cm:
                    self.run_convert(short)
                self.assertIn(name, str(cm.exception))


if __name__ == "__main__":
    unittest.main()
