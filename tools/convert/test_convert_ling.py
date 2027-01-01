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
E, HEADS, HD, CONV = 256, 8, 16, 4
Q_LORA, KV_LORA, QK, V, ROPE = 16, 64, 96, 16, 64
IDX_HEADS, IDX_DIM, KPOOL, FF = 2, 16, 2, 32
D = HEADS * HD
# GGUF dimension order; a layer's attn_output follows its kind
SHAPES = {
    "attn_norm.weight": [E], "ffn_norm.weight": [E], "attn_q.weight": [E, D], "attn_k.weight": [E, D],
    "attn_v.weight": [E, D], "ssm_a": [1, HEADS], "ssm_beta.weight": [E, HEADS], "ssm_dt.bias": [D],
    "ssm_norm.weight": [HD], "ssm_conv1d_q.weight": [CONV, 1, D], "ssm_conv1d_k.weight": [CONV, 1, D],
    "ssm_conv1d_v.weight": [CONV, 1, D], "ssm_f_a.weight": [E, D], "ssm_g_a.weight": [E, D],
    "attn_q_a.weight": [E, Q_LORA], "attn_q_a_norm.weight": [Q_LORA], "attn_q_b.weight": [Q_LORA, HEADS * QK],
    "attn_kv_a_mqa.weight": [E, KV_LORA + ROPE], "attn_kv_a_norm.weight": [KV_LORA],
    "attn_k_b.weight": [QK - ROPE, KV_LORA, HEADS], "attn_v_b.weight": [KV_LORA, V, HEADS],
    "attn_gate.weight": [E, HEADS], "indexer.attn_q_b.weight": [Q_LORA, IDX_HEADS * IDX_DIM],
    "indexer.attn_k.weight": [E, IDX_DIM], "indexer.proj.weight": [E, IDX_HEADS],
    "indexer.k_norm.weight": [IDX_DIM], "indexer.k_norm.bias": [IDX_DIM],
    "indexer_compressor_gate.weight": [E, IDX_DIM], "indexer_compressor_ape.weight": [IDX_DIM, KPOOL],
}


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
    for key, value in (("block_count", len(KINDS)), ("embedding_length", E), ("vocab_size", 3),
                       ("attention.head_count", HEADS), ("kda.head_dim", HD), ("ssm.conv_kernel", CONV),
                       ("expert_count", N_EXPERT), ("expert_used_count", 2), ("expert_group_count", 8),
                       ("expert_group_used_count", 4), ("leading_dense_block_count", DENSE),
                       ("attention.indexer.kpool", KPOOL), ("rope.dimension_count", ROPE), ("expert_shared_count", 1),
                       ("attention.q_lora_rank", Q_LORA), ("attention.kv_lora_rank", KV_LORA),
                       ("attention.key_length_mla", QK), ("attention.value_length_mla", V),
                       ("attention.indexer.head_count", IDX_HEADS), ("attention.indexer.key_length", IDX_DIM),
                       ("feed_forward_length", FF), ("expert_feed_forward_length", 256),
                       ("expert_shared_feed_forward_length", FF)):
        if key not in meta_drop:
            g.add(P + key, value, "u32")
    g.add(P + "rope.freq_base", 2e7, "f32")
    g.add(P + "attention.head_count_kv", KINDS)
    g.add("tokenizer.ggml.tokens", ["a", "b", "c"])
    f32("token_embd.weight", [E, 3])
    f32("output.weight", [E, 3])
    f32("output_norm.weight", [E])
    for l, kind in enumerate(KINDS):
        b = f"blk.{l}."
        names = Ling.kda_tensors if kind == 0 else Ling.dsa_tensors
        f32(b + "attn_output.weight", [HEADS * (HD if kind == 0 else V), E])
        for s in ("attn_norm.weight", "ffn_norm.weight", *names):
            f32(b + s, SHAPES[s])
        if l < DENSE:
            for s in ("ffn_gate.weight", "ffn_up.weight"):
                f32(b + s, [E, FF])
            f32(b + "ffn_down.weight", [FF, E])
        else:
            f32(b + "ffn_gate_inp.weight", [E, N_EXPERT])
            f32(b + "exp_probs_b.bias", [N_EXPERT])
            for s in ("ffn_gate_shexp.weight", "ffn_up_shexp.weight"):
                f32(b + s, [E, FF])
            f32(b + "ffn_down_shexp.weight", [FF, E])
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
