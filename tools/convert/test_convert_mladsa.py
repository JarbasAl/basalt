"""A tiny synthetic deepseek32 GGUF converted end to end: gated expert blobs, the layout that lists the MoE layers, the
geometry in meta, the drafter's layers left out, and what the converter refuses."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import convert  # noqa: E402
import mladsa_tiny_gguf as tiny  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import ModelFile  # noqa: E402


class MlaDsaGgufTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def convert(self, path, out="out.basalt"):
        d = dict(gguf=[str(path)], mmproj=None, out=str(self.t / out), mtp_source=None, mtp_dense=None,
                 draft_vocab=None, profile=None, profile_from=None, hc8=None, name="Tiny", compat_bf16=False,
                 no_vision=False, force=True, sections_from=None)
        convert.convert(type("A", (), d)())
        return ModelFile(str(self.t / out))

    def test_experts_are_gate_up_down_and_the_geometry_is_kept(self):
        mf = self.convert(tiny.build(self.t / "tiny.gguf"))
        meta = json.loads(mf.read("meta"))
        self.assertEqual(meta["arch"], "mladsa")
        self.assertEqual(meta["geometry"]["attention.indexer.types"], tiny.FULL)
        self.assertEqual(meta["geometry"]["leading_dense_block_count"], tiny.LEAD)
        matrix = tiny.E * tiny.FF_EXP // 32 * 34          # gate, up and down hold the same number of values
        blob = 3 * matrix
        lines = [l for l in mf.read("experts.layout").decode().splitlines() if not l.startswith("#")]
        moe = range(tiny.LEAD, len(tiny.FULL))
        self.assertEqual(lines, [f"{l} 8 8 {i * tiny.N_EXPERT * blob} {blob}" for i, l in enumerate(moe)])
        self.assertNotIn("blk.2.indexer.attn_k.weight", meta["tensors"])
        self.assertIn("blk.4.indexer.attn_k.weight", meta["tensors"])

    def test_the_drafter_layers_are_left_out(self):
        path = tiny.build(self.t / "tiny.gguf")
        mf = self.convert(path)
        last = len(tiny.FULL) - 1
        # the same file read with its last layer declared the drafter's
        g = path.read_bytes()
        key = b"deepseek32.nextn_predict_layers"
        at = g.index(key) + len(key) + 4                  # past the u32 type tag
        path.write_bytes(g[:at] + (1).to_bytes(4, "little") + g[at + 4:])
        cut = self.convert(path, "cut.basalt")
        self.assertIn(f"blk.{last}.attn_norm.weight", json.loads(mf.read("meta"))["tensors"])
        self.assertNotIn(f"blk.{last}.attn_norm.weight", json.loads(cut.read("meta"))["tensors"])
        self.assertEqual(len(cut.read("experts")), len(mf.read("experts")) * 3 // 4)

    def test_a_glm_loop_keeps_its_loop_and_needs_its_gates(self):
        mf = self.convert(tiny.build(self.t / "glm.gguf", arch="glm-loop"))
        geo = json.loads(mf.read("meta"))["geometry"]
        self.assertEqual((geo["loop.start"], geo["loop.end"], geo["attention.sliding_window"]),
                         (tiny.LOOP_START, tiny.LOOP_END, tiny.WINDOW))
        self.assertIn("loop_gate_1.bias", json.loads(mf.read("meta"))["tensors"])
        real = GGUFWriter.add_raw
        GGUFWriter.add_raw = lambda s, name, *a: None if name == "loop_gate_1.weight" else real(s, name, *a)
        try:
            path = tiny.build(self.t / "short.gguf", arch="glm-loop")
        finally:
            GGUFWriter.add_raw = real
        with self.assertRaises(SystemExit) as cm:
            self.convert(path, "short.basalt")
        self.assertIn("loop_gate_1.weight", str(cm.exception))

    def test_a_missing_tensor_is_refused(self):
        path = tiny.build(self.t / "tiny.gguf")
        real = GGUFWriter.add_raw
        GGUFWriter.add_raw = lambda s, name, *a: None if name == "blk.4.indexer.attn_k.weight" else real(s, name, *a)
        try:
            path = tiny.build(self.t / "short.gguf")
        finally:
            GGUFWriter.add_raw = real
        with self.assertRaises(SystemExit) as cm:
            self.convert(path)
        self.assertIn("blk.4.indexer.attn_k.weight", str(cm.exception))

    def patched(self, patch):
        """The tiny GGUF with `patch(method, name, *args)` in front of the writer's tensor and key calls."""
        real = {m: getattr(GGUFWriter, m) for m in ("add_f32", "add_raw", "add")}
        for meth, call in real.items():
            setattr(GGUFWriter, meth, lambda w, name, *a, meth=meth, call=call, **k: patch(meth, call, w, name, *a, **k))
        try:
            return tiny.build(self.t / "patched.gguf")
        finally:
            for meth, call in real.items():
                setattr(GGUFWriter, meth, call)

    def refused(self, path, word):
        with self.assertRaises(SystemExit) as cm:
            self.convert(path, "refused.basalt")
        self.assertIn(word, str(cm.exception))

    def test_a_tensor_of_another_shape_is_refused_by_name(self):
        names = json.loads(self.convert(tiny.build(self.t / "tiny.gguf")).read("meta"))["tensors"]
        names = sorted(set(names) | {f"blk.{l}.ffn_{r}_exps.weight" for l in range(tiny.LEAD, len(tiny.FULL))
                                     for r in ("gate", "up", "down")})
        # the file's own tensors, a dense layer and a routed layer that has an indexer
        routed = next(l for l in range(tiny.LEAD, len(tiny.FULL)) if tiny.FULL[l])
        names = [n for n in names if not n.startswith("blk.") or n.split(".")[1] in ("0", str(routed))]
        self.assertGreater(len(names), 30)

        calls = []          # the generator is slow: its writer calls are kept once and replayed with one tensor cut

        def keep(meth, call, w, n, *a):
            calls.append((meth, call, n, a))
            return call(w, n, *a)
        self.patched(keep)
        path = self.t / "patched.gguf"

        for name in names:
            w = GGUFWriter()
            for meth, call, n, a in calls:
                if n == name and meth == "add_f32":
                    a = (a[0][:-1],)
                elif n == name and meth == "add_raw":   # one row, or one expert, fewer
                    shape, type_name, data = a
                    a = ([*shape[:-1], shape[-1] - 1], type_name, data[:len(data) // shape[-1] * (shape[-1] - 1)])
                call(w, n, *a)
            w.write(path)
            with self.subTest(name):
                self.refused(path, name)

    def test_another_router_gate_is_refused(self):
        for key, value in (("expert_gating_func", 1), ("expert_weights_norm", False)):
            def change(meth, call, w, n, *a, key=key, value=value):
                return call(w, n, value, *a[1:]) if n == "deepseek32." + key else call(w, n, *a)
            with self.subTest(key):
                self.refused(self.patched(change), key)

    def test_a_truncated_gguf_is_refused(self):
        real = GGUFWriter.add_raw, GGUFWriter.add_f32
        for name in ("blk.5.ffn_gate_exps.weight", "blk.5.ffn_up_exps.weight", "blk.2.ffn_gate_inp.weight", "output.weight"):
            GGUFWriter.add_raw = lambda s, n, *a: None if n == name else real[0](s, n, *a)
            GGUFWriter.add_f32 = lambda s, n, *a: None if n == name else real[1](s, n, *a)
            try:
                path = tiny.build(self.t / "short.gguf")
            finally:
                GGUFWriter.add_raw, GGUFWriter.add_f32 = real
            with self.subTest(name), self.assertRaisesRegex(SystemExit, name.replace(".", "[.]")):
                self.convert(path, "short.basalt")


if __name__ == "__main__":
    unittest.main()
