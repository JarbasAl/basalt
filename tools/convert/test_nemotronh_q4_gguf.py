"""nemotronh_q4_gguf: every value of the rewritten file equals the source's, by the repo's own dequantizer, and the padding of
the experts is zeros."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ggufq  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402


def values(path: Path) -> dict:
    g = GGUFFile(path)
    data = path.read_bytes()
    out = {}
    for t in g.tensors:
        raw = np.frombuffer(data, np.uint8, t.expected_bytes(), g.data_start + t.offset)
        out[t.name] = (t.type_name, raw.view(np.float32) if t.type_name == "F32"
                       else ggufq.dequantize(raw, ggufq.GGMLQuantizationType[t.type_name]).reshape(-1))
    return out


def test_repacked_values_equal(tmp_path):
    rng = np.random.default_rng(3)
    w = GGUFWriter()
    w.add("general.architecture", "nemotron_h_moe")
    w.add("nemotron_h_moe.block_count", 2, "u32")
    # two experts: up rows of 288 values (to pad to 512), 2 of them; down rows of 32 values, 288 of them
    up, down = "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight"
    for name, type_name, head, shape in (("a", "Q4_0", 2, [32, 64]), ("b", "Q4_1", 4, [32, 64]),
                                         (up, "Q4_0", 2, [288, 2, 2]), (down, "Q4_1", 4, [32, 288, 2])):
        n = int(np.prod(shape)) // 32
        blocks = rng.integers(0, 256, (n, head + 16), dtype=np.uint8)   # every code
        blocks[:, :head] = rng.standard_normal((n, head // 2)).astype("<f2").view(np.uint8).reshape(n, head)
        w.add_raw(name, shape, type_name, blocks.tobytes())
    w.add_f32("c", rng.standard_normal((3, 5)))
    w.write(tmp_path / "in.gguf")
    subprocess.run([sys.executable, str(Path(__file__).parent / "nemotronh_q4_gguf.py"), str(tmp_path / "in.gguf"),
                    str(tmp_path / "out.gguf")], check=True)
    before, after = values(tmp_path / "in.gguf"), values(tmp_path / "out.gguf")
    assert [t for t, _ in after.values()] == ["Q5_0", "Q5_1", "Q5_0", "Q5_1", "F32"]
    for name in ("a", "b", "c"):
        np.testing.assert_array_equal(before[name][1], after[name][1])
    got = after[up][1].reshape(2, 2, 512)
    np.testing.assert_array_equal(got[:, :, :288], before[up][1].reshape(2, 2, 288))
    assert not got[:, :, 288:].any()
    got = after[down][1].reshape(2, 512, 32)
    np.testing.assert_array_equal(got[:, :288], before[down][1].reshape(2, 288, 32))
    assert not got[:, 288:].any()
    assert [t.shape for t in GGUFFile(tmp_path / "out.gguf").tensors][2:4] == [[512, 2, 2], [32, 512, 2]]
    assert GGUFFile(tmp_path / "out.gguf").metadata == GGUFFile(tmp_path / "in.gguf").metadata
