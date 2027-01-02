#!/usr/bin/env python3
"""A Nemotron-H GGUF with Q4_0 and Q4_1 tensors, made loadable: Q4_0 stored as Q5_0, Q4_1 as Q5_1, every value the same, and
the routed experts padded to whole 256-value widths.

The engine's expert kernels do not read Q4_0 and Q4_1. A Q4 code plus a zero high bit is a Q5 code of the same value (Q4_0
is offset by 8 and Q5_0 by 16, so its code rises by 8): no weight changes, and a block grows by its 4 bytes of high bits
(18 to 22 bytes, 20 to 24), which the engine then reads. The kernels take experts whose width is a multiple of 256: the up
rows get zero columns and the down matrix zero rows, as in a pack made from the release's checkpoint. The other tensors
and the metadata stay as they are.

    python3 nemotronh_q4_gguf.py IN.gguf OUT.gguf
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gguf_reader import BLOCK_GEOMETRY, GGUFFile  # noqa: E402
from gguf_writer import GGUFWriter, _Tensor  # noqa: E402

TO = {"Q4_0": "Q5_0", "Q4_1": "Q5_1"}


def repack(raw: np.ndarray, type_name: str) -> np.ndarray:
    """The Q5 blocks of `raw`, Q4_0 (scale, 16 code bytes) or Q4_1 (scale and minimum, 16 code bytes)."""
    head = 2 if type_name == "Q4_0" else 4
    b = raw.reshape(-1, head + 16)
    out = np.zeros((len(b), head + 20), np.uint8)
    out[:, :head] = b[:, :head]
    codes = b[:, head:]
    if type_name == "Q4_1":
        out[:, head + 4:] = codes
        return out
    # byte j holds value j in its low nibble and value j + 16 in its high one; bit i of the high bits belongs to value i
    v = np.concatenate([codes & 15, codes >> 4], axis=1) + 8
    out[:, head:head + 4] = np.packbits(v >> 4, axis=1, bitorder="little")
    out[:, head + 4:] = (v[:, :16] & 15) | ((v[:, 16:] & 15) << 4)
    return out


def pad_expert(raw: np.ndarray, name: str, shape: list[int], type_name: str, width: int) -> np.ndarray:
    """An expert tensor's blocks, GGUF shape [in, out, experts], with the experts' width raised to `width`: zero blocks
    (scale 0) after each up row's columns, zero rows after each expert's down rows."""
    block, size = BLOCK_GEOMETRY[type_name]
    n_in, n_out, n_exp = shape[:3]
    rows = raw.reshape(n_exp, n_out, n_in // block * size)
    if name.endswith(".ffn_up_exps.weight"):
        return np.pad(rows, ((0, 0), (0, 0), (0, (width - n_in) // block * size)))
    return np.pad(rows, ((0, 0), (0, width - n_out), (0, 0)))


class Source:
    """A tensor's blocks, read and rewritten when the file is written (what GGUFWriter takes in place of a file)."""

    def __init__(self, path: Path, offset: int, tensor, width: int):
        self.path, self.offset, self.tensor = path, offset, tensor
        self.type_name = TO.get(tensor.type_name, tensor.type_name)
        shape = list(tensor.shape)
        self.width = 0
        if tensor.name.endswith((".ffn_up_exps.weight", ".ffn_down_exps.weight")):
            axis = 0 if tensor.name.endswith(".ffn_up_exps.weight") else 1
            if shape[axis] != width:
                self.width, shape[axis] = width, width
        self.shape = shape
        block, size = BLOCK_GEOMETRY[self.type_name]
        self.size = int(np.prod(shape)) // block * size

    def stat(self):
        return type("Stat", (), {"st_size": self.size})

    def open(self, _mode):
        t = self.tensor
        with self.path.open("rb") as f:
            f.seek(self.offset)
            raw = np.frombuffer(f.read(t.expected_bytes()), np.uint8)
        if t.type_name in TO:
            raw = repack(raw, t.type_name)
        if self.width:
            raw = pad_expert(raw.reshape(-1), t.name, t.shape, self.type_name, self.width)
        return io.BytesIO(raw.tobytes())


def main() -> int:
    src, dst = map(Path, sys.argv[1:3])
    g = GGUFFile(src)
    if "split.count" in g.metadata:
        raise SystemExit("a split GGUF: merge it first")
    ups = [t for t in g.tensors if t.name.endswith(".ffn_up_exps.weight")]
    width = (int(ups[0].shape[0] if ups else 0) + 255) // 256 * 256
    w = GGUFWriter(g.alignment)
    for key, value in g.metadata.items():
        w.add(key, value, g.meta_types[key])
    repacked = padded = 0
    for t in g.tensors:
        if t.expected_bytes() is None:
            raise SystemExit(f"{t.name}: unknown block geometry of {t.type_name}")
        source = Source(src, g.data_start + t.offset, t, width)
        repacked += t.type_name in TO
        padded += bool(source.width)
        w.tensors.append(_Tensor(t.name, source.shape, source.type_name, source))
    w.write(dst)
    print(f"{dst}: {repacked} of {len(g.tensors)} tensors repacked, {padded} expert tensors padded to {width}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
