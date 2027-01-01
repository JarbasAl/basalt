"""Step 5's sparse path through the engine: a tiny pack and prompts past 4,104 tokens, the first length at which a row
drops blocks, read as a prompt and then decoded token by token, against reference.py's values. At 8,000 tokens a row
keeps half of its blocks, so the reference that attends everything (the dense control) is far from the reference that
selects: the engine's rows must be near the second and far from the first. A second case crosses 4,104 token by token.
MiniMax M3's block sparse attention is held the same way against reference_minimax.py, with rows read as a prompt and
decoded, and what the engine refuses at load is checked on packs edited after their conversion.

    python3 sparse_request.py BUILD/gqamoe_logits
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import numpy as np

    import reference
    import reference_minimax
    import tiny_gguf
    import tiny_minimax_gguf
    from model_file import ModelFile, ModelWriter
except ImportError as e:
    print(f"skipped: {e}")
    sys.exit(77)

# every expert is used: a router that takes 3 of 16 flips on the engine's int8 rounding and hides what is measured
SHAPE = dict(layers="SSSFSSSF", dense_layers=3, dense_last=1, head=192, heads_full=32, heads_sliding=8, kv_heads=2,
             experts_n=8, experts_used=8, window=512, context=8192, rope_full=1e7, rope_dims=64, indexer=1, sharp=4.0,
             dense="Q8_0", output="BF16")
# (tokens read in one prompt, tokens decoded after them)
CASES = [(7940, 60), (4080, 60)]
NEAR = 0.06   # the median row's distance from the reference: the int8 rounding of weights and activations
WORST = 0.2   # any row's
# MiniMax M3: 4 blocks of 32 and the local one of 600 tokens, so most blocks are left out
MINIMAX = dict(layers=8, dense_layers=3, experts_n=8, experts_used=8, context=8192, dense="Q8_0", output="BF16")
MINIMAX_CASE = (540, 60)
MINIMAX_NEAR = 0.1    # the median row's distance from the reference (without the indexer's RoPE or SwiGLU-OAI: over 0.3)


def rel(x, y):
    return np.linalg.norm(x - y, axis=1) / np.linalg.norm(y, axis=1)


def convert(root, env, gguf, pack):
    subprocess.run([sys.executable, str(root / "tools/convert/convert.py"), "--gguf", str(gguf), "--out", str(pack)],
                   check=True, env=env, stdout=subprocess.DEVNULL)


def read_then_decode(a, pack, d, ids, read, then):
    """The last prompt row and every decoded row."""
    (d / "a.ids").write_text(" ".join(map(str, ids[:read])))
    (d / "b.ids").write_text(" ".join(map(str, ids[read:read + then])))
    subprocess.run([a.logits, str(pack), str(d / "a.ids"), str(d / "o.f32"), "whole", "--context", "8192", "--then",
                    str(d / "b.ids")], check=True, timeout=a.seconds, capture_output=True)
    return np.fromfile(d / "o.f32", np.float32).reshape(-1, tiny_gguf.N_VOCAB)


def minimax(a, d, env, root) -> int:
    gguf, pack = d / "mm.gguf", d / "mm.basalt"
    tiny_minimax_gguf.write(gguf, tiny_minimax_gguf.options(**MINIMAX))
    convert(root, env, gguf, pack)
    read, then = MINIMAX_CASE
    ids = np.random.default_rng(5).integers(0, 256, read + then)
    got = read_then_decode(a, pack, d, ids, read, then)
    near = rel(got, reference_minimax.forward(gguf, ids)[read - 1:])
    far = rel(got, reference_minimax.forward(gguf, ids, dense_only=True)[read - 1:])
    ok = np.median(near) < MINIMAX_NEAR and np.median(far) > 2 * np.median(near)
    print(f"MiniMax, {read} tokens read, {then} decoded: from the reference median {np.median(near):.4f}, prompt row "
          f"{near[0]:.4f}, farthest {near.max():.4f}; from the dense control median {np.median(far):.4f}  "
          f"{'ok' if ok else 'FAIL'}", flush=True)
    return not ok


def edited(pack, out, sections):
    """The pack with some sections replaced."""
    src = ModelFile(pack)
    w = ModelWriter(str(out))
    for name, (offset, size, _) in src.sections.items():
        if name in sections:
            w.add_bytes(name, sections[name])
        else:
            w.add_file(name, str(pack), offset, size)
    w.close()


def refusals(a, d) -> int:
    """What the engine refuses at load, on the MiniMax pack edited after its conversion."""
    pack = d / "mm.basalt"
    meta, layout = ModelFile(str(pack)).read("meta"), ModelFile(str(pack)).read("experts.layout").decode()
    sparse, shape = "outside what the sparse attention takes", "does not have the shape the geometry gives"

    def geometry(**over):
        m = json.loads(meta)
        m["geometry"].update(over)
        return {"meta": json.dumps(m).encode()}

    def narrow(name):
        m = json.loads(meta)
        m["tensors"][name]["shape"] = [64] + m["tensors"][name]["shape"][1:]
        return {"meta": json.dumps(m).encode()}

    lines = [line.split() for line in layout.splitlines()]
    for line in lines[1:]:
        line[1] = "162"   # EXL3 gate and up rows
    exl3 = "\n".join([layout.splitlines()[0]] + [" ".join(line) for line in lines[1:]]) + "\n"
    cases = [("an indexer block of 0", geometry(**{"attention.indexer.block_size": 0}), sparse),
             ("33 indexer heads", geometry(**{"attention.head_count": [66] * 8, "attention.head_count_kv": [33] * 8,
                                              "attention.indexer.head_count": 33}), sparse),
             ("EXL3 experts", {"experts.layout": exl3.encode()}, "no SwiGLU-OAI kernel")]
    cases += [(f"a narrow {n}", narrow(f"blk.1.{n}.weight"), shape)
              for n in ("attn_q_norm", "attn_k_norm", "attn_k", "indexer.q_proj", "indexer.k_norm")]
    (d / "a.ids").write_text("1 2 3")
    failed = 0
    for what, sections, message in cases:
        edited(str(pack), d / "x.basalt", sections)
        r = subprocess.run([a.logits, str(d / "x.basalt"), str(d / "a.ids"), str(d / "o.f32"), "whole"],
                           capture_output=True, text=True, timeout=a.seconds)
        ok = r.returncode == 1 and message in r.stderr
        failed += not ok
        print(f"{what} is refused  {'ok' if ok else f'FAIL: exit {r.returncode} {r.stderr[-300:]}'}", flush=True)
    return failed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("logits")
    ap.add_argument("--seconds", type=float, default=300.0)
    a = ap.parse_args()
    root = tiny_gguf.ROOT
    env = dict(os.environ, PYTHONPATH=f"{root}:{root}/tools:{root}/tools/convert")
    ids = np.random.default_rng(5).integers(0, 256, max(n + m for n, m in CASES))

    failed = 0
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        gguf, pack = d / "m.gguf", d / "m.basalt"
        tiny_gguf.write(gguf, tiny_gguf.options(**SHAPE))
        convert(root, env, gguf, pack)
        for read, then in CASES:
            got = read_then_decode(a, pack, d, ids, read, then)
            ref = reference.forward(gguf, ids[:read + then])[read - 1:]
            near = rel(got, ref)
            ok = np.median(near) < NEAR and near.max() < WORST
            line = (f"{read} tokens read, {then} decoded: from the reference median {np.median(near):.4f}, "
                    f"prompt row {near[0]:.4f}, farthest {near.max():.4f}")
            if read > 4104:   # near 4104 too little is dropped to tell the two apart
                dense = reference.forward(gguf, ids[:read + then], dense_only=True)[read - 1:]
                far = rel(got, dense)
                ok = ok and np.median(far) > 2 * np.median(near) and far[0] > 2 * near[0]
                line += f"; from the dense control median {np.median(far):.4f}, prompt row {far[0]:.4f}"
            failed += not ok
            print(f"{line}  {'ok' if ok else 'FAIL'}", flush=True)
        failed += minimax(a, d, env, root)
        failed += refusals(a, d)
    print("FAILED" if failed else "PASSED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
