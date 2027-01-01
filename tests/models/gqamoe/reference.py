"""An independent CPU forward of a tiny Step 5 GGUF (F32, BF16, Q8_0; other types with `--lib`) in numpy, from StepFun's description of
the sparse indexer: the reference for prompts past the length at which the selection drops blocks, which no llama.cpp
runs. Below that length it matches llama.cpp on the same weights.

    python3 reference.py IN.gguf IDS.txt OUT.f32 [--full-rope 64] [--dense] [--top-k 512]

`--dense` ignores the indexer and `--top-k` changes its block count: the controls.
"""
from __future__ import annotations

import argparse
import ctypes
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from gguf_reader import GGUFFile  # noqa: E402

BLOCK = 8


def load(path, lib=None):
    f = GGUFFile(path)
    by_name = {t.name: t for t in f.tensors}
    raw = np.memmap(path, np.uint8, "r")

    def tensor(name):
        t = by_name[name]
        n = int(np.prod(t.shape))
        shape = tuple(reversed(t.shape))
        at = f.data_start + t.offset
        b = raw[at:at + t.expected_bytes()]
        if t.type_name == "F32":
            a = np.frombuffer(b, np.float32)
        elif t.type_name == "BF16":
            a = (np.frombuffer(b, np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif t.type_name == "Q8_0":
            r = b.reshape(-1, 34)
            a = (np.frombuffer(r[:, :2].tobytes(), np.float16).astype(np.float32)[:, None]
                 * r[:, 2:].view(np.int8).astype(np.float32)).ravel()
        elif lib:   # llama.cpp's libggml-base: the quantized expert types
            a = np.zeros(n, np.float32)
            fn = getattr(ctypes.CDLL(lib), "dequantize_row_" + t.type_name.replace("IQ", "iq").replace("Q", "q").replace("XXS", "xxs"))
            fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
            fn(b.ctypes.data, a.ctypes.data, n)
        else:
            raise SystemExit(f"{name}: {t.type_name} takes --lib")
        assert a.size == n, name
        return a.reshape(shape).astype(np.float32)

    return f.metadata, set(by_name), tensor


def bf16(x):
    u = np.asarray(x, np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).view(np.float32)


def e4m3(x):
    a = np.abs(x)
    _, e = np.frexp(a)
    step = np.ldexp(np.float32(1.0), np.maximum(e - 4, -9))
    y = np.copysign(np.minimum(np.rint(a / step) * step, 448.0), x).astype(np.float32)
    return np.where(a > 464.0, np.nan, y).astype(np.float32)


def rms(x, w, eps):
    return x * (1.0 / np.sqrt(np.mean(x * x, -1, keepdims=True) + eps)) * w


def rope(x, pos, dims, theta, factors=None):
    """NeoX pairs (i, i + dims/2) of the first `dims` values; x [T, heads, width]."""
    half = dims // 2
    freq = np.float64(theta) ** (-np.arange(half) / half)
    if factors is not None:
        freq = freq / factors[:half]
    ang = pos[:, None] * freq[None]
    c, s = np.cos(ang).astype(np.float32)[:, None], np.sin(ang).astype(np.float32)[:, None]
    a, b = x[..., :half].copy(), x[..., half:dims].copy()
    x[..., :half], x[..., half:dims] = a * c - b * s, a * s + b * c
    return x


def selection(tensor, p, x, theta, eps, n_kv, top_k):
    """[n_kv][T][T]: the keys each query attends."""
    T = x.shape[0]
    xb = bf16(x)
    pos = np.arange(T, dtype=np.float64)
    W = lambda s: tensor(p + "indexer." + s)
    heads = 16
    q = bf16(xb @ W("q_proj.weight").T).reshape(T, heads, 256)
    k = bf16(xb @ W("k_proj.weight").T)
    z = bf16(xb @ W("z_proj.weight").T)
    w = bf16(xb @ bf16(W("proj.weight")).T)

    def rot(v):
        half = 16
        ang = pos[:, None] * (np.float64(theta) ** (-np.arange(half) / half))[None]
        c, s = bf16(np.cos(ang))[:, None], bf16(np.sin(ang))[:, None]
        a, b = v[..., :half].copy(), v[..., half:32].copy()
        v[..., :half], v[..., half:32] = a * c - b * s, a * s + b * c
        return bf16(v)

    q = bf16(rms(q, 1.0 + bf16(W("q_norm.weight")), eps))
    q = e4m3(rot(q))
    mean = k.mean(-1, keepdims=True)
    var = (k * k).mean(-1, keepdims=True) - mean * mean
    k = bf16((k - mean) / np.sqrt(var + eps) * bf16(W("k_norm.weight")) + bf16(W("k_norm.bias")))
    k = rot(k[:, None])[:, 0]
    n_blocks = T // BLOCK
    kb = k[:n_blocks * BLOCK].reshape(n_blocks, BLOCK, 256)
    zb = z[:n_blocks * BLOCK].reshape(n_blocks, BLOCK, 256)
    ew = np.exp(zb - zb.max((1, 2), keepdims=True))
    summary = e4m3(bf16((ew * kb).sum(1) / np.maximum(ew.sum(1), 1e-20)))
    hpg = heads // n_kv
    mask = np.zeros((n_kv, T, T), bool)
    for g in range(n_kv):
        cols = slice(g * hpg, (g + 1) * hpg)
        dots = np.maximum(q[:, cols].reshape(T * hpg, 256) @ summary.T, 0.0).reshape(T, hpg, n_blocks)
        score = (dots * (w[:, cols] * np.float32(1.0 / np.sqrt(hpg)))[:, :, None]).sum(1)
        for t in range(T):
            before = t // BLOCK
            take = np.argsort(-score[t, :before], kind="stable")[:top_k]
            blocks = np.zeros(T // BLOCK + 1, bool)
            blocks[take] = True
            mask[g, t, :t + 1] = blocks[np.arange(t + 1) // BLOCK]
            mask[g, t, before * BLOCK:t + 1] = True
    return mask


def forward(path, ids, full_rope=0, dense_only=False, top_k=512, lib=None):
    meta, names, tensor = load(path, lib)
    kv = lambda k, d=None: meta.get("step35." + k, d)
    n_layers = kv("block_count") - kv("nextn_predict_layers", 0)
    heads, kvh = kv("attention.head_count"), kv("attention.head_count_kv")
    hd, eps = kv("attention.key_length"), kv("attention.layer_norm_rms_epsilon")
    sliding = kv("attention.sliding_window_pattern")
    window = kv("attention.sliding_window")
    full_rope = full_rope or kv("rope.dimension_count")
    used, scale = kv("expert_used_count"), kv("expert_weights_scale")
    T = len(ids)
    pos = np.arange(T, dtype=np.float64)
    x = tensor("token_embd.weight")[ids]
    silu = lambda v: v / (1.0 + np.exp(-v))
    for l in range(n_layers):
        p = f"blk.{l}."
        h, nk = heads[l], kvh[l]
        a = rms(x, tensor(p + "attn_norm.weight"), eps)
        q = rms((a @ tensor(p + "attn_q.weight").T).reshape(T, h, hd), tensor(p + "attn_q_norm.weight"), eps)
        k = rms((a @ tensor(p + "attn_k.weight").T).reshape(T, nk, hd), tensor(p + "attn_k_norm.weight"), eps)
        v = (a @ tensor(p + "attn_v.weight").T).reshape(T, nk, hd)
        if sliding[l]:
            q, k = (rope(t, pos, hd, kv("rope.freq_base_swa")) for t in (q, k))
        else:
            factors = tensor("rope_freqs.weight")
            q, k = (rope(t, pos, full_rope, kv("rope.freq_base"), factors) for t in (q, k))
        reach = window if sliding[l] else T
        seen = None
        if not sliding[l] and not dense_only and p + "indexer.proj.weight" in names:
            seen = selection(tensor, p, a, kv("rope.freq_base"), eps, nk, top_k)
        out = np.zeros((T, h, hd), np.float32)
        group = h // nk
        for t0 in range(0, T, 256):
            t1 = min(T, t0 + 256)
            lo = max(0, t0 - reach + 1)
            row, col = np.arange(t0, t1)[:, None], np.arange(lo, t1)[None]
            causal = (col <= row) & (col > row - reach)
            for gi in range(nk):
                m = causal if seen is None else seen[gi, t0:t1, lo:t1]
                qg = q[t0:t1, gi * group:(gi + 1) * group].transpose(1, 0, 2)          # [group, rows, hd]
                s = (qg.reshape(-1, hd) @ k[lo:t1, gi].T).reshape(group, t1 - t0, t1 - lo) / np.float32(np.sqrt(hd))
                s = np.where(m[None], s, -np.inf)
                s -= s.max(-1, keepdims=True)
                e = np.exp(s)
                e /= e.sum(-1, keepdims=True)
                y = (e.reshape(-1, t1 - lo) @ v[lo:t1, gi]).reshape(group, t1 - t0, hd)
                out[t0:t1, gi * group:(gi + 1) * group] = y.transpose(1, 0, 2)
        gate = 1.0 / (1.0 + np.exp(-(a @ tensor(p + "attn_gate.weight").T)))
        x = x + (out * gate[:, :, None]).reshape(T, h * hd) @ tensor(p + "attn_output.weight").T
        n = rms(x, tensor(p + "ffn_norm.weight"), eps)

        def mlp(suffix, limit):
            act = silu(n @ tensor(p + f"ffn_gate{suffix}.weight").T)
            up = n @ tensor(p + f"ffn_up{suffix}.weight").T
            if limit > 0:
                act, up = np.minimum(act, limit), np.clip(up, -limit, limit)
            return (act * up) @ tensor(p + f"ffn_down{suffix}.weight").T

        if p + "ffn_gate_inp.weight" not in names:
            x = x + mlp("", kv("swiglu_clamp_exp")[l])
            continue
        prob = 1.0 / (1.0 + np.exp(-(n @ tensor(p + "ffn_gate_inp.weight").T)))
        chosen = np.argsort(-(prob + tensor(p + "exp_probs_b.bias")), axis=1, kind="stable")[:, :used]
        weight = np.take_along_axis(prob, chosen, 1)
        weight = weight / weight.sum(1, keepdims=True) * scale
        gu = [tensor(p + f"ffn_{r}_exps.weight") for r in ("gate", "up", "down")]
        routed = np.zeros_like(x)
        limit = kv("swiglu_clamp_exp")[l]
        for e in range(gu[0].shape[0]):
            rows, slot = np.nonzero(chosen == e)
            if not len(rows):
                continue
            act, up = silu(n[rows] @ gu[0][e].T), n[rows] @ gu[1][e].T
            if limit > 0:
                act, up = np.minimum(act, limit), np.clip(up, -limit, limit)
            routed[rows] += weight[rows, slot][:, None] * ((act * up) @ gu[2][e].T)
        x = x + routed + mlp("_shexp", kv("swiglu_clamp_shexp")[l])
    return rms(x, tensor("output_norm.weight"), eps) @ tensor("output.weight").T


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("gguf")
    ap.add_argument("ids")
    ap.add_argument("out")
    ap.add_argument("--full-rope", type=int, default=0)
    ap.add_argument("--dense", action="store_true")
    ap.add_argument("--top-k", type=int, default=512)
    ap.add_argument("--lib")
    a = ap.parse_args()
    ids = np.array(Path(a.ids).read_text().split(), np.int64)
    forward(a.gguf, ids, a.full_rope, a.dense, a.top_k, a.lib).astype(np.float32).tofile(a.out)
    print("ok", len(ids))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
