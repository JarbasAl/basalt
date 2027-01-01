"""Ling 3.3 Flash's forward pass in numpy, over the tiny GGUF of bailingmoe3_tiny_gguf.py (F32 dense, Q8_0 experts).
Written from the authors' modeling file (modeling_bailing_moe_v3_3.py of inclusionAI/Ling-3.3-flash; the gated delta
recurrence, which that file takes from fla, as in transformers' modeling_bailing_hybrid.py).  It shares no code with the
engine.

It computes a whole sequence at once and returns the logits of the positions asked for.  Text only: a token has one
position on all three axes of the model's multimodal rope, so pair i turns by frequency i.
"""
from __future__ import annotations

import numpy as np

from gguf_reader import GGUFFile

E, HEADS, KDA_HD, QK, V, ROPE, KV = 512, 64, 128, 192, 128, 64, 512
IDX_HEADS, IDX_DIM, KPOOL, IDX_TOP_K = 32, 128, 4, 32
N_EXPERT, GROUPS, GROUPS_USED, TOP_K = 64, 8, 4, 8


class Weights:
    def __init__(self, path):
        f = GGUFFile(path)
        self.data = np.memmap(path, np.uint8, "r")
        self.start = f.data_start
        self.info = {t.name: t for t in f.tensors}
        self.meta = {k: v[0] if isinstance(v, tuple) else v for k, v in f.metadata.items()}

    def __call__(self, name):
        """The tensor as float32, its GGUF dimensions reversed: a matrix is (out, in)."""
        t = self.info[name]
        shape = t.shape[::-1]
        n = int(np.prod(shape))
        raw = self.data[self.start + t.offset:]
        if t.type_name == "F32":
            return np.frombuffer(raw[:4 * n], np.float32).reshape(shape)
        assert t.type_name == "Q8_0", t.type_name
        b = np.array(raw[:n // 32 * 34]).reshape(-1, 34)
        scale = b[:, :2].copy().view("<f2").astype(np.float32)
        return (b[:, 2:].view(np.int8).astype(np.float32) * scale).reshape(shape)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(np.minimum(-x, 60.0)))


def silu(x):
    return x * sigmoid(x)


def rms(x, w):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6) * w


def softmax(x, axis=-1):
    x = np.exp(x - x.max(axis, keepdims=True))
    return x / x.sum(axis, keepdims=True)


def rotate(x, pos, base, halves=False):
    """Channel pairs of x (token first, 64 channels last) turned by their position.  The model's pairs are adjacent
    channels; in the GGUF the two attention projections hold the first and second members in separate halves."""
    angle = pos[:, None] * base ** (-np.arange(0, ROPE, 2) / ROPE)
    angle = angle.reshape(len(pos), *[1] * (x.ndim - 2), ROPE // 2)
    c, s = np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)
    first, second = (x[..., :32], x[..., 32:]) if halves else (x[..., 0::2], x[..., 1::2])
    turned = (first * c - second * s, second * c + first * s)
    return np.concatenate(turned, -1) if halves else np.stack(turned, -1).reshape(x.shape)


def delta_attention(w, b, x):
    T = len(x)
    qkv = []
    for p in "qkv":
        h = x @ w(f"{b}attn_{p}.weight").T
        taps = w(f"{b}ssm_conv1d_{p}.weight").reshape(-1, 4)       # the last tap is the current token's
        padded = np.concatenate((np.zeros((3, h.shape[1]), np.float32), h))
        qkv.append(silu(sum(padded[i:i + T] * taps[:, i] for i in range(4))).reshape(T, HEADS, KDA_HD))
    q, k, v = qkv
    q = q / np.sqrt((q * q).sum(-1, keepdims=True) + 1e-6) / np.sqrt(KDA_HD)
    k = k / np.sqrt((k * k).sum(-1, keepdims=True) + 1e-6)
    rate = w(b + "ssm_a").reshape(HEADS)[:, None]            # the GGUF stores exp(A_log)
    gate = (x @ w(b + "ssm_f_a.weight").T + w(b + "ssm_dt.bias")).reshape(T, HEADS, KDA_HD)
    decay = np.exp(-5.0 * sigmoid(rate * gate))
    beta = sigmoid(x @ w(b + "ssm_beta.weight").T)
    S = np.zeros((HEADS, KDA_HD, KDA_HD), np.float32)              # key x value
    out = np.empty((T, HEADS, KDA_HD), np.float32)
    for t in range(T):
        S *= decay[t][:, :, None]
        delta = (v[t] - np.matmul(k[t][:, None], S)[:, 0]) * beta[t][:, None]
        S += k[t][:, :, None] * delta[:, None, :]
        out[t] = np.matmul(q[t][:, None], S)[:, 0]
    out = rms(out, w(b + "ssm_norm.weight")) * sigmoid((x @ w(b + "ssm_g_a.weight").T).reshape(out.shape))
    return out.reshape(T, -1) @ w(b + "attn_output.weight").T


def indexer_keep(w, b, x, q_lora, pos, base, rows):
    """For each row of `rows`, which of the positions before and at it the attention sees."""
    T = len(x)
    q = (q_lora @ w(b + "indexer.attn_q_b.weight").T).reshape(T, IDX_HEADS, IDX_DIM).copy()
    q[..., :ROPE] = rotate(q[..., :ROPE], pos, base)
    n = T // KPOOL * KPOOL
    raw = (x[:n] @ w(b + "indexer.attn_k.weight").T).reshape(-1, KPOOL, IDX_DIM)
    logit = (x[:n] @ w(b + "indexer_compressor_gate.weight").T).reshape(-1, KPOOL, IDX_DIM)
    pooled = (raw * softmax(logit + w(b + "indexer_compressor_ape.weight").reshape(KPOOL, IDX_DIM), 1)).sum(1)
    mean = pooled.mean(-1, keepdims=True)
    var = ((pooled - mean) ** 2).mean(-1, keepdims=True)
    keys = (pooled - mean) / np.sqrt(var + 1e-6) * w(b + "indexer.k_norm.weight") + w(b + "indexer.k_norm.bias")
    keys[:, :ROPE] = rotate(keys[:, :ROPE], pos[:n:KPOOL], base)       # a block turns by its first position
    weight = x @ w(b + "indexer.proj.weight").T
    budget = IDX_TOP_K // KPOOL
    keep = []
    for t in rows:
        seen = np.arange(t + 1) < T
        complete = (t + 1) // KPOOL
        if complete > budget:
            score = (np.maximum(q[t] @ keys[:complete].T, 0) * weight[t][:, None]).sum(0)
            chosen = np.zeros(complete, bool)
            chosen[np.argsort(-score, kind="stable")[:budget]] = True
            seen[:complete * KPOOL] = np.repeat(chosen, KPOOL)
        keep.append(seen)
    return keep


def latent_attention(w, b, x, pos, base, rows):
    T = len(x)
    q_lora = rms(x @ w(b + "attn_q_a.weight").T, w(b + "attn_q_a_norm.weight"))
    q = (q_lora @ w(b + "attn_q_b.weight").T).reshape(T, HEADS, QK)
    kv = x @ w(b + "attn_kv_a_mqa.weight").T
    latent = rms(kv[:, :KV], w(b + "attn_kv_a_norm.weight"))
    key = np.concatenate((latent, rotate(kv[:, KV:], pos, base, halves=True)), 1)
    w_k, w_v = w(b + "attn_k_b.weight"), w(b + "attn_v_b.weight")      # (heads, 512, 128), (heads, 128, 512)
    gate = sigmoid(x @ w(b + "attn_gate.weight").T)
    out = np.zeros((len(rows), HEADS, V), np.float32)
    for i, (t, keep) in enumerate(zip(rows, indexer_keep(w, b, x, q_lora, pos, base, rows))):
        absorbed = np.einsum("hq,hrq->hr", q[t, :, :QK - ROPE], w_k, optimize=True)
        query = np.concatenate((absorbed, rotate(q[None, t, :, QK - ROPE:], pos[t:t + 1], base, halves=True)[0]), 1)
        at = np.flatnonzero(keep)
        att = softmax(query @ key[at].T / np.sqrt(QK))
        out[i] = np.einsum("hr,hvr->hv", att @ latent[at], w_v, optimize=True) * gate[t][:, None]
    return out.reshape(len(rows), -1) @ w(b + "attn_output.weight").T


def swiglu(gate, up, clamp):
    # The engine limits the gate before SiLU and the release after it: equal at the release's 10, not at the tiny 0.5.
    if clamp:
        gate, up = np.minimum(gate, clamp), np.clip(up, -clamp, clamp)
    return silu(gate), up


def mlp(w, b, x, clamp, suffix=""):
    gate, up = swiglu(x @ w(f"{b}ffn_gate{suffix}.weight").T, x @ w(f"{b}ffn_up{suffix}.weight").T, clamp)
    return (gate * up) @ w(f"{b}ffn_down{suffix}.weight").T


def routed(w, b, x, clamp):
    score = sigmoid(x @ w(b + "ffn_gate_inp.weight").T)
    biased = score + w(b + "exp_probs_b.bias")
    groups = np.sort(biased.reshape(len(x), GROUPS, -1), -1)[..., -2:].sum(-1)
    best = np.argsort(-groups, 1, kind="stable")[:, :GROUPS_USED]
    allowed = np.zeros((len(x), GROUPS), bool)
    np.put_along_axis(allowed, best, True, 1)
    biased = np.where(np.repeat(allowed, N_EXPERT // GROUPS, 1), biased, -np.inf)
    chosen = np.argsort(-biased, 1, kind="stable")[:, :TOP_K]
    weight = np.take_along_axis(score, chosen, 1)
    weight = weight / (weight.sum(1, keepdims=True) + 1e-20) * 2.5
    gate, up, down = (w(f"{b}ffn_{r}_exps.weight") for r in ("gate", "up", "down"))
    out = np.zeros_like(x)
    for e in range(N_EXPERT):
        at, slot = np.nonzero(chosen == e)
        if not len(at):
            continue
        g, u = swiglu(x[at] @ gate[e].T, x[at] @ up[e].T, clamp)
        out[at] += weight[at, slot][:, None] * ((g * u) @ down[e].T)
    return out


def logits(gguf, ids, rows):
    """The logits after each position of `rows`, for the tokens `ids`."""
    w = Weights(gguf)
    m = w.meta
    kinds = m["bailingmoe3.attention.head_count_kv"]
    clamps = m["bailingmoe3.swiglu_clamp_exp"]
    dense, base = m["bailingmoe3.leading_dense_block_count"], float(m["bailingmoe3.rope.freq_base"])
    ids = np.asarray(ids)
    pos = np.arange(len(ids), dtype=np.float64)
    h = np.array(w("token_embd.weight")[ids])
    for l, kind in enumerate(kinds):
        b = f"blk.{l}."
        x = rms(h, w(b + "attn_norm.weight"))
        if kind == 0:
            h = h + delta_attention(w, b, x)
        elif l == len(kinds) - 1:
            h = h[rows] + latent_attention(w, b, x, pos, base, rows)       # nothing reads the other rows
        else:
            h = h + latent_attention(w, b, x, pos, base, range(len(ids)))
        x = rms(h, w(b + "ffn_norm.weight"))
        if l < dense:
            h = h + mlp(w, b, x, 0)
        else:
            h = h + routed(w, b, x, clamps[l]) + mlp(w, b, x, clamps[l], "_shexp")
    return rms(h, w("output_norm.weight")) @ w("output.weight").T
