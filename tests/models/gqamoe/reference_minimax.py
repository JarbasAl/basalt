"""An independent CPU forward of a tiny MiniMax M3 GGUF (F32, F16, BF16, Q8_0) in numpy, written from the Hugging Face
modeling file (transformers, minimax_m3_vl: attention, indexer, router, experts, SwiGLU-OAI MLPs)."""
from __future__ import annotations

import numpy as np

import reference


def forward(path, ids, dense_only=False):
    """Every position's logits; `dense_only` attends every block: the control for the block selection."""
    meta, _, tensor = reference.load(path)
    kv = lambda k: meta["minimax-m3." + k]
    heads, kvh, hd = kv("attention.head_count"), kv("attention.head_count_kv"), kv("attention.key_length")
    eps, block = kv("attention.layer_norm_rms_epsilon"), kv("attention.indexer.block_size")
    top_k, local = kv("attention.indexer.top_k"), kv("attention.indexer.local_blocks")
    rot, theta = kv("rope.dimension_count"), kv("rope.freq_base")
    T, group = len(ids), heads // kvh
    ang = np.arange(T)[:, None] * (np.float64(theta) ** (-np.arange(0, rot, 2) / rot))[None]
    cos, sin = np.cos(ang).astype(np.float32)[:, None], np.sin(ang).astype(np.float32)[:, None]

    def rope(x):   # the first `rot` values of [T, heads, hd]: (a, b) halves -> a cos - b sin, b cos + a sin
        a, b = x[..., :rot // 2].copy(), x[..., rot // 2:rot].copy()
        x[..., :rot // 2], x[..., rot // 2:rot] = a * cos - b * sin, b * cos + a * sin
        return x

    def glu(x, p, suffix):
        g = np.minimum(x @ tensor(p + f"ffn_gate{suffix}.weight").T, 7.0)
        u = np.clip(x @ tensor(p + f"ffn_up{suffix}.weight").T, -7.0, 7.0)
        return ((u + 1.0) * g / (1.0 + np.exp(-1.702 * g))) @ tensor(p + f"ffn_down{suffix}.weight").T

    seen = np.arange(T)[None] <= np.arange(T)[:, None]
    x = tensor("token_embd.weight")[ids]
    for l in range(kv("block_count")):
        p = f"blk.{l}."
        rms = lambda v, name: reference.rms(v, tensor(p + name + ".weight"), eps)
        a = rms(x, "attn_norm")
        q = rope(rms((a @ tensor(p + "attn_q.weight").T).reshape(T, heads, hd), "attn_q_norm"))
        k = rope(rms((a @ tensor(p + "attn_k.weight").T).reshape(T, kvh, hd), "attn_k_norm"))
        v = (a @ tensor(p + "attn_v.weight").T).reshape(T, kvh, hd)
        iq = rope(rms((a @ tensor(p + "indexer.q_proj.weight").T).reshape(T, kvh, hd), "indexer.q_norm"))
        ik = rope(rms((a @ tensor(p + "indexer.k_proj.weight").T).reshape(T, 1, hd), "indexer.k_norm"))[:, 0]
        out = np.zeros((T, heads, hd), np.float32)
        n_blocks = (T + block - 1) // block
        for h in range(kvh):
            mask = seen.copy()
            if not dense_only:
                scores = np.where(seen, iq[:, h] @ ik.T, -np.inf)
                scores = np.pad(scores, ((0, 0), (0, n_blocks * block - T)), constant_values=-np.inf)
                scores = scores.reshape(T, n_blocks, block).max(-1)
                distance = np.arange(T)[:, None] // block - np.arange(n_blocks)[None]
                scores[(distance >= 0) & (distance < local) & (scores > -np.inf)] = np.inf
                take = np.argsort(-scores, axis=1, kind="stable")[:, :top_k]
                chosen = np.zeros((T, n_blocks), bool)
                np.put_along_axis(chosen, take, np.take_along_axis(scores, take, 1) > -np.inf, 1)
                mask &= chosen[:, np.arange(T) // block]
            for g in range(h * group, (h + 1) * group):
                s = np.where(mask, q[:, g] @ k[:, h].T / np.float32(np.sqrt(hd)), -np.inf)
                e = np.exp(s - s.max(-1, keepdims=True))
                out[:, g] = (e / e.sum(-1, keepdims=True)) @ v[:, h]
        x = x + out.reshape(T, heads * hd) @ tensor(p + "attn_output.weight").T
        n = rms(x, "ffn_norm")
        if l < kv("leading_dense_block_count"):
            x = x + glu(n, p, "")
            continue
        prob = 1.0 / (1.0 + np.exp(-(n @ tensor(p + "ffn_gate_inp.weight").T)))
        used = kv("expert_used_count")
        chosen = np.argsort(-(prob + tensor(p + "exp_probs_b.bias")), axis=1, kind="stable")[:, :used]
        weight = np.take_along_axis(prob, chosen, 1)
        weight = weight / weight.sum(1, keepdims=True) * kv("expert_weights_scale")
        gate, up, down = (tensor(p + f"ffn_{r}_exps.weight") for r in ("gate", "up", "down"))
        routed = np.zeros_like(x)
        for e in range(gate.shape[0]):
            rows, slot = np.nonzero(chosen == e)
            g = np.minimum(n[rows] @ gate[e].T, 7.0)
            u = np.clip(n[rows] @ up[e].T, -7.0, 7.0)
            routed[rows] += weight[rows, slot][:, None] * (((u + 1.0) * g / (1.0 + np.exp(-1.702 * g))) @ down[e].T)
        x = x + routed + glu(n, p, "_shexp")
    return reference.rms(x, tensor("output_norm.weight"), eps) @ tensor("output.weight").T
