"""A tiny random `step35` GGUF of the real architecture: head width 128 (or 192, `--head`), full and sliding layers, per-layer head
counts, partial RoPE with llama3 factors in the full layers, the head gate, dense layers, sigmoid-routed gated experts
with a bias and a shared expert, SwiGLU clamps on the last layers. `--indexer 1` adds Step 5's sparse indexer to the
full layers (16 query heads a KV head); it draws from its own generator, so every other tensor is that of the file
without it. `--sharp` scales the full layers' query norms: a peaked attention, where a dropped block shows.

`--arch ergo` writes Amazon Ergo's instead: one head count, a combined QKV weight, post norms and residual scales, MLPs
and experts without a gate, a norm per expert and after the shared one, and a SentencePiece vocabulary.

    python3 tiny_gguf.py OUT.gguf [--experts IQ2_XXS] [--dense Q6_K] [--lib libggml-base.so] [--layers N] ...

`--lib` (llama.cpp's ggml) quantizes; without it only F32, F16, BF16 and Q8_0 are written (and the converter test's random
blocks).
"""
from __future__ import annotations

import argparse
import ctypes
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
from gguf_reader import BLOCK_GEOMETRY as BLOCK  # noqa: E402
from gguf_writer import TYPE_IDS, GGUFWriter  # noqa: E402
from tokenizer import BYTE_TO_UNICODE  # noqa: E402

SPECIAL = ["<|bos|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>",
           "<tool_response>", "</tool_response>"]
N_VOCAB = 512
TEMPLATE = ("{{bos_token}}{% for m in messages %}<|im_start|>{{m.role}}\n{{m.content}}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n<think>\n{% endif %}")
ERGO_SPECIAL = ["<pad>", "<eos>", "<bos>", "<unk>", "<ctrl0>", "<ctrl1>", "<ctrl2>", "<ctrl3>", "<ctrl4>", "<ctrl100>"]
ERGO_TEMPLATE = (ROOT / "serve" / "tests" / "fixtures" / "ergo_chat_template.jinja")


class Ggml:
    """ggml_quantize_chunk of llama.cpp's libggml-base."""

    def __init__(self, path):
        self.lib = ctypes.CDLL(str(path))
        self.lib.ggml_quantize_chunk.restype = ctypes.c_size_t
        self.lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                                                 ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]

    def __call__(self, arr: np.ndarray, type_name: str) -> bytes:
        n = arr.shape[-1]
        values, size = BLOCK[type_name]
        src = np.ascontiguousarray(arr, dtype=np.float32)
        out = np.zeros(arr.size // values * size, dtype=np.uint8)
        weights = np.ones(n, dtype=np.float32)     # a flat importance matrix, which the smallest i-quants require
        self.lib.ggml_quantize_chunk(TYPE_IDS[type_name], src.ctypes.data, out.ctypes.data, 0, arr.size // n, n,
                                     weights.ctypes.data)
        return out.tobytes()


def q8_0(arr: np.ndarray) -> bytes:
    """Q8_0 without llama.cpp's ggml: blocks of 32 int8 values after their f16 scale."""
    v = np.asarray(arr, dtype=np.float32).reshape(-1, 32)
    d = (np.abs(v).max(axis=1) / 127.0).astype(np.float16)
    q = np.rint(v / np.where(d == 0, 1, d.astype(np.float32))[:, None]).clip(-127, 127).astype(np.int8)
    return np.rec.fromarrays([d, q], dtype=[("d", "<f2"), ("q", "i1", 32)]).tobytes()


def options(**over) -> argparse.Namespace:
    o = argparse.Namespace(arch="step35", layers="FSSSFS", dense_layers=2, dense_last=0, n_embd=512, heads_full=4, heads_sliding=6, kv_heads=2,
                           window=16, ff=768, experts_n=8, experts_used=3, ff_expert=256, ff_shared=256,
                           experts="Q8_0", experts_down="", dense="F32", clamp=7.0, clamp_shared=16.0, mtp=0, context=4096,
                           seed=7, drop=(), rope_full=5000000.0, rope_sliding=10000.0, bias=0.2, gate=1.0, head=128,
                           rope_dims=0, indexer=0, sharp=1.0, gating=2, output="", reshape=None)
    for k, v in over.items():
        setattr(o, k, v)
    return o


def write(path, o, quantize=None) -> dict:
    """Writes the GGUF; `quantize(arr, type_name) -> bytes` for the block types. Returns name -> stored bytes."""
    rng = np.random.default_rng(o.seed)
    g = GGUFWriter()
    stored = {}
    n, hd, n_layers = o.n_embd, o.head, len(o.layers)
    ergo, P = o.arch == "ergo", o.arch + "."

    def put(name, arr, type_name):
        if name in o.drop:
            return
        arr = np.asarray(arr, dtype=np.float32)
        if name in (o.reshape or {}):   # a tensor of another shape than the metadata gives, for the refusals
            arr = np.ones(o.reshape[name], np.float32)
        shape = list(reversed(arr.shape))
        if type_name == "F32":
            data = arr.tobytes()
        elif type_name == "F16":
            data = arr.astype(np.float16).tobytes()
        elif type_name == "BF16":
            data = ((arr.view(np.uint32) + 0x7FFF + ((arr.view(np.uint32) >> 16) & 1)) >> 16).astype(np.uint16).tobytes()
        elif type_name == "Q8_0" and quantize is None:
            data = q8_0(arr)
        else:
            data = quantize(arr, type_name)
        stored[name] = data
        g.add_raw(name, shape, type_name, data)

    def rand(shape, std):
        return rng.standard_normal(shape) * std

    def matrix(name, n_out, n_in, type_name, std=None):
        put(name, rand((n_out, n_in), std or 1.0 / np.sqrt(n_in)), type_name)

    def norm(name, width):
        put(name, 1.0 + rand(width, 0.1), "F32")

    heads = [o.heads_full if k == "F" and not ergo else o.heads_sliding for k in o.layers]
    g.add("general.architecture", o.arch)
    g.add("general.name", "Tiny Ergo" if ergo else "Tiny Step")
    g.add("general.license", "apache-2.0")
    g.add(P + "block_count", n_layers + o.mtp, "u32")
    if o.mtp:
        g.add(P + "nextn_predict_layers", o.mtp, "u32")
    g.add(P + "context_length", o.context, "u32")
    g.add(P + "embedding_length", n, "u32")
    g.add(P + "feed_forward_length", o.ff, "u32")
    g.add(P + "attention.head_count", o.heads_sliding if ergo else heads + [o.heads_sliding] * o.mtp, *["u32"] * ergo)
    g.add(P + "attention.head_count_kv", o.kv_heads if ergo else [o.kv_heads] * (n_layers + o.mtp), *["u32"] * ergo)
    g.add(P + "attention.key_length", hd, "u32")
    g.add(P + "attention.value_length", hd, "u32")
    g.add(P + "attention.layer_norm_rms_epsilon", 1e-5, "f32")
    g.add(P + "attention.sliding_window", o.window, "u32")
    g.add(P + "attention.sliding_window_pattern", [k == "S" for k in o.layers] + [True] * o.mtp)
    if ergo:
        g.add(P + "rope.freq_base", o.rope_sliding, "f32")
        g.add(P + "expert_shared_count", 1, "u32")
    else:
        if o.rope_dims:   # the full layers' rotary width, the sliding ones the whole head (Step 5's two keys)
            g.add(P + "rope.dimension_count", o.rope_dims, "u32")
            g.add(P + "rope.dimension_count_swa", hd, "u32")
        g.add(P + "rope.freq_base", o.rope_full, "f32")
        g.add(P + "rope.freq_base_swa", o.rope_sliding, "f32")
    g.add(P + "expert_count", o.experts_n, "u32")
    g.add(P + "expert_used_count", o.experts_used, "u32")
    g.add(P + "expert_feed_forward_length", o.ff_expert, "u32")
    g.add(P + "expert_shared_feed_forward_length", o.ff_shared, "u32")
    if o.gating:
        g.add(P + "expert_gating_func", o.gating, "u32")
    g.add(P + "expert_weights_scale", 3.0, "f32")
    g.add(P + "expert_weights_norm", True)
    g.add(P + "leading_dense_block_count", o.dense_layers, "u32")
    clamped = lambda v: [v if v and l >= n_layers - 2 else 0.0 for l in range(n_layers + o.mtp)]
    if ergo:
        sentencepiece_vocab(g)
    else:
        g.add(P + "swiglu_clamp_exp", clamped(o.clamp))
        g.add(P + "swiglu_clamp_shexp", clamped(o.clamp_shared))
        byte_vocab(g)

    dense = o.dense
    put("token_embd.weight", rand((N_VOCAB, n), 1.0), dense)
    matrix("output.weight", N_VOCAB, n, o.output or dense)
    norm("output_norm.weight", n)
    if "F" in o.layers and not ergo:
        put("rope_freqs.weight", 1.0 + 3.0 * rng.random(hd // 2), "F32")
    for l, kind in enumerate(o.layers + "S" * o.mtp):
        p = f"blk.{l}."
        h = heads[l] if l < n_layers else o.heads_sliding
        norm(p + "attn_norm.weight", n)
        if ergo:
            matrix(p + "attn_qkv.weight", (h + 2 * o.kv_heads) * hd, n, dense)
            for name in ("post_attention_norm", "attn_resid_scale", "post_ffw_norm", "ffn_resid_scale"):
                norm(p + name + ".weight", n)
        else:
            matrix(p + "attn_q.weight", h * hd, n, dense)
            matrix(p + "attn_k.weight", o.kv_heads * hd, n, dense)
            matrix(p + "attn_v.weight", o.kv_heads * hd, n, dense)
            matrix(p + "attn_gate.weight", h, n, dense)
        put(p + "attn_q_norm.weight", (o.sharp if kind == "F" else 1.0) * (1.0 + rand(hd, 0.1)), "F32")
        norm(p + "attn_k_norm.weight", hd)
        matrix(p + "attn_output.weight", n, h * hd, dense)
        norm(p + "ffn_norm.weight", n)
        if o.indexer and kind == "F":
            own = np.random.default_rng([o.seed, l])
            draw = lambda shape, std: own.standard_normal(shape) * std
            put(p + "indexer.q_proj.weight", draw((16 * 256, n), 1.0 / np.sqrt(n)), "BF16")
            put(p + "indexer.k_proj.weight", draw((256, n), 1.0 / np.sqrt(n)), "BF16")
            put(p + "indexer.z_proj.weight", draw((256, n), 2.0 / np.sqrt(n)), "BF16")
            put(p + "indexer.proj.weight", draw((16, n), 4.0 / np.sqrt(n)), "F32")
            put(p + "indexer.q_norm.weight", draw(256, 0.1), "F32")
            put(p + "indexer.k_norm.weight", 1.0 + draw(256, 0.1), "F32")
            put(p + "indexer.k_norm.bias", draw(256, 0.1), "F32")
            put(p + "attn_ssmax_s", np.full(h, 0.0849576), "F32")
        if l < o.dense_layers or (o.dense_last and l == len(o.layers) - 1):
            if not ergo:
                matrix(p + "ffn_gate.weight", o.ff, n, dense)
            matrix(p + "ffn_up.weight", o.ff, n, dense)
            matrix(p + "ffn_down.weight", n, o.ff, dense)
            continue
        matrix(p + "ffn_gate_inp.weight", o.experts_n, n, "F32", std=o.gate * 4.0 / np.sqrt(n))
        put(p + "exp_probs_b.bias", rand(o.experts_n, o.bias), "F32")
        e = o.experts_n
        if ergo:
            put(p + "ffn_post_exp_norm.weight", 1.0 + rand((e, n), 0.1), "F32")
            norm(p + "ffn_post_shexp_norm.weight", n)
        else:
            put(p + "ffn_gate_exps.weight", rand((e, o.ff_expert, n), 1.0 / np.sqrt(n)), o.experts)
        put(p + "ffn_up_exps.weight", rand((e, o.ff_expert, n), 1.0 / np.sqrt(n)), o.experts)
        put(p + "ffn_down_exps.weight", rand((e, n, o.ff_expert), 1.0 / np.sqrt(o.ff_expert)), o.experts_down or o.experts)
        if not ergo:
            matrix(p + "ffn_gate_shexp.weight", o.ff_shared, n, dense)
        matrix(p + "ffn_up_shexp.weight", o.ff_shared, n, dense)
        matrix(p + "ffn_down_shexp.weight", n, o.ff_shared, dense)
    g.write(path)
    return stored


def byte_vocab(g) -> None:
    """Step's kind: byte-level BPE."""
    tokens = [BYTE_TO_UNICODE[b] for b in range(256)] + SPECIAL + ["ab"]
    tokens += [f"<t{i}>" for i in range(N_VOCAB - len(tokens))]
    types = [3 if t in SPECIAL else 1 for t in tokens]
    a, b = BYTE_TO_UNICODE[ord("a")], BYTE_TO_UNICODE[ord("b")]
    g.add("tokenizer.ggml.model", "gpt2")
    g.add("tokenizer.ggml.pre", "deepseek-v3")
    g.add("tokenizer.ggml.tokens", tokens)
    g.add("tokenizer.ggml.token_type", types)
    g.add("tokenizer.ggml.merges", [f"{a} {b}"])
    g.add("tokenizer.ggml.bos_token_id", tokens.index("<|bos|>"), "u32")
    g.add("tokenizer.ggml.eos_token_id", tokens.index("<|im_end|>"), "u32")
    g.add("tokenizer.ggml.add_bos_token", False)
    g.add("tokenizer.chat_template", TEMPLATE)


def sentencepiece_vocab(g) -> None:
    """Ergo's kind: llama.cpp's "llama" SentencePiece vocabulary."""
    tokens = ERGO_SPECIAL + [f"<0x{b:02X}>" for b in range(256)]
    types = [3] * len(ERGO_SPECIAL) + [6] * 256
    types[tokens.index("<unk>")] = 2
    words = ["\u2581", "a", "b", "c", "\u2581a", "ab", "\u2581ab", "\n", "{", "}", "\"", ":", ","]
    words += [f"w{i}" for i in range(N_VOCAB - len(tokens) - len(words))]
    tokens += words
    types += [1] * len(words)
    g.add("tokenizer.ggml.model", "llama")
    g.add("tokenizer.ggml.pre", "default")
    g.add("tokenizer.ggml.tokens", tokens)
    g.add("tokenizer.ggml.scores", [-float(i) for i in range(len(tokens))])
    g.add("tokenizer.ggml.token_type", types)
    for key, token in (("bos", "<bos>"), ("eos", "<ctrl100>"), ("unknown", "<unk>"), ("padding", "<pad>")):
        g.add(f"tokenizer.ggml.{key}_token_id", tokens.index(token), "u32")
    g.add("tokenizer.ggml.add_bos_token", False)
    g.add("tokenizer.ggml.add_space_prefix", False)
    g.add("tokenizer.chat_template", ERGO_TEMPLATE.read_text())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out")
    ap.add_argument("--lib")
    for k, v in vars(options()).items():
        if k not in ("drop", "reshape"):
            ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    a = ap.parse_args()
    o = options(**{k: getattr(a, k) for k in vars(options()) if k not in ("drop", "reshape")})
    write(a.out, o, Ggml(a.lib) if a.lib else None)
    print(a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
