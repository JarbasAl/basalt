"""A tiny random `deepseek32` GGUF with every feature the mladsa engine reads: a leading dense layer, layers that share
an indexer's selection, YaRN, sigmoid routing with a bias, a shared expert. Widths are the smallest the kernels take
(head widths are the release's).

    python3 tools/convert/mladsa_tiny_gguf.py OUT.gguf [--experts Q8_0] [--weights F32] [--ggml-lib libggml-base.so]

A quantized type other than F32 and Q8_0 needs --ggml-lib, which packs it with ggml_quantize_chunk.
"""
from __future__ import annotations

import argparse
import ctypes
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gguf_writer import TYPE_IDS, GGUFWriter  # noqa: E402
from tokenizer import bytes_to_unicode  # noqa: E402

P = "deepseek32."
E, HEADS, Q_LORA, KV_LORA, NOPE, ROPE, V = 512, 16, 96, 512, 128, 64, 128
IDX_HEADS, IDX_DIM = 8, 128
FF, N_EXPERT, TOP_K, FF_EXP, TOPK_IDX, VOCAB = 256, 32, 4, 256, 12, 1024
FULL = [True, True, False, False, True, False]
LEAD = 2
BIAS_STD = 0.05                      # of the router's selection bias; 0 and another TOPK_IDX make a parity control
SPECIALS = ("<_start>", "<_end>", "<_pad>", "<_user>", "<_bot>", "<_system>", "<_sep>", "<_observation>",
            "<think>", "</think>", "<tool_call>", "</tool_call>")
BLOCKS = {"Q8_0": (32, 34), "Q4_K": (256, 144), "IQ2_XXS": (256, 66), "IQ2_XS": (256, 74), "IQ3_XXS": (256, 98)}


class Quantizer:
    def __init__(self, lib):
        self.g = None
        if lib:
            self.g = ctypes.CDLL(lib)
            self.g.ggml_quantize_chunk.restype = ctypes.c_size_t
            self.g.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                                                   ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]

    def pack(self, x: np.ndarray, type_name: str) -> bytes:
        """`x` (rows, n) float32 in `type_name`'s blocks."""
        if type_name == "F32":
            return x.tobytes()
        rows, n = x.shape
        if type_name == "Q8_0" and self.g is None:
            b = x.reshape(-1, 32)
            scale = np.abs(b).max(axis=1) / 127.0
            scale[scale == 0] = 1.0
            q = np.clip(np.rint(b / scale[:, None]), -127, 127).astype(np.int8)
            out = np.empty((len(b), 34), np.uint8)
            out[:, :2] = scale.astype("<f2").view(np.uint8).reshape(-1, 2)
            out[:, 2:] = q.view(np.uint8)
            return out.tobytes()
        if self.g is None:
            raise SystemExit(f"{type_name} needs --ggml-lib")
        vals, size = BLOCKS[type_name]
        out = np.empty((rows, n // vals * size), np.uint8)
        weights = np.ones(n, np.float32)
        self.g.ggml_quantize_init(TYPE_IDS[type_name])
        self.g.ggml_quantize_chunk(TYPE_IDS[type_name], x.ctypes.data, out.ctypes.data, 0, rows, n, weights.ctypes.data)
        return out.tobytes()


def build(out, weights="F32", experts="Q8_0", ggml_lib=None, seed=7, template=None) -> Path:
    rng = np.random.default_rng(seed)
    quant = Quantizer(ggml_lib)
    g = GGUFWriter()
    n_layers = len(FULL)

    def matrix(name, n_in, n_out, type_name=weights, scale=None, n_stack=None):
        shape = [n_in, n_out] if n_stack is None else [n_in, n_out, n_stack]
        rows = math.prod(shape[1:])
        x = (rng.standard_normal((rows, n_in)) * (scale or n_in ** -0.5)).astype(np.float32)
        g.add_raw(name, shape, type_name, quant.pack(x, type_name))

    def vector(name, n, mean=1.0, std=0.2):
        g.add_f32(name, (mean + std * rng.standard_normal(n)).astype(np.float32))

    g.add("general.architecture", "deepseek32")
    g.add("general.name", "Tiny MLA-DSA")
    g.add("general.license", "mit")
    for key, value in (("block_count", n_layers), ("context_length", 4096), ("embedding_length", E),
                       ("feed_forward_length", FF), ("attention.head_count", HEADS), ("attention.head_count_kv", 1),
                       ("expert_count", N_EXPERT), ("expert_used_count", TOP_K), ("expert_shared_count", 1),
                       ("expert_feed_forward_length", FF_EXP), ("expert_gating_func", 2),
                       ("leading_dense_block_count", LEAD), ("vocab_size", VOCAB),
                       ("attention.q_lora_rank", Q_LORA), ("attention.kv_lora_rank", KV_LORA),
                       ("attention.key_length", KV_LORA + ROPE), ("attention.value_length", KV_LORA),
                       ("attention.key_length_mla", NOPE + ROPE), ("attention.value_length_mla", V),
                       ("rope.dimension_count", ROPE), ("rope.scaling.original_context_length", 32768),
                       ("nextn_predict_layers", 0), ("attention.indexer.head_count", IDX_HEADS),
                       ("attention.indexer.key_length", IDX_DIM), ("attention.indexer.top_k", TOPK_IDX)):
        g.add(P + key, value, "u32")
    for key, value in (("rope.freq_base", 100000.0), ("rope.scaling.factor", 32.0), ("rope.scaling.yarn_beta_fast", 32.0),
                       ("rope.scaling.yarn_beta_slow", 1.0), ("rope.scaling.yarn_log_multiplier", 0.1),
                       ("attention.layer_norm_rms_epsilon", 1e-5), ("expert_weights_scale", 2.5)):
        g.add(P + key, value, "f32")
    g.add(P + "rope.scaling.type", "yarn")
    g.add(P + "expert_weights_norm", True)
    g.add(P + "attention.indexer.types", FULL)

    byte_chars = bytes_to_unicode()
    tokens = [byte_chars[b] for b in range(256)] + list(SPECIALS)
    types = [1] * 256 + [3] * len(SPECIALS)
    tokens += [f"<unused{i}>" for i in range(VOCAB - len(tokens))]
    types += [5] * (VOCAB - len(types))
    g.add("tokenizer.ggml.model", "gpt2")
    g.add("tokenizer.ggml.pre", "llama-bpe")
    g.add("tokenizer.ggml.tokens", tokens)
    g.add("tokenizer.ggml.token_type", types)
    g.add("tokenizer.ggml.merges", ["a b"])
    g.add("tokenizer.ggml.bos_token_id", 256, "u32")
    g.add("tokenizer.ggml.eos_token_id", 257, "u32")
    g.add("tokenizer.ggml.add_bos_token", False)
    if template:
        g.add("tokenizer.chat_template", Path(template).read_text(encoding="utf-8"))

    matrix("token_embd.weight", E, VOCAB, scale=1.0)
    matrix("output.weight", E, VOCAB)
    vector("output_norm.weight", E)
    for l in range(n_layers):
        b = f"blk.{l}."
        for name, n in (("attn_norm", E), ("attn_q_a_norm", Q_LORA), ("attn_kv_a_norm", KV_LORA), ("ffn_norm", E)):
            vector(b + name + ".weight", n)
        matrix(b + "attn_q_a.weight", E, Q_LORA)
        matrix(b + "attn_q_b.weight", Q_LORA, HEADS * (NOPE + ROPE))
        matrix(b + "attn_kv_a_mqa.weight", E, KV_LORA + ROPE)
        matrix(b + "attn_k_b.weight", NOPE, KV_LORA, n_stack=HEADS)
        matrix(b + "attn_v_b.weight", KV_LORA, V, n_stack=HEADS)
        matrix(b + "attn_output.weight", HEADS * V, E)
        if FULL[l]:
            vector(b + "indexer.k_norm.weight", IDX_DIM)
            vector(b + "indexer.k_norm.bias", IDX_DIM, mean=0.0)
            matrix(b + "indexer.proj.weight", E, IDX_HEADS)
            matrix(b + "indexer.attn_k.weight", E, IDX_DIM)
            matrix(b + "indexer.attn_q_b.weight", Q_LORA, IDX_HEADS * IDX_DIM)
        if l < LEAD:
            matrix(b + "ffn_gate.weight", E, FF)
            matrix(b + "ffn_up.weight", E, FF)
            matrix(b + "ffn_down.weight", FF, E)
        else:
            matrix(b + "ffn_gate_inp.weight", E, N_EXPERT, type_name="F32")
            vector(b + "exp_probs_b.bias", N_EXPERT, mean=0.0, std=BIAS_STD)
            matrix(b + "ffn_gate_shexp.weight", E, FF_EXP)
            matrix(b + "ffn_up_shexp.weight", E, FF_EXP)
            matrix(b + "ffn_down_shexp.weight", FF_EXP, E)
            matrix(b + "ffn_gate_exps.weight", E, FF_EXP, type_name=experts, n_stack=N_EXPERT)
            matrix(b + "ffn_up_exps.weight", E, FF_EXP, type_name=experts, n_stack=N_EXPERT)
            matrix(b + "ffn_down_exps.weight", FF_EXP, E, type_name=experts, n_stack=N_EXPERT)
    return Path(g.write(Path(out)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--weights", default="F32", choices=["F32", "Q8_0"])
    ap.add_argument("--experts", default="Q8_0", choices=list(BLOCKS))
    ap.add_argument("--ggml-lib")
    ap.add_argument("--template")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    print(build(a.out, a.weights, a.experts, a.ggml_lib, a.seed, a.template))


if __name__ == "__main__":
    main()
