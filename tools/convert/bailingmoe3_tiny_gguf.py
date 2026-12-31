"""A tiny random `bailingmoe3` GGUF with the layout of Ling-3.3-flash's IQ3_M file, for the comparison with llama.cpp:
dense lead layers, KDA layers with full-rank gates, sparse MLA layers with a rotary key tail, an output gate and the
k-pooled indexer, group routing, no hyper-connections and no next-n block. As in the release, the first routed layers
keep their down projection in Q4_K under IQ3_S gate/up.

    python3 tools/convert/bailingmoe3_tiny_gguf.py OUT.gguf --ggml-lib libggml-base.so
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from gguf_writer import GGUFWriter  # noqa: E402
from mladsa_tiny_gguf import BLOCKS, Quantizer  # noqa: E402
from tokenizer import bytes_to_unicode  # noqa: E402

BLOCKS.update({"IQ3_S": (256, 110)})

P = "bailingmoe3."
E, HEADS, KDA_HD, CONV = 512, 64, 128, 4
Q_LORA, KV_LORA, QK, V, ROPE = 1536, 512, 192, 128, 64   # QK: 128 absorbed + 64 rotary
IDX_HEADS, IDX_DIM, KPOOL, IDX_TOP_K = 32, 128, 4, 32
FF, FF_EXP, N_EXPERT, GROUPS, GROUPS_USED, TOP_K, VOCAB = 1024, 256, 64, 8, 4, 8, 512
KINDS = [0, 0, 1, 0, 1]   # 1: sparse MLA
DENSE = 1
Q4_DOWN = (1, 2)          # routed layers whose down projection is Q4_K
CLAMP = [0.0, 0.0, 0.0, 0.5, 0.5]   # 0: no clamp, as in the release's lower layers


def build(out, ggml_lib, seed=11) -> Path:
    rng = np.random.default_rng(seed)
    quant = Quantizer(ggml_lib)
    g = GGUFWriter()

    def matrix(name, n_in, n_out, type_name="F32", scale=None, n_stack=None):
        shape = [n_in, n_out] if n_stack is None else [n_in, n_out, n_stack]
        rows = math.prod(shape[1:])
        x = (rng.standard_normal((rows, n_in)) * (scale or n_in ** -0.5)).astype(np.float32)
        g.add_raw(name, shape, type_name, quant.pack(x, type_name))

    def vector(name, n, mean=1.0, std=0.2):
        g.add_f32(name, (mean + std * rng.standard_normal(n)).astype(np.float32))

    g.add("general.architecture", "bailingmoe3")
    g.add("general.name", "Tiny Ling 3.3 Flash")
    for key, value in (("block_count", len(KINDS)), ("context_length", 4096), ("embedding_length", E),
                       ("feed_forward_length", FF), ("vocab_size", VOCAB), ("attention.head_count", HEADS),
                       ("attention.key_length", KV_LORA + ROPE), ("attention.value_length", V),
                       ("attention.key_length_mla", QK), ("attention.value_length_mla", V),
                       ("attention.q_lora_rank", Q_LORA), ("attention.kv_lora_rank", KV_LORA),
                       ("attention.indexer.head_count", IDX_HEADS), ("attention.indexer.key_length", IDX_DIM),
                       ("attention.indexer.top_k", IDX_TOP_K), ("attention.indexer.kpool", KPOOL),
                       ("kda.head_dim", KDA_HD), ("ssm.conv_kernel", CONV), ("expert_count", N_EXPERT),
                       ("expert_used_count", TOP_K), ("expert_group_count", GROUPS),
                       ("expert_group_used_count", GROUPS_USED), ("expert_shared_count", 1),
                       ("expert_feed_forward_length", FF_EXP), ("expert_shared_feed_forward_length", FF_EXP),
                       ("expert_gating_func", 2), ("leading_dense_block_count", DENSE), ("rope.dimension_count", ROPE)):
        g.add(P + key, value, "u32")
    for key, value in (("attention.layer_norm_rms_epsilon", 1e-6), ("attention.layer_norm_epsilon", 1e-6),
                       ("kda.gate_lower_bound", -5.0), ("expert_weights_scale", 2.5), ("rope.freq_base", 2e7)):
        g.add(P + key, value, "f32")
    g.add(P + "expert_weights_norm", True)
    g.add(P + "kda.safe_gate", True)
    g.add(P + "attention.indexer.kpool_select_tail", True)
    g.add(P + "attention.head_count_kv", KINDS)
    g.add(P + "rope.dimension_sections", [8, 12, 12, 0])
    g.add(P + "swiglu_clamp_exp", CLAMP)
    g.add(P + "swiglu_clamp_shexp", CLAMP)

    byte_chars = bytes_to_unicode()
    tokens = [byte_chars[b] for b in range(256)]
    tokens += [f"<unused{i}>" for i in range(VOCAB - len(tokens))]
    g.add("tokenizer.ggml.model", "gpt2")
    g.add("tokenizer.ggml.pre", "bailingmoe2")
    g.add("tokenizer.ggml.tokens", tokens)
    g.add("tokenizer.ggml.token_type", [1] * 256 + [5] * (VOCAB - 256))
    g.add("tokenizer.ggml.merges", ["a b"])
    g.add("tokenizer.ggml.eos_token_id", 256, "u32")
    g.add("tokenizer.ggml.add_bos_token", False)

    matrix("token_embd.weight", E, VOCAB, "Q8_0", scale=1.0)
    matrix("output.weight", E, VOCAB, "Q8_0")
    vector("output_norm.weight", E)
    d_inner = HEADS * KDA_HD
    for l, kind in enumerate(KINDS):
        b = f"blk.{l}."
        vector(b + "attn_norm.weight", E)
        vector(b + "ffn_norm.weight", E)
        if kind == 0:
            for p in ("q", "k", "v"):
                matrix(f"{b}attn_{p}.weight", E, d_inner, "Q8_0")
                taps = (0.5 * rng.standard_normal((d_inner, CONV))).astype(np.float32)
                # the release file keeps the fourth dimension
                g.add_raw(f"{b}ssm_conv1d_{p}.weight", [CONV, 1, d_inner, 1], "F32", taps.tobytes())
            matrix(b + "attn_output.weight", d_inner, E, "Q8_0")
            matrix(b + "ssm_a", 1, HEADS, scale=1.0)
            vector(b + "ssm_dt.bias", d_inner, mean=-3.0, std=1.0)
            vector(b + "ssm_norm.weight", KDA_HD)
            matrix(b + "ssm_beta.weight", E, HEADS)
            matrix(b + "ssm_f_a.weight", E, d_inner, "Q8_0")
            matrix(b + "ssm_g_a.weight", E, d_inner, "Q8_0")
        else:
            vector(b + "attn_q_a_norm.weight", Q_LORA)
            vector(b + "attn_kv_a_norm.weight", KV_LORA)
            matrix(b + "attn_q_a.weight", E, Q_LORA, "Q8_0")
            matrix(b + "attn_q_b.weight", Q_LORA, HEADS * QK, "Q8_0")
            matrix(b + "attn_kv_a_mqa.weight", E, KV_LORA + ROPE, "Q8_0")
            matrix(b + "attn_k_b.weight", QK - ROPE, KV_LORA, "Q8_0", n_stack=HEADS)
            matrix(b + "attn_v_b.weight", KV_LORA, V, "Q8_0", n_stack=HEADS)
            matrix(b + "attn_gate.weight", E, HEADS)
            matrix(b + "attn_output.weight", HEADS * V, E, "Q8_0")
            vector(b + "indexer.k_norm.weight", IDX_DIM)
            vector(b + "indexer.k_norm.bias", IDX_DIM, mean=0.0)
            matrix(b + "indexer.proj.weight", E, IDX_HEADS)
            matrix(b + "indexer.attn_k.weight", E, IDX_DIM)
            matrix(b + "indexer.attn_q_b.weight", Q_LORA, IDX_HEADS * IDX_DIM)
            matrix(b + "indexer_compressor_gate.weight", E, IDX_DIM)
            matrix(b + "indexer_compressor_ape.weight", IDX_DIM, KPOOL)
        if l < DENSE:
            matrix(b + "ffn_gate.weight", E, FF, "Q8_0")
            matrix(b + "ffn_up.weight", E, FF, "Q8_0")
            matrix(b + "ffn_down.weight", FF, E, "Q8_0")
        else:
            matrix(b + "ffn_gate_inp.weight", E, N_EXPERT)
            vector(b + "exp_probs_b.bias", N_EXPERT, mean=0.0, std=0.05)
            matrix(b + "ffn_gate_shexp.weight", E, FF_EXP, "Q8_0")
            matrix(b + "ffn_up_shexp.weight", E, FF_EXP, "Q8_0")
            matrix(b + "ffn_down_shexp.weight", FF_EXP, E, "Q8_0")
            matrix(b + "ffn_gate_exps.weight", E, FF_EXP, "IQ3_S", n_stack=N_EXPERT)
            matrix(b + "ffn_up_exps.weight", E, FF_EXP, "IQ3_S", n_stack=N_EXPERT)
            down = "Q4_K" if l in Q4_DOWN else "IQ3_S"
            matrix(b + "ffn_down_exps.weight", FF_EXP, E, down, n_stack=N_EXPERT)
    return Path(g.write(Path(out)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--ggml-lib", required=True)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    print(build(a.out, a.ggml_lib, a.seed))


if __name__ == "__main__":
    main()
