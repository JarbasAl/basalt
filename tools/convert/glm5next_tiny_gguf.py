"""A tiny random `glm5-next` GGUF with every feature glm5next reads, at the release's head widths, for the comparison
with llama.cpp: a dense lead layer, KDA and sparse MLA layers with the k-pooled indexer, mHC, the clamped SwiGLU, a
sigmoid router with a bias, a shared expert and the next-n block. The packed matrices are ggml's own quantization.

    python3 tools/convert/glm5next_tiny_gguf.py OUT.gguf --ggml-lib libggml-base.so [--experts mix]

`mix` gives each layer the routed types of Unsloth's UD-IQ3_XXS file (IQ2_S, IQ3_S, IQ4_XS, Q2_K, Q3_K) and IQ3_XXS;
a type name gives every layer that type. `--dense F32` keeps the other matrices in fp32, where llama.cpp's CPU
matches itself exactly; with packed ones its own logits move when the batch is split.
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

BLOCKS.update({"IQ2_S": (256, 82), "IQ3_S": (256, 110), "IQ4_XS": (256, 136), "Q2_K": (256, 84), "Q3_K": (256, 110),
               "Q6_K": (256, 210)})

P = "glm5-next."
E, HEADS, KDA_HD, CONV = 512, 64, 128, 4
Q_LORA, KV_LORA, QK, V = 1536, 512, 256, 256
IDX_HEADS, IDX_DIM, KPOOL, IDX_TOP_K = 32, 128, 4, 32
FF, N_EXPERT, TOP_K, FF_EXP, VOCAB = 512, 32, 8, 256, 512
CLAMP_EXP, CLAMP_SHEXP = 0.5, 0.4    # low enough that random activations reach them
BIAS_STD = 0.05
KINDS = [0, 0, 0, 1, 0, 0, 0, 1, 1]  # 1: sparse MLA; the last block is the drafter's
DENSE = 1
MIX = {1: ("IQ2_S", "IQ3_S"), 2: ("IQ2_S", "IQ4_XS"), 3: ("IQ2_S", "IQ3_S"), 4: ("IQ3_S", "IQ4_XS"),
       5: ("Q2_K", "Q3_K"), 6: ("IQ3_XXS", "IQ3_XXS"), 7: ("IQ2_S", "IQ3_S"), 8: ("Q2_K", "Q3_K")}
SPECIALS = ("<|endoftext|>", "<|user|>", "<|observation|>", "<|assistant|>", "<|image|>", "<|video|>", "<|system|>",
            "<tool_call>", "</tool_call>", "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>", "<think>",
            "</think>", "<|code_prefix|>")


def build(out, ggml_lib, experts="mix", seed=11, dense="packed") -> Path:
    rng = np.random.default_rng(seed)
    quant = Quantizer(ggml_lib)
    g = GGUFWriter()
    n_layers = len(KINDS)

    def matrix(name, n_in, n_out, type_name="F32", scale=None, n_stack=None):
        if dense == "F32" and "_exps" not in name:
            type_name = "F32"
        shape = [n_in, n_out] if n_stack is None else [n_in, n_out, n_stack]
        rows = math.prod(shape[1:])
        x = (rng.standard_normal((rows, n_in)) * (scale or n_in ** -0.5)).astype(np.float32)
        g.add_raw(name, shape, type_name, quant.pack(x, type_name))

    def vector(name, n, mean=1.0, std=0.2):
        g.add_f32(name, (mean + std * rng.standard_normal(n)).astype(np.float32))

    g.add("general.architecture", "glm5-next")
    g.add("general.name", "Tiny GLM 5.3 Flash")
    g.add("general.license", "mit")
    for key, value in (("block_count", n_layers), ("context_length", 4096), ("embedding_length", E),
                       ("feed_forward_length", FF), ("vocab_size", VOCAB), ("attention.head_count", HEADS),
                       ("attention.key_length", KV_LORA), ("attention.value_length", KV_LORA),
                       ("attention.key_length_mla", QK), ("attention.value_length_mla", V),
                       ("attention.q_lora_rank", Q_LORA), ("attention.kv_lora_rank", KV_LORA),
                       ("attention.indexer.head_count", IDX_HEADS), ("attention.indexer.key_length", IDX_DIM),
                       ("attention.indexer.top_k", IDX_TOP_K), ("attention.indexer.kpool", KPOOL),
                       ("kda.head_dim", KDA_HD), ("ssm.conv_kernel", CONV), ("expert_count", N_EXPERT),
                       ("expert_used_count", TOP_K), ("expert_group_count", 1), ("expert_group_used_count", 1),
                       ("expert_shared_count", 1), ("expert_feed_forward_length", FF_EXP),
                       ("expert_shared_feed_forward_length", FF_EXP), ("expert_gating_func", 2),
                       ("leading_dense_block_count", DENSE), ("nextn_predict_layers", 1),
                       ("hyper_connection.count", 4), ("hyper_connection.sinkhorn_iterations", 20),
                       ("rope.dimension_count", 0)):
        g.add(P + key, value, "u32")
    for key, value in (("attention.layer_norm_rms_epsilon", 1e-5), ("attention.layer_norm_epsilon", 1e-6),
                       ("kda.gate_lower_bound", -5.0), ("expert_weights_scale", 2.5),
                       ("hyper_connection.epsilon", 1e-6)):
        g.add(P + key, value, "f32")
    g.add(P + "expert_weights_norm", True)
    g.add(P + "attention.indexer.index_share_mtp", True)
    g.add(P + "attention.head_count_kv", KINDS)
    g.add(P + "swiglu_clamp_exp", [CLAMP_EXP] * n_layers)
    g.add(P + "swiglu_clamp_shexp", [CLAMP_SHEXP] * n_layers)

    byte_chars = bytes_to_unicode()
    tokens = [byte_chars[b] for b in range(256)] + list(SPECIALS)
    types = [1] * 256 + [3] * len(SPECIALS)
    tokens += [f"<unused{i}>" for i in range(VOCAB - len(tokens))]
    types += [5] * (VOCAB - len(types))
    g.add("tokenizer.ggml.model", "gpt2")
    g.add("tokenizer.ggml.pre", "glm4")
    g.add("tokenizer.ggml.tokens", tokens)
    g.add("tokenizer.ggml.token_type", types)
    g.add("tokenizer.ggml.merges", ["a b"])
    g.add("tokenizer.ggml.eos_token_id", 256, "u32")
    g.add("tokenizer.ggml.add_bos_token", False)

    matrix("token_embd.weight", E, VOCAB, "Q6_K", scale=1.0)
    matrix("output.weight", E, VOCAB, "Q6_K")
    vector("output_norm.weight", E)
    d_inner = HEADS * KDA_HD
    for l, kind in enumerate(KINDS):
        b = f"blk.{l}."
        mtp = l == n_layers - 1
        vector(b + "attn_norm.weight", E)
        vector(b + "ffn_norm.weight", E)
        if not mtp:
            for p in ("attn", "ffn"):
                vector(f"{b}hc_{p}_base.weight", 24, mean=0.0, std=1.0)
                vector(f"{b}hc_{p}_scale.weight", 3, mean=1.0, std=0.1)
                matrix(f"{b}hc_{p}_fn.weight", 4 * E, 24, "Q8_0")
        if kind == 0:
            for p in ("q", "k", "v"):
                matrix(f"{b}attn_{p}.weight", E, d_inner, "Q6_K")
                matrix(f"{b}ssm_conv1d_{p}.weight", CONV, 1, scale=0.5, n_stack=d_inner)
            matrix(b + "attn_output.weight", d_inner, E, "Q6_K")
            vector(b + "ssm_a", HEADS, mean=0.0, std=1.0)
            vector(b + "ssm_dt.bias", d_inner, mean=-3.0, std=1.0)
            vector(b + "ssm_norm.weight", KDA_HD)
            matrix(b + "ssm_beta.weight", E, HEADS, "Q8_0")
            for p in ("f", "g"):
                matrix(f"{b}ssm_{p}_a.weight", E, KDA_HD, "Q8_0")
                matrix(f"{b}ssm_{p}_b.weight", KDA_HD, d_inner, "Q8_0")
        else:
            vector(b + "attn_q_a_norm.weight", Q_LORA)
            vector(b + "attn_kv_a_norm.weight", KV_LORA)
            matrix(b + "attn_q_a.weight", E, Q_LORA, "Q6_K")
            matrix(b + "attn_q_b.weight", Q_LORA, HEADS * QK, "Q8_0")
            matrix(b + "attn_kv_a_mqa.weight", E, KV_LORA, "Q8_0")
            matrix(b + "attn_k_b.weight", QK, KV_LORA, "Q8_0", n_stack=HEADS)
            matrix(b + "attn_v_b.weight", KV_LORA, V, "Q8_0", n_stack=HEADS)
            matrix(b + "attn_output.weight", HEADS * V, E, "Q8_0" if mtp else "Q6_K")
            vector(b + "indexer.k_norm.weight", IDX_DIM)
            vector(b + "indexer.k_norm.bias", IDX_DIM, mean=0.0)
            matrix(b + "indexer.proj.weight", E, IDX_HEADS)
            matrix(b + "indexer.attn_k.weight", E, IDX_DIM, "Q8_0")
            matrix(b + "indexer.attn_q_b.weight", Q_LORA, IDX_HEADS * IDX_DIM, "Q8_0")
            matrix(b + "indexer_compressor_gate.weight", E, IDX_DIM, "Q8_0")
            matrix(b + "indexer_compressor_ape.weight", IDX_DIM, KPOOL)
        if l < DENSE:
            matrix(b + "ffn_gate.weight", E, FF, "Q6_K")
            matrix(b + "ffn_up.weight", E, FF, "Q6_K")
            matrix(b + "ffn_down.weight", FF, E, "Q6_K")
        else:
            gu, down = MIX[l] if experts == "mix" else (experts, experts)
            matrix(b + "ffn_gate_inp.weight", E, N_EXPERT)
            vector(b + "exp_probs_b.bias", N_EXPERT, mean=0.0, std=BIAS_STD)
            shared = "Q8_0" if mtp else "Q6_K"
            matrix(b + "ffn_gate_shexp.weight", E, FF_EXP, shared)
            matrix(b + "ffn_up_shexp.weight", E, FF_EXP, shared)
            matrix(b + "ffn_down_shexp.weight", FF_EXP, E, shared)
            matrix(b + "ffn_gate_exps.weight", E, FF_EXP, gu, n_stack=N_EXPERT)
            matrix(b + "ffn_up_exps.weight", E, FF_EXP, gu, n_stack=N_EXPERT)
            matrix(b + "ffn_down_exps.weight", FF_EXP, E, down, n_stack=N_EXPERT)
        if mtp:
            matrix(b + "nextn.eh_proj.weight", 2 * E, E, "Q8_0")
            for n in ("enorm", "hnorm", "shared_head_norm"):
                vector(f"{b}nextn.{n}.weight", E)
    return Path(g.write(Path(out)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--experts", default="mix", choices=["mix", *BLOCKS])
    ap.add_argument("--dense", default="packed", choices=["packed", "F32"], help="F32: every matrix but the routed experts in fp32")
    ap.add_argument("--ggml-lib", required=True)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    print(build(a.out, a.ggml_lib, a.experts, a.seed, a.dense))


if __name__ == "__main__":
    main()
