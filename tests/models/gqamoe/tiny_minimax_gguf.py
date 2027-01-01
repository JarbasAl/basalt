"""A tiny random `minimax-m3` GGUF of the real architecture: head width 128, several query heads a KV head, partial RoPE,
per-head QK norm, the block indexer with local blocks, leading dense layers, sigmoid-routed experts with a bias, one
shared expert and SwiGLU-OAI MLPs.

    python3 tiny_minimax_gguf.py OUT.gguf [--experts IQ3_XXS,IQ2_XS] [--experts-down IQ3_XXS] [--lib libggml-base.so] ...

`--experts` and `--experts-down` take one type, or a comma list cycled over the MoE layers. The real file's odd types:
`--down-types` cycles over the dense layers' `ffn_down`, `--last-type` is the last layer's attention and shared expert. `--lib` (llama.cpp's ggml)
quantizes; without it only F32, F16 and BF16 are written (and the converter test's random blocks).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tiny_gguf as T  # noqa: E402  (puts tools/ on the path)
from gguf_writer import GGUFWriter  # noqa: E402

P = "minimax-m3."
SPECIAL = ["]~!b[", "]~b]", "[e~[", "<mm:think>", "</mm:think>", "]<]minimax[>[", "<tool_call>", "</tool_call>"]
TEMPLATE = ("]~!b[{% for m in messages %}]~b]{{m.role}}\n{{m.content}}[e~[\n{% endfor %}"
            "{% if add_generation_prompt %}]~b]ai\n{% endif %}")


def options(**over) -> argparse.Namespace:
    o = argparse.Namespace(layers=4, dense_layers=1, n_embd=512, heads=8, kv_heads=2, ff=768, experts_n=8,
                           experts_used=4, ff_expert=256, shared_count=1, experts="Q8_0", experts_down="",
                           dense="F32", context=4096, seed=7, block=32, top_k=4, local=1, rope=10000000.0, rot=64,
                           bias=0.2, gate=1.0, output="", down_types="", last_type="", drop=(), gating=2, weights_norm=True,
                           drop_keys=(), reshape=None)
    for k, v in over.items():
        setattr(o, k, v)
    return o


def write(path, o, quantize=None) -> dict:
    """Writes the GGUF; `quantize(arr, type_name) -> bytes` for the block types. Returns name -> stored bytes."""
    rng = np.random.default_rng(o.seed)
    g = GGUFWriter()
    stored = {}
    n, hd = o.n_embd, 128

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
            data = T.q8_0(arr)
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

    g.add("general.architecture", "minimax-m3")
    g.add("general.name", "Tiny MiniMax")
    g.add("general.license", "apache-2.0")
    for key, v in (("block_count", o.layers), ("context_length", o.context), ("embedding_length", n),
                   ("feed_forward_length", o.ff), ("attention.head_count", o.heads),
                   ("attention.head_count_kv", o.kv_heads), ("attention.key_length", hd),
                   ("attention.value_length", hd), ("expert_count", o.experts_n), ("expert_used_count", o.experts_used),
                   ("expert_feed_forward_length", o.ff_expert), ("expert_shared_count", o.shared_count),
                   ("expert_gating_func", o.gating), ("leading_dense_block_count", o.dense_layers),
                   ("rope.dimension_count", o.rot), ("attention.indexer.head_count", o.kv_heads),
                   ("attention.indexer.key_length", hd), ("attention.indexer.top_k", o.top_k),
                   ("attention.indexer.block_size", o.block), ("attention.indexer.local_blocks", o.local)):
        if key not in o.drop_keys:
            g.add(P + key, v, "u32")
    g.add(P + "attention.layer_norm_rms_epsilon", 1e-6, "f32")
    g.add(P + "rope.freq_base", o.rope, "f32")
    g.add(P + "expert_weights_scale", 2.0, "f32")
    g.add(P + "expert_weights_norm", o.weights_norm)

    tokens = [T.BYTE_TO_UNICODE[b] for b in range(256)] + SPECIAL + ["ab"]
    tokens += [f"<t{i}>" for i in range(T.N_VOCAB - len(tokens))]
    # the real file's control tokens (3), and the markers it keeps as user-defined text (4)
    types = [3 if t in SPECIAL[:3] else 4 if t in SPECIAL else 1 for t in tokens]
    a, b = T.BYTE_TO_UNICODE[ord("a")], T.BYTE_TO_UNICODE[ord("b")]
    g.add("tokenizer.ggml.model", "gpt2")
    g.add("tokenizer.ggml.pre", "minimax-m2")
    g.add("tokenizer.ggml.tokens", tokens)
    g.add("tokenizer.ggml.token_type", types)
    g.add("tokenizer.ggml.merges", [f"{a} {b}"])
    g.add("tokenizer.ggml.bos_token_id", tokens.index("]~b]"), "u32")
    g.add("tokenizer.ggml.eos_token_id", tokens.index("[e~["), "u32")
    g.add("tokenizer.ggml.add_bos_token", False)
    g.add("tokenizer.chat_template", TEMPLATE)

    dense = o.dense
    put("token_embd.weight", rand((T.N_VOCAB, n), 1.0), dense)
    matrix("output.weight", T.N_VOCAB, n, o.output or dense)
    norm("output_norm.weight", n)
    ups, downs = o.experts.split(","), (o.experts_down or o.experts).split(",")
    for l in range(o.layers):
        p = f"blk.{l}."
        odd = o.last_type if l == o.layers - 1 and o.last_type else dense
        norm(p + "attn_norm.weight", n)
        matrix(p + "attn_q.weight", o.heads * hd, n, odd)
        matrix(p + "attn_k.weight", o.kv_heads * hd, n, odd)
        matrix(p + "attn_v.weight", o.kv_heads * hd, n, odd)
        norm(p + "attn_q_norm.weight", hd)
        norm(p + "attn_k_norm.weight", hd)
        matrix(p + "attn_output.weight", n, o.heads * hd, odd)
        matrix(p + "indexer.q_proj.weight", o.kv_heads * hd, n, "F32")
        matrix(p + "indexer.k_proj.weight", hd, n, "F32")
        norm(p + "indexer.q_norm.weight", hd)
        norm(p + "indexer.k_norm.weight", hd)
        norm(p + "ffn_norm.weight", n)
        if l < o.dense_layers:
            matrix(p + "ffn_gate.weight", o.ff, n, dense)
            matrix(p + "ffn_up.weight", o.ff, n, dense)
            downs_dense = (o.down_types or dense).split(",")
            matrix(p + "ffn_down.weight", n, o.ff, downs_dense[l % len(downs_dense)])
            continue
        i = l - o.dense_layers
        up_type, down_type = ups[i % len(ups)], downs[i % len(downs)]
        matrix(p + "ffn_gate_inp.weight", o.experts_n, n, "F32", std=o.gate * 4.0 / np.sqrt(n))
        put(p + "exp_probs_b.bias", rand(o.experts_n, o.bias), "F32")
        e = o.experts_n
        put(p + "ffn_gate_exps.weight", rand((e, o.ff_expert, n), 1.0 / np.sqrt(n)), up_type)
        put(p + "ffn_up_exps.weight", rand((e, o.ff_expert, n), 1.0 / np.sqrt(n)), up_type)
        put(p + "ffn_down_exps.weight", rand((e, n, o.ff_expert), 1.0 / np.sqrt(o.ff_expert)), down_type)
        shared = o.ff_expert * o.shared_count
        matrix(p + "ffn_gate_shexp.weight", shared, n, odd)
        matrix(p + "ffn_up_shexp.weight", shared, n, odd)
        matrix(p + "ffn_down_shexp.weight", n, shared, odd)
    g.write(path)
    return stored


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out")
    ap.add_argument("--lib")
    for k, v in vars(options()).items():
        if k not in ("drop", "drop_keys", "reshape"):
            ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    a = ap.parse_args()
    o = options(**{k: getattr(a, k) for k in vars(options()) if k not in ("drop", "drop_keys", "reshape")})
    write(a.out, o, T.Ggml(a.lib) if a.lib else None)
    print(a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
