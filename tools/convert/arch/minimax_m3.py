"""MiniMax M3: GGUF architecture `minimax-m3`, converted into the engine's `gqamoe` pack.

Every layer has grouped-query attention with RMS-normed query and key heads and block sparse attention: an indexer head
per KV head picks the blocks of positions each row attends. The first `leading_dense_block_count` layers have a dense MLP,
the others gated experts with a sigmoid router and shared experts, all SwiGLU-OAI. Tensors keep the GGUF's types; the
routed experts go to `experts` as [gate | up | down] blobs.
"""
from __future__ import annotations

from . import Arch, gguf_stem, register
from .gqamoe import GLOBAL_TENSORS, GqaMoe

P = "minimax-m3."
SIGMOID = 2

ATTN_TENSORS = ("attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_q_norm.weight",
                "attn_k_norm.weight", "attn_output.weight", "ffn_norm.weight", "indexer.q_proj.weight",
                "indexer.k_proj.weight", "indexer.q_norm.weight", "indexer.k_norm.weight")
DENSE_TENSORS = ("ffn_gate.weight", "ffn_up.weight", "ffn_down.weight")
MOE_TENSORS = ("ffn_gate_inp.weight", "exp_probs_b.bias", "ffn_gate_shexp.weight", "ffn_up_shexp.weight",
               "ffn_down_shexp.weight")
REQUIRED = ("block_count", "embedding_length", "expert_count", "expert_used_count", "expert_feed_forward_length",
            "expert_shared_count", "attention.key_length", "feed_forward_length", "rope.dimension_count",
            "attention.head_count", "attention.head_count_kv", "attention.indexer.head_count",
            "attention.indexer.key_length", "attention.indexer.top_k", "attention.indexer.block_size",
            "attention.indexer.local_blocks")


class MiniMaxM3(Arch):
    name = "gqamoe"
    side_sections = False     # vision is not ported
    sampling_kv = {}
    check_tensors = GqaMoe.check_tensors
    attn_matrices = GqaMoe.attn_matrices
    shapes = GqaMoe.shapes
    check_widths = GqaMoe.check_widths
    prefix = P

    def stack(self, kv):
        return int(kv[P + "block_count"])

    def shared_width(self, kv):
        return int(kv[P + "expert_feed_forward_length"]) * int(kv[P + "expert_shared_count"])

    def indexer_shapes(self, kv, E):
        D, heads = int(kv[P + "attention.indexer.key_length"]), int(kv[P + "attention.indexer.head_count"])
        return {"indexer.q_proj.weight": [E, heads * D], "indexer.k_proj.weight": [E, D],
                "indexer.q_norm.weight": [D], "indexer.k_norm.weight": [D]}

    def split_source(self, model, kv):
        self.present = set(model.where)
        self.check_widths(model, kv)

    def expert_layers(self, model):
        return sorted(int(n.split(".")[1]) for n in model.where if n.endswith(".ffn_up_exps.weight"))

    def license(self, kv):
        lic = {"name": kv.get("general.license.name") or kv.get("general.license") or "see the model card"}
        if kv.get("general.license.link"):
            lic["url"] = kv["general.license.link"]
        if kv.get("general.quantized_by"):
            lic["quantized_by"] = kv["general.quantized_by"]
        return lic

    def default_name(self, first_gguf, kv, sections_from=False):
        return gguf_stem(first_gguf)

    def check(self, kv, own):
        from model_sections import ConvertError
        for key in REQUIRED:
            if kv.get(P + key) is None:
                raise ConvertError(f"the GGUF lacks {P}{key}")
        if int(kv.get(P + "expert_gating_func", 0)) != SIGMOID:
            raise ConvertError(f"{P}expert_gating_func is not sigmoid ({SIGMOID})")
        if not kv.get(P + "expert_weights_norm"):
            raise ConvertError(f"{P}expert_weights_norm is off; the engine's sigmoid router normalises the weights")
        block = int(kv[P + "attention.indexer.block_size"])
        if not 0 < block <= 1024 or block % 32:
            raise ConvertError(f"{P}attention.indexer.block_size is {block}; the engine takes multiples of 32 up to 1024")

    def meta_extra(self, kv, tensors, own):
        from model_sections import ConvertError
        n = int(kv[P + "block_count"])
        names = set(tensors)
        dense = int(kv.get(P + "leading_dense_block_count", 0))
        for s in GLOBAL_TENSORS:
            if s not in names:
                raise ConvertError(f"the GGUF lacks {s}")
        for l in range(n):
            need = ATTN_TENSORS + (DENSE_TENSORS if l < dense else MOE_TENSORS)
            for s in need:
                if f"blk.{l}.{s}" not in names:
                    raise ConvertError(f"layer {l} has no blk.{l}.{s}")
            for r in ("gate", "up", "down") if l >= dense else ():   # the routed experts are not among `tensors`
                if f"blk.{l}.ffn_{r}_exps.weight" not in self.present:
                    raise ConvertError(f"layer {l} has no blk.{l}.ffn_{r}_exps.weight")
        geometry = {k[len(P):]: v for k, v in kv.items() if k.startswith(P)}
        for key in ("attention.head_count", "attention.head_count_kv"):
            v = kv[P + key]
            geometry[key] = v[:n] if isinstance(v, list) else [v] * n
        geometry["layer_kinds"] = "B" * n
        geometry["expert_shared_feed_forward_length"] = (int(kv[P + "expert_feed_forward_length"]) *
                                                         int(kv[P + "expert_shared_count"]))
        geometry["swiglu_oai"] = 1
        geometry["vocab_size"] = int(tensors["output.weight"].shape[1])
        return {"arch": self.name, "geometry": geometry}


register(MiniMaxM3(), "minimax-m3")
