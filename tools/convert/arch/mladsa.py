"""DeepSeek V3.2 style models (GGUF architecture `deepseek32`, as Xing4.1 Flash): MLA attention over the cells a
lightning indexer selects, a few dense SwiGLU layers, then sigmoid-routed gated experts with a shared expert.

Every tensor keeps the GGUF's type: the float tensors in `dense`, the quantized non-expert tensors in `gguf`, the routed
experts in `experts`, listed by layer id. A layer whose `attention.indexer.types` flag is false has no indexer and uses
the selection of the last layer that has one. The drafter (MTP) layers past `block_count - nextn_predict_layers` are
left out.
"""
from __future__ import annotations

import re

from . import Arch, gguf_stem, register

P = "deepseek32."

ATTN_TENSORS = ("attn_norm", "attn_q_a_norm", "attn_kv_a_norm", "attn_q_a", "attn_q_b", "attn_kv_a_mqa", "attn_k_b",
                "attn_v_b", "attn_output", "ffn_norm")
INDEXER_TENSORS = ("indexer.k_norm.weight", "indexer.k_norm.bias", "indexer.proj.weight", "indexer.attn_k.weight",
                   "indexer.attn_q_b.weight")
DENSE_TENSORS = ("ffn_gate", "ffn_up", "ffn_down")
MOE_TENSORS = ("ffn_gate_inp.weight", "exp_probs_b.bias", "ffn_gate_exps.weight", "ffn_up_exps.weight",
               "ffn_down_exps.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight")


def main_layers(kv: dict) -> int:
    return int(kv[P + "block_count"]) - int(kv.get(P + "nextn_predict_layers", 0))


def indexer_full(kv: dict) -> list[bool]:
    n = main_layers(kv)
    types = kv.get(P + "attention.indexer.types")
    return [True] * n if types is None else [bool(x) for x in types[:n]]


class MlaDsa(Arch):
    name = "mladsa"
    side_sections = False     # no hc8, no --mtp-source, no vision
    sampling_kv = {}

    def split_source(self, model, kv):
        n = main_layers(kv)
        for name in list(model.where):
            m = re.match(r"blk\.(\d+)\.", name)
            if m and int(m.group(1)) >= n:
                del model.where[name]

    def expert_layers(self, model):
        return sorted(int(n.split(".")[1]) for n in model.where if n.endswith(".ffn_gate_exps.weight"))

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
        for key in ("block_count", "embedding_length", "attention.head_count", "attention.q_lora_rank",
                    "attention.kv_lora_rank", "attention.key_length", "attention.key_length_mla",
                    "attention.value_length_mla", "rope.dimension_count", "attention.indexer.head_count",
                    "attention.indexer.key_length", "attention.indexer.top_k", "expert_count", "expert_used_count"):
            if int(kv.get(P + key, 0)) <= 0:
                raise ConvertError(f"the GGUF lacks {P}{key}")
        if main_layers(kv) <= 0:
            raise ConvertError("the GGUF has no layers besides the drafter's")
        if not indexer_full(kv)[0]:
            raise ConvertError("layer 0 has no indexer, so it has no selection to use")

    def meta_extra(self, kv, tensors, own):
        from model_sections import ConvertError
        names = set(tensors)
        full = indexer_full(kv)
        lead = int(kv.get(P + "leading_dense_block_count", 0))
        need = ["token_embd.weight", "output_norm.weight"]
        for l in range(main_layers(kv)):
            b = f"blk.{l}."
            need += [b + t + ".weight" for t in ATTN_TENSORS]
            if full[l]:
                need += [b + t for t in INDEXER_TENSORS]
            if l < lead:
                need += [b + t + ".weight" for t in DENSE_TENSORS]
            else:
                # the routed experts are in their own section, not among `tensors`
                need += [b + t for t in MOE_TENSORS if not t.endswith("_exps.weight") and t != "exp_probs_b.bias"]
        for n in need:
            if n not in names:
                raise ConvertError(f"the GGUF has no {n}")
        geometry = {k[len(P):]: v for k, v in kv.items() if k.startswith(P)}
        return {"arch": self.name, "geometry": geometry}


register(MlaDsa(), "deepseek32")
