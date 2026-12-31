"""DeepSeek V3.2 style models (GGUF architectures `deepseek32`, as Xing4.1 Flash, and `glm-loop`, as GLM-5.4): MLA
attention over the cells a lightning indexer selects, a few dense SwiGLU layers, then sigmoid-routed gated experts with
a shared expert. A `glm-loop` model runs the layers `loop.start` to `loop.end` two times.

Every tensor keeps the GGUF's type: the float tensors in `dense`, the quantized non-expert tensors in `gguf`, the routed
experts in `experts`, listed by layer id. A layer whose `attention.indexer.types` flag is false has no indexer and uses
the selection of the last layer that has one. The drafter (MTP) layers past `block_count - nextn_predict_layers` are
left out.
"""
from __future__ import annotations

import re

from . import Arch, gguf_stem, register

ATTN_TENSORS = ("attn_norm", "attn_q_a_norm", "attn_kv_a_norm", "attn_q_a", "attn_q_b", "attn_kv_a_mqa", "attn_k_b",
                "attn_v_b", "attn_output", "ffn_norm")
INDEXER_TENSORS = ("indexer.k_norm.weight", "indexer.k_norm.bias", "indexer.proj.weight", "indexer.attn_k.weight",
                   "indexer.attn_q_b.weight")
DENSE_TENSORS = ("ffn_gate", "ffn_up", "ffn_down")
MOE_TENSORS = ("ffn_gate_inp.weight", "exp_probs_b.bias", "ffn_gate_exps.weight", "ffn_up_exps.weight",
               "ffn_down_exps.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight")


def prefix(kv: dict) -> str:
    return kv["general.architecture"] + "."


def main_layers(kv: dict) -> int:
    return int(kv[prefix(kv) + "block_count"]) - int(kv.get(prefix(kv) + "nextn_predict_layers", 0))


def indexer_full(kv: dict) -> list[bool]:
    n = main_layers(kv)
    types = kv.get(prefix(kv) + "attention.indexer.types")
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
        # the routed experts and the router are read before `meta_extra`, and an absent layer of experts is a shorter list
        from model_sections import ConvertError
        for l in range(int(kv.get(prefix(kv) + "leading_dense_block_count", 0)), n):
            for t in ("ffn_gate_inp", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
                if f"blk.{l}.{t}.weight" not in model.where:
                    raise ConvertError(f"the GGUF has no blk.{l}.{t}.weight")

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
        P = prefix(kv)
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
        if kv["general.architecture"] == "glm-loop":
            start, end = int(kv.get(P + "loop.start", 0)), int(kv.get(P + "loop.end", 0))
            if int(kv.get(P + "loop.count", 0)) != 2 or not 0 <= start < end <= main_layers(kv):
                raise ConvertError("mladsa runs a loop of two cycles inside the layers")
            if int(kv.get(P + "attention.sliding_window", 0)) <= 0:
                raise ConvertError("the loop has no window")

    def meta_extra(self, kv, tensors, own):
        from model_sections import ConvertError
        names = set(tensors)
        full = indexer_full(kv)
        P = prefix(kv)
        lead = int(kv.get(P + "leading_dense_block_count", 0))
        need = ["token_embd.weight", "output_norm.weight", "output.weight"]
        if kv["general.architecture"] == "glm-loop":
            need += [f"loop_gate_{c}.{part}" for c in (0, 1) for part in ("weight", "bias")]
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


register(MlaDsa(), "deepseek32", "glm-loop")
