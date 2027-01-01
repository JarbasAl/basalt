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
        # here, before anything is read: the experts and the router are read before `meta_extra`
        from model_sections import check_shapes
        self.check(kv, {})
        check_shapes(model, self.shapes(kv, model.where))

    def shapes(self, kv, have) -> dict:
        """Every tensor the engine reads with its dimensions in GGUF order. `exp_probs_b.bias` is the one a file may lack."""
        P = prefix(kv)
        get = lambda key: int(kv[P + key])
        e, h, ql, kl = (get(k) for k in ("embedding_length", "attention.head_count", "attention.q_lora_rank",
                                         "attention.kv_lora_rank"))
        rope, qk, v = (get(k) for k in ("rope.dimension_count", "attention.key_length_mla", "attention.value_length_mla"))
        ih, id_ = get("attention.indexer.head_count"), get("attention.indexer.key_length")
        ne, ffx = get("expert_count"), get("expert_feed_forward_length")
        shared = ffx * int(kv.get(P + "expert_shared_count", 0))
        vocab = int(kv.get(P + "vocab_size") or len(kv["tokenizer.ggml.tokens"]))
        lead = int(kv.get(P + "leading_dense_block_count", 0))
        ff = get("feed_forward_length") if lead else 0
        want = {"token_embd.weight": [e, vocab], "output_norm.weight": [e], "output.weight": [e, vocab]}
        if kv["general.architecture"] == "glm-loop":
            for c in (0, 1):
                want.update({f"loop_gate_{c}.weight": [e, 1], f"loop_gate_{c}.bias": [1]})
        full = indexer_full(kv)
        for l in range(main_layers(kv)):
            layer = {"attn_norm": [e], "attn_q_a_norm": [ql], "attn_kv_a_norm": [kl], "ffn_norm": [e],
                     "attn_q_a": [e, ql], "attn_q_b": [ql, h * qk], "attn_kv_a_mqa": [e, kl + rope],
                     "attn_k_b": [qk - rope, kl, h], "attn_v_b": [kl, v, h], "attn_output": [h * v, e]}
            if full[l]:
                layer.update({"indexer.proj": [e, ih], "indexer.attn_k": [e, id_], "indexer.attn_q_b": [ql, ih * id_]})
                want.update({f"blk.{l}.indexer.k_norm.{p}": [id_] for p in ("weight", "bias")})
            if l < lead:
                layer.update({"ffn_gate": [e, ff], "ffn_up": [e, ff], "ffn_down": [ff, e]})
            else:
                layer.update({"ffn_gate_inp": [e, ne], "ffn_gate_exps": [e, ffx, ne], "ffn_up_exps": [e, ffx, ne],
                              "ffn_down_exps": [ffx, e, ne]})
                if shared:
                    layer.update({"ffn_gate_shexp": [e, shared], "ffn_up_shexp": [e, shared],
                                  "ffn_down_shexp": [shared, e]})
                if f"blk.{l}.exp_probs_b.bias" in have:
                    want[f"blk.{l}.exp_probs_b.bias"] = [ne]
            want.update({f"blk.{l}.{name}.weight": dims for name, dims in layer.items()})
        return want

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
        # llama.cpp reads a glm-loop file without the key as sigmoid
        if int(kv.get(P + "expert_gating_func", 2 if kv["general.architecture"] == "glm-loop" else 0)) != 2:
            raise ConvertError(f"{P}expert_gating_func is not sigmoid (2)")
        if not kv.get(P + "expert_weights_norm"):
            raise ConvertError(f"{P}expert_weights_norm is off; the engine's sigmoid router normalises the weights")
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
        P = prefix(kv)
        geometry = {k[len(P):]: v for k, v in kv.items() if k.startswith(P)}
        return {"arch": self.name, "geometry": geometry}


register(MlaDsa(), "deepseek32", "glm-loop")
