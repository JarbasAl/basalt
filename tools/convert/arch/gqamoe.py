"""Ordinary attention over many experts: GGUF architecture `step35` (Step 3.7 Flash).

Every layer has grouped-query attention with a head gate and RMS-normed query and key heads. The full layers see the whole
context, the sliding ones the last `sliding_window` positions. The first `leading_dense_block_count` layers have a dense
SwiGLU MLP, the others gated experts with a sigmoid router and one shared expert. Tensors keep the GGUF's types; the routed
experts go to `experts` as [gate | up | down] blobs. The multi-token-prediction blocks after the stack are left out, and
`meta.geometry.dropped_mtp_layers` records how many.
"""
from __future__ import annotations

from . import Arch, gguf_stem, register

P = "step35."
SIGMOID = 2

ATTN_TENSORS = ("attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_q_norm.weight",
                "attn_k_norm.weight", "attn_gate.weight", "attn_output.weight", "ffn_norm.weight")
DENSE_TENSORS = ("ffn_gate.weight", "ffn_up.weight", "ffn_down.weight")
MOE_TENSORS = ("ffn_gate_inp.weight", "exp_probs_b.bias", "ffn_gate_shexp.weight", "ffn_up_shexp.weight",
               "ffn_down_shexp.weight")
# The sparse indexer of the full layers (Step 5): the GGUF carries no key for its numbers, which are StepFun's config.
# proj is F32 and the other projections BF16; attn_ssmax_s is at its initial value and the released code does not use it.
INDEXER_TENSORS = ("indexer.q_proj.weight", "indexer.k_proj.weight", "indexer.z_proj.weight", "indexer.proj.weight",
                   "indexer.q_norm.weight", "indexer.k_norm.weight", "indexer.k_norm.bias")
INDEXER = {"indexer.head_count": 16, "indexer.key_length": 256, "indexer.rope_dimension_count": 32,
           "indexer.block_size": 8, "indexer.top_k": 512}


def _stack(kv: dict) -> int:
    """The main stack's layers: block_count counts the MTP blocks after them as well."""
    return int(kv.get(P + "block_count", 0)) - int(kv.get(P + "nextn_predict_layers", 0) or 0)


def layer_kinds(kv: dict) -> str:
    """One letter a layer: F full attention, S sliding window."""
    pattern = kv.get(P + "attention.sliding_window_pattern") or []
    return "".join("S" if s else "F" for s in pattern[:_stack(kv)])


def _indexed_layers(names, kinds: str) -> list[int]:
    """The full layers that carry a sparse indexer: all of them or none."""
    from model_sections import ConvertError
    full = [l for l, k in enumerate(kinds) if k == "F"]
    have = [l for l in full if any(f"blk.{l}.{s}" in names for s in INDEXER_TENSORS)]
    if have and have != full:
        raise ConvertError(f"the sparse indexer is on {len(have)} of the {len(full)} full layers")
    for l in have:
        for s in INDEXER_TENSORS:
            if f"blk.{l}.{s}" not in names:
                raise ConvertError(f"layer {l} has no blk.{l}.{s}")
    return have


class GqaMoe(Arch):
    name = "gqamoe"
    side_sections = False     # no hc8 and no drafter; vision is not ported
    sampling_kv = {}

    def split_source(self, model, kv):
        n = _stack(kv)
        for name in [x for x in model.where if x.startswith("blk.") and int(x.split(".")[1]) >= n]:
            del model.where[name]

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
        n = _stack(kv)
        if n <= 0:
            raise ConvertError(f"the GGUF has no {P}block_count")
        for key in ("embedding_length", "expert_count", "expert_used_count", "expert_feed_forward_length",
                    "expert_shared_feed_forward_length", "attention.sliding_window", "attention.key_length",
                    "feed_forward_length"):
            if not kv.get(P + key):
                raise ConvertError(f"the GGUF lacks {P}{key}")
        for key in ("attention.head_count", "attention.head_count_kv", "attention.sliding_window_pattern"):
            v = kv.get(P + key)
            if not isinstance(v, list) or len(v) < n:
                raise ConvertError(f"{P}{key} is not a list of the {n} layers")
        if int(kv.get(P + "expert_gating_func", SIGMOID)) != SIGMOID:   # a step35 file without the key is sigmoid, as in llama.cpp
            raise ConvertError(f"{P}expert_gating_func is not sigmoid ({SIGMOID})")
        if not kv.get(P + "expert_weights_norm"):
            raise ConvertError(f"{P}expert_weights_norm is off; the engine's sigmoid router normalises the weights")
        kinds = layer_kinds(kv)
        for key in ("attention.head_count", "attention.head_count_kv"):
            heads = kv[P + key][:n]
            for k in "FS":
                if len({h for h, c in zip(heads, kinds) if c == k}) > 1:
                    raise ConvertError(f"{P}{key} differs among the {'full' if k == 'F' else 'sliding'} layers")

    def meta_extra(self, kv, tensors, own):
        from model_sections import ConvertError
        n = _stack(kv)
        names = set(tensors)
        kinds = layer_kinds(kv)
        if "output.weight" not in names or "token_embd.weight" not in names:
            raise ConvertError("the GGUF has no output.weight and token_embd.weight")
        for l in range(n):
            # Step 5's last layer is dense like the leading ones, which no key says
            need = ATTN_TENSORS + (DENSE_TENSORS if f"blk.{l}.ffn_up.weight" in names else MOE_TENSORS)
            for s in need:
                if f"blk.{l}.{s}" not in names:
                    raise ConvertError(f"layer {l} has no blk.{l}.{s}")
        indexed = _indexed_layers(names, kinds)
        if "F" in kinds and "rope_freqs.weight" not in names:
            raise ConvertError("the full layers' rope_freqs.weight (the llama3 rope factors) is missing")
        geometry = {k[len(P):]: (v[:n] if isinstance(v, list) else v) for k, v in kv.items() if k.startswith(P)}
        geometry["block_count"] = n
        geometry["layer_kinds"] = kinds
        geometry["vocab_size"] = int(tensors["output.weight"].shape[1])
        geometry["dropped_mtp_layers"] = int(kv.get(P + "nextn_predict_layers", 0) or 0)
        if indexed:
            geometry.update(INDEXER)
        return {"arch": self.name, "geometry": geometry}


register(GqaMoe(), "step35")
