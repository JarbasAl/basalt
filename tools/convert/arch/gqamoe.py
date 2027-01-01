"""Ordinary attention over many experts: GGUF architectures `step35` (Step 3.7 Flash) and `ergo` (Amazon Ergo).

Every layer has grouped-query attention with a head gate and RMS-normed query and key heads. The full layers see the whole
context, the sliding ones the last `sliding_window` positions. The first `leading_dense_block_count` layers have a dense
SwiGLU MLP, the others gated experts with a sigmoid router and one shared expert. Tensors keep the GGUF's types; the routed
experts go to `experts` as [gate | up | down] blobs. The multi-token-prediction blocks after the stack are left out, and
`meta.geometry.dropped_mtp_layers` records how many.

Ergo has no head gate (one combined `attn_qkv` weight), a norm and a residual scale after each sublayer, squared-ReLU
MLPs without a gate and a norm after each expert and after the shared one; its experts are [up | down] blobs.
"""
from __future__ import annotations

from . import Arch, gguf_stem, register

SIGMOID = 2

ATTN_TENSORS = ("attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_q_norm.weight",
                "attn_k_norm.weight", "attn_gate.weight", "attn_output.weight", "ffn_norm.weight")
GLOBAL_TENSORS = ("token_embd.weight", "output_norm.weight", "output.weight")
# the matrices the engine multiplies; BF16 and MXFP8 products take only whole blocks of rows
PRODUCTS = ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight", "attn_qkv.weight", "attn_output.weight",
            "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight",
            "ffn_down_shexp.weight", "output.weight")
BLOCK_ROWS = {"BF16": 16, "MXFP8": 16}
DENSE_TENSORS = ("ffn_gate.weight", "ffn_up.weight", "ffn_down.weight")
MOE_TENSORS = ("ffn_gate_inp.weight", "exp_probs_b.bias", "ffn_gate_shexp.weight", "ffn_up_shexp.weight",
               "ffn_down_shexp.weight")


class GqaMoe(Arch):
    """Step 3.7 Flash."""

    name = "gqamoe"
    side_sections = False     # no hc8 and no drafter; vision is not ported
    sampling_kv = {}
    prefix = "step35."
    full_rope = True          # the full layers rotate by the file's llama3 factors
    attn_tensors = ATTN_TENSORS
    dense_tensors = DENSE_TENSORS
    moe_tensors = MOE_TENSORS

    def stack(self, kv: dict) -> int:
        """The main stack's layers: block_count counts the MTP blocks after them as well."""
        return int(kv.get(self.prefix + "block_count", 0)) - int(kv.get(self.prefix + "nextn_predict_layers", 0) or 0)

    def layer_kinds(self, kv: dict) -> str:
        """One letter a layer: F full attention, S sliding window."""
        pattern = kv.get(self.prefix + "attention.sliding_window_pattern") or []
        return "".join("S" if s else "F" for s in pattern[:self.stack(kv)])

    def split_source(self, model, kv):
        n = self.stack(kv)
        for name in [x for x in model.where if x.startswith("blk.") and int(x.split(".")[1]) >= n]:
            del model.where[name]
        self.present = set(model.where)

    def needed(self, kv: dict) -> list[str]:
        """Every tensor the engine reads for this GGUF's stack."""
        need = list(GLOBAL_TENSORS)
        if self.full_rope and "F" in self.layer_kinds(kv):
            need.append("rope_freqs.weight")
        dense = int(kv.get(self.prefix + "leading_dense_block_count", 0))
        exps = tuple(f"ffn_{r}_exps.weight" for r in self.expert_roles)
        for l in range(self.stack(kv)):
            layer = self.attn_tensors + (self.dense_tensors if l < dense else self.moe_tensors + exps)
            need += [f"blk.{l}.{s}" for s in layer]
        return need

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
        P, n = self.prefix, self.stack(kv)
        if n <= 0:
            raise ConvertError(f"the GGUF has no {P}block_count")
        for key in ("embedding_length", "expert_count", "expert_used_count", "expert_feed_forward_length",
                    "expert_shared_feed_forward_length", "attention.sliding_window", "attention.key_length",
                    "feed_forward_length"):
            if not kv.get(P + key):
                raise ConvertError(f"the GGUF lacks {P}{key}")
        heads = {}
        for key in ("attention.head_count", "attention.head_count_kv"):
            v = kv.get(P + key)
            heads[key] = v[:n] if isinstance(v, list) else [v] * n
            if not v or len(heads[key]) < n:
                raise ConvertError(f"{P}{key} does not name the heads of the {n} layers")
        pattern = kv.get(P + "attention.sliding_window_pattern")
        if not isinstance(pattern, list) or len(pattern) < n:
            raise ConvertError(f"{P}attention.sliding_window_pattern is not a list of the {n} layers")
        if int(kv.get(P + "expert_gating_func", 0)) != SIGMOID:
            raise ConvertError(f"{P}expert_gating_func is not sigmoid ({SIGMOID})")
        if not kv.get(P + "expert_weights_norm"):
            raise ConvertError(f"{P}expert_weights_norm is off; the engine's sigmoid router normalises the weights")
        kinds = self.layer_kinds(kv)
        for key, counts in heads.items():
            for k in "FS":
                if len({h for h, c in zip(counts, kinds) if c == k}) > 1:
                    raise ConvertError(f"{P}{key} differs among the {'full' if k == 'F' else 'sliding'} layers")
        missing = [t for t in self.needed(kv) if t not in self.present]
        if missing:
            more = f" and {len(missing) - 8} more" if len(missing) > 8 else ""
            raise ConvertError(f"the GGUF lacks {', '.join(missing[:8])}{more}")

    def check_tensors(self, tensors):
        from model_sections import ConvertError
        for name, t in tensors.items():
            block = BLOCK_ROWS.get(t.type_name)
            if block and name.endswith(PRODUCTS) and len(t.shape) == 2 and int(t.shape[1]) % block:
                raise ConvertError(f"{name} is {t.type_name} with {int(t.shape[1])} rows, and the engine multiplies "
                                   f"{t.type_name} only in blocks of {block} rows; quantize that tensor to Q8_0")

    def meta_extra(self, kv, tensors, own):
        P, n = self.prefix, self.stack(kv)
        kinds = self.layer_kinds(kv)
        geometry = {k[len(P):]: (v[:n] if isinstance(v, list) else v) for k, v in kv.items() if k.startswith(P)}
        geometry["block_count"] = n
        geometry["layer_kinds"] = kinds
        geometry["vocab_size"] = int(tensors["output.weight"].shape[1])
        geometry["dropped_mtp_layers"] = int(kv.get(P + "nextn_predict_layers", 0) or 0)
        return {"arch": self.name, "geometry": geometry}


class Ergo(GqaMoe):
    """Amazon Ergo."""

    prefix = "ergo."
    full_rope = False         # the full layers do not rotate
    expert_roles = ("up", "down")
    attn_tensors = ("attn_norm.weight", "attn_qkv.weight", "attn_q_norm.weight", "attn_k_norm.weight",
                    "attn_output.weight", "post_attention_norm.weight", "attn_resid_scale.weight", "ffn_norm.weight",
                    "post_ffw_norm.weight", "ffn_resid_scale.weight")
    dense_tensors = ("ffn_up.weight", "ffn_down.weight")
    moe_tensors = ("ffn_gate_inp.weight", "exp_probs_b.bias", "ffn_post_exp_norm.weight", "ffn_up_shexp.weight",
                   "ffn_down_shexp.weight", "ffn_post_shexp_norm.weight")


register(GqaMoe(), "step35")
register(Ergo(), "ergo")
