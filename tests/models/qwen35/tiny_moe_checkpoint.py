"""A tiny synthetic qwen35moe BF16 / FP8 checkpoint for qwen35_logits: three gated delta-net layers and one attention layer
of 2048 values, 32 routed experts of 512 (8 used) per layer and in the drafter's layer, random weights. `--wide` takes
Ornith 122B's layer sizes: 3072 values, experts of 1024, 64 value heads, 32 attention heads.

    python3 tests/models/qwen35/tiny_moe_checkpoint.py OUT_DIR [--wide] [--experts N] [--layers gdn,attn,...] [--no-mtp]
        [--context N]
    python3 tools/convert/convert.py --checkpoint OUT_DIR --out tiny.basalt"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools" / "convert"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
import checkpoint_qwen35moe  # noqa: E402
import test_checkpoint_qwen35 as T  # noqa: E402
from test_checkpoint import write_safetensors  # noqa: E402

USED, VOCAB, NKV, HD = 8, 256, 2, 256
KIND = {"gdn": "linear_attention", "attn": "full_attention"}


class Moe(T.Fixture):
    def __init__(self, d: Path, wide: bool, experts: int, kinds: list, mtp: bool, context: int):
        H, FF, NHEAD, VHEADS = (3072, 1024, 32, 64) if wide else (2048, 512, 8, 32)
        E = experts
        VALUE = VHEADS * 128             # GDN value channels
        QKV = 2 * 16 * 128 + VALUE
        self.h, self.ff, self.e = H, FF, E
        self.ct = False
        self.rng = np.random.default_rng(11)
        self.v, self.fp8, self.fp4, self.tens = {}, {}, {}, {}
        P = "model.language_model."
        self.small(P + "embed_tokens.weight", (VOCAB, H), 1.0)
        self.small(P + "norm.weight", (H,), 0.1)
        self.head(VOCAB, H)
        for l, kind in enumerate(kinds):
            L = P + f"layers.{l}."
            self.small(L + "input_layernorm.weight", (H,), 0.1)
            self.small(L + "post_attention_layernorm.weight", (H,), 0.1)
            if kind == "linear_attention":
                a = L + "linear_attn."
                self.f8(a + "in_proj_qkv.weight", (QKV, H))
                self.f8(a + "in_proj_z.weight", (VALUE, H))
                self.f8(a + "out_proj.weight", (H, VALUE))
                for n in ("in_proj_a", "in_proj_b"):
                    self.small(a + f"{n}.weight", (VHEADS, H), 0.02)
                self.small(a + "A_log", (VHEADS,), 0.5)
                self.small(a + "dt_bias", (VHEADS,), 0.5)
                self.small(a + "conv1d.weight", (QKV, 1, 4), 0.3)
                self.small(a + "norm.weight", (128,), 0.1)
            else:
                a = L + "self_attn."
                self.f8(a + "q_proj.weight", (2 * NHEAD * HD, H))
                self.f8(a + "k_proj.weight", (NKV * HD, H))
                self.f8(a + "v_proj.weight", (NKV * HD, H))
                self.f8(a + "o_proj.weight", (H, NHEAD * HD))
                self.small(a + "q_norm.weight", (HD,), 0.1)
                self.small(a + "k_norm.weight", (HD,), 0.1)
            self.moe(L + "mlp.")
        if mtp:
            M = "mtp.layers.0."
            self.small("mtp.fc.weight", (H, 2 * H), 0.02)
            for n in ("norm", "pre_fc_norm_embedding", "pre_fc_norm_hidden"):
                self.small(f"mtp.{n}.weight", (H,), 0.1)
            self.small(M + "input_layernorm.weight", (H,), 0.1)
            self.small(M + "post_attention_layernorm.weight", (H,), 0.1)
            for n, shape in (("q_proj", (2 * NHEAD * HD, H)), ("k_proj", (NKV * HD, H)), ("v_proj", (NKV * HD, H)),
                             ("o_proj", (H, NHEAD * HD))):
                self.small(M + f"self_attn.{n}.weight", shape, 0.02)
            self.small(M + "self_attn.q_norm.weight", (HD,), 0.1)
            self.small(M + "self_attn.k_norm.weight", (HD,), 0.1)
            self.moe(M + "mlp.")
        self.vision()
        write_safetensors(d / "model-00001-of-00001.safetensors", self.tens)
        text = dict(T.TEXT_CONFIG, model_type="qwen3_5_moe_text", num_hidden_layers=len(kinds), layer_types=kinds,
                    hidden_size=H, intermediate_size=FF, num_attention_heads=NHEAD, num_key_value_heads=NKV, head_dim=HD,
                    vocab_size=VOCAB, full_attention_interval=4, linear_num_value_heads=VHEADS, num_experts=E,
                    max_position_embeddings=context, mtp_num_hidden_layers=int(mtp),
                    num_experts_per_tok=USED, moe_intermediate_size=FF, shared_expert_intermediate_size=FF)
        (d / "config.json").write_text(json.dumps({"model_type": "qwen3_5_moe", "image_token_id": 14, "video_token_id": 13, "vision_start_token_id": 15,
                                                   "vision_config": dict(T.VISION_CONFIG, out_hidden_size=H),
                                                   "text_config": text}))
        (d / "generation_config.json").write_text(json.dumps({"top_k": 20, "top_p": 0.95, "temperature": 0.6}))
        (d / "preprocessor_config.json").write_text(json.dumps({"image_mean": [0.5] * 3, "image_std": [0.25] * 3}))
        (d / "README.md").write_text("---\nlicense: apache-2.0\n---\n# tiny\n")
        tokens = T.TOKENS + [f"[PAD{i}]" for i in range(len(T.TOKENS), VOCAB)]
        (d / "tokenizer.json").write_text(json.dumps({
            "model": {"type": "BPE", "vocab": {t: i for i, t in enumerate(tokens[:12])}, "merges": [["a", "b"], ["c", "d"]]},
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": T.C.QWEN35_HF_SPLIT}}, {"type": "ByteLevel"}]},
            "added_tokens": [{"id": i, "content": t, "special": True} for i, t in enumerate(tokens) if i >= 12]}))
        (d / "tokenizer_config.json").write_text(json.dumps(
            {"eos_token": "<|im_end|>", "pad_token": "<|endoftext|>", "add_bos_token": False, "chat_template": "{{ messages }}"}))

    def vision(self):
        """The two-block tower the converter wants beside the text model."""
        V, VH, VFF = "model.visual.", T.VH, T.VFF
        for l in range(T.VDEPTH):
            B = V + f"blocks.{l}."
            for n, shape in (("attn.qkv", (3 * VH, VH)), ("attn.proj", (VH, VH)), ("mlp.linear_fc1", (VFF, VH)),
                             ("mlp.linear_fc2", (VH, VFF))):
                self.bf(B + n + ".weight", shape)
                self.bf(B + n + ".bias", shape[:1])
            for n in ("norm1", "norm2"):
                self.bf(B + n + ".weight", (VH,))
                self.bf(B + n + ".bias", (VH,))
        for n, shape in (("merger.linear_fc1", (4 * VH, 4 * VH)), ("merger.linear_fc2", (self.h, 4 * VH))):
            self.bf(V + n + ".weight", shape)
            self.bf(V + n + ".bias", shape[:1])
        self.bf(V + "merger.norm.weight", (VH,))
        self.bf(V + "merger.norm.bias", (VH,))
        self.bf(V + "patch_embed.proj.weight", (VH, 3, 2, 16, 16))
        self.bf(V + "patch_embed.proj.bias", (VH,))
        self.bf(V + "pos_embed.weight", (T.NPOS, VH))

    def small(self, name, shape, std):
        u = self.rng.standard_normal(shape, dtype=np.float32) * np.float32(std)
        u = (u.view(np.uint32) + 0x8000) >> 16
        self.tens[name] = ("BF16", shape, u.astype("<u2").tobytes())

    def moe(self, p):
        H, FF, E = self.h, self.ff, self.e
        self.small(p + "gate.weight", (E, H), 0.02)
        self.small(p + "shared_expert_gate.weight", (1, H), 0.02)
        self.small(p + "shared_expert.gate_proj.weight", (FF, H), 0.02)
        self.small(p + "shared_expert.up_proj.weight", (FF, H), 0.02)
        self.small(p + "shared_expert.down_proj.weight", (H, FF), 0.02)
        self.small(p + "experts.gate_up_proj", (E, 2 * FF, H), 0.02)
        self.small(p + "experts.down_proj", (E, H, FF), 0.02)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--wide", action="store_true")
    ap.add_argument("--experts", type=int, default=32)
    ap.add_argument("--layers", default="gdn,gdn,gdn,attn")
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--context", type=int, default=4096)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    Moe(a.out, a.wide, a.experts, [KIND[k] for k in a.layers.split(",")], not a.no_mtp, a.context)
