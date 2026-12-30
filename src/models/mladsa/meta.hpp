// src/models/mladsa/meta.hpp - what the file's metadata says about the model: free of the runtime, so a CPU test can
// check it without linking the model. The keys keep llama.cpp's GGUF prefix `deepseek32.`.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/model/adapter.hpp"

#include <string>

namespace basalt::models::mladsa {

inline constexpr const char* kArch = "mladsa";           ///< the Basalt name, `meta.arch` of the pack
inline constexpr const char* kGgufArch = "deepseek32";   ///< the GGUF's own architecture, which the pack's gguf_kv keeps

inline uint64_t key_u(const GgufFile& g, const char* suffix) {
    const MetaValue* v = g.get(std::string(kGgufArch) + "." + suffix);
    return v ? v->u : 0;
}

inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != kArch && arch->s != kGgufArch)
        return "architecture is '" + arch->s + "', this adapter requires '" + kGgufArch + "'";
    for (const char* k : {"block_count", "embedding_length", "attention.head_count", "attention.q_lora_rank",
                          "attention.kv_lora_rank", "attention.indexer.head_count", "attention.indexer.top_k"})
        if (key_u(g, k) == 0) return std::string("missing or zero ") + kGgufArch + "." + k;
    return {};
}

inline model::ModelDesc describe_meta(const GgufFile& g) {
    model::ModelDesc d;
    d.arch = kArch;
    d.n_layers = (int64_t) (key_u(g, "block_count") - key_u(g, "nextn_predict_layers"));
    d.n_embd = (int64_t) key_u(g, "embedding_length");
    d.n_expert = (int64_t) key_u(g, "expert_count");
    d.n_expert_used = (int64_t) key_u(g, "expert_used_count");
    d.n_ff_exp = (int64_t) key_u(g, "expert_feed_forward_length");
    d.n_expert_shared = (int64_t) key_u(g, "expert_shared_count");
    d.context_length = (int64_t) key_u(g, "context_length");
    if (const MetaValue* t = g.get("tokenizer.ggml.tokens")) d.n_vocab = (int64_t) t->count;
    return d;
}

}  // namespace basalt::models::mladsa
