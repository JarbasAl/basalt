// src/models/gqamoe/meta.hpp - what the file's metadata says about the model: free of the runtime, so a CPU test can
// check it without linking the model.
//
// gqamoe is ordinary grouped-query attention with many routed experts, its geometry read from the metadata. A pack keeps
// the GGUF's keys under the architecture's prefix: `step35.` (Step 3.7 Flash), `ergo.` (Amazon Ergo) or `minimax-m3.`
// (MiniMax M3, block sparse attention).
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/model/adapter.hpp"

#include <string>

namespace basalt::models::gqamoe {

inline constexpr const char* kArch = "gqamoe";      ///< the Basalt name, `meta.arch` of the pack
inline constexpr const char* kStepArch = "step35";  ///< the GGUF's own architecture, which the pack's gguf_kv keeps
inline constexpr const char* kErgoArch = "ergo";

/// The prefix of the file's keys: its GGUF architecture (a file that names gqamoe is read as Step's).
inline std::string key_prefix(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    return arch && arch->s == kErgoArch ? kErgoArch : kStepArch;
}

inline constexpr const char* kMiniMaxArch = "minimax-m3";

inline uint64_t minimax_u(const GgufFile& g, const char* suffix) {
    const MetaValue* v = g.get(std::string(kMiniMaxArch) + "." + suffix);
    return v ? v->u : 0;
}

inline std::string validate_minimax(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != kArch && arch->s != kMiniMaxArch)
        return "architecture is '" + arch->s + "', this adapter requires '" + kMiniMaxArch + "'";
    for (const char* k : {"block_count", "embedding_length", "expert_count", "expert_used_count", "attention.key_length",
                          "attention.indexer.block_size", "attention.indexer.top_k"})
        if (minimax_u(g, k) == 0) return std::string("missing or zero ") + kMiniMaxArch + "." + k;
    return {};
}

inline model::ModelDesc describe_minimax(const GgufFile& g) {
    model::ModelDesc d;
    d.arch = kArch;
    d.n_layers = (int64_t) minimax_u(g, "block_count");
    d.n_embd = (int64_t) minimax_u(g, "embedding_length");
    d.n_expert = (int64_t) minimax_u(g, "expert_count");
    d.n_expert_used = (int64_t) minimax_u(g, "expert_used_count");
    d.n_ff_exp = (int64_t) minimax_u(g, "expert_feed_forward_length");
    d.n_expert_shared = 1;
    d.context_length = (int64_t) minimax_u(g, "context_length");
    if (const MetaValue* t = g.get("tokenizer.ggml.tokens")) d.n_vocab = (int64_t) t->count;
    return d;
}

inline uint64_t key_u(const GgufFile& g, const char* suffix) {
    const MetaValue* v = g.get(key_prefix(g) + "." + suffix);
    return v ? v->u : 0;
}

inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != kArch && arch->s != kStepArch && arch->s != kErgoArch)
        return "architecture is '" + arch->s + "', this adapter requires '" + kStepArch + "' or '" + kErgoArch + "'";
    for (const char* k : {"block_count", "embedding_length", "expert_count", "expert_used_count", "attention.sliding_window",
                          "attention.key_length"})
        if (key_u(g, k) == 0) return "missing or zero " + key_prefix(g) + "." + k;
    if (key_u(g, "expert_used_count") > key_u(g, "expert_count"))
        return "the router keeps " + std::to_string(key_u(g, "expert_used_count")) + " of " +
               std::to_string(key_u(g, "expert_count")) + " experts";
    return {};
}

inline model::ModelDesc describe_meta(const GgufFile& g) {
    model::ModelDesc d;
    d.arch = kArch;
    d.n_layers = (int64_t) key_u(g, "block_count");
    d.n_embd = (int64_t) key_u(g, "embedding_length");
    d.n_expert = (int64_t) key_u(g, "expert_count");
    d.n_expert_used = (int64_t) key_u(g, "expert_used_count");
    d.n_ff_exp = (int64_t) key_u(g, "expert_feed_forward_length");
    d.n_expert_shared = 1;
    d.context_length = (int64_t) key_u(g, "context_length");
    if (const MetaValue* t = g.get("tokenizer.ggml.tokens")) d.n_vocab = (int64_t) t->count;
    return d;
}

}  // namespace basalt::models::gqamoe
