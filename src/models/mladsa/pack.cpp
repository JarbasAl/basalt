// src/models/mladsa/pack.cpp - reads the mladsa pack's meta section into a Pack.
#include "models/mladsa/pack.hpp"

#include "models/mladsa/kernels/mla.hpp"   // the widths the kernels take

#include <cstdlib>
#include <sstream>

namespace basalt::models::mladsa {
namespace {

using core::Json;

// "layer gate_up_type down_type offset blob" per line; layers without experts are absent.
bool read_expert_layout(const core::ModelFile& file, int n_layers, std::vector<ExpertLayer>& out, std::string& err) {
    std::vector<uint8_t> text;
    if (!file.read("experts.layout", text, err)) return false;
    std::istringstream in(std::string(text.begin(), text.end()));
    std::string line;
    out.assign((size_t) n_layers, {});
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        long long l, gu, d;
        unsigned long long off, by;
        if (!(ls >> l >> gu >> d >> off >> by) || l < 0 || l >= n_layers) {
            err = "experts.layout: bad line '" + line + "'";
            return false;
        }
        out[(size_t) l] = {(int) gu, (int) d, off, by};
    }
    return true;
}

}  // namespace

bool open_pack(const std::string& path, Pack& p, std::string& err) {
    if (!p.file.open(path, err) || !p.file.load_meta(err)) return false;
    const Json& meta = p.file.meta();
    const Json* arch = meta.get("arch");
    if (!arch || !arch->is_string() || arch->s != "mladsa") {
        err = path + ": not a mladsa pack";
        return false;
    }
    const Json* gj = meta.get("geometry");
    const Json* tj = meta.get("tensors");
    if (!gj || !gj->is_object() || !tj || !tj->is_object()) {
        err = path + ": meta has no geometry / tensors";
        return false;
    }
    std::string missing;
    auto at = [&](const char* k) {
        const Json* j = gj->get(k);
        if (j && j->is_number()) return j->num();
        missing += std::string(" ") + k;
        return 0.;
    };
    auto opt = [&](const char* k, double d) {
        const Json* j = gj->get(k);
        return j && j->is_number() ? j->num() : d;
    };
    Geometry& g = p.geo;
    const int blocks = (int) at("block_count");
    g.n_layers = blocks - (int) opt("nextn_predict_layers", 0);
    g.n_embd = (int) at("embedding_length");
    g.n_vocab = (int) at("vocab_size");
    g.n_head = (int) at("attention.head_count");
    g.q_lora = (int) at("attention.q_lora_rank");
    g.nope = (int) at("attention.key_length_mla") - kRope;
    g.v_dim = (int) at("attention.value_length_mla");
    g.idx_heads = (int) at("attention.indexer.head_count");
    g.top_k = (int) at("attention.indexer.top_k");
    g.n_expert = (int) at("expert_count");
    g.n_used = (int) at("expert_used_count");
    g.n_shared = (int) opt("expert_shared_count", 0);
    g.n_ff_exp = (int) at("expert_feed_forward_length");
    g.n_ff = (int) opt("feed_forward_length", 0);
    g.n_dense = (int) opt("leading_dense_block_count", 0);
    g.expert_scale = (float) opt("expert_weights_scale", 1.0);
    g.rms_eps = (float) opt("attention.layer_norm_rms_epsilon", 1e-5);
    g.context_length = (int64_t) opt("context_length", 0);
    g.freq_base = (float) at("rope.freq_base");
    const Json* kind = gj->get("rope.scaling.type");
    if (kind) {
        g.rope_factor = (float) at("rope.scaling.factor");
        g.orig_ctx = (float) at("rope.scaling.original_context_length");
    }
    const Json* gk = meta.get("gguf_kv");
    const Json* source = gk ? gk->get("general.architecture") : nullptr;
    if (source && source->is_string() && source->s == "glm-loop") {
        g.idx_pairs = true;
        g.loop_start = (int) at("loop.start");
        g.loop_end = (int) at("loop.end");
        g.window = (int) at("attention.sliding_window");
        if (at("loop.count") != 2 || g.loop_start < 0 || g.loop_start >= g.loop_end || g.loop_end > g.n_layers || g.window <= 0)
            missing += " (a loop of two cycles with a window)";
    }
    g.beta_fast = (float) opt("rope.scaling.yarn_beta_fast", 32);
    g.beta_slow = (float) opt("rope.scaling.yarn_beta_slow", 1);
    // llama.cpp's converter stores the multiplier times 0.1
    g.yarn_log_mul = (float) (opt("rope.scaling.yarn_log_multiplier", 0) / 0.1);
    const int kv_lora = (int) at("attention.kv_lora_rank");
    const int rope = (int) at("rope.dimension_count");
    const int idx_dim = (int) at("attention.indexer.key_length");
    if (!missing.empty()) {
        err = path + ": meta.geometry lacks" + missing;
        return false;
    }
    if (kind && (!kind->is_string() || kind->s != "yarn")) {
        err = path + ": mladsa runs YaRN rope scaling or none";
        return false;
    }
    if (kv_lora != kLatent || rope != kRope || idx_dim != kIndexerDim || g.top_k <= 0 || g.top_k > kMaxSelected) {
        err = path + ": mladsa's kernels take a KV latent of " + std::to_string(kLatent) + ", " + std::to_string(kRope) +
              " rope dims, indexer heads of " + std::to_string(kIndexerDim) + " and at most " + std::to_string(kMaxSelected) +
              " selected cells; this pack has " + std::to_string(kv_lora) + ", " + std::to_string(rope) + ", " +
              std::to_string(idx_dim) + " and " + std::to_string(g.top_k);
        return false;
    }
    if (g.n_head <= 0 || g.n_head % 8 || g.nope <= 0 || g.nope % 32 || g.n_embd % 256 || g.idx_heads <= 0 || g.idx_heads > 64) {
        err = path + ": mladsa wants heads in eights, query and embedding widths in whole blocks and at most 64 indexer heads";
        return false;
    }
    g.full.assign((size_t) g.n_layers, 1);
    if (const Json* j = gj->get("attention.indexer.types"); j && j->is_array())
        for (int l = 0; l < g.n_layers && l < (int) j->items.size(); ++l) g.full[(size_t) l] = j->items[(size_t) l].b;
    if (g.n_layers <= 0 || !g.full[0]) {
        err = path + ": layer 0 needs an indexer";
        return false;
    }
    if (gk)
        if (const Json* t = gk->get("tokenizer.ggml.tokens"); t && (int) t->count != g.n_vocab) {
            err = path + ": geometry vocab_size " + std::to_string(g.n_vocab) + " disagrees with the vocabulary's " +
                  std::to_string(t->count) + " tokens";
            return false;
        }
    for (const auto& [name, t] : tj->members) {
        TensorRef r;
        r.name = name;
        const Json* type = t.get("type_id");
        r.type = type ? (int) type->num() : 0;
        if (const Json* sh = t.get("shape"))
            for (const Json& d : sh->items) r.shape.push_back(d.u64());
        const Json* bytes = t.get("bytes");
        r.bytes = bytes ? bytes->u64() : 0;
        std::string section = "gguf";
        if (const Json* s = t.get("section"); s && s->is_string()) section = s->s;
        const core::ModelFile::Section* sec = p.file.find(section);
        if (!sec) {
            err = path + ": tensor " + name + " names a missing section " + section;
            return false;
        }
        r.offset = sec->offset + t.get("offset")->u64();
        p.tensors.emplace(name, std::move(r));
    }
    p.experts_range = p.file.range("experts");
    if (!read_expert_layout(p.file, g.n_layers, p.experts, err)) return false;
    for (int l = 0; l < g.n_layers; ++l)
        if ((p.experts[(size_t) l].blob_bytes != 0) != (l >= g.n_dense)) {
            err = path + ": layer " + std::to_string(l) + (l >= g.n_dense ? " has no routed experts" : " is dense but lists experts");
            return false;
        }
    return true;
}

}  // namespace basalt::models::mladsa
