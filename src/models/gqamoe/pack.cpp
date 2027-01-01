// src/models/gqamoe/pack.cpp - reads the gqamoe pack's meta section into a Pack.
#include "models/gqamoe/pack.hpp"
#include "models/gqamoe/kernels/indexer.hpp"

#include "basalt/artifact/gguf_reader.hpp"   // ggml_type_name, for what a pack's experts are
#include "models/gqamoe/kernels/sparse_attn.hpp"

#include <cstdlib>
#include <sstream>

namespace basalt::models::gqamoe {
namespace {

using core::Json;

double num_or(const Json* j, double d) { return j && j->is_number() ? j->num() : d; }

// "layer up_type down_type offset blob" per line after a "# experts vN" header; layers without experts are absent.
bool read_expert_layout(const core::ModelFile& file, int n_layers, std::vector<ExpertLayer>& out, std::string& err) {
    std::vector<uint8_t> text;
    if (!file.read("experts.layout", text, err)) return false;
    std::istringstream in(std::string(text.begin(), text.end()));
    std::string line;
    int version = 0;
    while (std::getline(in, line)) {
        if (line.rfind("# experts v", 0) == 0) version = std::atoi(line.c_str() + 11);
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        long long l, gu, d, up = -1;
        unsigned long long off, by;
        if (!(ls >> l >> gu >> d >> off >> by) || l < 0 || l >= n_layers || (version >= 7 && !(ls >> up)) || (version >= 7 && up != gu)) {
            err = "experts.layout: bad line '" + line + "'";
            return false;
        }
        if (gu == 0 || d == 0) {
            err = "experts.layout: layer " + std::to_string(l) + "'s experts are " + ggml_type_name((uint32_t) gu) + " (gate and up) and " +
                  ggml_type_name((uint32_t) d) + " (down); gqamoe computes them in their packed formats";
            return false;
        }
        if ((size_t) l >= out.size()) out.resize((size_t) l + 1);
        out[(size_t) l] = {(int) gu, (int) d, off, by};
    }
    return true;
}

// The values of a per-layer array, or one number for every layer.
std::vector<float> per_layer(const Json* j, int n) {
    std::vector<float> out((size_t) n, 0.f);
    if (!j) return out;
    for (int l = 0; l < n; ++l) {
        if (j->is_number()) out[(size_t) l] = (float) j->num();
        else if (j->is_array() && l < (int) j->items.size()) out[(size_t) l] = (float) j->items[(size_t) l].num();
    }
    return out;
}

// The head counts of the layers whose kind is in `k`, which the converter holds equal.
int heads_of(const std::vector<float>& heads, const std::string& kinds, const char* k) {
    for (size_t l = 0; l < kinds.size(); ++l)
        if (std::string(k).find(kinds[l]) != std::string::npos) return (int) heads[l];
    return 0;
}

}  // namespace

bool open_pack(const std::string& path, Pack& p, std::string& err) {
    if (!p.file.open(path, err) || !p.file.load_meta(err)) return false;
    const Json& meta = p.file.meta();
    const Json* arch = meta.get("arch");
    if (!arch || !arch->is_string() || arch->s != "gqamoe") {
        err = path + ": not a gqamoe pack";
        return false;
    }
    const Json* gj = meta.get("geometry");
    const Json* tj = meta.get("tensors");
    if (!gj || !gj->is_object() || !tj || !tj->is_object()) {
        err = path + ": meta has no geometry / tensors";
        return false;
    }
    Geometry& g = p.geo;
    std::vector<std::string> missing;
    auto at = [&](const char* k) {
        const Json* j = gj->get(k);
        if (!j || !j->is_number()) {
            missing.emplace_back(k);
            return 0.;
        }
        return j->num();
    };
    auto opt = [&](const char* k, double d) { return num_or(gj->get(k), d); };
    if (const Json* gk = meta.get("gguf_kv"))
        if (const Json* a = gk->get("general.architecture"); a && a->is_string()) g.ergo = a->s == "ergo";
    g.n_layers = (int) at("block_count");
    g.n_embd = (int) at("embedding_length");
    g.n_vocab = (int) at("vocab_size");
    g.head_dim = (int) at("attention.key_length");
    g.n_expert = (int) at("expert_count");
    g.n_used = (int) at("expert_used_count");
    g.n_ff_exp = (int) at("expert_feed_forward_length");
    g.n_ff_shexp = (int) at("expert_shared_feed_forward_length");
    g.n_ff = (int) at("feed_forward_length");
    g.expert_scale = (float) opt("expert_weights_scale", 1.0);
    g.rms_eps = (float) opt("attention.layer_norm_rms_epsilon", 1e-5);
    g.context_length = (int64_t) opt("context_length", 0);
    if (const Json* j = gj->get("layer_kinds"); j && j->is_string())
        g.kinds = j->s;
    else
        missing.emplace_back("layer_kinds");
    if (g.sparse()) {
        g.index_heads = (int) at("attention.indexer.head_count");
        g.index_dim = (int) at("attention.indexer.key_length");
        g.top_k = (int) at("attention.indexer.top_k");
        g.block = (int) at("attention.indexer.block_size");
        g.local_blocks = (int) at("attention.indexer.local_blocks");
    } else {
        g.window = (int) at("attention.sliding_window");
    }
    if (const Json* j = gj->get("swiglu_oai")) g.oai = j->is_number() && j->num() != 0;
    if (!missing.empty()) {
        err = path + ": meta.geometry lacks";
        for (const std::string& k : missing) err += " " + k + ",";
        err.pop_back();
        return false;
    }
    if (g.n_layers <= 0 || (int) g.kinds.size() != g.n_layers || (g.kinds.find_first_not_of("FS") != std::string::npos && g.kinds.find_first_not_of("B") != std::string::npos)) {
        err = path + ": meta.geometry.layer_kinds '" + g.kinds + "' does not describe " + std::to_string(g.n_layers) + " layers";
        return false;
    }
    // a file that names both rotary widths (Step 5) means them; otherwise llama.cpp's step35: the dimension count (the
    // head width without one) in the sliding layers and half of it in the full ones
    const int rot = (int) opt("rope.dimension_count", g.head_dim);
    // ergo's full layers do not rotate: a zero-frequency pair is the identity. MiniMax rotates the whole dimension count
    g.full.rot = g.ergo ? 2 : g.sparse() || gj->get("rope.dimension_count_swa") ? rot : rot / 2;
    g.sliding.rot = (int) opt("rope.dimension_count_swa", rot);
    g.full.theta = (float) opt("rope.freq_base", 10000.0);
    g.sliding.theta = (float) opt("rope.freq_base_swa", g.full.theta);
    const std::vector<float> heads = per_layer(gj->get("attention.head_count"), g.n_layers);
    const std::vector<float> kvs = per_layer(gj->get("attention.head_count_kv"), g.n_layers);
    g.full.n_head = heads_of(heads, g.kinds, "FB");
    g.full.n_head_kv = heads_of(kvs, g.kinds, "FB");
    g.sliding.n_head = heads_of(heads, g.kinds, "S");
    g.sliding.n_head_kv = heads_of(kvs, g.kinds, "S");
    for (char k : g.kinds) {
        const Attention& a = k == 'S' ? g.sliding : g.full;
        if (a.n_head <= 0 || a.n_head_kv <= 0 || a.n_head % a.n_head_kv) {
            err = path + ": the attention heads (" + std::to_string(a.n_head) + " over " + std::to_string(a.n_head_kv) +
                  " KV heads) do not divide";
            return false;
        }
    }
    g.idx_heads = (int) opt("indexer.head_count", 0);
    if (g.idx_heads) {
        g.idx_dim = (int) at("indexer.key_length");
        g.idx_rope = (int) at("indexer.rope_dimension_count");
        g.idx_block = (int) at("indexer.block_size");
        g.idx_top_k = (int) at("indexer.top_k");
        if (!missing.empty() || g.idx_dim != 256 || g.idx_block != 8 || g.idx_rope <= 0 || g.idx_rope % 2 || g.idx_rope > 256 ||
            g.idx_top_k <= 0 || g.full.n_head_kv <= 0 || g.idx_heads % g.full.n_head_kv || g.idx_heads / g.full.n_head_kv > kMaxGroupHeads ||
            g.full.n_head != 16 * g.full.n_head_kv ||
            g.head_dim != 192) {
            err = path + ": the sparse indexer takes keys of 256, blocks of 8, 16 query heads of 192 values a KV head and "
                         "indexer heads that divide among the KV heads, at most 16 each";
            return false;
        }
    }
    if (g.sparse() && (g.index_heads != g.full.n_head_kv || g.index_dim != kSparseHead || g.index_heads > 32 || g.block < 32 || g.block % 32 || g.block > 1024 ||
                       g.full.n_head / g.full.n_head_kv > kSparseGroupHeads || g.top_k < 1 || g.top_k > kSparseMaxBlocks ||
                       g.local_blocks < 0 || g.local_blocks > g.top_k)) {
        err = path + ": the indexer (" + std::to_string(g.index_heads) + " heads of " + std::to_string(g.index_dim) + ", " +
              std::to_string(g.top_k) + " blocks of " + std::to_string(g.block) + ", " + std::to_string(g.local_blocks) +
              " local) is outside what the sparse attention takes: one head of 128 a KV head, at most " +
              std::to_string(kSparseGroupHeads) + " query heads a KV head, blocks of a multiple of 32 up to 1024, at most " +
              std::to_string(kSparseMaxBlocks) + " of them";
        return false;
    }
    g.clamp_exp = per_layer(gj->get("swiglu_clamp_exp"), g.n_layers);
    g.clamp_shexp = per_layer(gj->get("swiglu_clamp_shexp"), g.n_layers);
    if (const Json* gk = meta.get("gguf_kv"))
        if (const Json* t = gk->get("tokenizer.ggml.tokens"); t && (int) t->count != g.n_vocab) {
            err = path + ": geometry vocab_size " + std::to_string(g.n_vocab) + " disagrees with the vocabulary's " +
                  std::to_string(t->count) + " tokens";
            return false;
        }

    for (const auto& [name, t] : tj->members) {
        TensorRef r;
        r.name = name;
        r.type = (int) num_or(t.get("type_id"), 0);
        if (const Json* sh = t.get("shape"))
            for (const Json& d : sh->items) r.shape.push_back(d.u64());
        r.bytes = (uint64_t) num_or(t.get("bytes"), 0);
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
    // the head norms and the sparse indexer's matrices: kernels read as many values as the geometry says
    for (int l = 0; l < g.n_layers; ++l) {
        const Attention& a = g.attention(l);
        const uint64_t E = (uint64_t) g.n_embd, hd = (uint64_t) g.head_dim;
        auto has = [&](const char* suffix, std::vector<uint64_t> shape, bool f32) {
            const TensorRef* t = p.find("blk." + std::to_string(l) + "." + suffix);
            if (!err.empty() || !t || (t->shape == shape && (!f32 || t->type == 0))) return;
            err = path + ": blk." + std::to_string(l) + "." + suffix + " does not have the shape the geometry gives";
        };
        has("attn_q.weight", {E, (uint64_t) a.n_head * hd}, false);
        has("attn_k.weight", {E, (uint64_t) a.n_head_kv * hd}, false);
        has("attn_v.weight", {E, (uint64_t) a.n_head_kv * hd}, false);
        has("attn_qkv.weight", {E, (uint64_t) (a.n_head + 2 * a.n_head_kv) * hd}, false);
        has("attn_q_norm.weight", {hd}, true);
        has("attn_k_norm.weight", {hd}, true);
        if (g.sparse()) {
            const uint64_t D = (uint64_t) g.index_dim;
            has("indexer.q_proj.weight", {E, (uint64_t) g.index_heads * D}, true);
            has("indexer.k_proj.weight", {E, D}, true);
            has("indexer.q_norm.weight", {D}, true);
            has("indexer.k_norm.weight", {D}, true);
        }
        if (!err.empty()) return false;
    }
    // the dense layers lead the stack, and Step 5's last layer is dense too: the tensors say which they are
    for (int l = 0; l < g.n_layers; ++l) {
        const bool listed = l < (int) p.experts.size() && p.experts[(size_t) l].blob_bytes != 0;
        if (listed == (p.find("blk." + std::to_string(l) + ".ffn_up.weight") != nullptr)) {
            err = path + ": layer " + std::to_string(l) + " needs either experts in experts.layout or a dense ffn_up.weight";
            return false;
        }
        g.moe.push_back(listed);
    }
    p.experts.resize((size_t) g.n_layers);
    return true;
}

}  // namespace basalt::models::gqamoe
