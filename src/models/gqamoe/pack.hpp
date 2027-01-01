// src/models/gqamoe/pack.hpp - the gqamoe .basalt pack as the loader sees it: geometry, the tensor table and the
// routed-experts layout, all read from the pack's meta section. meta.geometry carries the GGUF's `step35.*` or `ergo.*`
// block with the prefix stripped, `layer_kinds` (F full attention, S sliding window, one letter a layer) and the dropped
// MTP blocks. A routed expert's blob is [gate | up | down], Ergo's [up | down]. A pack with a sparse indexer names its
// numbers in `indexer.*`.
#pragma once

#include "basalt/core/model_file.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::gqamoe {

/// One kind of attention layer: its heads and its rotary part.
struct Attention {
    int n_head = 0, n_head_kv = 0;
    int rot = 0;          ///< leading dims of each head that rotate
    float theta = 0.f;    ///< rotary base
};

/// Ergo differs from Step 3.7 Flash: no head gate, no rotation in the full layers and interleaved pairs (2i, 2i + 1) in
/// the sliding ones, a norm and a residual scale after each sublayer, squared-ReLU MLPs without a gate, and a norm of its
/// own after each expert and after the shared one.
struct Geometry {
    bool ergo = false;
    int n_layers = 0;
    int n_embd = 0, n_vocab = 0, head_dim = 0;
    Attention full, sliding;
    int window = 0;              ///< the sliding layers' cells, the row's own included
    std::vector<bool> moe;       ///< by layer: routed experts and a shared one; false: a dense MLP
    int n_ff = 0;                ///< dense MLP width
    int n_expert = 0, n_used = 0, n_ff_exp = 0, n_ff_shexp = 0;
    float expert_scale = 1.f;
    /// The full layers' sparse indexer (0 heads: none): attention over the `idx_top_k` best blocks of `idx_block`
    /// earlier positions, and the current block, for every KV head.
    int idx_heads = 0, idx_dim = 0, idx_rope = 0, idx_block = 0, idx_top_k = 0;
    float rms_eps = 1e-5f;
    int64_t context_length = 0;
    std::string kinds;           ///< one letter a layer: F full, S sliding, B block sparse (MiniMax M3)
    /// MiniMax M3's indexer (B layers): one indexer head a KV head, `index_dim` wide; a row attends `top_k` blocks of
    /// `block` positions, the last `local_blocks` of them always.
    int index_heads = 0, index_dim = 0, block = 0, top_k = 0, local_blocks = 0;
    bool oai = false;            ///< SwiGLU-OAI in the MLPs and experts
    std::vector<float> clamp_exp, clamp_shexp;   ///< by layer; 0: none. The dense layers take clamp_shexp.

    const Attention& attention(int l) const { return kinds[(size_t) l] == 'S' ? sliding : full; }
    bool sparse() const { return kinds.find('B') != std::string::npos; }
    bool head_gate() const { return !ergo && !sparse(); }   ///< each attention head's output times its gate (Step)
    bool step37() const { return head_gate() && idx_heads == 0; }   ///< Step 3.5 and 3.7: Step without Step 5's indexer
    bool is_moe(int l) const { return moe[(size_t) l]; }
};

struct TensorRef {
    std::string name;
    int type = 0;
    std::vector<uint64_t> shape;   ///< GGUF order, innermost first
    uint64_t offset = 0;           ///< absolute file offset
    uint64_t bytes = 0;
};

struct ExpertLayer {
    int gu_type = 0, d_type = 0;               ///< the gate and up rows' type, and the down rows'
    uint64_t offset = 0, blob_bytes = 0;       ///< inside the experts section, and ONE expert's blob
};

struct Pack {
    core::ModelFile file;
    Geometry geo;
    std::map<std::string, TensorRef> tensors;
    std::vector<ExpertLayer> experts;          ///< by layer; empty entries for the dense layers
    core::FileRange experts_range;

    const TensorRef* find(const std::string& n) const {
        auto it = tensors.find(n);
        return it == tensors.end() ? nullptr : &it->second;
    }
};

/// Opens the pack and fills `p`. False with `err` when it is not a gqamoe pack or is malformed.
bool open_pack(const std::string& path, Pack& p, std::string& err);

}  // namespace basalt::models::gqamoe
