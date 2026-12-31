// src/models/mladsa/pack.hpp - the mladsa .basalt pack as the loader sees it: geometry, the tensor table and the
// routed-experts layout, all read from the pack's meta section. meta.geometry carries the whole `deepseek32.*` GGUF block
// with the prefix stripped (`glm-loop.*` for GLM-5.4). A routed expert's blob is [gate | up | down].
#pragma once

#include "basalt/core/model_file.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::mladsa {

struct Geometry {
    int n_layers = 0;                    ///< without the drafter's
    int n_embd = 0, n_vocab = 0;
    int n_head = 0, q_lora = 0;
    int nope = 0;                        ///< a query head's dims before the rotated ones
    int v_dim = 0;                       ///< a head's value width behind wv_b
    int idx_heads = 0, top_k = 0;
    int n_expert = 0, n_used = 0, n_shared = 0, n_ff_exp = 0, n_ff = 0;
    int n_dense = 0;                     ///< leading layers with a dense SwiGLU MLP
    float expert_scale = 1.f;
    float rms_eps = 1e-5f;
    float freq_base = 1e5f, rope_factor = 1.f, orig_ctx = 0.f, beta_fast = 32.f, beta_slow = 1.f;
    float yarn_log_mul = 1.f;            ///< scales the temperature's log term
    int64_t context_length = 0;
    int loop_start = 0, loop_end = 0;    ///< the layers that run two times (none: equal)
    int window = 0;                      ///< the second cycle's window over its own cache
    bool idx_pairs = false;              ///< the indexer rotates dims (2i, 2i + 1), else (i, i + kRope / 2)
    int loop_width() const { return loop_end - loop_start; }
    std::vector<uint8_t> full;           ///< per layer: it has an indexer of its own
    int count_full() const {
        int n = 0;
        for (uint8_t f : full) n += f;
        return n;
    }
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
    std::vector<ExpertLayer> experts;          ///< by layer; empty entries for the layers without experts
    core::FileRange experts_range;

    const TensorRef* find(const std::string& n) const {
        auto it = tensors.find(n);
        return it == tensors.end() ? nullptr : &it->second;
    }
};

/// Opens the pack and fills `p`. False with `err` when it is not a mladsa pack or is malformed.
bool open_pack(const std::string& path, Pack& p, std::string& err);

}  // namespace basalt::models::mladsa
