// src/models/gqamoe/indexer.hpp - the full layers' sparse indexer (Step 5). Per full layer: its keys of the last rows, and
// one summary for every block of 8 positions so far. Each KV head's 16 query heads attend the top_k blocks its indexer
// heads score highest and the query's own block; with no more than top_k blocks before it, a row attends everything and
// takes the dense path. A block's summary depends on its own rows alone, so a session that goes back only recomputes.
#pragma once

#include "basalt/kernels/window_gemm.hpp"
#include "models/gqamoe/pack.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::gqamoe {

class GqaMoeModel;

class Indexer {
public:
    Indexer() = default;
    Indexer(const Indexer&) = delete;
    Indexer& operator=(const Indexer&) = delete;
    ~Indexer();
    bool init(GqaMoeModel& model, const Geometry& g, int64_t context, int max_rows, cudaStream_t stream, std::string& err);
    /// The rows of a pass at positions from `pos` that attend everything.
    int dense_rows(int64_t pos, int T) const;
    /// The indexer of full layer `layer` over its attention inputs normed[T][E] at positions pos ..: keys kept, blocks
    /// that fill summarised. `q_first` >= 0: also the queries of rows q_first .. T - 1, for attend().
    bool index(int layer, const float* normed, int64_t pos, int T, int q_first);
    /// The sparse attention of the rows index() took queries for, over the layer's cache: q[n][NH][hd] is their rows of
    /// the prepared queries, out likewise. `wide`: a prompt chunk's split count.
    void attend(int layer, const float* q, const uint16_t* k_cache, const uint16_t* v_cache, int64_t cap, int64_t pos, int n,
                float* out, bool wide);

private:
    struct Layer {
        const float *q_norm = nullptr, *k_norm = nullptr, *k_bias = nullptr;
        const void *wq = nullptr, *wk = nullptr, *wz = nullptr;
        const void* proj = nullptr; // F32
        uint16_t* ww = nullptr;     // proj as BF16, made at the first pass
        float* ring = nullptr;      // [cells][512]: k and z of the last rows
        uint16_t* sum = nullptr;    // [blocks][256]
        bool ready = false;         // ww is made
    };
    bool round_proj(Layer& L);
    Geometry g_;
    std::vector<Layer> layers_;   // by layer; empty for a sliding one
    cudaStream_t stream_ = nullptr;
    int64_t max_blocks_ = 0, cells_ = 0, stride_ = 0;
    int q_first_ = 0;
    void* act_ = nullptr;
    float *iq_ = nullptr, *ik_ = nullptr, *iz_ = nullptr, *iw_ = nullptr;
    float *scores_ = nullptr, *att_ = nullptr;
    int32_t *list_ = nullptr, *count_ = nullptr;
    kernels::wgemm::Workspace ws_;
    std::vector<void*> blocks_;
};

}  // namespace basalt::models::gqamoe
