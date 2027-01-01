// src/models/gqamoe/kernels/indexer.hpp - the sparse indexer of the full layers (Step 5): its norms, the blocks'
// summaries and the choice of each query's blocks. The projections are BF16 products; every value here is the reference's
// BF16 or E4M3 value held as fp32 or fp16.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::gqamoe {

/// The indexer's key width; the summaries, the query heads and the keys have it.
constexpr int kIdxDim = 256;
/// The positions of one summarised block.
constexpr int kIdxBlock = 8;
/// The most indexer heads of one KV head that a selection scores.
constexpr int kMaxGroupHeads = 16;

/// In place, x [T][heads][256] at positions pos0 + t: BF16, normed per head, BF16, the first `rope` dims rotated NeoX-style
/// (theta), BF16. `bias` null: the query form, an RMS norm with weight 1 + w, the result rounded to E4M3 (what scores
/// read). `bias` set: the key form, a layer norm with weight w and that bias.
void indexer_norm(float* x, int T, int heads, const float* w, const float* bias, float eps, int64_t pos0, float theta,
                  int rope, cudaStream_t stream);

/// ring[(pos0 + t) % cells] = {k[t], BF16(z[t])}: [cells][512] fp32. Rows whose block is not yet full wait here.
void indexer_store(const float* k, const float* z, float* ring, int64_t cells, int64_t pos0, int T, cudaStream_t stream);

/// The summaries of blocks block0 .. block0 + n - 1 into sum [..][256] (fp16 holding E4M3 values): per dim the mean of the
/// block's 8 keys weighted by exp(z - max), max over the whole block, BF16, E4M3.
void indexer_summaries(const float* ring, int64_t cells, uint16_t* sum, int64_t block0, int n, cudaStream_t stream);

/// The cells row t (position pos0 + t) attends through KV head g: of the blocks before its own, the `top_k` with the
/// highest score sum_h max(0, q_h . s) w_h over the head's heads/n_kv indexer heads (w BF16, times
/// (heads/n_kv)^-0.5; a tie keeps the lower block), in ascending order, then the positions of its own block up to its own.
/// list [T n_kv][stride] positions, count [T n_kv]; scores is scratch [T n_kv][max_blocks], stride >= (top_k + 1) 8.
void indexer_select(const float* q, const float* w, const uint16_t* sum, int64_t pos0, int T, int heads, int n_kv, int top_k,
                    float* scores, int64_t max_blocks, int32_t* list, int64_t stride, int32_t* count, cudaStream_t stream);

}  // namespace basalt::models::gqamoe
