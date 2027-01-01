// include/basalt/kernels/indexer.hpp - the sparse-attention indexer: pool scores from a token's multi-head query and
// the pooled keys, and the top-K of them. For token t and pool p:
//
//   acc[h] = sum_d iq[t][h][d] * pooled[p][d]                     (the head's dot, d in head_dim order)
//   score[t][p] = sum_h fmax(acc[h], 0) * (w[t][h] * w_scale)     (sum over heads, h ascending)
//
// A pool p is visible to token t when p < (pos[t] + 1) / pool - the pool of the token's own position is incomplete and
// not yet scored; a non-visible pool scores -INFINITY so the selection drops it. The selection keeps the K highest
// finite scores, ties to the lower pool index, ids ascending and padded with -1. A token's result does not depend on the
// other tokens of the call. All buffers are fp32/int32 device pointers; `stream` may be null (the call synchronises).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels {

/// Scores of every visible pool (pool = 1: every token cell). head_dim 128 with 32 heads has a fast path.
///   iq      [n_tokens][n_head][head_dim] the token's query heads
///   w       [n_tokens][n_head]           the head weights (before w_scale)
///   pooled  [n_pool][head_dim]           all pools' pooled keys (from kpool), shared across tokens
///   pos     [n_tokens] int32             each token's position
///   scores  [n_tokens][n_pool]           score, or -INFINITY where the pool is not visible
void idx_score(const float* iq, const float* w, const float* pooled, const int32_t* pos, float* scores, int n_tokens,
               int n_pool, int n_head, int head_dim, int pool, float w_scale, cudaStream_t stream);

///   scores [n_tokens][n_pool]  pool scores, -INFINITY where not visible
///   ids    [n_tokens][K]       selected pool ids, ascending, -1 after them
///   out_n  [n_tokens]          number of pools kept for each token
/// K must not exceed kIdxTopkMax.
constexpr int kIdxTopkMax = 2048;

void idx_select(const float* scores, int32_t* ids, int32_t* out_n, int n_tokens, int n_pool, int K,
                cudaStream_t stream);

}  // namespace basalt::kernels
