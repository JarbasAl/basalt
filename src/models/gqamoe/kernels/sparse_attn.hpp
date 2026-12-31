// src/models/gqamoe/kernels/sparse_attn.hpp - block sparse attention (MiniMax Sparse Attention): an indexer picks, for
// every query and every KV head, the blocks of positions that the head group attends.
//
// Position p lives in cell p of the K, V and indexer key caches. A row at position p sees positions <= p only. Heads are
// 128 wide. Every pointer is device memory, activations are fp32, the caches fp16.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::gqamoe {

constexpr int kSparseHead = 128;
constexpr int kSparseGroupHeads = 16;   ///< the most query heads that share one KV head
constexpr int kSparseMaxBlocks = 32;    ///< the most blocks a row selects

/// The indexer's rows: x [T][H][128] RMS-normed by `w`, its first `rot` dims rotated NeoX style at position pos0 + t
/// (inv_freq: rot / 2 values). Writes fp32 rows to `out` [T][H][128] (queries), or, with H = 1, fp16 rows to
/// `cache` [cell][128] at cells pos0 + t (keys). One of the two is null.
void index_rows(const float* x, const float* w, float eps, const float* inv_freq, int rot, int64_t pos0, int T, int H,
                float* out, uint16_t* cache, cudaStream_t stream);

/// scores[t][h][b] = max over the positions of block b that row t sees of q[t][h] . key, for b < n_blocks; -inf for a
/// block it does not see. `block` is a multiple of 32, at most 1024; H at most 32.
void block_scores(const float* q, const uint16_t* keys, int64_t pos0, int T, int H, int block, int n_blocks, float* scores,
                  cudaStream_t stream);

/// ids[t][h][0 .. top_k) = the row's own block, the `local` - 1 before it, then the best of the earlier blocks by score
/// (the lower block on a tie), in rising order and padded with -1.
void select_blocks(const float* scores, int64_t pos0, int T, int H, int block, int n_blocks, int top_k, int local,
                   int32_t* ids, cudaStream_t stream);

/// out[t][head][128] = softmax(q . k / sqrt(128)) v over the selected blocks' positions up to pos0 + t, the heads
/// h * n_head / n_kv .. reading KV head h and its blocks ids[t][h]. k, v: [cell][n_kv][128].
void sparse_attend(const float* q, const uint16_t* k, const uint16_t* v, const int32_t* ids, int64_t pos0, int T,
                   int n_head, int n_kv, int block, int top_k, float* out, cudaStream_t stream);

}  // namespace basalt::models::gqamoe
