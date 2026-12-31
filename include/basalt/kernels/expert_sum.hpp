// include/basalt/kernels/expert_sum.hpp - the last launches of a routed MoE block whose experts live in the shared
// tier: the weighted sum of a token's expert rows (read from wherever the tier keeps them), the block's plan upload, and
// a prompt span's per-expert rows added into their tokens' sums.
//
// Every activation is fp32 and every pointer device memory unless said otherwise; `stream` orders the launches.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels {

/// Most experts a token routes to here (Nemotron 3 Super: 22), and most expert rows one block sums: kBlockTokens of them.
constexpr int kMaxExpertsPerToken = 32;
constexpr int kBlockTokens = 4;
constexpr int kMaxSumRows = kBlockTokens * kMaxExpertsPerToken;

/// A block's expert rows in the order the sum reads them: token t's k-th pick is p[t * K + k]; never null.
struct RowPtrs {
    const float* p[kMaxSumRows];
};

/// Loads weighted_sum_block's module. Call it on an idle device: a module loads at the first launch of its kernels, and a
/// launch that loads one while the stream waits for the host never returns.
void load_weighted_sum_block();

/// out[t][i] = sum over k < K of w[t * K + k] * p[t * K + k][i], K ascending.
void weighted_sum_block(const RowPtrs& rows, const float* w, int n_tokens, int K, int n, float* out, cudaStream_t stream);

/// The grouped experts of one block, as kernels::native_expert_grouped reads them.
struct ExpertPlan {
    unsigned long long ptr[kMaxSumRows];
    int32_t start[kMaxSumRows + 1];
    int32_t ng[1];
    int32_t dst[kMaxSumRows];
    int32_t tok[kMaxSumRows];
};
constexpr int kPlanWords = (int) (sizeof(ExpertPlan) / 4);

/// dst[0..n_words) = src[0..n_words) for `src` in host memory, the words riding in the kernel's parameters.
void put_words(const void* src, void* dst, int n_words, cudaStream_t stream);

/// h[r][i] = max(s_up u[r][i], 0)^2 s_down over `rows` rows of n_ff values. Without `tails` the scales are 1; with them
/// row r belongs to expert q where bounds[q] <= r < bounds[q + 1] (q < n), whose NVFP4 FP32 scales are the 16 bytes at
/// tails + 16 q: {s_up, s_up, s_down, 0}.
void relu2_rows(const float* u, float* h, int64_t rows, int n_ff, const float* tails, const int32_t* bounds, int n,
                cudaStream_t stream);

/// out[tok[r]][i] += w[pair[r]] * rows[r][i] for r < n_rows: one expert's rows of a prompt span, whose tokens are all
/// different (`rows` and `out` n floats apart).
void scatter_rows_add(const float* rows, const int32_t* tok, const int32_t* pair, const float* w, int n_rows, int n, float* out,
                      cudaStream_t stream);

/// The widest row the two norms below take.
constexpr int kMaxNormWidth = 16384;

/// out[r] = x / sqrt(mean x^2 + eps) * table[ids[r]] for r < n_rows, where x is the n values at in.p[r] and table[e] the
/// n values at table + e * n: each expert's output normed, then scaled by that expert's weights. `ids` is on the device;
/// a row of out may be the row it reads.
void norm_rows_by_expert(const RowPtrs& in, const int32_t* ids, const float* table, float eps, int n_rows, int n, float* out,
                         cudaStream_t stream);

/// rows[r] = rows[r] / sqrt(mean rows[r]^2 + eps) * w for n_rows rows of n values, in place.
void norm_rows_inplace(float* rows, const float* w, int n_rows, int n, float eps, cudaStream_t stream);

}  // namespace basalt::kernels
