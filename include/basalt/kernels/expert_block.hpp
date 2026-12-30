// include/basalt/kernels/expert_block.hpp - the glue of one decode block of routed experts: the card's grouped plan, put on
// the device in the kernel's parameters, and the weighted sum of each token's expert rows, read from wherever the tier
// keeps them.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels {

/// Most experts a token routes to, and most expert rows one block sums: kBlockTokens of them.
constexpr int kMaxExpertsPerToken = 32;
constexpr int kBlockTokens = 4;
constexpr int kMaxSumRows = kBlockTokens * kMaxExpertsPerToken;

/// A block's expert rows in the order the sum reads them: token t's k-th pick is p[t * K + k]; never null.
struct RowPtrs {
    const float* p[kMaxSumRows];
};

/// out[t][i] = sum over k < K of w[t * K + k] * p[t * K + k][i], K ascending.
void weighted_sum_block(const RowPtrs& rows, const float* w, int n_tokens, int K, int n, float* out, cudaStream_t stream);

/// The grouped experts of one block, as native_expert_grouped reads them.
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

}  // namespace basalt::kernels
