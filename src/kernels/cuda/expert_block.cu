// src/kernels/cuda/expert_block.cu - see basalt/kernels/expert_block.hpp.
#include "basalt/kernels/expert_block.hpp"

#include <cmath>
#include <cstring>

namespace basalt::kernels {
namespace {

__global__ void k_weighted_sum_block(RowPtrs r, const float* __restrict__ w, int K, int n, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int t = blockIdx.y;
    float v[kMaxExpertsPerToken];
#pragma unroll
    for (int k = 0; k < kMaxExpertsPerToken; ++k) v[k] = k < K ? r.p[t * K + k][i] : 0.f;   // all loads in flight first
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < kMaxExpertsPerToken; ++k)
        if (k < K) s = fmaf(w[(size_t) t * K + k], v[k], s);
    out[(size_t) t * n + i] = s;
}

struct PutWords {
    int w[kPlanWords];
};

__global__ void k_put_words(const PutWords s, int* __restrict__ dst, int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = s.w[i];
}

}  // namespace

void weighted_sum_block(const RowPtrs& rows, const float* w, int n_tokens, int K, int n, float* out, cudaStream_t stream) {
    k_weighted_sum_block<<<dim3((unsigned) ((n + 255) / 256), (unsigned) n_tokens), 256, 0, stream>>>(rows, w, K, n, out);
}

void put_words(const void* src, void* dst, int n_words, cudaStream_t stream) {
    PutWords s;
    std::memcpy(s.w, src, (size_t) n_words * 4);
    k_put_words<<<1, 256, 0, stream>>>(s, (int*) dst, n_words);
}

}  // namespace basalt::kernels
