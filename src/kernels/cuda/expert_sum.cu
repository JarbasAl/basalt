// src/kernels/cuda/expert_sum.cu - see expert_sum.hpp.
#include "basalt/kernels/expert_sum.hpp"

#include "basalt/kernels/cuda_launch.hpp"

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

__global__ void k_relu2_rows(const float* __restrict__ u, float* __restrict__ h, int n_ff, const float* __restrict__ tails,
                             const int32_t* __restrict__ bounds, int n) {
    const int64_t r = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_ff) return;
    float s_up = 1.f, s_down = 1.f;
    if (tails) {
        int q = 0;
        while (q + 1 < n && r >= bounds[q + 1]) ++q;
        s_up = tails[4 * q];
        s_down = tails[4 * q + 2];
    }
    const float v = fmaxf(s_up * u[r * n_ff + i], 0.f);
    h[r * n_ff + i] = v * v * s_down;
}

__global__ void k_scatter_rows_add(const float* __restrict__ rows, const int32_t* __restrict__ tok,
                                   const int32_t* __restrict__ pair, const float* __restrict__ w, int n,
                                   float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int r = blockIdx.y;
    float* o = out + (size_t) tok[r] * n + i;
    *o = fmaf(w[pair[r]], rows[(size_t) r * n + i], *o);
}

struct PutWords {
    int w[kPlanWords];
};

__global__ void k_put_words(const PutWords s, int* __restrict__ dst, int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = s.w[i];
}

}  // namespace

void load_weighted_sum_block() { cuda_launch::load_module<k_weighted_sum_block>(); }

void weighted_sum_block(const RowPtrs& rows, const float* w, int n_tokens, int K, int n, float* out, cudaStream_t stream) {
    k_weighted_sum_block<<<dim3((unsigned) ((n + 255) / 256), (unsigned) n_tokens), 256, 0, stream>>>(rows, w, K, n, out);
}

void put_words(const void* src, void* dst, int n_words, cudaStream_t stream) {
    PutWords s;
    std::memcpy(s.w, src, (size_t) n_words * 4);
    k_put_words<<<1, 256, 0, stream>>>(s, (int*) dst, n_words);
}

void relu2_rows(const float* u, float* h, int64_t rows, int n_ff, const float* tails, const int32_t* bounds, int n,
                cudaStream_t stream) {
    if (rows <= 0) return;
    k_relu2_rows<<<dim3((unsigned) ((n_ff + 255) / 256), (unsigned) rows), 256, 0, stream>>>(u, h, n_ff, tails, bounds, n);
}

void scatter_rows_add(const float* rows, const int32_t* tok, const int32_t* pair, const float* w, int n_rows, int n, float* out,
                      cudaStream_t stream) {
    for (int r0 = 0; r0 < n_rows; r0 += 65535) {   // grid.y
        const int nr = n_rows - r0 < 65535 ? n_rows - r0 : 65535;
        k_scatter_rows_add<<<dim3((unsigned) ((n + 255) / 256), (unsigned) nr), 256, 0, stream>>>(rows + (size_t) r0 * n, tok + r0,
                                                                                                    pair + r0, w, n, out);
    }
}

}  // namespace basalt::kernels
