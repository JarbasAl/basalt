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

// y = x / sqrt(mean x^2 + eps) * w over n values, one row a block of 256 threads; y may be x.
__device__ void norm_row(const float* x, const float* w, float* y, int n, float eps) {
    __shared__ float red[8];
    float v[kMaxNormWidth / 256];
    float ss = 0.f;
    int m = 0;
    for (int c = threadIdx.x; c < n; c += 256, ++m) {
        v[m] = x[c];
        ss = fmaf(v[m], v[m], ss);
    }
    for (int d = 16; d > 0; d >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, d);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    float sum = 0.f;
    for (int i = 0; i < 8; ++i) sum += red[i];
    const float inv = rsqrtf(sum / (float) n + eps);
    m = 0;
    for (int c = threadIdx.x; c < n; c += 256, ++m) y[c] = v[m] * inv * w[c];
}

__global__ void k_norm_rows_by_expert(const RowPtrs in, const int32_t* ids, const float* table, float eps, int n, float* out) {
    const int r = blockIdx.x;
    norm_row(in.p[r], table + (size_t) ids[r] * n, out + (size_t) r * n, n, eps);
}

__global__ void k_norm_rows(float* rows, const float* w, int n, float eps) {
    float* x = rows + (size_t) blockIdx.x * n;
    norm_row(x, w, x, n, eps);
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

void norm_rows_by_expert(const RowPtrs& in, const int32_t* ids, const float* table, float eps, int n_rows, int n, float* out,
                         cudaStream_t stream) {
    if (n_rows <= 0) return;
    k_norm_rows_by_expert<<<(unsigned) n_rows, 256, 0, stream>>>(in, ids, table, eps, n, out);
}

void norm_rows_inplace(float* rows, const float* w, int n_rows, int n, float eps, cudaStream_t stream) {
    if (n_rows <= 0) return;
    k_norm_rows<<<(unsigned) n_rows, 256, 0, stream>>>(rows, w, n, eps);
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
