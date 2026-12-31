// src/models/gqamoe/kernels/ops.cu - see ops.hpp.
#include "models/gqamoe/kernels/ops.hpp"

#include <cuda_runtime.h>

namespace basalt::models::gqamoe {
namespace {

__global__ void k_fill_positions(int32_t* __restrict__ pos, int64_t pos0, int T) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    for (int a = 0; a < 3; ++a) pos[t * 3 + a] = (int32_t) (pos0 + t);
}

__global__ void k_head_gate(float* __restrict__ x, const float* __restrict__ gate, int n_head, int hd) {
    const int h = blockIdx.x, t = blockIdx.y;
    const float s = 1.0f / (1.0f + __expf(-gate[(size_t) t * n_head + h]));
    float* xr = x + ((size_t) t * n_head + h) * hd;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) xr[d] *= s;
}

__global__ void k_swiglu(const float* __restrict__ g, const float* __restrict__ u, float limit, float* __restrict__ h, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = g[i] / (1.0f + __expf(-g[i])), v = u[i];
    if (limit > 0.0f) {
        a = fminf(a, limit);
        v = fmaxf(fminf(v, limit), -limit);
    }
    h[i] = a * v;
}

__global__ void k_scale_columns(float* __restrict__ x, const float* __restrict__ scale, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[(size_t) blockIdx.y * n + i] *= scale[i];
}

__global__ void k_deinterleave(float* x, int hd) {
    float* h = x + (size_t) blockIdx.x * hd;
    const int i = threadIdx.x;
    const float v = i < hd ? h[i] : 0.f;
    __syncthreads();
    if (i < hd) h[i / 2 + (i & 1) * (hd / 2)] = v;
}

}  // namespace

void fill_positions(int32_t* pos, int64_t pos0, int T, cudaStream_t stream) {
    if (T <= 0) return;
    k_fill_positions<<<(unsigned) ((T + 255) / 256), 256, 0, stream>>>(pos, pos0, T);
}

void head_gate(float* x, const float* gate, int T, int n_head, int hd, cudaStream_t stream) {
    if (T <= 0) return;
    k_head_gate<<<dim3((unsigned) n_head, (unsigned) T), 128, 0, stream>>>(x, gate, n_head, hd);
}

void swiglu(const float* g, const float* u, float limit, float* h, int64_t n, cudaStream_t stream) {
    if (n <= 0) return;
    k_swiglu<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(g, u, limit, h, n);
}

void scale_columns(float* x, const float* scale, int rows, int n, cudaStream_t stream) {
    if (rows <= 0) return;
    k_scale_columns<<<dim3((unsigned) ((n + 255) / 256), (unsigned) rows), 256, 0, stream>>>(x, scale, n);
}

void deinterleave_heads(float* x, int heads, int hd, cudaStream_t stream) {
    if (heads <= 0) return;
    k_deinterleave<<<(unsigned) heads, 256, 0, stream>>>(x, hd);
}

}  // namespace basalt::models::gqamoe
