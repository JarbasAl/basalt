// src/models/gqamoe/kernels/indexer.cu - see indexer.hpp.
#include "models/gqamoe/kernels/indexer.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace basalt::models::gqamoe {
namespace {

__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// E4M3 as the reference rounds: to the nearest step (ties to even), at most 448, NaN past the format's last midpoint
__device__ __forceinline__ float e4m3r(float x) {
    const float a = fabsf(x);
    if (a == 0.0f || !isfinite(a)) return x;
    if (a > 464.0f) return NAN;
    int e;
    frexpf(a, &e);
    const float step = ldexpf(1.0f, max(e - 4, -9));
    return copysignf(fminf(448.0f, rintf(a / step) * step), x);
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__global__ void __launch_bounds__(kIdxDim) k_norm_rope(float* x, int heads, const float* __restrict__ w,
                                                       const float* __restrict__ bias, float eps, int64_t pos0, float theta,
                                                       int rope) {
    __shared__ float sum[kIdxDim], sq[kIdxDim], normed[kIdxDim];
    const int d = threadIdx.x, t = blockIdx.x, h = blockIdx.y;
    float* row = x + ((size_t) t * heads + h) * kIdxDim;
    const float v = bf16r(row[d]);
    sum[d] = v;
    sq[d] = v * v;
    // a pairwise tree over the indices, the reference's order of additions
    for (int s = kIdxDim / 2; s; s >>= 1) {
        __syncthreads();
        if (d < s) {
            sum[d] += sum[d + s];
            sq[d] += sq[d + s];
        }
    }
    __syncthreads();
    const float mean = bias ? sum[0] / kIdxDim : 0.0f;
    const float rs = 1.0f / sqrtf(sq[0] / kIdxDim - mean * mean + eps);
    const float y = bf16r((v - mean) * rs * (bf16r(w[d]) + (bias ? 0.0f : 1.0f)) + (bias ? bf16r(bias[d]) : 0.0f));
    normed[d] = y;
    __syncthreads();
    float out = y;
    const int half = rope / 2;
    if (d < rope) {
        const int i = d < half ? d : d - half;
        const float ang = (float) (pos0 + t) * (1.0f / powf(theta, (float) i / (float) half));
        const float c = bf16r(cosf(ang)), s = bf16r(sinf(ang));
        out = bf16r(d < half ? y * c - normed[d + half] * s : normed[d - half] * s + y * c);
    }
    row[d] = bias ? out : e4m3r(out);
}

__global__ void k_store(const float* __restrict__ k, const float* __restrict__ z, float* __restrict__ ring, int64_t cells,
                        int64_t pos0) {
    const int d = threadIdx.x, t = blockIdx.x;
    float* cell = ring + (size_t) ((pos0 + t) % cells) * 2 * kIdxDim;
    cell[d] = k[(size_t) t * kIdxDim + d];
    cell[kIdxDim + d] = bf16r(z[(size_t) t * kIdxDim + d]);
}

__global__ void __launch_bounds__(kIdxDim) k_summaries(const float* __restrict__ ring, int64_t cells, uint16_t* __restrict__ sum,
                                                       int64_t block0) {
    __shared__ float red[kIdxDim / 32];
    const int d = threadIdx.x, lane = d & 31, warp = d >> 5;
    const int64_t block = block0 + blockIdx.x;
    const float* cell[kIdxBlock];
    float m = -INFINITY;
#pragma unroll
    for (int t = 0; t < kIdxBlock; ++t) {
        cell[t] = ring + (size_t) ((block * kIdxBlock + t) % cells) * 2 * kIdxDim;
        m = fmaxf(m, cell[t][kIdxDim + d]);
    }
    m = warp_max(m);
    if (lane == 0) red[warp] = m;
    __syncthreads();
    for (int i = 0; i < kIdxDim / 32; ++i) m = fmaxf(m, red[i]);
    float num = 0.0f, den = 0.0f;
#pragma unroll
    for (int t = 0; t < kIdxBlock; ++t) {
        const float w = expf(cell[t][kIdxDim + d] - m);
        num += w * cell[t][d];
        den += w;
    }
    const float v = e4m3r(bf16r(den > 0.0f ? num / fmaxf(den, 1e-20f) : 0.0f));
    sum[(size_t) block * kIdxDim + d] = __half_as_ushort(__float2half_rn(v));
}

constexpr int kSelThreads = 256;
constexpr int kMaxGroupHeads = 16;   // indexer heads of one KV head

// The key that orders scores as numbers (-0 equals +0).
__device__ __forceinline__ unsigned score_key(float s) {
    const unsigned b = __float_as_uint(s + 0.0f);
    return s < 0.0f ? ~b : b | 0x80000000u;
}

// Block (row t, KV head g): score every earlier block, find the top_k-th key by a radix pass per byte, write the chosen
// positions in ascending order.
__global__ void __launch_bounds__(kSelThreads) k_select(const float* __restrict__ q, const float* __restrict__ w,
                                                        const uint16_t* __restrict__ sum, int64_t pos0, int heads, int n_kv,
                                                        int top_k, float* __restrict__ scores, int64_t max_blocks,
                                                        int32_t* __restrict__ list, int64_t stride, int32_t* __restrict__ count) {
    __shared__ float qs[kMaxGroupHeads][kIdxDim];
    __shared__ unsigned hist[256], keys[kSelThreads];
    __shared__ unsigned prefix, remaining;
    __shared__ int n_sel, ties;
    __shared__ int slot[kSelThreads];
    const int tid = threadIdx.x, t = blockIdx.x, g = blockIdx.y, hpg = heads / n_kv;
    const int64_t pos = pos0 + t, blocks = pos / kIdxBlock;   // the blocks before the row's own
    int32_t* out = list + (size_t) (t * n_kv + g) * stride;
    int64_t chosen = blocks;
    if (blocks > top_k) {
        chosen = top_k;
        for (int i = tid; i < hpg * kIdxDim; i += kSelThreads)
            qs[i / kIdxDim][i % kIdxDim] = q[((size_t) t * heads + g * hpg) * kIdxDim + i];
        __syncthreads();
        const float prescale = rsqrtf((float) hpg);
        float wh[kMaxGroupHeads];
        for (int h = 0; h < hpg; ++h) wh[h] = bf16r(w[(size_t) t * heads + g * hpg + h]) * prescale;
        float* sc = scores + (size_t) (t * n_kv + g) * max_blocks;
        for (int64_t r = tid; r < blocks; r += kSelThreads) {
            const __half2* s = reinterpret_cast<const __half2*>(sum + (size_t) r * kIdxDim);
            float dot[kMaxGroupHeads];
            for (int h = 0; h < hpg; ++h) dot[h] = 0.0f;
            for (int d = 0; d < kIdxDim; d += 2) {
                const float2 v = __half22float2(s[d / 2]);
                for (int h = 0; h < hpg; ++h) {
                    dot[h] += qs[h][d] * v.x;
                    dot[h] += qs[h][d + 1] * v.y;
                }
            }
            float score = 0.0f;
            for (int h = 0; h < hpg; ++h) score += fmaxf(0.0f, dot[h]) * wh[h];
            sc[r] = score;
        }
        __syncthreads();
        if (tid == 0) {
            prefix = 0;
            remaining = (unsigned) top_k;
        }
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (int i = tid; i < 256; i += kSelThreads) hist[i] = 0;
            __syncthreads();
            const unsigned above = shift == 24 ? 0u : 0xffffffffu << (shift + 8);
            for (int64_t r = tid; r < blocks; r += kSelThreads) {
                const unsigned k = score_key(sc[r]);
                if ((k & above) == prefix) atomicAdd(&hist[(k >> shift) & 255u], 1u);
            }
            __syncthreads();
            if (tid == 0) {
                unsigned seen = 0;
                int b = 255;
                while (b > 0 && seen + hist[b] < remaining) seen += hist[b--];
                prefix |= (unsigned) b << shift;
                remaining -= seen;
            }
            __syncthreads();
        }
        // `prefix` is the top_k-th key: everything above it, and the first `remaining` blocks that hold it
        if (tid == 0) {
            n_sel = 0;
            ties = 0;
        }
        for (int64_t base = 0; base < blocks; base += kSelThreads) {
            keys[tid] = base + tid < blocks ? score_key(sc[base + tid]) : 0u;
            __syncthreads();
            if (tid == 0) {
                const int n = (int) min((int64_t) kSelThreads, blocks - base);
                for (int i = 0; i < n; ++i) {
                    bool take = keys[i] > prefix;
                    if (keys[i] == prefix) take = (unsigned) ties++ < remaining;
                    slot[i] = take ? n_sel++ : -1;
                }
                for (int i = n; i < kSelThreads; ++i) slot[i] = -1;
            }
            __syncthreads();
            if (slot[tid] >= 0)
                for (int j = 0; j < kIdxBlock; ++j) out[slot[tid] * kIdxBlock + j] = (int32_t) ((base + tid) * kIdxBlock + j);
            __syncthreads();
        }
    } else {
        for (int64_t i = tid; i < blocks * kIdxBlock; i += kSelThreads) out[i] = (int32_t) i;
    }
    if (tid < kIdxBlock && blocks * kIdxBlock + tid <= pos) out[chosen * kIdxBlock + tid] = (int32_t) (blocks * kIdxBlock + tid);
    if (tid == 0) count[t * n_kv + g] = (int32_t) (chosen * kIdxBlock + pos % kIdxBlock + 1);
}

}  // namespace

void indexer_norm(float* x, int T, int heads, const float* w, const float* bias, float eps, int64_t pos0, float theta,
                  int rope, cudaStream_t stream) {
    if (T <= 0) return;
    k_norm_rope<<<dim3((unsigned) T, (unsigned) heads), kIdxDim, 0, stream>>>(x, heads, w, bias, eps, pos0, theta, rope);
}

void indexer_store(const float* k, const float* z, float* ring, int64_t cells, int64_t pos0, int T, cudaStream_t stream) {
    if (T <= 0) return;
    k_store<<<(unsigned) T, kIdxDim, 0, stream>>>(k, z, ring, cells, pos0);
}

void indexer_summaries(const float* ring, int64_t cells, uint16_t* sum, int64_t block0, int n, cudaStream_t stream) {
    if (n <= 0) return;
    k_summaries<<<(unsigned) n, kIdxDim, 0, stream>>>(ring, cells, sum, block0);
}

void indexer_select(const float* q, const float* w, const uint16_t* sum, int64_t pos0, int T, int heads, int n_kv, int top_k,
                    float* scores, int64_t max_blocks, int32_t* list, int64_t stride, int32_t* count, cudaStream_t stream) {
    if (T <= 0) return;
    k_select<<<dim3((unsigned) T, (unsigned) n_kv), kSelThreads, 0, stream>>>(q, w, sum, pos0, heads, n_kv, top_k, scores,
                                                                             max_blocks, list, stride, count);
}

}  // namespace basalt::models::gqamoe
