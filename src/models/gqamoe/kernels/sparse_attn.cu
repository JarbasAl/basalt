// src/models/gqamoe/kernels/sparse_attn.cu - see sparse_attn.hpp.
#include "models/gqamoe/kernels/sparse_attn.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <math.h>

namespace basalt::models::gqamoe {
namespace {

constexpr int D = kSparseHead;
constexpr int kTile = 32;   // cells of a block read into shared memory at once, one per lane

__device__ __forceinline__ float fp16(uint16_t bits) { return __half2float(__ushort_as_half(bits)); }

__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float warp_add(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__global__ void __launch_bounds__(D) k_index_rows(const float* __restrict__ x, const float* __restrict__ w, float eps,
                                                  const float* __restrict__ inv_freq, int rot, int64_t pos0, int H,
                                                  float* __restrict__ out, uint16_t* __restrict__ cache) {
    __shared__ float row[D], sq[D / 32];
    const int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const size_t at = ((size_t) t * H + h) * D;
    const float v = x[at + i];
    const float s = warp_add(v * v);
    if ((i & 31) == 0) sq[i >> 5] = s;
    __syncthreads();
    float sum = 0.0f;
    for (int k = 0; k < D / 32; ++k) sum += sq[k];
    row[i] = v * rsqrtf(sum / D + eps) * w[i];
    __syncthreads();
    float r = row[i];
    if (i < rot) {
        const int half = rot / 2, p = i < half ? i : i - half;
        float sn, cs;
        sincosf((float) (pos0 + t) * inv_freq[p], &sn, &cs);
        r = i < half ? r * cs - row[i + half] * sn : r * cs + row[i - half] * sn;
    }
    if (out)
        out[at + i] = r;
    else
        cache[(size_t) (pos0 + t) * D + i] = __half_as_ushort(__float2half_rn(r));
}

// One block of the grid per (position block, row): thread c holds cell c and takes its dot with every indexer head.
__global__ void k_block_scores(const float* __restrict__ q, const uint16_t* __restrict__ keys, int64_t pos0, int H,
                               int block, int n_blocks, float* __restrict__ scores) {
    extern __shared__ float smem[];   // the row's queries [H][D], then each warp's maxima [block / 32][H]
    const int b = blockIdx.x, t = blockIdx.y, i = threadIdx.x, warps = block / 32;
    float* qs = smem;
    float* best = smem + (size_t) H * D;
    for (int k = i; k < H * D; k += block) qs[k] = q[(size_t) t * H * D + k];
    __syncthreads();
    const int64_t cell = (int64_t) b * block + i;
    const bool seen = cell <= pos0 + t;
    float key[D / 4];
    float acc[32];
    for (int h = 0; h < H; ++h) acc[h] = 0.0f;
    if (seen) {
        const uint32_t* kr = (const uint32_t*) (keys + (size_t) cell * D);
        for (int j = 0; j < D / 2; j += D / 8) {
#pragma unroll
            for (int u = 0; u < D / 8; ++u) {
                const uint32_t two = kr[j + u];
                key[2 * u] = fp16((uint16_t) two);
                key[2 * u + 1] = fp16((uint16_t) (two >> 16));
            }
            for (int h = 0; h < H; ++h) {
                const float* qh = qs + h * D + 2 * j;
#pragma unroll
                for (int u = 0; u < D / 4; ++u) acc[h] = fmaf(key[u], qh[u], acc[h]);
            }
        }
    }
    for (int h = 0; h < H; ++h) {
        const float m = warp_max(seen ? acc[h] : -INFINITY);
        if ((i & 31) == 0) best[(i >> 5) * H + h] = m;
    }
    __syncthreads();
    if (i < H) {
        float m = -INFINITY;
        for (int w = 0; w < warps; ++w) m = fmaxf(m, best[w * H + i]);
        scores[((size_t) t * H + i) * n_blocks + b] = m;
    }
}

__global__ void __launch_bounds__(128) k_select_blocks(const float* __restrict__ scores, int64_t pos0, int T, int H,
                                                       int block, int n_blocks, int top_k, int local,
                                                       int32_t* __restrict__ ids) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= T * H) return;
    const float* s = scores + (size_t) row * n_blocks;
    const int own = (int) ((pos0 + row / H) / block);
    const int forced = min(local, own + 1);
    const int want = min(top_k - forced, own + 1 - forced);   // of the blocks before the forced ones
    float best[kSparseMaxBlocks];
    int32_t at[kSparseMaxBlocks];
    int n = 0;
    for (int b = 0; b <= own - forced; ++b) {
        const float v = s[b];
        if (n == want && (want == 0 || v <= best[n - 1])) continue;
        int j = n < want ? n++ : n - 1;
        for (; j > 0 && best[j - 1] < v; --j) {
            best[j] = best[j - 1];
            at[j] = at[j - 1];
        }
        best[j] = v;
        at[j] = b;
    }
    for (int i = 1; i < n; ++i) {   // by position
        const int32_t v = at[i];
        int j = i;
        for (; j > 0 && at[j - 1] > v; --j) at[j] = at[j - 1];
        at[j] = v;
    }
    int32_t* out = ids + (size_t) row * top_k;
    for (int i = 0; i < n; ++i) out[i] = at[i];
    for (int i = 0; i < forced; ++i) out[n + i] = own - forced + 1 + i;
    for (int i = n + forced; i < top_k; ++i) out[i] = -1;
}

// One block of the grid per (KV head, row): warp w is query head w of the group, lane j holds cell j of the tile for the
// scores and values 4j .. 4j + 3 of the head's output.
__global__ void k_sparse_attend(const float* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
                                const int32_t* __restrict__ ids, int64_t pos0, int n_head, int n_kv, int block, int top_k,
                                float* __restrict__ out) {
    __shared__ float ks[kTile][D], vs[kTile][D], qs[kSparseGroupHeads][D], ps[kSparseGroupHeads][kTile];
    const int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x, w = i >> 5, lane = i & 31;
    const int group = n_head / n_kv, threads = group * 32;
    const size_t head = (size_t) t * n_head + (size_t) h * group;
    for (int a = i; a < group * D; a += threads) qs[a / D][a % D] = q[head * D + a];
    const int64_t pos = pos0 + t;
    const float scale = rsqrtf((float) D);
    float m = -INFINITY, sum = 0.0f, acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int32_t* list = ids + ((size_t) t * n_kv + h) * top_k;
    for (int n = 0; n < top_k && list[n] >= 0; ++n) {
        const int64_t first = (int64_t) list[n] * block;
        for (int c0 = 0; c0 < block && first + c0 <= pos; c0 += kTile) {
            const int64_t cell = first + c0;
            __syncthreads();
            for (int a = i; a < kTile * D; a += threads) {
                const int row = a / D, d = a % D;
                if (cell + row > pos) break;
                const size_t x = ((size_t) (cell + row) * n_kv + h) * D + d;
                ks[row][d] = fp16(k[x]);
                vs[row][d] = fp16(v[x]);
            }
            __syncthreads();
            const bool seen = cell + lane <= pos;
            float s = -INFINITY;
            if (seen) {
                float dot = 0.0f;
#pragma unroll 8
                for (int d = 0; d < D; ++d) dot = fmaf(qs[w][d], ks[lane][d], dot);
                s = dot * scale;
            }
            const float next = fmaxf(m, warp_max(s));
            const float keep = expf(m - next);
            const float p = seen ? expf(s - next) : 0.0f;
            m = next;
            sum = sum * keep + warp_add(p);
            ps[w][lane] = p;
            __syncwarp();
            const int valid = (int) min((int64_t) kTile, pos - cell + 1);
#pragma unroll
            for (int u = 0; u < 4; ++u) acc[u] *= keep;
            for (int j = 0; j < valid; ++j) {
                const float pj = ps[w][j];
#pragma unroll
                for (int u = 0; u < 4; ++u) acc[u] = fmaf(pj, vs[j][4 * lane + u], acc[u]);
            }
        }
    }
    const float inv = 1.0f / sum;
#pragma unroll
    for (int u = 0; u < 4; ++u) out[(head + w) * D + 4 * lane + u] = acc[u] * inv;
}

}  // namespace

void index_rows(const float* x, const float* w, float eps, const float* inv_freq, int rot, int64_t pos0, int T, int H,
                float* out, uint16_t* cache, cudaStream_t stream) {
    if (T <= 0) return;
    k_index_rows<<<dim3((unsigned) H, (unsigned) T), D, 0, stream>>>(x, w, eps, inv_freq, rot, pos0, H, out, cache);
}

void block_scores(const float* q, const uint16_t* keys, int64_t pos0, int T, int H, int block, int n_blocks, float* scores,
                  cudaStream_t stream) {
    if (T <= 0) return;
    const size_t smem = ((size_t) H * D + (size_t) (block / 32) * H) * sizeof(float);
    k_block_scores<<<dim3((unsigned) n_blocks, (unsigned) T), block, smem, stream>>>(q, keys, pos0, H, block, n_blocks,
                                                                                    scores);
}

void select_blocks(const float* scores, int64_t pos0, int T, int H, int block, int n_blocks, int top_k, int local,
                   int32_t* ids, cudaStream_t stream) {
    if (T <= 0) return;
    k_select_blocks<<<(unsigned) ((T * H + 127) / 128), 128, 0, stream>>>(scores, pos0, T, H, block, n_blocks, top_k, local, ids);
}

void sparse_attend(const float* q, const uint16_t* k, const uint16_t* v, const int32_t* ids, int64_t pos0, int T,
                   int n_head, int n_kv, int block, int top_k, float* out, cudaStream_t stream) {
    if (T <= 0) return;
    k_sparse_attend<<<dim3((unsigned) n_kv, (unsigned) T), n_head / n_kv * 32, 0, stream>>>(q, k, v, ids, pos0, n_head, n_kv,
                                                                                            block, top_k, out);
}

}  // namespace basalt::models::gqamoe
