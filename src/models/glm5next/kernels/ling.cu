// src/models/glm5next/kernels/ling.cu - see ling.hpp. The reference is llama.cpp's bailingmoe3 and the release's
// modeling_bailing_moe_v3_3.py (BailingCSAIndexer._rotate, BailingMoeV3Gate.group_limited_topk).
#include "models/glm5next/kernels/ling.hpp"

namespace basalt::models::glm5next {
namespace {

__global__ void rope_rows_kernel(float* __restrict__ x, int stride, int offset, int rows_per_pos, int64_t pos0,
                                 int pos_step, float base, int gap) {
    const int row = blockIdx.x, i = threadIdx.x;
    float* v = x + (size_t) row * stride + offset + (gap == 1 ? 2 * i : i);
    const float theta = (float) (pos0 + (int64_t) (row / rows_per_pos) * pos_step) * powf(base, -2.0f * i / kRope);
    float s, c;
    sincosf(theta, &s, &c);
    const float a = v[0], b = v[gap];
    v[0] = a * c - b * s;
    v[gap] = b * c + a * s;
}

// One block per (token, head).
__global__ void gate_heads_kernel(float* __restrict__ x, const float* __restrict__ gate, int H, int V) {
    const int row = blockIdx.y * H + blockIdx.x;
    const float g = 1.0f / (1.0f + expf(-gate[row]));
    for (int i = threadIdx.x; i < V; i += blockDim.x) x[(size_t) row * V + i] *= g;
}

// One block per token: the threads make the keys, thread 0 does the two selections.
__global__ void __launch_bounds__(256) group_route_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                                                          int n, int groups, int used, int k, float scale,
                                                          int32_t* __restrict__ ids, float* __restrict__ weights) {
    __shared__ float s[kMaxGroupedExperts], key[kMaxGroupedExperts];
    const int t = blockIdx.x;
    for (int e = threadIdx.x; e < n; e += blockDim.x) {
        s[e] = 1.0f / (1.0f + expf(-logits[(size_t) t * n + e]));
        key[e] = s[e] + bias[e];
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    const int per = n / groups;
    float score[kMaxGroups];
    for (int g = 0; g < groups; ++g) {
        float a = -INFINITY, b = -INFINITY;
        for (int e = g * per; e < (g + 1) * per; ++e) {
            if (key[e] > a) { b = a; a = key[e]; }
            else if (key[e] > b) b = key[e];
        }
        score[g] = a + b;
    }
    bool in[kMaxGroups] = {};
    for (int u = 0; u < used; ++u) {
        int best = -1;
        for (int g = 0; g < groups; ++g)
            if (!in[g] && (best < 0 || score[g] > score[best])) best = g;
        in[best] = true;
    }
    for (int g = 0; g < groups; ++g)
        if (!in[g])
            for (int e = g * per; e < (g + 1) * per; ++e) key[e] = -INFINITY;
    float sum = 0.f;
    for (int r = 0; r < k; ++r) {
        int best = 0;
        for (int e = 1; e < n; ++e)
            if (key[e] > key[best]) best = e;
        key[best] = -INFINITY;
        ids[(size_t) t * k + r] = best;
        weights[(size_t) t * k + r] = s[best];
        sum += s[best];
    }
    for (int r = 0; r < k; ++r) weights[(size_t) t * k + r] *= scale / (sum + 1e-20f);
}

}  // namespace

void rope_rows(float* x, int stride, int offset, int rows, int rows_per_pos, int64_t pos0, int pos_step, float base,
               bool halves, cudaStream_t stream) {
    rope_rows_kernel<<<(unsigned) rows, kRope / 2, 0, stream>>>(x, stride, offset, rows_per_pos, pos0, pos_step, base,
                                                                halves ? kRope / 2 : 1);
}

void gate_heads(float* x, const float* gate, int T, int H, int V, cudaStream_t stream) {
    gate_heads_kernel<<<dim3((unsigned) H, (unsigned) T), 128, 0, stream>>>(x, gate, H, V);
}

void group_route(const float* logits, const float* bias, int T, int n_expert, int groups, int used, int k, float scale,
                 int32_t* ids, float* weights, cudaStream_t stream) {
    group_route_kernel<<<(unsigned) T, 256, 0, stream>>>(logits, bias, n_expert, groups, used, k, scale, ids, weights);
}

}  // namespace basalt::models::glm5next
