// src/models/glm5next/kernels/ling.hpp - see ling.cu: what Ling 3.3 Flash (bailingmoe3) needs beside the glm5-next
// kernels - the rotary part of its MLA and indexer heads, the per-head output gate and the grouped expert choice.
// All buffers are fp32/int32 device pointers; `stream` orders the launches.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::glm5next {

constexpr int kRope = 64;              ///< the rotated dims of an MLA head and of an indexer head
constexpr int kMaxGroupedExperts = 512, kMaxGroups = 16;

/// Rotates, in place, the kRope dims at x[row * stride + offset], pair i by position * base^(-2i / kRope). Pair i is
/// dims (2i, 2i + 1), or (i, i + kRope / 2) with `halves`. Row r is at position pos0 + (r / rows_per_pos) * pos_step.
void rope_rows(float* x, int stride, int offset, int rows, int rows_per_pos, int64_t pos0, int pos_step, float base,
               bool halves, cudaStream_t stream);

/// x[t][h][d] *= sigmoid(gate[t][h]) over T tokens' H heads of V dims.
void gate_heads(float* x, const float* gate, int T, int H, int V, cudaStream_t stream);

/// The grouped expert choice. Per token: s = sigmoid(logits), the key s + bias; the experts lie in `groups` equal
/// groups, a group scores the sum of its two best keys, the `used` best groups stay, and the `k` best keys inside them
/// are picked (ties to the lower index). weights are the picks' s over their sum + 1e-20, times `scale`.
void group_route(const float* logits, const float* bias, int T, int n_expert, int groups, int used, int k, float scale,
                 int32_t* ids, float* weights, cudaStream_t stream);

}  // namespace basalt::models::glm5next
