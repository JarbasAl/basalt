// src/models/gqamoe/kernels/ops.hpp - the gqamoe layers' own element-wise kernels; attention, norms, rotation, the router
// and the experts are the shared ones.
//
// Every activation is fp32 and every pointer device memory; `stream` orders the launches.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::gqamoe {

/// The rows' positions pos0 + t as the rotation reads them, [T][3] (t, h, w all the same).
void fill_positions(int32_t* pos, int64_t pos0, int T, cudaStream_t stream);

/// x[t][h][d] *= sigmoid(gate[t][h]) for heads of `hd` values: each head's output times its gate.
void head_gate(float* x, const float* gate, int T, int n_head, int hd, cudaStream_t stream);

/// h[i] = a * u[i] over n values, with a = silu(g[i]) and, when limit > 0, a = min(a, limit) and u clamped to +-limit
/// (the clamp the release applies to the activation and to up).
void swiglu(const float* g, const float* u, float limit, float* h, int64_t n, cudaStream_t stream);

/// x[r][c] *= scale[c] over `rows` rows of n values.
void scale_columns(float* x, const float* scale, int rows, int n, cudaStream_t stream);

/// Each head of `hd` values, in place: value 2i moves to i and value 2i + 1 to hd / 2 + i, so the rotation of the pairs
/// (i, hd / 2 + i) rotates the heads' pairs (2i, 2i + 1). `x` holds `heads` heads.
void deinterleave_heads(float* x, int heads, int hd, cudaStream_t stream);

}  // namespace basalt::models::gqamoe
