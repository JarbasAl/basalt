// src/models/flint/kernels/attn_mma.cu - Flint's prompt attention and decode chunks on the shared 128-wide kernel
// (basalt/kernels/attn128.hpp).
#include "attn_split.cuh"
#include "basalt/models/flint/kernels.hpp"

#include <cuda_runtime.h>

namespace basalt::models::flint {

void attn_prompt(const AttnPrompt& p, int rows, void* stream) {
    if (rows <= 0) return;
    check_shape(p.sh);
    basalt::kernels::attn128_prompt({p.q, p.pos0, p.sinks, {p.sh.n_head, p.sh.n_kv, p.sh.window}, p.kv, p.out}, rows, stream);
}

void attn_chunks(const Attn& d, int rows, cudaStream_t st) {
    basalt::kernels::attn128_chunks(d.q, d.pos, {d.sh.n_head, d.sh.n_kv, d.sh.window}, d.kv, d.max_keys, d.scratch, rows, st);
}

}  // namespace basalt::models::flint
