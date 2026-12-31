// src/models/gqamoe/session_sparse.cpp - MiniMax M3's block sparse attention: the indexer's projections, the blocks each
// row's KV heads pick, and the attention over them.
#include "models/gqamoe/session.hpp"

#include "basalt/kernels/dense_ops.hpp"
#include "models/gqamoe/kernels/sparse_attn.hpp"
#include "models/gqamoe/model.hpp"
#include "models/gqamoe/session_scratch.hpp"

#include <string>

namespace basalt::models::gqamoe {

bool GqaMoeSession::sparse_attention(int layer, const float* normed, int T, int64_t pos, std::string& err) {
    const Geometry& g = g_;
    const int E = g.n_embd, H = g.index_heads;
    const DevTensor *wq = need(layer, "indexer.q_proj.weight", err), *wk = need(layer, "indexer.k_proj.weight", err),
                    *qn = need(layer, "indexer.q_norm.weight", err), *kn = need(layer, "indexer.k_norm.weight", err);
    if (!err.empty()) return false;
    if (wq->type != 0 || wk->type != 0 || qn->type != 0 || kn->type != 0 ||
        wq->bytes != (uint64_t) E * H * kSparseHead * sizeof(float) || wk->bytes != (uint64_t) E * kSparseHead * sizeof(float)) {
        err = "gqamoe: layer " + std::to_string(layer) + "'s indexer is not the F32 projections of the geometry";
        return false;
    }
    Scratch* s = cur_;
    const LayerKv& kv = kv_[(size_t) layer];
    kernels::f32_rows_dot(normed, (const float*) wq->ptr, s->iq, T, H * kSparseHead, E, stream_);
    kernels::f32_rows_dot(normed, (const float*) wk->ptr, s->ik, T, kSparseHead, E, stream_);
    index_rows(s->iq, (const float*) qn->ptr, g.rms_eps, d_inv_freq_, g.full.rot, pos, T, H, s->iq, nullptr, stream_);
    index_rows(s->ik, (const float*) kn->ptr, g.rms_eps, d_inv_freq_, g.full.rot, pos, T, 1, nullptr, kv.idx, stream_);
    const int n_blocks = (int) ((pos + T - 1) / g.block) + 1;
    block_scores(s->iq, kv.idx, pos, T, H, g.block, n_blocks, s->scores, stream_);
    select_blocks(s->scores, pos, T, H, g.block, n_blocks, g.top_k, g.local_blocks, s->picked, stream_);
    sparse_attend(s->qr, kv.k, kv.v, s->picked, pos, T, g.full.n_head, g.full.n_head_kv, g.block, g.top_k, s->ao, stream_);
    return ck(cudaGetLastError(), "the sparse attention", err);
}

}  // namespace basalt::models::gqamoe
