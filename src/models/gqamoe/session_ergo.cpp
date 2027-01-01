// src/models/gqamoe/session_ergo.cpp - what a gqamoe forward pass does differently for Ergo: the norm and residual scale
// that join a sublayer to the residual, the norms of the experts' outputs, and its prompt layers' shared expert.
#include "models/gqamoe/session.hpp"
#include "models/gqamoe/session_scratch.hpp"

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_sum.hpp"
#include "models/gqamoe/kernels/ops.hpp"
#include "models/gqamoe/model.hpp"

#include <algorithm>
#include <string>

namespace basalt::models::gqamoe {

bool GqaMoeSession::join(int layer, const char* norm, const char* scale, float* x, const float* sub, int T, std::string& err) {
    const Geometry& g = g_;
    const int E = g.n_embd;
    if (!g.ergo) {
        kernels::add_scaled(x, sub, nullptr, (int64_t) T * E, stream_);
        return true;
    }
    const DevTensor *w = need(layer, norm, err), *rs = need(layer, scale, err);
    if (!err.empty()) return false;
    kernels::rms_norm_rows(sub, (const float*) w->ptr, cur_->normed, T, E, g.rms_eps, stream_);
    scale_columns(x, (const float*) rs->ptr, T, E, stream_);
    kernels::add_scaled(x, cur_->normed, nullptr, (int64_t) T * E, stream_);
    return true;
}

void GqaMoeSession::norm_experts(const DevTensor& weights, kernels::RowPtrs& rows, const int32_t* ids, int n_rows) {
    const int E = g_.n_embd;
    kernels::norm_rows_by_expert(rows, ids, (const float*) weights.ptr, g_.rms_eps, n_rows, E, ex_rows_, stream_);
    for (int r = 0; r < n_rows; ++r) rows.p[r] = ex_rows_ + (size_t) r * E;
}

bool GqaMoeSession::norm_shared(int layer, const float* shared, float* out, int T, std::string& err) {
    const DevTensor* w = need(layer, "ffn_post_shexp_norm.weight", err);
    if (!w) return false;
    kernels::rms_norm_rows(shared, (const float*) w->ptr, out, T, g_.n_embd, g_.rms_eps, stream_);
    return true;
}

// The norm after the FFN takes the routed experts' sum together with the shared expert's output, so a prompt layer runs
// its shared expert after the routed ones, over the inputs span_moe kept.
bool GqaMoeSession::span_shared_after(int layer, float* X, int T, std::string& err) {
    const Geometry& g = g_;
    const int E = g.n_embd;
    for (int off = 0; off < T; off += kPromptChunk) {
        const int n = std::min(kPromptChunk, T - off);
        if (!mlp(layer, "_shexp", g.n_ff_shexp, snorm_ + (size_t) off * E, ws_->mix, n, err) ||
            !norm_shared(layer, ws_->mix, ws_->aux, n, err))
            return false;
        kernels::add_scaled(ws_->aux, sesum_ + (size_t) off * E, nullptr, (int64_t) n * E, stream_);
        if (!join(layer, "post_ffw_norm.weight", "ffn_resid_scale.weight", X + (size_t) off * E, ws_->aux, n, err)) return false;
    }
    return true;
}

}  // namespace basalt::models::gqamoe
