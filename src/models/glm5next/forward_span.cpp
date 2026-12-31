// src/models/glm5next/forward_span.cpp - see GlmForward::run_span: the layer loop outside, the dense chunks inside.
#include "models/glm5next/forward.hpp"
#include "models/glm5next/forward_scratch.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/mhc.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "models/glm5next/kernels/expert_sum.hpp"
#include "models/glm5next/model.hpp"
#include "models/glm5next/prefill_plan.hpp"
#include "models/glm5next/prompt_moe.hpp"
#include "models/glm5next/session.hpp"

#include <algorithm>

namespace basalt::models::glm5next {

bool GlmForward::set_positions(int64_t pos, int n, std::string& err) {
    host_pos_.resize((size_t) n);
    host_len_.resize((size_t) n);
    for (int t = 0; t < n; ++t) {
        host_pos_[(size_t) t] = (int32_t) (pos + t);
        host_len_[(size_t) t] = (int32_t) (pos + t + 1);
    }
    return ck(cudaMemcpyAsync(s_->pos_i32, host_pos_.data(), (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice,
                              session_.stream()), "positions", err) &&
           ck(cudaMemcpyAsync(s_->cache_len, host_len_.data(), (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice,
                              session_.stream()), "cache lengths", err);
}

bool GlmForward::run_span(const int32_t* tokens, int T, int64_t pos, const std::function<bool(int)>& go, bool& cancelled,
                          std::string& err) {
    cancelled = false;
    core::ExpertTier* tier = model_.tier();
    if (!ok_ || !prompt_ || !tier || drafts_ || T <= prefillp::kSpanChunk || T > prefillp::kMaxSpan || pos < 0 ||
        (uint64_t) pos + (uint64_t) T > session_.caches().context()) {
        err = "glm5next forward: a prompt span this pass cannot read";
        return false;
    }
    const int C = prefillp::kSpanChunk;
    if ((cap_ < C || span_ < T) && !grow(C, err, T)) return false;
    if (!h_span_ids_ && !ck(cudaHostAlloc(reinterpret_cast<void**>(&h_span_ids_),
                                          (size_t) prefillp::kMaxSpan * geo_.n_used * sizeof(int32_t),
                                          cudaHostAllocDefault), "pinned expert ids", err))
        return false;
    kda_first_pos_ = -1;
    kda_end_ = pos + T;
    tier->begin_token(T);
    tier->settle();   // a prompt reads the places, so the copies land first
    prompt_->ring_begin(T);

    Scratch* s = s_;
    cudaStream_t stream = session_.stream();
    const int E = geo_.n_embd, K = geo_.n_used, streams = geo_.hc_count ? kernels::kHcMult : 1;
    const bool hc = geo_.hc_count > 0;
    float* x = s->streams[0];
    float* other = s->streams[1];
    const size_t XE = (size_t) streams * E;   // a token's residual
    for (int off = 0; off < T; off += C) {
        const int n = std::min(C, T - off);
        if (!embed(tokens + off, n, s->normed, err)) return false;
        for (int i = 0; i < streams; ++i)
            if (!ck(cudaMemcpy2DAsync(x + (size_t) off * XE + (size_t) i * E, XE * sizeof(float), s->normed,
                                      E * sizeof(float), E * sizeof(float), n, cudaMemcpyDeviceToDevice, stream),
                    "streams", err)) return false;
    }

    kernels::HcArgs hca;
    hca.n_embd = E;
    hca.rms_eps = geo_.rms_eps;
    hca.hc_eps = geo_.hc_eps;
    hca.sinkhorn_iters = geo_.sinkhorn_iters;

    int kda_layer = 0, mla_layer = 0;
    for (int il = 0, nl = geo_.n_model_layers(); il < nl; ++il) {
        if (!go(il)) {
            cancelled = true;
            return true;
        }
        const bool moe = il >= geo_.leading_dense, mla = geo_.is_mla(il);
        const float *aw = weight(il, "attn_norm.weight", err), *fw = weight(il, "ffn_norm.weight", err);
        const float *hfn = nullptr, *hsc = nullptr, *hbs = nullptr, *ffn = nullptr, *fsc = nullptr, *fbs = nullptr;
        if (hc) {
            hfn = weight(il, "hc_attn_fn.weight", err);
            hsc = weight(il, "hc_attn_scale.weight", err);
            hbs = weight(il, "hc_attn_base.weight", err);
            ffn = weight(il, "hc_ffn_fn.weight", err);
            fsc = weight(il, "hc_ffn_scale.weight", err);
            fbs = weight(il, "hc_ffn_base.weight", err);
            if (!hfn || !hsc || !hbs || !ffn || !fsc || !fbs) return false;
        }
        if (!aw || !fw) return false;
        const float clamp_exp = il < (int) geo_.clamp_exp.size() ? geo_.clamp_exp[(size_t) il] : 0.f;
        const float clamp_shexp = il < (int) geo_.clamp_shexp.size() ? geo_.clamp_shexp[(size_t) il] : 0.f;
        // the FFN's output of a chunk, merged into the residual
        const auto merge = [&](const float* ffn_out, int off, int n) {
            if (hc)
                kernels::hc_post(ffn_out, other + (size_t) off * XE, s->coef_f + (size_t) off * kernels::kHcCoef,
                                 kernels::kHcCoef, n, E, x + (size_t) off * XE, stream);
            else
                kernels::add_inplace(x + (size_t) off * E, ffn_out, (int64_t) n * E, stream);
        };
        for (int off = 0; off < T; off += C) {
            const int n = std::min(C, T - off);
            float* xc = x + (size_t) off * XE;
            if (!set_positions(pos + off, n, err)) return false;
            if (hc) {
                kernels::hc_mixes(xc, hfn, hsc, hbs, n, hca, s->hc_ws, s->coef_a, stream);
                kernels::hc_pre_rms_norm(xc, s->coef_a, kernels::kHcCoef, aw, n, E, geo_.rms_eps, s->cur, s->normed, stream);
            } else {
                kernels::rms_norm_rows(xc, aw, n, E, geo_.rms_eps, s->normed, stream);
            }
            if (mla ? !mla_attention(il, mla_layer, s->normed, n, pos + off, err)
                    : !kda_attention(il, kda_layer, s->normed, n, err))
                return false;
            if (hc) {
                float* oc = other + (size_t) off * XE;
                float* coef = s->coef_f + (size_t) off * kernels::kHcCoef;
                kernels::hc_post(s->attn_out, xc, s->coef_a, kernels::kHcCoef, n, E, oc, stream);
                kernels::hc_mixes(oc, ffn, fsc, fbs, n, hca, s->hc_ws, coef, stream);
                kernels::hc_pre_rms_norm(oc, coef, kernels::kHcCoef, fw, n, E, geo_.rms_eps, s->cur, s->normed, stream);
            } else {
                kernels::add_inplace(xc, s->attn_out, (int64_t) n * E, stream);
                kernels::rms_norm_rows(xc, fw, n, E, geo_.rms_eps, s->normed, stream);
            }
            if (!moe) {
                if (!mlp(il, s->normed, n, err)) return false;
                merge(s->ffn_out, off, n);
                continue;
            }
            if (!route(il, s->normed, n, err) || !shared_rows(il, s->normed, n, clamp_shexp, err) ||
                !ck(cudaMemcpyAsync(s->span_normed + (size_t) off * E, s->normed, (size_t) n * E * sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream), "span rows", err) ||
                !ck(cudaMemcpyAsync(s->span_ids + (size_t) off * K, s->rids, (size_t) n * K * sizeof(int32_t),
                                    cudaMemcpyDeviceToDevice, stream), "span expert ids", err) ||
                !ck(cudaMemcpyAsync(s->span_w + (size_t) off * K, s->rweights, (size_t) n * K * sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream), "span router weights", err))
                return false;
            if (geo_.shared_ffn() * geo_.n_shared > 0) {
                if (!ck(cudaMemcpyAsync(s->span_shared + (size_t) off * E, s->g_d, (size_t) n * E * sizeof(float),
                                        cudaMemcpyDeviceToDevice, stream), "span shared experts", err))
                    return false;
            } else if (!ck(cudaMemsetAsync(s->span_shared + (size_t) off * E, 0, (size_t) n * E * sizeof(float), stream),
                           "span shared experts", err)) {
                return false;
            }
        }
        if (mla) ++mla_layer;
        else ++kda_layer;
        if (!moe) continue;
        if (!model_.has_experts(il)) {
            err = "glm5next forward: layer " + std::to_string(il) + " routes to experts and has none";
            return false;
        }
        if (!prompt_->start_ids(s->span_ids, h_span_ids_, T, err) || !prompt_->wait_ids(err) ||
            !prompt_->routed(il, T, s->span_normed, h_span_ids_, s->span_w, clamp_exp, s->ffn_out, err))
            return false;
        kernels::add_scaled(s->ffn_out, s->span_shared, nullptr, (int64_t) T * E, stream);
        for (int off = 0; off < T; off += C) merge(s->ffn_out + (size_t) off * E, off, std::min(C, T - off));
    }

    float* last = x + (size_t) (T - 1) * XE;
    if (hc) {
        kernels::hc_pre(last, s->hc_head, kernels::kHcMult, 1, E, s->hsum, stream);
        last = s->hsum;
    }
    const float* ow = weight(-1, "output_norm.weight", err);
    if (!ow) return false;
    kernels::rms_norm_rows(last, ow, 1, E, geo_.rms_eps, s->normed, stream);
    logit_rows_ = 1;
    if (!proj(model_.tensor("output.weight"), s->normed, session_.logits(), 1, geo_.n_vocab, E, err)) return false;
    return ck(core::window_sync::host_sync(stream), "the prompt span", err);
}

}  // namespace basalt::models::glm5next
