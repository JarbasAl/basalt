// src/models/gqamoe/session.cpp - one gqamoe conversation and its forward pass.
//
// A layer is x += o_proj(gate * attention(rms_norm(x))), then x += ffn(rms_norm(x)): a dense SwiGLU MLP in the leading
// layers, gated experts with a sigmoid router plus one shared expert after them. Attention rotates the query and key
// heads after their own RMS norm, the full layers over the first half of each head with llama3 frequencies, the sliding
// ones over all of it; the full layers read every earlier cell, the sliding ones their window. The head is the final
// norm and output.weight on the rows the caller asks logits for.
//
// Ergo (Geometry): each sublayer's output is normed and the residual scaled before they are added; the MLPs are
// down(relu(up(x))^2), the shared expert's output and each routed expert's normed on their own; attention has no head
// gate, the full layers do not rotate and the sliding ones rotate interleaved pairs.
#include "models/gqamoe/session.hpp"
#include "models/gqamoe/session_scratch.hpp"

#include "basalt/artifact/dequant.hpp"
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_sum.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "models/gqamoe/kernels/ops.hpp"
#include "models/gqamoe/model.hpp"

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

namespace basalt::models::gqamoe {

using kernels::ExpertPlan;
using kernels::kBlockTokens;
using kernels::kMaxSumRows;
using kernels::kPlanWords;
using kernels::RowPtrs;

namespace {

constexpr int kF32 = 0, kF16 = 1, kQ8_0 = 8, kQ6_K = 14, kIQ4_NL = 20, kIQ4_XS = 23, kBF16 = 30;
constexpr int kAttnRows = kernels::kGqaMaxWindow;   // rows of one attention call

int max_heads(const Geometry& g) { return std::max(g.full.n_head, g.sliding.n_head); }
int max_kv_heads(const Geometry& g) { return std::max(g.full.n_head_kv, g.sliding.n_head_kv); }
int max_ff(const Geometry& g) { return std::max(g.n_ff, g.n_ff_shexp); }

int max_input(const Geometry& g) { return std::max({g.n_embd, g.n_ff, g.n_ff_shexp, max_heads(g) * g.head_dim, 32}); }

}  // namespace

GqaMoeSession::GqaMoeSession(GqaMoeModel& model, std::string& err) : model_(model), g_(model.geo()), kHd(g_.head_dim) {
    const Geometry& g = g_;
    n_vocab_ = g.n_vocab;
    context_ = (uint64_t) model.context();
    if (cudaStreamCreate(&stream_) != cudaSuccess) {
        err = "gqamoe: cannot create a CUDA stream";
        return;
    }
    // the sliding rings keep their window and a chunk written ahead of it
    const int64_t ring = std::min<int64_t>((int64_t) context_, (int64_t) g.window + kPromptChunk);
    size_t full_cells = 0, ring_cells = 0;
    for (int l = 0; l < g.n_layers; ++l) {
        const bool full = g.kinds[(size_t) l] != 'S';
        (full ? full_cells : ring_cells) += (size_t) (full ? (int64_t) context_ : ring) * g.attention(l).n_head_kv * kHd;
    }
    const size_t index_cells = (size_t) std::count(g.kinds.begin(), g.kinds.end(), 'B') * (size_t) context_ * kHd;
    if (index_cells && !ck(cudaMalloc(reinterpret_cast<void**>(&kv_index_), index_cells * sizeof(uint16_t)), "the indexer's keys", err))
        return;
    if ((full_cells && !ck(cudaMalloc(reinterpret_cast<void**>(&kv_full_), 2 * full_cells * sizeof(uint16_t)), "the KV cache", err)) ||
        (ring_cells && !ck(cudaMalloc(reinterpret_cast<void**>(&kv_ring_), 2 * ring_cells * sizeof(uint16_t)), "the KV cache", err)))
        return;
    uint16_t* at_full = kv_full_;
    uint16_t* at_ring = kv_ring_;
    uint16_t* at_index = kv_index_;
    for (int l = 0; l < g.n_layers; ++l) {
        const bool full = g.kinds[(size_t) l] != 'S';
        const int64_t cap = full ? (int64_t) context_ : ring;
        const size_t n = (size_t) cap * g.attention(l).n_head_kv * kHd;
        uint16_t*& at = full ? at_full : at_ring;
        kv_.push_back({at, at + n, cap});
        if (g.kinds[(size_t) l] == 'B') {
            kv_.back().idx = at_index;
            at_index += (size_t) cap * kHd;
        }
        at += 2 * n;
    }
    for (auto [spec, a] : {std::pair<kernels::RopeSpec*, const Attention*>{&rope_full_, &g.full}, {&rope_sliding_, &g.sliding}}) {
        spec->rot = a->rot;
        spec->theta = a->theta;
    }
    rope_full_.inv_freq_given = true;
    std::copy(model.full_inv_freq().begin(), model.full_inv_freq().end(), rope_full_.inv_freq);
    const std::vector<float>& freq = model.full_inv_freq();
    if (g.sparse() &&
        (!ck(cudaMalloc(reinterpret_cast<void**>(&d_inv_freq_), freq.size() * sizeof(float)), "the indexer's frequencies", err) ||
         !ck(cudaMemcpy(d_inv_freq_, freq.data(), freq.size() * sizeof(float), cudaMemcpyHostToDevice), "the indexer's frequencies", err)))
        return;
    s_ = std::make_unique<Scratch>();
    const int T = kMaxWindow;
    if (!alloc_scratch(*s_, T, err)) return;
    cur_ = s_.get();
    att_full_cells_ = (int64_t) context_ + kAttnRows;
    att_sliding_cells_ = g.window + kAttnRows;
    // a decode window's attention splits its cells finely; a prompt chunk's ("wide") a quarter as much over more rows
    const size_t att = g.sparse() ? 1 : std::max(kernels::gqa_decode_scratch_floats(att_full_cells_, kMaxWindow, max_heads(g), kHd),
                                kernels::gqa_decode_scratch_floats(att_full_cells_ / 4 + kAttnRows, kAttnRows, max_heads(g), kHd));
    for (float** q : {&ex_rows_, &rows_, &att_scr_}) {
        const size_t n = q == &ex_rows_ ? (size_t) kMaxSumRows * g.n_embd : q == &rows_ ? (size_t) kMaxWindow * n_vocab_ : att;
        if (!ck(cudaMalloc(reinterpret_cast<void**>(q), n * sizeof(float)), "the window scratch", err)) return;
    }
    if (!ck(cudaMalloc(&dq8_, (size_t) T * max_input(g) / 32 * 36), "the q8_1 rows", err) ||
        !ck(cudaMalloc(&x_q8_, (size_t) kBlockTokens * g.n_embd / 32 * 36), "the experts' q8_1 rows", err) ||
        !ck(cudaMalloc(&ex_scr_, kernels::native_expert_scratch_bytes(kMaxSumRows, std::max(g.n_ff_exp, 32))), "the experts' scratch", err) ||
        !ck(cudaMalloc(&plan_dev_[0], sizeof(ExpertPlan)), "the expert plan", err) ||
        !ck(cudaMalloc(&plan_dev_[1], sizeof(ExpertPlan)), "the expert plan", err) ||
        !ck(cudaMalloc(reinterpret_cast<void**>(&pick_), kMaxWindow * sizeof(int32_t)), "the pick", err) ||
        !ck(cudaHostAlloc(reinterpret_cast<void**>(&h_ids_), (size_t) T * std::max(g.n_used, 1) * sizeof(int32_t), cudaHostAllocDefault),
            "the pinned picks", err) ||
        !ck(cudaHostAlloc(reinterpret_cast<void**>(&h_x_), (size_t) T * g.n_embd * sizeof(float), cudaHostAllocDefault), "the pinned rows", err) ||
        !ck(cudaHostAlloc(&h_join_, 64, cudaHostAllocMapped | cudaHostAllocPortable), "the join word", err) ||
        !ck(cudaHostGetDevicePointer(&d_join_, h_join_, 0), "the join word's mapping", err) ||
        !ck(cudaEventCreateWithFlags(&ids_ready_, cudaEventDisableTiming), "the picks' event", err))
        return;
    if (g.idx_heads) {
        indexer_ = std::make_unique<Indexer>();
        if (!indexer_->init(model, g, (int64_t) context_, kPromptChunk, stream_, err)) return;
    }
    pend_ = std::make_unique<PendingCpu>();
    std::memset(h_join_, 0, 64);
    kernels::load_weighted_sum_block();   // moe() queues it behind the join word
    std::string why;
    if (!open_prompt_path(why)) {
        basalt::log::warn("basalt gqamoe session", "prompt path off (%s): prompts are read %d tokens a window", why.c_str(), kMaxWindow);
        pmoe_.reset();
        if (ws_)
            for (void* q : ws_->blocks) cudaFree(q);
        ws_.reset();
    }
    basalt::log::info("basalt gqamoe session", "context=%llu caches=%.1f MiB prompt chunk=%d", (unsigned long long) context_,
                      (double) (full_cells + ring_cells) * 2 * sizeof(uint16_t) / 1048576.0, ws_ ? kPromptChunk : 0);
}

bool GqaMoeSession::alloc_scratch(Scratch& sc, int T, std::string& err) {
    const Geometry& g = g_;
    const int E = g.n_embd;
    auto f = [&]<typename P>(P*& q, size_t n) {
        if (!err.empty()) return;
        void* v = nullptr;
        if (cudaMalloc(&v, std::max<size_t>(n, 1) * sizeof(P)) != cudaSuccess) {
            cudaGetLastError();
            err = "gqamoe: out of device memory for a pass's scratch";
            return;
        }
        sc.blocks.push_back(v);
        q = static_cast<P*>(v);
    };
    f(sc.x, (size_t) T * E);
    f(sc.normed, (size_t) T * E);
    f(sc.mix, (size_t) T * E);
    f(sc.aux, (size_t) T * E);
    f(sc.q, (size_t) T * max_heads(g) * kHd);
    f(sc.qr, (size_t) T * max_heads(g) * kHd);
    f(sc.k, (size_t) T * max_kv_heads(g) * kHd);
    f(sc.v, (size_t) T * max_kv_heads(g) * kHd);
    f(sc.ao, (size_t) T * max_heads(g) * kHd);
    f(sc.gate, (size_t) T * max_heads(g));
    f(sc.g, (size_t) T * max_ff(g));
    f(sc.u, (size_t) T * max_ff(g));
    f(sc.h, (size_t) T * max_ff(g));
    f(sc.esum, (size_t) T * E);
    f(sc.rlogits, (size_t) T * g.n_expert);
    f(sc.rweights, (size_t) T * std::max(g.n_used, 1));
    f(sc.rids, (size_t) T * std::max(g.n_used, 1));
    f(sc.pos, (size_t) T * 3);
    if (g.sparse()) {
        const size_t H = (size_t) g.index_heads, blocks = (size_t) ((context_ + g.block - 1) / g.block);
        f(sc.iq, (size_t) T * H * kHd);
        f(sc.ik, (size_t) T * kHd);
        f(sc.scores, (size_t) T * H * blocks);
        f(sc.picked, (size_t) T * H * g.top_k);
    }
    return err.empty();
}

bool GqaMoeSession::open_prompt_path(std::string& err) {
    namespace mmq = prefill::mmq;
    const Geometry& g = g_;
    const Pack& p = model_.pack();
    prefill::ExpertPromptSpec spec;
    spec.area = "gqamoe";
    spec.n_expert = g.n_expert;
    spec.n_used = g.n_used;
    spec.width = g.n_embd;
    spec.n_ff = g.n_ff_exp;
    spec.gated = !g.ergo;
    spec.norm_eps = g.rms_eps;
    for (int l = 0; l < g.n_layers; ++l) {
        const ExpertLayer& e = p.experts[(size_t) l];
        const float* norm = nullptr;
        if (g.ergo && e.blob_bytes) {
            const DevTensor* t = need(l, "ffn_post_exp_norm.weight", err);
            if (!t) return false;
            norm = static_cast<const float*>(t->ptr);
        }
        spec.layers.push_back({e.gu_type, e.d_type, e.blob_bytes,
                               e.blob_bytes ? model_.expert_layout(l) : kernels::NativeExpertLayout{}, g.clamp_exp[(size_t) l], norm,
                               g.oai});
    }
    if (!prefill::expert_prompt_usable(spec)) {
        err = "the build or the experts' formats have no MMQ product";
        return false;
    }
    // every projection a chunk multiplies needs an MMQ product at its rows
    for (int l = 0; l < g.n_layers; ++l) {
        const Attention& a = g.attention(l);
        std::vector<std::pair<const char*, int>> names = {{"attn_q.weight", a.n_head * kHd}, {"attn_k.weight", a.n_head_kv * kHd},
                                                          {"attn_v.weight", a.n_head_kv * kHd}, {"attn_output.weight", g.n_embd}};
        if (g.head_gate()) names.push_back({"attn_gate.weight", a.n_head});
        const char* mlp = g.is_moe(l) ? "_shexp" : "";
        const int width = g.is_moe(l) ? g.n_ff_shexp : g.n_ff;
        const std::string gate = std::string("ffn_gate") + mlp + ".weight", up = std::string("ffn_up") + mlp + ".weight",
                          down = std::string("ffn_down") + mlp + ".weight";
        if (!g.ergo) names.push_back({gate.c_str(), width});
        names.push_back({up.c_str(), width});
        names.push_back({down.c_str(), g.n_embd});
        for (const auto& [name, rows] : names) {
            const DevTensor* t = model_.tensor("blk." + std::to_string(l) + "." + name);
            if (!t || !mmq::supported(t->type) || !mmq::fits(t->type, rows)) {
                err = "blk." + std::to_string(l) + "." + name + " has no MMQ product";
                return false;
            }
            const int64_t tile = ((int64_t) t->type << 32) | (uint32_t) rows;
            if (std::find(mmq_tiles_.begin(), mmq_tiles_.end(), tile) == mmq_tiles_.end()) mmq_tiles_.push_back(tile);
        }
    }
    ws_ = std::make_unique<Scratch>();
    if (!alloc_scratch(*ws_, kPromptChunk, err)) return false;
    mmq_ = std::make_unique<mmq::Context>();
    pmoe_ = std::make_unique<prefill::ExpertPrompt>(std::move(spec), stream_);
    if (!ck(cudaMalloc(&wxq_, mmq::q8_bytes(kPromptChunk, max_input(g))), "the prompt chunk's activations", err) ||
        !ck(cudaMalloc(reinterpret_cast<void**>(&wbounds_), 2 * sizeof(int32_t)), "the prompt chunk's bounds", err) ||
        !ck(cudaMalloc(reinterpret_cast<void**>(&wids_), (kPromptChunk + 512) * sizeof(int32_t)), "the prompt chunk's rows", err) ||
        !ck(cudaHostAlloc(reinterpret_cast<void**>(&h_wids_), (size_t) kPromptSpan * std::max(g.n_used, 1) * sizeof(int32_t),
                          cudaHostAllocDefault), "the prompt span's pinned picks", err) ||
        !pmoe_->init(kPromptSpan, err))
        return false;
    const size_t S = kPromptSpan, E = (size_t) g.n_embd, K = (size_t) std::max(g.n_used, 1);
    if (!ck(cudaMalloc(reinterpret_cast<void**>(&sx_), S * E * sizeof(float)), "the prompt span", err) ||
        !ck(cudaMalloc(reinterpret_cast<void**>(&snorm_), S * E * sizeof(float)), "the prompt span", err) ||
        !ck(cudaMalloc(reinterpret_cast<void**>(&sesum_), S * E * sizeof(float)), "the prompt span", err) ||
        !ck(cudaMalloc(reinterpret_cast<void**>(&sids_), S * K * sizeof(int32_t)), "the prompt span", err) ||
        !ck(cudaMalloc(reinterpret_cast<void**>(&sw_), S * K * sizeof(float)), "the prompt span", err))
        return false;
    mmq::iota(wids_, kPromptChunk + 512, stream_);
    // every tile a chunk's projections take, readied now: their modules then count before the expert tier is sized
    for (int64_t tile : mmq_tiles_) mmq::load((int) (tile >> 32), (int64_t) (uint32_t) tile);
    return ck(cudaDeviceSynchronize(), "the prompt path", err);
}

GqaMoeSession::~GqaMoeSession() {
    if (pend_) finish_pending();
    if (stream_) cudaStreamSynchronize(stream_);
    pmoe_.reset();
    for (auto* sc : {s_.get(), ws_.get()})
        if (sc)
            for (void* p : sc->blocks) cudaFree(p);
    for (void* p : {(void*) kv_full_, (void*) kv_ring_, (void*) kv_index_, (void*) d_inv_freq_, (void*) att_scr_, (void*) ex_rows_, (void*) rows_, dq8_, x_q8_, ex_scr_, plan_dev_[0],
                    plan_dev_[1], (void*) pick_, (void*) d_bias_, (void*) d_resample_bias_, (void*) d_mask_, (void*) lp_,
                    (void*) lp_pick_, wxq_, (void*) wbounds_, (void*) wids_, (void*) sx_, (void*) snorm_, (void*) sesum_,
                    (void*) sids_, (void*) sw_})
        if (p) cudaFree(p);
    for (void* q : mmq_pad_) cudaFree(q);
    for (void* q : {(void*) h_ids_, (void*) h_x_, h_join_, (void*) h_wids_})
        if (q) cudaFreeHost(q);
    if (ids_ready_) cudaEventDestroy(ids_ready_);
    if (stream_) cudaStreamDestroy(stream_);
}

bool GqaMoeSession::can_resume(int64_t pos, int64_t) const {
    if (pos > end_) return false;
    for (const LayerKv& kv : kv_)
        if (kv.cap < (int64_t) context_ && high_ - pos > kv.cap - g_.window) return false;
    return true;
}

void GqaMoeSession::finish_pending() {
    if (!pend_ || !pend_->on) return;
    core::ExpertTier* tier = model_.tier();
    tier->finish_cpu();
    pend_->jw.raise();
    tier->promote(pend_->layer, pend_->lk);
    pend_->on = false;
}

const DevTensor* GqaMoeSession::need(int layer, const char* suffix, std::string& err) const {
    const std::string name = layer < 0 ? std::string(suffix) : "blk." + std::to_string(layer) + "." + suffix;
    const DevTensor* t = model_.tensor(name);
    if (!t || !t->ptr) err = "gqamoe: the pack has no " + name;
    return t;
}

bool GqaMoeSession::proj(const DevTensor* w, const float* x, float* y, int T, int N, int K, std::string& err, bool q8_ready) {
    if (!w) return false;
    uint64_t rows = 1;
    for (size_t a = 1; a < w->shape.size(); ++a) rows *= w->shape[a];
    if (w->shape.empty() || w->shape[0] != (uint64_t) K || rows != (uint64_t) N) {
        err = "gqamoe: '" + w->name + "' is not the " + std::to_string(K) + " x " + std::to_string(N) + " the geometry wants";
        return false;
    }
    if (wide_) return wide_proj(w, x, y, T, N, K, err);
    if (!kernels::native_mmvq_supported(w->type)) {
        err = "gqamoe: '" + w->name + "' is " + ggml_type_name((uint32_t) w->type) + ", which the decode product does not take";
        return false;
    }
    if (!q8_ready) kernels::native_quantize_q8_1(x, dq8_, K, T, stream_);
    kernels::native_mmvq(w->type, w->ptr, dq8_, y, K, N, T, stream_);
    return true;
}

bool GqaMoeSession::embed(const int32_t* tokens, int T, float* out, std::string& err) {
    const Geometry& g = g_;
    const int E = g.n_embd;
    const TensorRef* te = model_.pack().find("token_embd.weight");
    if (!te || te->shape.empty() || (int) te->shape[0] != E) {
        err = "gqamoe: token_embd.weight is not the geometry's width";
        return false;
    }
    uint64_t row = 0;
    int blck = 1;
    switch (te->type) {
        case kF32: row = 4ull * E; break;
        case kF16: row = 2ull * E; break;
        case kBF16: row = 2ull * E; break;
        case kQ8_0: blck = 32; row = (uint64_t) E / 32 * 34; break;
        case kQ6_K: blck = 256; row = (uint64_t) E / 256 * 210; break;
        case kIQ4_NL: blck = 32; row = (uint64_t) E / 32 * 18; break;
        case kIQ4_XS: blck = 256; row = (uint64_t) E / 256 * 136; break;
        default: break;
    }
    if (!row || E % blck) {
        err = "gqamoe: token_embd.weight is " + std::string(ggml_type_name((uint32_t) te->type)) + ", which the pass does not read";
        return false;
    }
    std::vector<float> host((size_t) T * E);
    std::vector<uint8_t> buf(row);
    for (int t = 0; t < T; ++t) {
        const int32_t v = tokens[t];
        if (v < 0 || v >= g.n_vocab) {
            err = "gqamoe: token id " + std::to_string(v) + " is outside the vocabulary";
            return false;
        }
        if (!platform::pread_all(model_.read_fd(), buf.data(), row, te->offset + (uint64_t) v * row)) {
            err = "gqamoe: cannot read the embedding of token " + std::to_string(v);
            return false;
        }
        float* dst = host.data() + (size_t) t * E;
        const uint8_t* p = buf.data();
        switch (te->type) {
            case kF32: dequantize_f32(p, dst, E); break;
            case kF16: dequantize_f16(p, dst, E); break;
            case kBF16: dequantize_bf16(p, dst, E); break;
            case kQ8_0: for (int b = 0; b < E / 32; ++b) dequantize_q8_0(p + b * 34, dst + b * 32); break;
            case kQ6_K: for (int b = 0; b < E / 256; ++b) dequantize_q6_K(p + b * 210, dst + b * 256); break;
            case kIQ4_NL: for (int b = 0; b < E / 32; ++b) dequantize_iq4_nl(p + b * 18, dst + b * 32); break;
            case kIQ4_XS: for (int b = 0; b < E / 256; ++b) dequantize_iq4_xs(p + b * 136, dst + b * 256); break;
            default: break;
        }
    }
    return ck(cudaMemcpyAsync(out, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice, stream_), "the embedding", err);
}

bool GqaMoeSession::attention(int layer, const float* normed, float* out, int T, int64_t pos, std::string& err) {
    const Geometry& g = g_;
    const Attention& a = g.attention(layer);
    const int E = g.n_embd, NH = a.n_head, NKV = a.n_head_kv;
    const char kind = g.kinds[(size_t) layer];
    const bool full = kind != 'S', gated = g.head_gate();
    const DevTensor *wq = need(layer, "attn_q.weight", err), *wk = need(layer, "attn_k.weight", err),
                    *wv = need(layer, "attn_v.weight", err), *wg = gated ? need(layer, "attn_gate.weight", err) : nullptr,
                    *qn = need(layer, "attn_q_norm.weight", err), *kn = need(layer, "attn_k_norm.weight", err),
                    *wo = need(layer, "attn_output.weight", err);
    if (!err.empty()) return false;
    Scratch* s = cur_;
    if (!wide_) kernels::native_quantize_q8_1(normed, dq8_, E, T, stream_);   // the four projections read the same row
    if (!proj(wq, normed, s->q, T, NH * kHd, E, err, !wide_) || !proj(wk, normed, s->k, T, NKV * kHd, E, err, !wide_) ||
        !proj(wv, normed, s->v, T, NKV * kHd, E, err, !wide_) || (gated && !proj(wg, normed, s->gate, T, NH, E, err, !wide_)))
        return false;
    if (g.ergo && !full) {
        deinterleave_heads(s->q, T * NH, kHd, stream_);
        deinterleave_heads(s->k, T * NKV, kHd, stream_);
    }
    const LayerKv& kv = kv_[(size_t) layer];
    fill_positions(s->pos, pos, T, stream_);
    kernels::attn_qk_prepare(s->q, s->k, s->v, (const float*) qn->ptr, (const float*) kn->ptr, g.rms_eps,
                             full ? rope_full_ : rope_sliding_, s->pos, T, NH, NKV, s->qr, kv.k, kv.v, pos, stream_, kHd,
                             /*gated=*/false, kv.cap);
    if (kind == 'B')
        return sparse_attention(layer, normed, T, pos, err) && proj(wo, s->ao, out, T, E, NH * kHd, err);
    // rows with more blocks behind them than the indexer takes attend its choice, the rows before them everything
    int dense = T;
    if (indexer_ && full) {
        dense = indexer_->dense_rows(pos, T);
        if (!indexer_->index(layer, normed, pos, T, dense < T ? dense : -1)) {
            err = "gqamoe: cannot make the indexer's head weights";
            return false;
        }
    }
    kernels::GqaWindowSeg segs[(kPromptChunk + kAttnRows - 1) / kAttnRows];
    int n = 0;
    for (int off = 0; off < dense; off += kAttnRows) {
        kernels::GqaWindowSeg& seg = segs[n++];
        seg.k_cache = kv.k;
        seg.v_cache = kv.v;
        seg.pos0 = pos + off;
        seg.T = std::min(kAttnRows, dense - off);
        seg.hi = seg.pos0 + seg.T;
        seg.window = full ? (int64_t) context_ : g.window;
        seg.cap = kv.cap;
        seg.causal = true;
    }
    // one call a segment: the scratch holds one call's rows
    for (int i = 0; i < n; ++i)
        kernels::gqa_window_attn_segs(s->qr + (size_t) i * kAttnRows * NH * kHd, NH, NKV, kHd, &segs[i], 1, att_scr_,
                                      full ? att_full_cells_ : att_sliding_cells_, s->ao + (size_t) i * kAttnRows * NH * kHd,
                                      stream_, wide_);
    if (dense < T)
        indexer_->attend(layer, s->qr + (size_t) dense * NH * kHd, kv.k, kv.v, kv.cap, pos + dense, T - dense,
                         s->ao + (size_t) dense * NH * kHd, wide_);
    if (gated) head_gate(s->ao, s->gate, T, NH, kHd, stream_);
    return proj(wo, s->ao, out, T, E, NH * kHd, err);
}

bool GqaMoeSession::mlp(int layer, const char* suffix, int width, const float* normed, float* out, int T, std::string& err) {
    const Geometry& g = g_;
    const std::string gn = std::string("ffn_gate") + suffix + ".weight", un = std::string("ffn_up") + suffix + ".weight",
                      dn = std::string("ffn_down") + suffix + ".weight";
    const DevTensor *gate = g.ergo ? nullptr : need(layer, gn.c_str(), err), *up = need(layer, un.c_str(), err),
                    *down = need(layer, dn.c_str(), err);
    if (!err.empty()) return false;
    Scratch* s = cur_;
    if (!proj(up, normed, s->u, T, width, g.n_embd, err)) return false;
    if (g.ergo) {
        kernels::relu2_rows(s->u, s->h, T, width, nullptr, nullptr, 0, stream_);
    } else {
        if (!proj(gate, normed, s->g, T, width, g.n_embd, err)) return false;
        if (g.oai)
            kernels::swiglu_oai(s->g, s->u, s->h, T, width, width, stream_);
        else
            swiglu(s->g, s->u, g.clamp_shexp[(size_t) layer], s->h, (int64_t) T * width, stream_);
    }
    return proj(down, s->h, out, T, g.n_embd, width, err);
}

bool GqaMoeSession::moe(int layer, const float* normed, float* out, int T, std::string& err) {
    const Geometry& g = g_;
    const int E = g.n_embd, K = g.n_used;
    core::ExpertTier* tier = model_.tier();
    if (!tier) {
        err = "gqamoe: layer " + std::to_string(layer) + " routes to experts and the model opened no expert tier for them";
        return false;
    }
    const kernels::NativeExpertLayout& L = model_.expert_layout(layer);
    const DevTensor *gate = need(layer, "ffn_gate_inp.weight", err), *bias = need(layer, "exp_probs_b.bias", err),
                    *enorm = g.ergo ? need(layer, "ffn_post_exp_norm.weight", err) : nullptr;
    if (!err.empty()) return false;
    if (gate->type != kF32 || bias->type != kF32) {
        err = "gqamoe: layer " + std::to_string(layer) + "'s router is not F32";
        return false;
    }
    Scratch* s = cur_;
    kernels::RouterArgs ra;
    ra.n_expert = g.n_expert;
    ra.n_embd = E;
    ra.k = K;
    ra.weight_scale = g.expert_scale;
    ra.gate = kernels::RouterGate::Sigmoid;
    kernels::router(normed, (const float*) gate->ptr, (const float*) bias->ptr, T, ra, s->rlogits, s->rids, s->rweights, stream_);
    if (!ck(cudaMemcpyAsync(h_ids_, s->rids, (size_t) T * K * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_), "expert ids", err) ||
        !ck(cudaMemcpyAsync(h_x_, normed, (size_t) T * E * sizeof(float), cudaMemcpyDeviceToHost, stream_), "expert activation", err) ||
        !ck(cudaEventRecord(ids_ready_, stream_), "expert ids", err))
        return false;
    // the shared expert on the normed row, on the card while the host and the CPU work on the routed experts
    if (!mlp(layer, "_shexp", g.n_ff_shexp, normed, s->aux, T, err)) return false;
    // the layer before's CPU share ends here: the copies above are queued behind its word
    finish_pending();
    if (!ck(cudaEventSynchronize(ids_ready_), "expert ids", err)) return false;
    for (int t0 = 0; t0 < T; t0 += kBlockTokens) {
        const int nt = std::min(kBlockTokens, T - t0);
        // the blocks share the host rows the card sums from, and this block's fetch may replace an expert the block before
        // still has queued
        if (t0 > 0 && !ck(cudaStreamSynchronize(stream_), "the block before", err)) return false;
        tier->pump(layer, 2 + nt);
        kernels::native_quantize_q8_1(normed + (size_t) t0 * E, x_q8_, E, nt, stream_);
        int32_t uniq[kMaxSumRows];
        int uidx[kMaxSumRows];
        core::ExpertTier::Use use[kMaxSumRows];
        int nu = 0;
        for (int t = 0; t < nt; ++t)
            for (int k = 0; k < K; ++k) {
                const int32_t e = h_ids_[(size_t) (t0 + t) * K + k];
                int u = 0;
                while (u < nu && uniq[u] != e) ++u;
                if (u == nu) {
                    uniq[nu] = e;
                    use[nu] = core::ExpertTier::Use{};
                    ++nu;
                }
                uidx[t * K + k] = u;
                core::ExpertTier::Use& us = use[u];
                us.tok[us.nt] = t;
                us.row[us.nt] = t * K + k;
                ++us.nt;
            }
        core::ExpertTier::Lookup lk;
        if (!tier->lookup(layer, uniq, nu, lk, err)) return false;
        const int n_fetched = tier->fetch(layer, lk, use);
        bool cpu = false, reading = false;
        for (int i = 0; i < nu; ++i) {
            cpu = cpu || (!lk.dev[i] && !lk.peer[i] && !lk.reading[i] && !lk.dropped[i]);
            reading = reading || lk.reading[i];
        }
        if (cpu) tier->start_cpu_window(layer, h_x_ + (size_t) t0 * E, lk, use, model_.host_rows());
        RowPtrs rp{};
        for (int r = 0; r < nt * K; ++r) {
            const int i = uidx[r];
            rp.p[r] = lk.dev[i] ? ex_rows_ + (size_t) r * E : lk.dropped[i] ? tier->zero_row() : model_.host_rows_dev() + (size_t) r * E;
        }
        const auto gpu_share = [&](ExpertPlan& pl, int ngroups, int nentries, void* dev_plan) {
            put_words(&pl, dev_plan, kPlanWords, stream_);
            const ExpertPlan* dp = (const ExpertPlan*) dev_plan;
            kernels::native_expert_grouped(L, dp->ptr, dp->start, dp->ng, dp->dst, dp->tok, ngroups, nentries, x_q8_, ex_scr_, ex_rows_,
                                           stream_);
        };
        ExpertPlan held{}, fetched{};
        int ngh = 0, neh = 0, ngf = 0, nef = 0;
        for (int i = 0; i < nu; ++i) {
            if (!lk.dev[i]) continue;
            ExpertPlan& pl = lk.fetched[i] ? fetched : held;
            int& ng = lk.fetched[i] ? ngf : ngh;
            int& ne = lk.fetched[i] ? nef : neh;
            pl.ptr[ng] = (unsigned long long) lk.dev[i];
            pl.start[ng] = ne;
            for (int j = 0; j < use[i].nt; ++j) {
                pl.dst[ne] = use[i].row[j];
                pl.tok[ne] = use[i].tok[j];
                ++ne;
            }
            ++ng;
        }
        held.start[ngh] = neh;
        held.ng[0] = ngh;
        if (ngh) gpu_share(held, ngh, neh, plan_dev_[0]);
        if (n_fetched) {
            fetched.start[ngf] = nef;
            fetched.ng[0] = ngf;
            if (!tier->await_fetch(stream_, err)) {
                if (cpu) tier->finish_cpu();   // the pool still writes the host rows
                return false;
            }
            if (ngf) gpu_share(fetched, ngf, nef, plan_dev_[1]);
        }
        core::JoinWord jw;
        if (cpu || reading) {
            jw.word = (uint32_t*) h_join_;
            jw.value = ++join_seq_;
            jw.armed = true;
            kernels::wait_flag_ge((const uint32_t*) d_join_, jw.value, stream_);
        }
        if (g.ergo) norm_experts(*enorm, rp, s->rids + (size_t) t0 * K, nt * K);
        weighted_sum_block(rp, s->rweights + (size_t) t0 * K, nt, K, E, s->esum + (size_t) t0 * E, stream_);
        if (cpu && !reading && T <= kBlockTokens && (ran_sizes_ >> T & 1) != 0) {
            // the host goes on queueing the layers that follow, all behind the word; the CPU's share ends before the next
            // wait on the host (finish_pending)
            pend_->on = true;
            pend_->layer = layer;
            pend_->lk = lk;
            pend_->jw = jw;
            jw.armed = false;
            tier->mark_gap(stream_);
            break;
        }
        if (cpu) tier->finish_cpu();
        if (reading) {
            if (!tier->await_reads(err)) return false;
            tier->start_cpu_window(layer, h_x_ + (size_t) t0 * E, lk, use, model_.host_rows(), /*reading=*/true);
            tier->finish_cpu();
        }
        jw.raise();
        if (cpu || reading) tier->promote(layer, lk);
        tier->mark_gap(stream_);
    }
    if (g.ergo) {
        if (!norm_shared(layer, s->aux, out, T, err)) return false;
    } else if (!ck(cudaMemcpyAsync(out, s->aux, (size_t) T * E * sizeof(float), cudaMemcpyDeviceToDevice, stream_), "the shared expert", err))
        return false;
    kernels::add_scaled(out, s->esum, nullptr, (int64_t) T * E, stream_);
    return true;
}

bool GqaMoeSession::run(const int32_t* tokens, int T, int64_t pos, int logit_rows, std::string& err) {
    const Geometry& g = g_;
    const int E = g.n_embd;
    if (T <= 0 || T > kMaxWindow) {
        err = "gqamoe: a window of " + std::to_string(T) + " tokens; the pass runs 1 to " + std::to_string(kMaxWindow);
        return false;
    }
    if (pos < 0 || (uint64_t) pos + (uint64_t) T > context_) {
        err = "gqamoe: the window reaches position " + std::to_string(pos + T) + ", past the " + std::to_string(context_) +
              "-token cache";
        return false;
    }
    if (core::ExpertTier* tier = model_.tier()) tier->begin_token(T);
    high_ = pos == 0 ? T : std::max(high_, pos + T);
    cur_ = s_.get();
    wide_ = false;
    Scratch* s = cur_;
    if (!embed(tokens, T, s->x, err)) return false;
    for (int l = 0; l < g.n_layers; ++l) {
        const DevTensor *an = need(l, "attn_norm.weight", err), *fn = need(l, "ffn_norm.weight", err);
        bool ok = an && fn && err.empty();
        if (ok) {
            kernels::rms_norm_rows(s->x, (const float*) an->ptr, s->normed, T, E, g.rms_eps, stream_);
            ok = attention(l, s->normed, s->mix, T, pos, err);
        }
        ok = ok && join(l, "post_attention_norm.weight", "attn_resid_scale.weight", s->x, s->mix, T, err);
        if (ok) {
            kernels::rms_norm_rows(s->x, (const float*) fn->ptr, s->normed, T, E, g.rms_eps, stream_);
            ok = g.is_moe(l) ? moe(l, s->normed, s->mix, T, err) : mlp(l, "", g.n_ff, s->normed, s->mix, T, err);
        }
        ok = ok && join(l, "post_ffw_norm.weight", "ffn_resid_scale.weight", s->x, s->mix, T, err);
        if (!ok) {
            finish_pending();
            return false;
        }
    }
    end_ = pos + T;
    const DevTensor *on = need(-1, "output_norm.weight", err), *head = need(-1, "output.weight", err);
    if (!on || !head) {
        finish_pending();
        return false;
    }
    const int rows = std::max(1, std::min(logit_rows, T));
    kernels::rms_norm_rows(s->x + (size_t) (T - rows) * E, (const float*) on->ptr, s->normed, rows, E, g.rms_eps, stream_);
    // the head's kernel depends on the row count and may not be loaded: nothing may hold the stream while it is launched
    finish_pending();
    if (!proj(head, s->normed, rows_, rows, g.n_vocab, E, err)) return false;
    ran_sizes_ |= 1u << T;
    logit_rows_ = rows;
    ran_ = true;
    return ck(cudaGetLastError(), "the forward pass", err);
}

bool GqaMoeSession::run_span(const int32_t* tokens, int T, int64_t pos, std::string& err) {
    const Geometry& g = g_;
    const int E = g.n_embd;
    if (!ws_ || T <= 0 || T > kPromptSpan) {
        err = "gqamoe: a prompt span of " + std::to_string(T) + " tokens without a prompt path for it";
        return false;
    }
    if (pos < 0 || (uint64_t) pos + (uint64_t) T > context_) {
        err = "gqamoe: the span reaches position " + std::to_string(pos + T) + ", past the " + std::to_string(context_) +
              "-token cache";
        return false;
    }
    high_ = pos == 0 ? T : std::max(high_, pos + T);
    // a promotion under way leaves the expert it replaces without a copy until it lands, and the span reads the copies
    finish_pending();
    if (core::ExpertTier* tier = model_.tier()) tier->settle();
    cur_ = ws_.get();
    wide_ = true;
    Scratch* s = cur_;
    bool ok = embed(tokens, T, sx_, err);
    for (int l = 0; ok && l < g.n_layers; ++l) {
        const DevTensor *an = need(l, "attn_norm.weight", err), *fn = need(l, "ffn_norm.weight", err);
        if (!an || !fn || !err.empty()) return false;
        for (int off = 0; ok && off < T; off += kPromptChunk) {
            const int n = std::min(kPromptChunk, T - off);
            float* x = sx_ + (size_t) off * E;
            kernels::rms_norm_rows(x, (const float*) an->ptr, s->normed, n, E, g.rms_eps, stream_);
            ok = attention(l, s->normed, s->mix, n, pos + off, err) &&
                 join(l, "post_attention_norm.weight", "attn_resid_scale.weight", x, s->mix, n, err);
            if (!ok || g.is_moe(l)) continue;
            kernels::rms_norm_rows(x, (const float*) fn->ptr, s->normed, n, E, g.rms_eps, stream_);
            ok = mlp(l, "", g.n_ff, s->normed, s->mix, n, err) &&
                 join(l, "post_ffw_norm.weight", "ffn_resid_scale.weight", x, s->mix, n, err);
        }
        if (ok && g.is_moe(l)) ok = span_moe(l, sx_, T, err);
    }
    if (ok) {
        end_ = pos + T;
        const DevTensor *on = need(-1, "output_norm.weight", err), *head = need(-1, "output.weight", err);
        ok = on && head;
        if (ok) {
            kernels::rms_norm_rows(sx_ + (size_t) (T - 1) * E, (const float*) on->ptr, s->normed, 1, E, g.rms_eps, stream_);
            wide_ = false;   // the head reads one row
            ok = proj(head, s->normed, rows_, 1, g.n_vocab, E, err);
        }
    }
    if (ok) {
        logit_rows_ = 1;
        ran_ = true;
    }
    cur_ = s_.get();
    wide_ = false;
    return ok && ck(cudaGetLastError(), "the prompt span", err);
}

bool GqaMoeSession::span_moe(int layer, float* X, int T, std::string& err) {
    const Geometry& g = g_;
    const int E = g.n_embd, K = g.n_used;
    const DevTensor *nw = need(layer, "ffn_norm.weight", err), *gate = need(layer, "ffn_gate_inp.weight", err),
                    *bias = need(layer, "exp_probs_b.bias", err);
    if (!err.empty()) return false;
    kernels::RouterArgs ra;
    ra.n_expert = g.n_expert;
    ra.n_embd = E;
    ra.k = K;
    ra.weight_scale = g.expert_scale;
    ra.gate = kernels::RouterGate::Sigmoid;
    // the router, the experts' rows and the shared expert, a chunk at a time; the shared expert's output joins the
    // residual now, the routed experts' once they have run over the whole span (Ergo's both after them)
    for (int off = 0; off < T; off += kPromptChunk) {
        const int n = std::min(kPromptChunk, T - off);
        float* x = X + (size_t) off * E;
        float* normed = snorm_ + (size_t) off * E;
        kernels::rms_norm_rows(x, (const float*) nw->ptr, normed, n, E, g.rms_eps, stream_);
        kernels::router(normed, (const float*) gate->ptr, (const float*) bias->ptr, n, ra, ws_->rlogits, sids_ + (size_t) off * K,
                        sw_ + (size_t) off * K, stream_);
        if (g.ergo) continue;
        if (!mlp(layer, "_shexp", g.n_ff_shexp, normed, ws_->mix, n, err)) return false;
        kernels::add_scaled(x, ws_->mix, nullptr, (int64_t) n * E, stream_);
    }
    if (!ck(cudaMemcpyAsync(h_wids_, sids_, (size_t) T * K * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_), "expert ids", err) ||
        !ck(cudaStreamSynchronize(stream_), "expert ids", err))
        return false;
    if (!pmoe_->routed(*model_.tier(), layer, T, snorm_, h_wids_, sw_, sesum_, err)) return false;
    if (g.ergo) return span_shared_after(layer, X, T, err);
    kernels::add_scaled(X, sesum_, nullptr, (int64_t) T * E, stream_);
    return true;
}

model::Result GqaMoeSession::decode_window(const model::DecodeRequest& r) {
    if (r.n_tokens <= 0) return {model::Status::Refused, "gqamoe: an empty decode window"};
    if (r.sampling && r.sampling->penalty_last_n > 0)
        return {model::Status::Refused, "gqamoe: repetition penalties need the window's token history, which this session does not keep"};
    const int rows = r.row_tokens ? r.n_tokens : 1;
    if (r.n_tokens > kMaxWindow)
        return {model::Status::Refused, "gqamoe: a window of " + std::to_string(r.n_tokens) + " rows; at most " + std::to_string(kMaxWindow)};
    if (r.pos == 0) end_ = 0;
    else if (!can_resume(r.pos, r.pos + r.n_tokens)) return {model::Status::Error, "gqamoe: position " + std::to_string(r.pos) + " is past what the sliding caches hold"};
    std::string err;
    if (!run(r.tokens, r.n_tokens, r.pos, rows, err)) return {model::Status::Error, err};
    std::vector<int32_t> picks((size_t) rows, -1);
    const bool sampled = r.sampling && !r.sampling->greedy;
    sampling_ = r.sampling ? *r.sampling : kernels::SamplerParams{};
    if (!sampled) sampling_.greedy = true;
    if (sampled) {
        kernels::SamplerParams sp = *r.sampling;
        sp.counter = draws_++;
        sp.logit_bias = bias_on_ ? d_bias_ : nullptr;
        kernels::sample_tokens(rows_, rows, n_vocab_, nullptr, 0, sp, pick_, stream_);
        if (cudaGetLastError() != cudaSuccess ||
            cudaMemcpyAsync(picks.data(), pick_, (size_t) rows * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
            core::window_sync::host_sync(stream_) != cudaSuccess)
            return {model::Status::Error, "gqamoe: the sampled pick failed"};
        if (r.logits &&
            cudaMemcpy(r.logits, rows_ + (size_t) (rows - 1) * n_vocab_, (size_t) n_vocab_ * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
            return {model::Status::Error, "gqamoe: the logits copy failed"};
    } else {
        std::vector<float> host((size_t) rows * n_vocab_);
        if (cudaStreamSynchronize(stream_) != cudaSuccess ||
            cudaMemcpy(host.data(), rows_, host.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
            return {model::Status::Error, "gqamoe: the logits copy failed"};
        if (r.logits) std::memcpy(r.logits, host.data() + (size_t) (rows - 1) * n_vocab_, (size_t) n_vocab_ * sizeof(float));
        for (int i = 0; i < rows; ++i) {
            const float* lg = host.data() + (size_t) i * n_vocab_;
            int best = 0;
            float best_v = lg[0] + (bias_on_ ? host_bias_[0] : 0.0f);
            for (int v = 1; v < n_vocab_; ++v) {
                const float b = lg[v] + (bias_on_ ? host_bias_[(size_t) v] : 0.0f);
                if (b > best_v) {
                    best_v = b;
                    best = v;
                }
            }
            picks[(size_t) i] = best;
        }
    }
    if (r.row_tokens)
        for (int i = 0; i < rows; ++i) r.row_tokens[i] = picks[(size_t) i];
    if (r.next_token) *r.next_token = picks[(size_t) rows - 1];
    return {};
}

model::Result GqaMoeSession::prefill_chunk(const model::PrefillRequest& r) {
    if (r.n_tokens <= 0) return {model::Status::Refused, "gqamoe: an empty prompt chunk"};
    if (r.pos == 0) {
        end_ = 0;
        if (core::ExpertTier* t = model_.tier()) t->forget_use();
    } else if (!can_resume(r.pos, r.pos + r.n_tokens)) {
        return {model::Status::Error, "gqamoe: position " + std::to_string(r.pos) + " is past what the sliding caches hold"};
    }
    std::string err;
    for (int done = 0; done < r.n_tokens;) {
        const int left = r.n_tokens - done;
        // spans through the prompt path while kPromptMin tokens or more are left, the rest in windows
        const bool span = ws_ && left >= kPromptMin;
        const int piece = span ? std::min(kPromptSpan, left) : std::min(kMaxWindow, left);
        const bool ok = span ? run_span(r.tokens + done, piece, r.pos + done, err) : run(r.tokens + done, piece, r.pos + done, 1, err);
        if (!ok) return {model::Status::Error, err};
        done += piece;
        if (r.progress) r.progress(done);
        if (r.stop && r.stop()) return {};
    }
    return {};
}

const void* GqaMoeSession::mmq_weight(const DevTensor& w, int K, std::string& err) {
    const size_t past = prefill::mmq::read_past_bytes(w.type, K);
    if (!past) return w.ptr;
    // the products read the last row of a matrix whose rows are not whole 256-value tiles on to the next tile: such a
    // weight gets a copy of its own with a zeroed tail
    for (size_t i = 0; i < mmq_src_.size(); ++i)
        if (mmq_src_[i] == w.ptr) return mmq_pad_[i];
    void* pad = nullptr;
    if (!ck(cudaMalloc(&pad, w.bytes + past), w.name.c_str(), err)) return nullptr;
    if (!ck(cudaMemcpy(pad, w.ptr, w.bytes, cudaMemcpyDeviceToDevice), w.name.c_str(), err) ||
        !ck(cudaMemset((uint8_t*) pad + w.bytes, 0, past), w.name.c_str(), err)) {
        cudaFree(pad);
        return nullptr;
    }
    mmq_src_.push_back(w.ptr);
    mmq_pad_.push_back(pad);
    return pad;
}

bool GqaMoeSession::wide_proj(const DevTensor* w, const float* x, float* y, int T, int N, int K, std::string& err) {
    namespace mmq = prefill::mmq;
    const void* wdev = mmq_weight(*w, K, err);
    if (!wdev) return false;
    const int64_t tile = ((int64_t) w->type << 32) | (uint32_t) N;   // a type's tiles are readied once per row count
    if (std::find(mmq_tiles_.begin(), mmq_tiles_.end(), tile) == mmq_tiles_.end()) {
        mmq::load(w->type, N);
        mmq_tiles_.push_back(tile);
    }
    mmq::quantize(x, nullptr, wxq_, w->type, K, K, T, stream_);
    if (wbounds_host_[1] != T) {
        wbounds_host_[0] = 0;
        wbounds_host_[1] = T;
        if (!ck(cudaMemcpyAsync(wbounds_, wbounds_host_, sizeof wbounds_host_, cudaMemcpyHostToDevice, stream_), "the chunk's bounds", err) ||
            !ck(cudaStreamSynchronize(stream_), "the chunk's bounds", err))
            return false;
    }
    mmq::Product q;
    q.w = wdev;
    q.type = w->type;
    q.w_rows = N;
    q.w_cols = K;
    q.expert_bytes = mmq::matrix_bytes(w->type, N, K);
    q.n = 1;
    q.xq = wxq_;
    q.bounds = wbounds_;
    q.ids = wids_;
    q.total_rows = T;
    q.max_rows = T;
    q.dst = y;
    q.ld_dst = N;
    mmq_->run(q, stream_);
    return true;
}

std::unique_ptr<model::ModelSession> make_session(GqaMoeModel& model, std::string& err) {
    auto s = std::make_unique<GqaMoeSession>(model, err);
    if (!err.empty()) return nullptr;
    return s;
}

}  // namespace basalt::models::gqamoe
