// src/models/gqamoe/session.hpp - one gqamoe conversation: the KV caches, the window scratch, and the forward pass.
//
// A full layer's fp16 KV cache holds the whole context; a sliding layer's is a ring of its window plus one prompt chunk,
// so a read may go back at most kPromptChunk rows (can_resume). A window is at most kMaxWindow tokens (native_mmvq's
// columns). A prompt is read a layer at a time over spans of up to kPromptSpan tokens: the dense parts in chunks of
// kPromptChunk rows through the MMQ products, the experts of a layer staged once for the span (prefill/expert_prompt.hpp).
// The session keeps no checkpoints.
#pragma once

#include "basalt/kernels/dense_ops.hpp"      // RopeSpec
#include "basalt/kernels/sampler.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/kernels/expert_sum.hpp"
#include "basalt/prefill/expert_prompt.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "models/gqamoe/indexer.hpp"
#include "models/gqamoe/pack.hpp"

#include <cuda_runtime.h>

#include <algorithm>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::gqamoe {

class GqaMoeModel;
struct DevTensor;

constexpr int kMaxWindow = 8;
constexpr int kPromptChunk = 512;
constexpr int kPromptSpan = 8192;
/// The fewest tokens a prompt chunk takes: below it the chunk's staging of nearly every expert costs more than windows.
constexpr int kPromptMin = 64;

class GqaMoeSession final : public model::ModelSession {
public:
    GqaMoeSession(GqaMoeModel& model, std::string& err);
    ~GqaMoeSession() override;
    GqaMoeSession(const GqaMoeSession&) = delete;
    GqaMoeSession& operator=(const GqaMoeSession&) = delete;

    model::Result decode_window(const model::DecodeRequest& r) override;
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    bool can_resume(int64_t pos, int64_t stop) const override;
    model::Result copy_logits(int row, float* out) override;
    model::Result set_logit_bias(const float* bias) override;
    model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override;
    void end_prompt() override;
    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    int max_window() const override { return 1; }

private:
    struct Scratch;
    struct LayerKv {
        uint16_t* k = nullptr;   // [cap][n_kv][hd] fp16
        uint16_t* v = nullptr;
        int64_t cap = 0;         // cells; position p lives in cell p % cap
        uint16_t* idx = nullptr; // a block sparse layer's indexer keys [cap][128] fp16
    };
    /// The model over `T` tokens at positions pos .. pos + T - 1; the last `logit_rows` rows' logits land in `rows_`.
    bool run(const int32_t* tokens, int T, int64_t pos, int logit_rows, std::string& err);
    /// The model over a prompt span of `T` <= kPromptSpan tokens, a layer at a time; the last row's logits land in `rows_`.
    bool run_span(const int32_t* tokens, int T, int64_t pos, std::string& err);
    /// One MoE layer over the span's residual `X` [T][E]: the router and shared expert in chunks, the routed experts once.
    bool span_moe(int layer, float* X, int T, std::string& err);
    bool alloc_scratch(Scratch& s, int T, std::string& err);
    bool open_prompt_path(std::string& err);
    /// y[T][N] = x[T][K] . w through the MMQ products (a prompt chunk).
    bool wide_proj(const DevTensor* w, const float* x, float* y, int T, int N, int K, std::string& err);
    const void* mmq_weight(const DevTensor& w, int K, std::string& err);
    bool embed(const int32_t* tokens, int T, float* out, std::string& err);
    /// y[T][N] = x[T][K] . w, `w` the pack tensor [K] x N (GGUF order); `q8_ready`: x is already in dq8_.
    bool proj(const DevTensor* w, const float* x, float* y, int T, int N, int K, std::string& err, bool q8_ready = false);
    bool attention(int layer, const float* normed, float* out, int T, int64_t pos, std::string& err);
    /// A block sparse layer's heads over the blocks its indexer picks, into cur_->ao; q in cur_->qr, k and v cached.
    bool sparse_attention(int layer, const float* normed, int T, int64_t pos, std::string& err);
    /// The SwiGLU MLP `ffn_gate`/`ffn_up`/`ffn_down` + `suffix` (dense layers "", shared experts "_shexp").
    bool mlp(int layer, const char* suffix, int width, const float* normed, float* out, int T, std::string& err);
    bool moe(int layer, const float* normed, float* out, int T, std::string& err);
    /// x += sub; in Ergo x = x * `scale` + rms(sub) * `norm`, the layer's norm and residual scale of those names.
    bool join(int layer, const char* norm, const char* scale, float* x, const float* sub, int T, std::string& err);
    // Ergo's (session_ergo.cpp)
    void norm_experts(const DevTensor& weights, kernels::RowPtrs& rows, const int32_t* ids, int n_rows);
    bool norm_shared(int layer, const float* shared, float* out, int T, std::string& err);
    bool span_shared_after(int layer, float* X, int T, std::string& err);
    /// The CPU's share of the last decode MoE layer, left running while the host queued what follows: waited for, its
    /// word raised, its misses promoted.
    void finish_pending();
    const DevTensor* need(int layer, const char* suffix, std::string& err) const;

    GqaMoeModel& model_;
    const Geometry& g_;
    const int kHd;   // head width: 128 or 192
    cudaStream_t stream_ = nullptr;
    // caches
    uint16_t* kv_full_ = nullptr;    // every full layer's K then V
    uint16_t* kv_ring_ = nullptr;    // every sliding layer's
    uint16_t* kv_index_ = nullptr;   // every block sparse layer's indexer keys
    std::vector<LayerKv> kv_;        // by layer
    uint64_t context_ = 0;
    int64_t end_ = 0;                // the cells written: [0, end_), a sliding layer keeping the last of them
    int64_t high_ = 0;               // the furthest position written since the last read from 0: a ring holds its last cells
    kernels::RopeSpec rope_full_, rope_sliding_;
    std::unique_ptr<Indexer> indexer_;   // the full layers' sparse attention (Step 5)
    float* d_inv_freq_ = nullptr;    // the indexer's rotary frequencies
    float* att_scr_ = nullptr;
    int64_t att_full_cells_ = 0, att_sliding_cells_ = 0;
    // scratch
    std::unique_ptr<Scratch> s_;
    Scratch* cur_ = nullptr;         // the pass's buffers: s_, or the prompt chunk's
    bool wide_ = false;              // the pass is a prompt chunk: its products are MMQ
    // the prompt path (open when the pack's formats have MMQ products)
    std::unique_ptr<Scratch> ws_;
    std::unique_ptr<prefill::ExpertPrompt> pmoe_;
    std::unique_ptr<prefill::mmq::Context> mmq_;
    void* wxq_ = nullptr;            // a chunk's activations quantized for MMQ
    int32_t* wbounds_ = nullptr;     // {0, T}
    int32_t* wids_ = nullptr;        // the identity row map
    int32_t* h_wids_ = nullptr;      // pinned: a span's router picks
    float* sx_ = nullptr;            // [span][E]: the residual
    float* snorm_ = nullptr;         // [span][E]: a MoE layer's experts' inputs
    float* sesum_ = nullptr;         // [span][E]: and their sums
    int32_t* sids_ = nullptr;        // [span][n_used]: its picks
    float* sw_ = nullptr;            // [span][n_used]: and their weights
    int32_t wbounds_host_[2] = {0, 0};
    std::vector<int64_t> mmq_tiles_;
    std::vector<const void*> mmq_src_;
    std::vector<void*> mmq_pad_;
    void* dq8_ = nullptr;            // one q8_1 row per token, for the widest product input
    void* x_q8_ = nullptr;           // the experts' q8_1 activations
    void* ex_scr_ = nullptr;         // native_expert_grouped's scratch
    float* ex_rows_ = nullptr;       // the rows the card's experts write, [kMaxSumRows][E]
    void* plan_dev_[2] = {nullptr, nullptr};
    int32_t* h_ids_ = nullptr;       // pinned: the router's picks of a window
    float* h_x_ = nullptr;           // pinned: the experts' activations of a window
    void* h_join_ = nullptr;         // mapped: the word the sum waits on while the pool writes its rows
    void* d_join_ = nullptr;
    cudaEvent_t ids_ready_ = nullptr;   // a decode MoE layer's picks and rows are on the host
    struct PendingCpu {
        bool on = false;
        int layer = -1;
        core::ExpertTier::Lookup lk;
        core::JoinWord jw;
    };
    std::unique_ptr<PendingCpu> pend_;
    uint32_t join_seq_ = 0;
    // logits and sampling
    int n_vocab_ = 0;
    float* rows_ = nullptr;          // [kMaxWindow][n_vocab]: the last window's rows of logits
    int logit_rows_ = 0;
    int32_t* pick_ = nullptr;
    float* d_bias_ = nullptr;
    float* d_resample_bias_ = nullptr;
    uint32_t* d_mask_ = nullptr;
    float* lp_ = nullptr;            // row_logprobs' scratch, then its rows (allocated at the first request for them)
    int32_t* lp_pick_ = nullptr;
    std::vector<float> host_bias_;
    bool bias_on_ = false;
    uint64_t draws_ = 0;
    kernels::SamplerParams sampling_{};
    bool ran_ = false;
    // Window sizes a pass has run: their kernels are loaded, so a later one may queue layers behind the join word.
    // A launch that loads a kernel while the stream waits for the host never returns.
    uint32_t ran_sizes_ = 0;
};

std::unique_ptr<model::ModelSession> make_session(GqaMoeModel& model, std::string& err);

}  // namespace basalt::models::gqamoe
