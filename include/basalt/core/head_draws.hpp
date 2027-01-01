// include/basalt/core/head_draws.hpp - the requests on a window's head rows that every model answers the same way: a
// request's logit bias on the card, a row drawn again under a grammar mask, and the rows' log probabilities; and the window's
// own draw for a session that keeps nothing of its own for it.
//
// A session holds one HeadDraws and forwards the engine's calls to it (model::ModelSession::set_logit_bias, resample_row,
// row_logprobs). The session says where its head rows stand at each call (HeadRows) and keeps what is its own: the card
// it makes current, its range checks and the wording of its errors. A window's own draw is draw() where the session's
// head rows are all it needs; else it stays with the session, which reads the request's bias through bias().
#pragma once

#include "basalt/kernels/sampler.hpp"
#include "basalt/model/adapter.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

namespace basalt::core {

/// High counter bits XORed into a redraw's Philox counter so a masked or biased redraw never reuses the refused pick's
/// uniform draw, and mask redraws stay independent of bias-only redraws.
inline constexpr uint64_t kRedrawMaskBit = 1ull << 63;
inline constexpr uint64_t kRedrawBiasBit = 1ull << 62;

/// Counter for a row redraw: flips `kRedrawMaskBit` when masked, else `kRedrawBiasBit` when a redraw bias overrides the
/// request's bias, else leaves `counter` unchanged.
inline uint64_t redraw_counter(uint64_t counter, bool has_mask, bool has_bias) noexcept {
    if (has_mask) return counter ^ kRedrawMaskBit;
    if (has_bias) return counter ^ kRedrawBiasBit;
    return counter;
}

/// Where a window left its head rows, as the session states it at each call.
struct HeadRows {
    const float* logits = nullptr;      ///< [rows][n_vocab] on the current card
    cudaStream_t stream = nullptr;      ///< the stream the window's draws ran on
    const int32_t* history = nullptr;   ///< [rows][history_len] on the card, the penalties' tokens of each row; null: none
    int history_len = 0;
    const int* row_of = nullptr;        ///< a request's row -> its row of `logits` and `history`; null: the same row
};

/// The widest penalty window draw() takes: the server's (penalty_last_n).
inline constexpr int kMaxPenaltyWindow = 4096;

/// Why draw() cannot take a window that counts penalties: it has no history for them. Empty when it can. A session asks
/// before it runs the window. The text starts with "sampling ", which the server answers with HTTP 400.
inline std::string penalty_refusal(const model::DecodeRequest& r) {
    if (!r.sampling || r.sampling->penalty_last_n <= 0 || (r.history && r.history_len > 0 && r.history_len <= kMaxPenaltyWindow))
        return {};
    return "sampling penalties need the window's token history (penalty_last_n up to " + std::to_string(kMaxPenaltyWindow) + ")";
}

class HeadDraws {
public:
    /// Device memory the session owns from then on (it frees it with its other buffers); null when there is none.
    using Take = std::function<void*(size_t bytes)>;

    /// Before the first request: the vocabulary, and how the buffers below are taken (each once, at its first use).
    void init(int n_vocab, Take take) {
        n_vocab_ = n_vocab;
        take_ = std::move(take);
    }

    /// The request's bias for the draws that follow (null: none), uploaded on `stream` so a draw queued after it reads it.
    bool set_bias(const float* host, cudaStream_t stream, std::string& err);
    /// The device copy of the request's bias while one is set, else null: what a window's draw adds to its logits.
    const float* bias() const { return bias_on_ ? d_bias_ : nullptr; }
    bool bias_on() const { return bias_on_; }

    /// The picks of a window whose last `rows` rows have their logits at h.logits ([rows][n_vocab]): with the request's
    /// bias, penalties and sampler (none: greedy), row i at the draw index of its window row. Fills r.row_tokens,
    /// r.next_token and r.logits, synced. `kept` is the sampler redraw() takes for these rows, and history() / history_len()
    /// their penalties' tokens. `d_pick`: [rows] on the card; `max_rows`: the widest window, which sizes the history.
    bool draw(const HeadRows& h, const model::DecodeRequest& r, int rows, int max_rows, kernels::SamplerParams& kept,
              int32_t* d_pick, std::string& err);
    const int32_t* history() const { return history_len_ > 0 ? d_history_ : nullptr; }
    int history_len() const { return history_len_; }

    /// Row `row` of the last window drawn again with the window's sampler `sp` at draw
    /// `redraw_counter(sp.counter + row, mask != nullptr, bias != nullptr)`, under `mask`
    /// (packed, (n_vocab + 31) / 32 words; null: none) and `bias` (n_vocab floats, in place of the request's; null: the
    /// request's). The pick lands in `h_pick[0]` through the device word `d_pick`, synced. `reserve_wide`: the wide
    /// sampler's buffers are made here when `sp` samples a list past the narrow path.
    bool redraw(const HeadRows& h, int row, kernels::SamplerParams sp, const uint32_t* mask, const float* bias,
                bool reserve_wide, int32_t* d_pick, int32_t* h_pick, std::string& err);

    /// What failed in logprobs(): the picks' upload, or the kernel, the rows' copy back or the sync.
    enum class Logprobs { ok, picks, rows };
    /// Rows row0 .. row0 + n of the last window: kernels::kLogprobStride floats a row to the host `out`, synced. `d_scratch`
    /// (kernels::row_logprobs_scratch_floats), `d_out` (n rows) and `d_picks` (n) are the session's device buffers.
    Logprobs logprobs(const HeadRows& h, int row0, int n, const int32_t* picks, int top, float* d_scratch, float* d_out,
                      int32_t* d_picks, float* out);

private:
    bool device_bias(float*& dev, const float* host, cudaStream_t stream, std::string& err);
    bool device_mask(const uint32_t* host, cudaStream_t stream, std::string& err);

    int n_vocab_ = 0;
    Take take_;
    float* d_bias_ = nullptr;            // the request's bias
    float* d_resample_bias_ = nullptr;   // one redraw's own bias
    uint32_t* d_mask_ = nullptr;         // one redraw's grammar mask
    bool bias_on_ = false;
    int32_t* d_history_ = nullptr;       // [max_rows][kMaxPenaltyWindow]: the drawn rows' penalty tokens
    int history_len_ = 0;
};

}  // namespace basalt::core
