// src/models/mladsa/session_head.cpp - one mladsa conversation's logits and what is drawn from them: the copied rows, the
// bias, resampling and log-probabilities.
#include "models/mladsa/session.hpp"

#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/sampler.hpp"
#include "models/mladsa/model.hpp"

#include <string>

namespace basalt::models::mladsa {

model::Result MlaDsaSession::copy_logits(int row, float* out) {
    if (!ran_) return {model::Status::Error, "mladsa: no window has run, so there are no logits to read"};
    if (row < 0 || row >= logit_rows_)
        return {model::Status::Error, "mladsa: row " + std::to_string(row) + " is outside the last window's " + std::to_string(logit_rows_) + " rows"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess ||
        cudaMemcpy(out, rows_ + (size_t) row * n_vocab_, (size_t) n_vocab_ * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, "mladsa: the logits copy failed"};
    return {};
}

model::Result MlaDsaSession::set_logit_bias(const float* bias) {
    std::string err;
    if (!head_.set_bias(bias, stream_, err)) return {model::Status::Error, "mladsa: " + err};
    return {};
}

model::Result MlaDsaSession::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    if (!ran_) return {model::Status::Error, "mladsa: no window has run, so there is nothing to draw again"};
    if (row < 0 || row >= logit_rows_) return {model::Status::Error, "mladsa: row " + std::to_string(row) + " is outside the last window"};
    std::string err;
    const core::HeadRows rows{rows_, stream_, head_.history(), head_.history_len()};
    if (!head_.redraw(rows, row, sampling_, allow_mask, bias, true, pick_, &token, err)) return {model::Status::Error, "mladsa: " + err};
    return {};
}

model::Result MlaDsaSession::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (!ran_ || row0 < 0 || n < 1 || row0 + n > logit_rows_)
        return {model::Status::Error, "mladsa: the session keeps the last window's logits only"};
    const size_t scratch = kernels::row_logprobs_scratch_floats(kMaxWindow, n_vocab_);
    if (!lp_ && (cudaMalloc(reinterpret_cast<void**>(&lp_), (scratch + (size_t) kMaxWindow * kernels::kLogprobStride) * sizeof(float)) != cudaSuccess ||
                 cudaMalloc(reinterpret_cast<void**>(&lp_pick_), kMaxWindow * sizeof(int32_t)) != cudaSuccess))
        return {model::Status::Error, "mladsa: out of device memory for the log probabilities"};
    float* d_out = lp_ + scratch;
    if (cudaMemcpyAsync(lp_pick_, picks, (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
        return {model::Status::Error, "mladsa: the log probabilities failed"};
    kernels::row_logprobs(rows_ + (size_t) row0 * n_vocab_, n, n_vocab_, lp_pick_, top, d_out, lp_, stream_);
    if (cudaMemcpyAsync(out, d_out, (size_t) n * kernels::kLogprobStride * sizeof(float), cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
        cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "mladsa: the log probabilities failed"};
    return {};
}

void MlaDsaSession::end_prompt() {
    if (core::ExpertTier* t = model_.tier()) t->grow();
}

}  // namespace basalt::models::mladsa
