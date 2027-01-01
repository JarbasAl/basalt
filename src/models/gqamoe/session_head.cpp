// src/models/gqamoe/session_head.cpp - one gqamoe conversation's logits and what is drawn from them: the copied rows,
// the bias, resampling and log-probabilities.
#include "models/gqamoe/session.hpp"

#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/sampler.hpp"
#include "models/gqamoe/session_scratch.hpp"

#include <cstring>
#include <string>
#include <vector>
#include "models/gqamoe/model.hpp"

namespace basalt::models::gqamoe {

model::Result GqaMoeSession::copy_logits(int row, float* out) {
    if (!ran_) return {model::Status::Error, "gqamoe: no window has run, so there are no logits to read"};
    if (row < 0 || row >= logit_rows_)
        return {model::Status::Error, "gqamoe: row " + std::to_string(row) + " is outside the last window's " + std::to_string(logit_rows_) + " rows"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess ||
        cudaMemcpy(out, rows_ + (size_t) row * n_vocab_, (size_t) n_vocab_ * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, "gqamoe: the logits copy failed"};
    return {};
}

model::Result GqaMoeSession::set_logit_bias(const float* bias) {
    std::string err;
    if (!head_.set_bias(bias, stream_, err)) return {model::Status::Error, "gqamoe: " + err};
    return {};
}

model::Result GqaMoeSession::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    if (!ran_) return {model::Status::Error, "gqamoe: no window has run, so there is nothing to draw again"};
    if (row < 0 || row >= logit_rows_) return {model::Status::Error, "gqamoe: row " + std::to_string(row) + " is outside the last window"};
    std::string err;
    const core::HeadRows rows{rows_, stream_, head_.history(), head_.history_len()};
    if (!head_.redraw(rows, row, sampling_, allow_mask, bias, true, pick_, &token, err)) return {model::Status::Error, "gqamoe: " + err};
    return {};
}

model::Result GqaMoeSession::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (!ran_ || row0 < 0 || n < 1 || row0 + n > logit_rows_)
        return {model::Status::Error, "gqamoe: the session keeps the last window's logits only"};
    const size_t scratch = kernels::row_logprobs_scratch_floats(kMaxWindow, n_vocab_);
    if (!lp_ && (cudaMalloc(reinterpret_cast<void**>(&lp_), (scratch + (size_t) kMaxWindow * kernels::kLogprobStride) * sizeof(float)) != cudaSuccess ||
                 cudaMalloc(reinterpret_cast<void**>(&lp_pick_), kMaxWindow * sizeof(int32_t)) != cudaSuccess))
        return {model::Status::Error, "gqamoe: out of device memory for the log probabilities"};
    float* d_out = lp_ + scratch;
    if (cudaMemcpyAsync(lp_pick_, picks, (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
        return {model::Status::Error, "gqamoe: the log probabilities failed"};
    kernels::row_logprobs(rows_ + (size_t) row0 * n_vocab_, n, n_vocab_, lp_pick_, top, d_out, lp_, stream_);
    if (cudaMemcpyAsync(out, d_out, (size_t) n * kernels::kLogprobStride * sizeof(float), cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
        cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "gqamoe: the log probabilities failed"};
    return {};
}

void GqaMoeSession::end_prompt() {
    if (core::ExpertTier* t = model_.tier()) t->grow();
}

}  // namespace basalt::models::gqamoe
