// src/core/head_draws.cpp - a request's logit bias, the masked redraw of a row and the rows' log probabilities.
#include "basalt/core/head_draws.hpp"

#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/logprobs.hpp"

#include <vector>

namespace basalt::core {

bool HeadDraws::device_bias(float*& dev, const float* host, cudaStream_t stream, std::string& err) {
    const size_t bytes = (size_t) n_vocab_ * sizeof(float);
    if (dev == nullptr) {
        dev = (float*) take_(bytes);
        if (dev == nullptr) {
            err = "out of device memory for a logit bias";
            return false;
        }
    }
    // on the sampling stream itself: a plain cudaMemcpy does not order against it, so a draw could read the previous bias
    if (cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        err = "the logit bias upload failed";
        return false;
    }
    return true;
}

bool HeadDraws::device_mask(const uint32_t* host, cudaStream_t stream, std::string& err) {
    const size_t bytes = (((size_t) n_vocab_ + 31u) / 32u) * sizeof(uint32_t);
    if (d_mask_ == nullptr) {
        d_mask_ = (uint32_t*) take_(bytes);
        if (d_mask_ == nullptr) {
            err = "out of device memory for a grammar mask";
            return false;
        }
    }
    if (cudaMemcpyAsync(d_mask_, host, bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        err = "the grammar mask upload failed";
        return false;
    }
    return true;
}

bool HeadDraws::set_bias(const float* host, cudaStream_t stream, std::string& err) {
    bias_on_ = host != nullptr;
    if (!bias_on_) return true;
    return device_bias(d_bias_, host, stream, err);
}

bool HeadDraws::draw(const HeadRows& h, const model::DecodeRequest& r, int rows, int max_rows, kernels::SamplerParams& kept,
                     int32_t* d_pick, std::string& err) {
    const int first = r.n_tokens - rows;   // the window's row of the first logits row
    kept = r.sampling ? *r.sampling : kernels::SamplerParams{};
    if (!r.sampling) kept.greedy = true;
    kept.counter += (uint64_t) first;
    history_len_ = 0;
    if (kept.penalty_last_n > 0) {
        if (d_history_ == nullptr) d_history_ = (int32_t*) take_((size_t) max_rows * kMaxPenaltyWindow * sizeof(int32_t));
        if (d_history_ == nullptr) {
            err = "out of device memory for the penalties' history";
            return false;
        }
        if (cudaMemcpyAsync(d_history_, r.history + (size_t) first * r.history_len, (size_t) rows * r.history_len * sizeof(int32_t),
                            cudaMemcpyHostToDevice, h.stream) != cudaSuccess) {
            err = "the penalty history upload failed";
            return false;
        }
        history_len_ = r.history_len;
    }
    kernels::SamplerParams sp = kept;
    sp.logit_bias = bias();
    if (!sp.greedy && sp.temperature > 0.f && kernels::sampler_list_len(sp.top_k, n_vocab_) > kernels::kSamplerNarrowMax &&
        !kernels::sampler_wide_reserve(n_vocab_, h.stream)) {
        err = "out of device memory for the sampler";
        return false;
    }
    kernels::sample_tokens(h.logits, rows, n_vocab_, history(), history_len_, sp, d_pick, h.stream);
    std::vector<int32_t> picks((size_t) rows, -1);
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpyAsync(picks.data(), d_pick, (size_t) rows * sizeof(int32_t), cudaMemcpyDeviceToHost, h.stream) != cudaSuccess ||
        (r.logits && cudaMemcpyAsync(r.logits, h.logits + (size_t) (rows - 1) * n_vocab_, (size_t) n_vocab_ * sizeof(float),
                                     cudaMemcpyDeviceToHost, h.stream) != cudaSuccess) ||
        window_sync::host_sync(h.stream) != cudaSuccess) {
        err = "the pick failed";
        return false;
    }
    if (r.row_tokens)
        for (int i = 0; i < rows; ++i) r.row_tokens[i] = picks[(size_t) i];
    if (r.next_token) *r.next_token = picks[(size_t) rows - 1];
    return true;
}

bool HeadDraws::redraw(const HeadRows& h, int row, kernels::SamplerParams sp, const uint32_t* mask, const float* bias,
                       bool reserve_wide, int32_t* d_pick, int32_t* h_pick, std::string& err) {
    if (mask && !device_mask(mask, h.stream, err)) return false;
    if (bias && !device_bias(d_resample_bias_, bias, h.stream, err)) return false;
    sp.logit_bias = bias ? d_resample_bias_ : (bias_on_ ? d_bias_ : nullptr);
    sp.allow_mask = mask ? d_mask_ : nullptr;
    sp.counter = redraw_counter(sp.counter + (uint64_t) row, mask != nullptr, bias != nullptr);
    if (reserve_wide && !sp.greedy && sp.temperature > 0.f &&
        kernels::sampler_list_len(sp.top_k, n_vocab_) > kernels::kSamplerNarrowMax &&
        !kernels::sampler_wide_reserve(n_vocab_, h.stream)) {
        err = "out of device memory for the sampler";
        return false;
    }
    const size_t at = (size_t) (h.row_of ? h.row_of[row] : row);
    kernels::sample_tokens(h.logits + at * (size_t) n_vocab_, 1, n_vocab_,
                           h.history_len > 0 ? h.history + at * (size_t) h.history_len : nullptr, h.history_len, sp, d_pick,
                           h.stream);
    if (cudaMemcpyAsync(h_pick, d_pick, sizeof(int32_t), cudaMemcpyDeviceToHost, h.stream) != cudaSuccess ||
        cudaStreamSynchronize(h.stream) != cudaSuccess) {
        err = "the masked draw failed";
        return false;
    }
    return true;
}

HeadDraws::Logprobs HeadDraws::logprobs(const HeadRows& h, int row0, int n, const int32_t* picks, int top, float* d_scratch,
                                        float* d_out, int32_t* d_picks, float* out) {
    if (cudaMemcpyAsync(d_picks, picks, (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice, h.stream) != cudaSuccess)
        return Logprobs::picks;
    bool contiguous = true;   // rows that follow each other in `logits` go in one launch
    if (h.row_of)
        for (int i = 1; i < n; ++i) contiguous = contiguous && h.row_of[row0 + i] == h.row_of[row0] + i;
    if (contiguous) {
        const size_t at = (size_t) (h.row_of ? h.row_of[row0] : row0);
        kernels::row_logprobs(h.logits + at * (size_t) n_vocab_, n, n_vocab_, d_picks, top, d_out, d_scratch, h.stream);
    } else {
        for (int i = 0; i < n; ++i)
            kernels::row_logprobs(h.logits + (size_t) h.row_of[row0 + i] * (size_t) n_vocab_, 1, n_vocab_, d_picks + i, top,
                                  d_out + (size_t) i * kernels::kLogprobStride, d_scratch, h.stream);
    }
    if (cudaMemcpyAsync(out, d_out, (size_t) n * kernels::kLogprobStride * sizeof(float), cudaMemcpyDeviceToHost,
                        h.stream) != cudaSuccess ||
        cudaStreamSynchronize(h.stream) != cudaSuccess)
        return Logprobs::rows;
    return Logprobs::ok;
}

}  // namespace basalt::core
