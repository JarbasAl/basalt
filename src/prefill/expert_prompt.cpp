// src/prefill/expert_prompt.cpp - see basalt/prefill/expert_prompt.hpp.
//
// One layer: the host groups the span's pairs by expert, then stages the experts kPromptStageExperts at a time on a copy
// stream - a set's copies run while the set before it multiplies - and the products of each set run over all of its
// rows, each expert's rows then added into their tokens' sums. A staged expert's NVFP4 scale tail is copied out beside it
// and the bytes after its down rows are zeroed: the down product reads the last row on to the next 256 values, and the
// activations there are zeros, so zeroed weights keep the products finite.
#include "basalt/prefill/expert_prompt.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/dense_ops.hpp"

#include <algorithm>
#include <numeric>

namespace basalt::prefill {

namespace {

constexpr int kNvfp4 = 40;
constexpr int64_t kIdentTile = 512;   // the identity map reaches past the last row by a tile of the products

using Layer = ExpertPromptSpec::Layer;

int64_t gu_rows(const ExpertPromptSpec& s) { return s.gated ? 2 * s.n_ff : s.n_ff; }

size_t read_past(const ExpertPromptSpec& s) {
    size_t past = 16;
    for (const Layer& e : s.layers) {
        if (!e.blob_bytes) continue;
        past = std::max(past, mmq::read_past_bytes(e.gu_type, s.width));
        past = std::max(past, mmq::read_past_bytes(e.d_type, s.n_ff));
    }
    return past;
}

size_t stage_stride(const ExpertPromptSpec& s) {
    uint64_t unit = 16, blob = 0;
    for (const Layer& e : s.layers) {
        if (!e.blob_bytes) continue;
        for (int t : {e.gu_type, e.d_type}) unit = std::lcm<uint64_t>(unit, ggml_type_size((ggml_type) t));
        blob = std::max<uint64_t>(blob, e.blob_bytes);
    }
    return blob ? (size_t) ((blob + unit - 1) / unit * unit) : 0;
}

}  // namespace

bool expert_prompt_usable(const ExpertPromptSpec& s) {
    if (!mmq::built()) return false;
    bool any = false;
    for (const Layer& e : s.layers) {
        if (!e.blob_bytes) continue;
        // the gated path reads NVFP4's scale tail for relu^2 only
        if (!mmq::supported(e.gu_type) || !mmq::supported(e.d_type) || !mmq::fits(e.gu_type, gu_rows(s)) ||
            !mmq::fits(e.d_type, s.width) || (s.gated && e.gu_type == kNvfp4))
            return false;
        any = true;
    }
    return any && s.n_used <= kernels::kMaxExpertsPerToken;
}

ExpertPrompt::~ExpertPrompt() {
    if (copy_) cudaStreamSynchronize(copy_);
    if (stream_) cudaStreamSynchronize(stream_);
    for (Stage& s : stage_) {
        if (s.blobs) cudaFree(s.blobs);
        if (s.tails) cudaFree(s.tails);
        if (s.bounds) cudaFree(s.bounds);
        if (s.host) cudaFreeHost(s.host);
        if (s.copied) cudaEventDestroy(s.copied);
        if (s.done) cudaEventDestroy(s.done);
    }
    for (void* q : {(void*) rows_, (void*) pair_, (void*) ident_, (void*) tok_, (void*) u_, (void*) h_, xq_tok_, xq1_, xq2_})
        if (q) cudaFree(q);
    if (tok_pin_) cudaFreeHost(tok_pin_);
    if (pair_pin_) cudaFreeHost(pair_pin_);
    if (host_done_) cudaEventDestroy(host_done_);
    if (copy_) cudaStreamDestroy(copy_);
}

bool ExpertPrompt::init(int tokens, std::string& err) {
    const int64_t T = tokens, P = T * s_.n_used, W = s_.width, F = s_.n_ff;
    stride_ = stage_stride(s_);
    const size_t past = read_past(s_);
    bool ok = cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) == cudaSuccess &&
              cudaEventCreateWithFlags(&host_done_, cudaEventDisableTiming) == cudaSuccess &&
              cudaHostAlloc((void**) &tok_pin_, (size_t) P * 4, cudaHostAllocDefault) == cudaSuccess &&
              cudaHostAlloc((void**) &pair_pin_, (size_t) P * 4, cudaHostAllocDefault) == cudaSuccess &&
              cudaMalloc((void**) &rows_, (size_t) T * W * 4) == cudaSuccess &&
              cudaMalloc((void**) &pair_, (size_t) P * 4) == cudaSuccess &&
              cudaMalloc((void**) &ident_, (size_t) (T + kIdentTile) * 4) == cudaSuccess &&
              cudaMalloc((void**) &tok_, (size_t) P * 4) == cudaSuccess &&
              cudaMalloc((void**) &u_, (size_t) T * gu_rows(s_) * 4) == cudaSuccess &&
              ((s_.gated && std::none_of(s_.layers.begin(), s_.layers.end(), [](const Layer& e) { return e.oai; })) ||
               cudaMalloc((void**) &h_, (size_t) T * F * 4) == cudaSuccess) &&
              cudaMalloc(&xq_tok_, mmq::q8_bytes(T, W)) == cudaSuccess && cudaMalloc(&xq1_, mmq::q8_bytes(T, W)) == cudaSuccess &&
              cudaMalloc(&xq2_, mmq::q8_bytes(T, F)) == cudaSuccess;
    if (ok) cudaEventRecord(host_done_, stream_);
    for (Stage& s : stage_) {
        ok = ok && cudaMalloc((void**) &s.blobs, kPromptStageExperts * stride_ + past) == cudaSuccess &&
             cudaMemset(s.blobs, 0, kPromptStageExperts * stride_ + past) == cudaSuccess &&
             cudaMalloc((void**) &s.tails, 16 * kPromptStageExperts) == cudaSuccess &&
             cudaMemset(s.tails, 0, 16 * kPromptStageExperts) == cudaSuccess &&
             cudaMalloc((void**) &s.bounds, (kPromptStageExperts + 1) * 4) == cudaSuccess &&
             cudaHostAlloc((void**) &s.host, (kPromptStageExperts + 1) * 4, cudaHostAllocDefault) == cudaSuccess &&
             cudaEventCreateWithFlags(&s.copied, cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&s.done, cudaEventDisableTiming) == cudaSuccess;
        if (ok) cudaEventRecord(s.done, stream_);
    }
    if (!ok) {
        cudaGetLastError();
        err = std::string(s_.area) + ": out of device memory for the prompt path's experts";
        return false;
    }
    mmq::iota(ident_, T + kIdentTile, stream_);
    // every tile the products may pick: a tile readied at its first launch would wait for the copies queued on the card
    std::vector<std::pair<int, int64_t>> tiles;
    for (const Layer& e : s_.layers) {
        if (!e.blob_bytes) continue;
        for (const auto& t : {std::make_pair(e.gu_type, gu_rows(s_)), std::make_pair(e.d_type, W)})
            if (std::find(tiles.begin(), tiles.end(), t) == tiles.end()) tiles.push_back(t);
    }
    for (const auto& [t, rows] : tiles) mmq::load(t, rows);
    cap_ = tokens;
    return cudaDeviceSynchronize() == cudaSuccess;
}

bool ExpertPrompt::stage_set(core::ExpertTier& tier, int layer, const int* experts, int nb, Stage& s, std::string& err) {
    const Layer& el = s_.layers[(size_t) layer];
    const kernels::NativeExpertLayout& L = el.layout;
    cudaError_t ce = cudaSuccess;
    std::vector<std::pair<int, uint8_t*>> from_file;
    for (int q = 0; q < nb && ce == cudaSuccess; ++q) {
        const int e = experts[q];
        uint8_t* dst = s.blobs + stride_ * (size_t) q;
        const core::ExpertTier::Source src = tier.locate(layer, e);
        if (src.dev) {
            ce = cudaMemcpyAsync(dst, src.dev, el.blob_bytes, cudaMemcpyDeviceToDevice, copy_);
        } else if (src.pinned) {
            ce = cudaMemcpyAsync(dst, src.pinned, el.blob_bytes, cudaMemcpyHostToDevice, copy_);
        } else if (tier.file_only(layer, e)) {
            from_file.emplace_back(e, dst);
        } else if (const uint8_t* hb = tier.host_blob(layer, e)) {
            ce = cudaMemcpyAsync(dst, hb, el.blob_bytes, cudaMemcpyHostToDevice, copy_);
        } else {
            err = std::string(s_.area) + " prompt: expert " + std::to_string(e) + " of layer " + std::to_string(layer) +
                  " has no copy";
            return false;
        }
    }
    if (ce == cudaSuccess && !files_.copy(tier, layer, from_file, kPromptStageExperts, copy_, err)) return false;
    const size_t down_end = L.down_off + (size_t) L.n_embd * L.d_row;
    for (int q = 0; q < nb && ce == cudaSuccess; ++q) {
        uint8_t* dst = s.blobs + stride_ * (size_t) q;
        if (el.gu_type == kNvfp4)
            ce = cudaMemcpyAsync(s.tails + 4 * q, dst + L.bytes - kernels::cpu::kNvfp4Tail, kernels::cpu::kNvfp4Tail,
                                 cudaMemcpyDeviceToDevice, copy_);
        if (ce == cudaSuccess) ce = cudaMemsetAsync(dst + down_end, 0, stride_ - down_end, copy_);
    }
    if (ce != cudaSuccess) {
        err = std::string(s_.area) + " prompt: staging an expert: " + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

void ExpertPrompt::products(int layer, int T, const Stage& s, int nb, int64_t pos, int64_t rows, int64_t max_rows) {
    const int64_t W = s_.width, F = s_.n_ff;
    const Layer& el = s_.layers[(size_t) layer];
    mmq::gather_q8(xq_tok_, T, tok_ + pos, xq1_, rows, W, stream_);
    mmq::Product u;
    u.w = s.blobs;
    u.type = el.gu_type;
    u.w_rows = gu_rows(s_);
    u.w_cols = W;
    u.expert_bytes = stride_;
    u.n = nb;
    u.xq = xq1_;
    u.bounds = s.bounds;
    u.ids = ident_;
    u.total_rows = rows;
    u.max_rows = max_rows;
    u.dst = u_;
    u.ld_dst = gu_rows(s_);
    ctx_.run(u, stream_);
    if (el.oai) {
        kernels::swiglu_oai(u_, u_ + F, h_, rows, F, gu_rows(s_), stream_);
        mmq::quantize(h_, nullptr, xq2_, el.d_type, F, F, rows, stream_);
    } else if (s_.gated) {
        mmq::swiglu_clamped_quantize(u_, nullptr, xq2_, el.d_type, rows, F, el.limit, stream_, nullptr, /*exact_exp=*/true);
    } else {
        kernels::relu2_rows(u_, h_, rows, (int) F, el.gu_type == kNvfp4 ? s.tails : nullptr, s.bounds, nb, stream_);
        mmq::quantize(h_, nullptr, xq2_, el.d_type, F, F, rows, stream_);
    }
    mmq::Product d;
    d.w = s.blobs + el.layout.down_off;
    d.type = el.d_type;
    d.w_rows = W;
    d.w_cols = F;
    d.expert_bytes = stride_;
    d.n = nb;
    d.xq = xq2_;
    d.bounds = s.bounds;
    d.ids = ident_;   // the launch's rows from rows_'s first
    d.total_rows = rows;
    d.max_rows = max_rows;
    d.dst = rows_;
    d.ld_dst = W;
    ctx_.run(d, stream_);
}

bool ExpertPrompt::routed(core::ExpertTier& tier, int layer, int T, const float* x, const int32_t* ids, const float* w,
                          float* out, std::string& err) {
    const int K = s_.n_used, NE = s_.n_expert, P = T * K;
    const int64_t W = s_.width;
    if (T > cap_) {
        err = std::string(s_.area) + " prompt: a chunk wider than its buffers";
        return false;
    }
    for (int i = 0; i < P; ++i)
        if (ids[i] < 0 || ids[i] >= NE) {
            err = std::string(s_.area) + " prompt: the router returned expert " + std::to_string(ids[i]);
            return false;
        }
    // the pinned maps of the last layer are uploaded before they are written again
    cudaEventSynchronize(host_done_);
    if (cudaMemsetAsync(out, 0, (size_t) T * W * sizeof(float), stream_) != cudaSuccess) {
        err = std::string(s_.area) + " prompt: clearing the experts' sums failed";
        return false;
    }
    start_.assign((size_t) NE + 1, 0);
    for (int i = 0; i < P; ++i) ++start_[(size_t) ids[i] + 1];
    for (int e = 0; e < NE; ++e) start_[(size_t) e + 1] += start_[(size_t) e];
    fill_.assign(start_.begin(), start_.end() - 1);
    pairs_.resize((size_t) P);
    for (int i = 0; i < P; ++i) pairs_[(size_t) fill_[(size_t) ids[i]]++] = i;
    std::vector<int> experts;
    for (int e = 0; e < NE; ++e)
        if (start_[(size_t) e + 1] > start_[(size_t) e]) experts.push_back(e);
    auto n_rows = [&](int e) { return (int64_t) (start_[(size_t) e + 1] - start_[(size_t) e]); };
    int64_t at = 0;
    for (int e : experts)
        for (int32_t i = start_[(size_t) e]; i < start_[(size_t) e + 1]; ++i) {
            tok_pin_[at] = pairs_[(size_t) i] / K;
            pair_pin_[at] = pairs_[(size_t) i];
            ++at;
        }
    const Layer& el = s_.layers[(size_t) layer];
    if (cudaMemcpyAsync(tok_, tok_pin_, (size_t) P * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
        cudaMemcpyAsync(pair_, pair_pin_, (size_t) P * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
        err = std::string(s_.area) + " prompt: the row maps' upload failed";
        return false;
    }
    cudaEventRecord(host_done_, stream_);
    mmq::quantize(x, nullptr, xq_tok_, el.gu_type, W, W, T, stream_);
    int64_t pos = 0;
    for (size_t b0 = 0; b0 < experts.size();) {
        // a launch: up to kPromptStageExperts experts and up to cap_ rows (one expert has at most T rows)
        int nb = 0;
        int64_t rows = 0, max_rows = 0;
        while (b0 + (size_t) nb < experts.size() && nb < kPromptStageExperts) {
            const int64_t c = n_rows(experts[b0 + (size_t) nb]);
            if (nb > 0 && rows + c > cap_) break;
            rows += c;
            max_rows = std::max(max_rows, c);
            ++nb;
        }
        Stage& s = stage_[launch_++ % kPromptStages];
        cudaEventSynchronize(s.done);   // its blobs, tails and pinned bounds are free
        if (!stage_set(tier, layer, experts.data() + b0, nb, s, err)) return false;
        cudaEventRecord(s.copied, copy_);
        s.host[0] = 0;
        for (int q = 0; q < nb; ++q) s.host[q + 1] = s.host[q] + (int32_t) n_rows(experts[b0 + (size_t) q]);
        cudaMemcpyAsync(s.bounds, s.host, (size_t) (nb + 1) * 4, cudaMemcpyHostToDevice, stream_);
        cudaStreamWaitEvent(stream_, s.copied, 0);
        products(layer, T, s, nb, pos, rows, max_rows);
        cudaEventRecord(s.done, stream_);
        // each expert's rows into their tokens' sums, the experts in order: one expert's tokens are all different
        for (int q = 0; q < nb; ++q) {
            const int64_t r0 = s.host[q], n = s.host[q + 1] - s.host[q];
            if (el.out_norm)
                kernels::norm_rows_inplace(rows_ + (size_t) r0 * W, el.out_norm + (size_t) experts[b0 + (size_t) q] * W, (int) n,
                                           (int) W, s_.norm_eps, stream_);
            kernels::scatter_rows_add(rows_ + (size_t) r0 * W, tok_ + pos + r0, pair_ + pos + r0, w, (int) n, (int) W, out, stream_);
        }
        b0 += (size_t) nb;
        pos += rows;
    }
    if (const cudaError_t ce = cudaGetLastError(); ce != cudaSuccess) {
        err = std::string(s_.area) + " prompt: " + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

}  // namespace basalt::prefill
