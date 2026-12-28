// src/models/mistral5/prompt_mmq.cpp - the prompt path's products over weights in a GGUF's types (prompt_mmq.hpp).
#include "models/mistral5/prompt_mmq.hpp"

#include "basalt/kernels/expert_plan.hpp"
#include "models/mistral5/mmq_slices.hpp"

#include <algorithm>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mmq = basalt::prefill::mmq;

namespace {

// The widest input of a dense product (the drafter's concatenated rows, the attention's or the mixer's output).
int64_t widest(const Geometry& g) {
    return std::max({(int64_t) g.n_head * g.head_dim, 2 * (int64_t) g.n_embd, (int64_t) g.gdp.out_cols()});
}

size_t q8_input_bytes(const Geometry& g, int rows) {
    return std::max(mmq::q8_bytes((int64_t) rows * g.n_used, g.n_latent), mmq::q8_bytes(rows, widest(g)));
}

}  // namespace

MmqProducts::~MmqProducts() {
    if (bounds_h_) cudaFreeHost(bounds_h_);
    if (rel_h_) cudaFreeHost(rel_h_);
}

bool MmqProducts::init(const Mistral5Model& m, std::string& err) {
    if (!mmq::built()) {
        err = "experts or dense matrices in a GGUF's types need the MMQ prompt path, which this build lacks";
        return false;
    }
    std::set<std::pair<int, int64_t>> products;   // (type, rows) of the weights
    for (int l = 0; l < g_.n_moe; ++l) {
        const ExpertLayer& e = m.pack().experts[(size_t) l];
        if (e.mxfp4()) continue;
        products.insert({e.gu_type, g_.n_ff_exp});
        products.insert({e.d_type, g_.n_latent});
    }
    const auto dense = [&](const Mx8& w) {
        if (w.w && !w.mxfp8()) products.insert({w.type, w.rows});
    };
    const auto sdsa = [&](const SdsaWeights& s) { dense(s.qkv), dense(s.out), dense(s.idx_q); };
    for (const BlockWeights& b : m.blocks()) {
        dense(b.up), dense(b.down), dense(b.gdp.in), dense(b.gdp.out), dense(b.moe.sh_up), dense(b.moe.sh_down);
        sdsa(b.sdsa);
    }
    if (const MtpWeights* t = m.mtp()) dense(t->eh), sdsa(t->sdsa);
    for (const auto& [type, rows] : products) {
        if (!mmq::supported(type) || !mmq::fits(type, rows)) {
            err = "MMQ has no tile for weights of type " + std::to_string(type) + " with " + std::to_string(rows) + " rows";
            return false;
        }
        mmq::load(type, rows);
    }
    if (cudaHostAlloc((void**) &bounds_h_, (size_t) (g_.n_expert + 1) * 4, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &rel_h_, (size_t) 2 * g_.n_expert * 4, cudaHostAllocDefault) != cudaSuccess) {
        cudaGetLastError();
        err = "cannot pin the prompt's expert bounds";
        return false;
    }
    return true;
}

uint64_t MmqProducts::bytes(const Geometry& g, int rows) {
    return q8_input_bytes(g, rows) + (uint64_t) kSlice * g.n_ff_exp * 4 + mmq::q8_bytes(kSlice, g.n_ff_exp) + (uint64_t) rows * g.n_used * 4 +
           2 * (uint64_t) g.n_expert * 4 + 6 * 256;
}

void MmqProducts::take(PromptBuffers& bufs, int rows, bool& ok) {
    rows_ = rows;
    xq_bytes_ = q8_input_bytes(g_, rows);
    xq_ = bufs.take(xq_bytes_, ok);
    h_ = (float*) bufs.take((size_t) kSlice * g_.n_ff_exp * 4, ok);
    hq_ = bufs.take(mmq::q8_bytes(kSlice, g_.n_ff_exp), ok);
    ident_ = (int32_t*) bufs.take((size_t) rows * g_.n_used * 4, ok);
    rel_ = (int32_t*) bufs.take((size_t) 2 * g_.n_expert * 4, ok);
    one_ = (int32_t*) bufs.take(8, ok);
    ident_ready_ = false;
    one_rows_ = 0;
}

void MmqProducts::identity(cudaStream_t st) {
    if (!ident_ready_) mmq::iota(ident_, (int64_t) rows_ * g_.n_used, st);
    ident_ready_ = true;
}

void MmqProducts::dense(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st) {
    if (!x || rows > rows_ || mmq::q8_bytes(rows, m.K) > xq_bytes_)
        throw std::runtime_error("mistral5 prompt: a product's input does not fit the MMQ buffers");
    identity(st);
    if (rows != one_rows_) {
        const int32_t b[2] = {0, rows};
        cudaMemcpyAsync(one_, b, 8, cudaMemcpyHostToDevice, st);   // pageable: copied before the call returns
        one_rows_ = rows;
    }
    mmq::quantize(x, nullptr, xq_, m.type, m.K, m.K, rows, st);
    mmq::Product p;
    p.w = m.w;
    p.type = m.type;
    p.w_rows = m.rows;
    p.w_cols = m.K;
    p.expert_bytes = mmq::matrix_bytes(m.type, m.rows, m.K);
    p.n = 1;
    p.xq = xq_;
    p.bounds = one_;
    p.ids = ident_;
    p.total_rows = p.max_rows = rows;
    p.dst = y;
    p.ld_dst = m.rows;
    ctx_.run(p, st);
}

void MmqProducts::mlp(const Mx8& up, const Mx8& down, const float* x, int rows, float* y, cudaStream_t st) {
    const size_t pad = mmq::q8_bytes(0, up.rows), row = mmq::q8_bytes(1, up.rows) - pad;
    const int most = (int) std::min<int64_t>({rows, (int64_t) kSlice * g_.n_ff_exp / up.rows, (int64_t) ((xq_bytes_ - pad) / row)});
    if (most < 1) throw std::runtime_error("mistral5 prompt: an MLP's hidden rows do not fit the MMQ buffers");
    for (int r = 0; r < rows; r += most) {
        const int n = std::min(most, rows - r);
        dense(up, x + (size_t) r * up.K, n, h_, st);
        relu2(h_, h_, (int64_t) n * up.rows, g_.clamp, st);
        dense(down, h_, n, y + (size_t) r * down.rows, st);
    }
}

void MmqProducts::experts(const bk::NativeExpertLayout& L, const ExpertBufs& b, const void* const* up, const void* const* dn,
                          const float* lat, const int32_t* ids, int rows, float* out, cudaEvent_t staged, cudaStream_t st) {
    const int NE = g_.n_expert, LT = g_.n_latent, F = g_.n_ff_exp;
    const int64_t pairs = (int64_t) rows * g_.n_used;
    identity(st);
    bk::moe_sort(ids, rows, g_.n_used, NE, b.sort_scr, b.bounds, b.tok, b.dst, nullptr, st);
    mmq::quantize(lat, b.tok, xq_, L.up_type, LT, LT, pairs, st);
    // rel_h_ is free too once the stream is idle: the layer before has copied it
    if (cudaMemcpyAsync(bounds_h_, b.bounds, (size_t) (NE + 1) * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess)
        throw std::runtime_error("mistral5 prompt: reading the experts' bounds failed");
    if (staged) cudaStreamWaitEvent(st, staged, 0);
    const std::vector<MmqSlice> slices = mmq_slices(bounds_h_, NE, kSlice);
    std::vector<size_t> rel_at;
    size_t at = 0;
    for (const MmqSlice& s : slices) {
        if (s.rows > kSlice) throw std::runtime_error("mistral5 prompt: an expert with more pairs than the MMQ buffers hold");
        rel_at.push_back(at);
        for (int e = s.e0; e <= s.e1; ++e) rel_h_[at++] = (int32_t) (bounds_h_[e] - s.first);
    }
    if (at) cudaMemcpyAsync(rel_, rel_h_, at * 4, cudaMemcpyHostToDevice, st);
    for (size_t i = 0; i < slices.size(); ++i) {
        const MmqSlice& s = slices[i];
        mmq::Product u;
        u.type = L.up_type;
        u.w_rows = F;
        u.w_cols = LT;
        u.n = s.e1 - s.e0;
        u.w_ptrs = up + s.e0;
        u.xq = xq_;
        u.bounds = b.bounds + s.e0;
        u.ids = ident_;
        u.total_rows = pairs;
        u.max_rows = s.most;
        u.dst = h_ - (ptrdiff_t) s.first * F;   // pair p's hidden row is p - first
        u.ld_dst = F;
        ctx_.run(u, st);
        relu2(h_, h_, s.rows * F, g_.clamp, st);
        mmq::quantize(h_, nullptr, hq_, L.d_type, F, F, s.rows, st);
        mmq::Product d;
        d.type = L.d_type;
        d.w_rows = LT;
        d.w_cols = F;
        d.n = u.n;
        d.w_ptrs = dn + s.e0;
        d.xq = hq_;
        d.bounds = rel_ + rel_at[i];
        d.ids = b.dst + s.first;
        d.total_rows = s.rows;
        d.max_rows = s.most;
        d.dst = out;
        d.ld_dst = LT;
        ctx_.run(d, st);
    }
}

}  // namespace basalt::models::mistral5
