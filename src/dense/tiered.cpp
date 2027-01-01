// src/dense/tiered.cpp - see tiered.hpp.
#include "tiered.hpp"

#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_sum.hpp"
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/prefill/moe_fp4.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::dense {

namespace {
constexpr uint64_t kModuleRoom = 1ull << 28;   // kernel modules and buffers still to come when the tier opens
constexpr int kArenaRetries = 8;               // reopenings of an expert arena that did not map
constexpr int kArenaRetryStepMib = 512;        // the reserve each reopening adds
}  // namespace

bool TieredExperts::open(const Model& m, core::ExpertTierSpec spec, core::LoadPlan& reads, std::string& err) {
    const Geometry& g = m.g;
    const size_t K = (size_t) g.moe_used, H = (size_t) g.n_embd, E = (size_t) g.moe_experts;
    blob_ = kernels::moe::blob_bytes(g.n_embd, g.moe_ff);
    fd_ = spec.fd;
    const size_t picks = std::max<size_t>((size_t) m.rows, kMoeTile) * K;
    constexpr unsigned kMapped = cudaHostAllocMapped | cudaHostAllocPortable;
    bool ok = cudaHostAlloc((void**) &h_ids_, picks * 4, cudaHostAllocDefault) == cudaSuccess &&
              cudaHostAlloc((void**) &h_x_, (size_t) m.rows * H * 4, cudaHostAllocDefault) == cudaSuccess &&
              cudaHostAlloc((void**) &h_rows_, kRows * K * H * 4, kMapped) == cudaSuccess &&
              cudaHostGetDevicePointer((void**) &d_rows_, h_rows_, 0) == cudaSuccess &&
              cudaHostAlloc((void**) &h_join_, 64, kMapped) == cudaSuccess &&
              cudaHostGetDevicePointer((void**) &d_join_, h_join_, 0) == cudaSuccess &&
              cudaMalloc((void**) &plan_[0], sizeof(kernels::ExpertPlan)) == cudaSuccess &&
              cudaMalloc((void**) &plan_[1], sizeof(kernels::ExpertPlan)) == cudaSuccess &&
              cudaEventCreateWithFlags(&ids_ready_, cudaEventDisableTiming) == cudaSuccess &&
              cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) == cudaSuccess;
    for (Set& s : set_) {
        ok = ok && cudaMalloc((void**) &s.blobs, kStaged * blob_ + 4096) == cudaSuccess &&
             cudaMalloc((void**) &s.table, E * 8) == cudaSuccess &&
             cudaHostAlloc((void**) &s.h_table, E * 8, cudaHostAllocDefault) == cudaSuccess &&
             cudaMalloc((void**) &s.rel, (E + 1) * 4) == cudaSuccess &&
             cudaHostAlloc((void**) &s.h_rel, (E + 1) * 4, cudaHostAllocDefault) == cudaSuccess &&
             cudaEventCreateWithFlags(&s.copied, cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&s.done, cudaEventDisableTiming) == cudaSuccess;
    }
    if (!ok) {
        cudaGetLastError();
        err = m.o.arch + ": out of memory for the buffers of the experts in RAM";
        return false;
    }
    std::memset(h_join_, 0, 64);
    core::ExpertTier::Reserve r;
    r.copies = r.homes = r.modules = kModuleRoom + m.drafter_tmp + (m.o.vision ? pool_spare_bytes(m.o) : 0);
    for (int attempt = 0;; ++attempt) {
        tier_ = std::make_unique<core::ExpertTier>(spec);
        core::LoadPlan trial = reads;
        err.clear();
        if (tier_->open(r, h_rows_, trial, err)) {
            reads = std::move(trial);
            return true;
        }
        tier_.reset();
        if (attempt >= kArenaRetries || err.find("cudaMalloc failed") == std::string::npos) return false;
        spec.vram_reserve_mib += kArenaRetryStepMib;
        basalt::log::warn("basalt dense", "expert arena did not map (%s): reserve raised to %d MiB", err.c_str(), spec.vram_reserve_mib);
    }
}

TieredExperts::~TieredExperts() {
    finish();
    if (copy_) cudaStreamSynchronize(copy_);
    tier_.reset();   // the tier writes through the mapped rows
    for (Set& s : set_) {
        for (void* p : {(void*) s.blobs, (void*) s.table, (void*) s.rel})
            if (p) cudaFree(p);
        if (s.h_table) cudaFreeHost(s.h_table);
        if (s.h_rel) cudaFreeHost(s.h_rel);
        if (s.copied) cudaEventDestroy(s.copied);
        if (s.done) cudaEventDestroy(s.done);
    }
    for (void* p : {(void*) plan_[0], (void*) plan_[1]})
        if (p) cudaFree(p);
    for (void* p : {(void*) h_ids_, (void*) h_x_, (void*) h_rows_, (void*) h_join_})
        if (p) cudaFreeHost(p);
    if (ids_ready_) cudaEventDestroy(ids_ready_);
    if (copy_) cudaStreamDestroy(copy_);
    if (fd_ >= 0) platform::close_fd(fd_);
}

bool TieredExperts::fail(const std::string& what) {
    if (error_.empty()) error_ = what;
    return false;
}

bool TieredExperts::cuda(cudaError_t e, const char* what) {
    return e == cudaSuccess || fail(std::string(what) + ": " + cudaGetErrorString(e));
}

bool TieredExperts::ok(std::string& err) const {
    if (error_.empty()) return true;
    err = "experts in RAM: " + error_;
    return false;
}

void TieredExperts::finish() {
    if (!pend_.on) return;
    tier_->finish_cpu();
    pend_.jw.raise();
    tier_->promote(pend_.layer, pend_.lk);
    pend_.on = false;
}

void TieredExperts::window(Model& m, int layer, uint16_t* resid, const float* xn, const float* shared, int n, cudaStream_t s,
                           cudaEvent_t shared_ready) {
    const Geometry& g = m.g;
    MoeScratch& ms = m.wmoe;
    const int H = g.n_embd, E = g.moe_experts, K = g.moe_used, F = g.moe_ff, ld = E + 1;
    const kernels::moe::Experts ex{nullptr, blob_, E, H, F};
    if (!error_.empty()) return;
    const kernels::PdlScope plain(false);
    if (!cuda(cudaMemcpyAsync(h_ids_, ms.idx, (size_t) n * K * 4, cudaMemcpyDeviceToHost, s), "expert ids") ||
        !cuda(cudaMemcpyAsync(h_x_, xn, (size_t) n * H * 4, cudaMemcpyDeviceToHost, s), "expert inputs") ||
        !cuda(cudaEventRecord(ids_ready_, s), "expert ids"))
        return;
    // the layer before's CPU share ends here: the copies above are queued behind its word
    finish();
    if (!cuda(cudaEventSynchronize(ids_ready_), "expert ids")) return;
    cudaStreamWaitEvent(s, shared_ready, 0);
    std::string err;
    for (int t0 = 0; t0 < n; t0 += kRows) {
        const int nt = std::min(kRows, n - t0);
        // the blocks share the host rows the card sums from, and this block's fetch may replace an expert the block before
        // still has queued
        if (t0 > 0 && !cuda(cudaStreamSynchronize(s), "the block before")) return;
        tier_->pump(layer, 2 + nt);
        int32_t uniq[kRows * 16];
        core::ExpertTier::Use use[kRows * 16];
        int uidx[kRows * 16];
        int nu = 0;
        for (int t = 0; t < nt; ++t)
            for (int k = 0; k < K; ++k) {
                const int32_t e = h_ids_[(size_t) (t0 + t) * K + k];
                int u = 0;
                while (u < nu && uniq[u] != e) ++u;
                if (u == nu) {
                    uniq[nu] = e;
                    use[nu++] = core::ExpertTier::Use{};
                }
                uidx[t * K + k] = u;
                core::ExpertTier::Use& us = use[u];
                us.tok[us.nt] = t;
                us.row[us.nt] = t * K + k;
                ++us.nt;
            }
        core::ExpertTier::Lookup lk;
        if (!tier_->lookup(layer, uniq, nu, lk, err)) {
            fail(err);
            return;
        }
        const int n_fetched = tier_->fetch(layer, lk, use);
        bool cpu = false, reading = false;
        for (int i = 0; i < nu; ++i) {
            cpu = cpu || (!lk.dev[i] && !lk.reading[i]);
            reading = reading || lk.reading[i];
        }
        const float* x = h_x_ + (size_t) t0 * H;
        if (cpu) tier_->start_cpu_window(layer, x, lk, use, h_rows_);
        float* y = ms.y + (size_t) t0 * K * H;
        kernels::RowPtrs rows{};
        for (int r = 0; r < nt * K; ++r) rows.p[r] = lk.dev[uidx[r]] ? y + (size_t) r * H : d_rows_ + (size_t) r * H;
        // the card's share: the experts it holds, then those on their way over the bus
        for (int fetched = 0; fetched < 2; ++fetched) {
            kernels::ExpertPlan pl{};
            int ng = 0, ne = 0;
            for (int i = 0; i < nu; ++i) {
                if (!lk.dev[i] || lk.fetched[i] != (fetched == 1)) continue;
                pl.ptr[ng] = (unsigned long long) lk.dev[i];
                pl.start[ng++] = ne;
                for (int j = 0; j < use[i].nt; ++j, ++ne) {
                    pl.dst[ne] = use[i].row[j];
                    pl.tok[ne] = use[i].tok[j];
                }
            }
            pl.start[ng] = ne;
            pl.ng[0] = ng;
            if (fetched && n_fetched && !tier_->await_fetch(s, err)) {
                if (cpu) tier_->finish_cpu();   // the pool still writes the host rows
                fail(err);
                return;
            }
            if (!ng) continue;
            const kernels::ExpertPlan* d = plan_[fetched];
            kernels::put_words(&pl, plan_[fetched], kernels::kPlanWords, s);
            const kernels::moe::TilePlan tp{d->ptr, d->start, d->ng, d->dst, d->tok, ne};
            kernels::moe::gate_up_tile(ex, tp, xn + (size_t) t0 * H, nt, ms.xh, ms.h16, s);
            kernels::moe::down_tile(ex, tp, ms.h16, y, s);
        }
        core::JoinWord jw;
        if (cpu || reading) {
            jw.word = h_join_;
            jw.value = ++join_seq_;
            jw.armed = true;
            kernels::wait_flag_ge(d_join_, jw.value, s);
        }
        kernels::moe::combine_rows(resid + (size_t) t0 * H, rows, ms.wgt + (size_t) t0 * K, ms.logits + (size_t) t0 * ld + E, ld,
                                   shared + (size_t) t0 * H, nt, K, H, s);
        if (n_fetched) tier_->release_fetch(s);
        if (cpu && !reading && n <= kRows && (ran_sizes_[kind_] >> n & 1) != 0) {
            // the host goes on queueing what follows, all behind the word; the CPU's share ends before the next wait on the
            // host (finish)
            pend_.on = true;
            pend_.layer = layer;
            pend_.lk = lk;
            pend_.jw = jw;
            jw.armed = false;
            tier_->mark_gap(s);
            break;
        }
        if (cpu) tier_->finish_cpu();
        if (reading) {
            if (!tier_->await_reads(err)) {
                jw.raise();   // the card goes on; the output is refused
                fail(err);
                return;
            }
            tier_->start_cpu_window(layer, x, lk, use, h_rows_, /*reading=*/true);
            tier_->finish_cpu();
        }
        jw.raise();
        if (cpu || reading) tier_->promote(layer, lk);
        tier_->mark_gap(s);
    }
}

void TieredExperts::prompt(Model& m, int layer, uint16_t* resid, const float* xn, const float* shared, int n, cudaStream_t s) {
    namespace fp4 = prefill::fp4;
    const Geometry& g = m.g;
    MoeScratch& ms = m.moe;
    const int H = g.n_embd, E = g.moe_experts, K = g.moe_used, F = g.moe_ff, ld = E + 1, pairs = n * K;
    if (!error_.empty()) return;
    // a promotion under way leaves the expert it replaces without a copy until it lands, and the chunk reads the copies
    finish();
    tier_->settle();
    kernels::moe::group(ms.idx, n, K, E, ms.bounds, ms.tok, ms.dst, ms.exp, s);
    fp4::quantize_tokens(xn, n, H, H, ms.a4x, ms.gsx, s, true);
    if (!cuda(cudaMemcpyAsync(h_ids_, ms.idx, (size_t) pairs * 4, cudaMemcpyDeviceToHost, s), "expert ids") ||
        !cuda(cudaStreamSynchronize(s), "expert ids"))
        return;
    std::vector<int> count((size_t) E, 0);
    for (int i = 0; i < pairs; ++i) ++count[(size_t) h_ids_[i]];
    uint16_t* h16 = reinterpret_cast<uint16_t*>(ms.gu);
    // rounds of consecutive experts, at most kStaged of each off the card: their rows are one run of the grouped rows
    for (int e0 = 0, r0 = 0; e0 < E;) {
        Set& st = set_[rounds_++ % kSets];
        if (!cuda(cudaEventSynchronize(st.done), "the staging")) return;   // its blobs and pinned table are free
        cudaStreamWaitEvent(copy_, st.done, 0);
        int e1 = e0, staged = 0, rows = 0;
        for (; e1 < E; ++e1) {
            st.h_rel[e1 - e0] = rows;
            if (!count[(size_t) e1]) continue;
            const core::ExpertTier::Source src = tier_->locate(layer, e1);
            if (!src.dev) {
                if (staged == kStaged) break;
                const uint8_t* from = src.pinned ? src.pinned : tier_->host_blob(layer, e1);
                if (!from) {
                    fail("expert " + std::to_string(e1) + " of layer " + std::to_string(layer) + " has no copy");
                    return;
                }
                uint8_t* to = st.blobs + (size_t) staged++ * blob_;
                if (!cuda(cudaMemcpyAsync(to, from, blob_, cudaMemcpyHostToDevice, copy_), "staging an expert")) return;
                st.h_table[e1] = (unsigned long long) to;
            } else {
                st.h_table[e1] = (unsigned long long) src.dev;
            }
            rows += count[(size_t) e1];
        }
        const int ne = e1 - e0;
        if (rows) {
            cudaMemcpyAsync(st.table + e0, st.h_table + e0, (size_t) ne * 8, cudaMemcpyHostToDevice, s);
            cudaEventRecord(st.copied, copy_);
            cudaStreamWaitEvent(s, st.copied, 0);
            st.h_rel[ne] = rows;
            cudaMemcpyAsync(st.rel, st.h_rel, (size_t) (ne + 1) * 4, cudaMemcpyHostToDevice, s);
            fp4::plan_blocks(st.rel, ne, ms.tile_off, ms.blk_off, s);
            fp4::Product p;
            p.blobs = st.table + e0;
            p.blk_off = ms.blk_off;
            p.blocks = fp4::max_blocks(rows, ne);
            p.n = ne;
            p.w_rows = 2 * F;
            p.w_cols = H;
            p.a4 = ms.a4x;
            p.gs = ms.gsx;
            p.bounds = st.rel;
            p.ids = ms.tok + r0;
            p.tokens = n;
            p.swiglu = true;
            p.tail_off = kernels::moe::tail_offset(H, F);
            p.dst_f16 = h16;
            p.ld_dst = F;
            p.two = true;
            fp4::run(p, s);
            fp4::quantize_f16(h16, st.rel, ms.tile_off, ne, ms.a4h, ms.gsh, F, F, rows, s);
            fp4::Product d = p;
            d.swiglu = false;
            d.ids = nullptr;
            d.w_off = 2 * (size_t) F * ((size_t) H / 64 * 36);
            d.w_rows = H;
            d.w_cols = F;
            d.a4 = ms.a4h;
            d.gs = ms.gsh;
            d.tile_off = ms.tile_off;
            d.dst_f16 = reinterpret_cast<uint16_t*>(ms.y);
            d.dst_ids = ms.dst + r0;
            d.ld_dst = H;
            fp4::run(d, s);
        }
        cudaEventRecord(st.done, s);
        r0 += rows;
        e0 = e1;
    }
    kernels::moe::combine_f16(resid, reinterpret_cast<const uint16_t*>(ms.y), ms.wgt, ms.logits + E, ld, shared, n, K, H, s);
    cuda(cudaGetLastError(), "the prompt's experts");
}

}  // namespace basalt::dense
