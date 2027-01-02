// src/core/resident_experts.cpp - see basalt/core/resident_experts.hpp.
#include "basalt/core/resident_experts.hpp"

#include "basalt/kernels/expert_plan.hpp"

#include <cuda_runtime.h>

#include <algorithm>

namespace basalt::core {

namespace {

bool ok(cudaError_t e, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("resident experts: ") + cudaGetErrorString(e);
    return false;
}

}  // namespace

ResidentExperts::~ResidentExperts() {
    for (void* p : {(void*) d_table_, (void*) d_tally_, plan_})
        if (p) cudaFree(p);
    if (h_tally_) cudaFreeHost(h_tally_);
}

bool ResidentExperts::open(int n_layers, int n_expert, int max_pairs, std::string& err) {
    n_layers_ = n_layers;
    n_expert_ = n_expert;
    max_pairs_ = max_pairs;
    const size_t total = (size_t) n_layers * n_expert, m = (size_t) max_pairs;
    // ptr [m] u64, then start [m + 2], n_groups [1], dst [m] and tok [m] int32
    if (!ok(cudaMalloc(&plan_, m * sizeof(unsigned long long) + (3 * m + 3) * sizeof(int32_t)), err) ||
        !ok(cudaMalloc(reinterpret_cast<void**>(&d_table_), total * sizeof(unsigned long long)), err) ||
        !ok(cudaMalloc(reinterpret_cast<void**>(&d_tally_), total * sizeof(uint32_t)), err) ||
        !ok(cudaHostAlloc(reinterpret_cast<void**>(&h_tally_), total * sizeof(uint32_t), cudaHostAllocDefault), err) ||
        !ok(cudaMemset(d_tally_, 0, total * sizeof(uint32_t)), err))
        return false;
    ptr_ = static_cast<unsigned long long*>(plan_);
    start_ = reinterpret_cast<int32_t*>(ptr_ + m);
    n_groups_ = start_ + m + 2;
    dst_ = n_groups_ + 1;
    tok_ = dst_ + m;
    counted_.assign(total, 0u);
    delta_.assign(total, 0u);
    kernels::moe_plan_warm(n_expert);
    return true;
}

bool ResidentExperts::begin(ExpertTier& tier, void* stream) {
    if (!plan_ || !tier.resident_table(table_) || table_.size() != (size_t) n_layers_ * n_expert_) return false;
    if (table_ != seen_table_) {
        const auto st = static_cast<cudaStream_t>(stream);
        // the wait lets table_ change again: a copy from pageable memory may or may not have taken its bytes on return
        if (cudaMemcpyAsync(d_table_, table_.data(), table_.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice, st) !=
                cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess) {
            (void) cudaGetLastError();
            seen_table_.clear();
            return false;
        }
        seen_table_ = table_;
    }
    return true;
}

void ResidentExperts::run(int layer, const kernels::NativeExpertLayout& L, const int32_t* ids, int rows, int k, const void* x_q8,
                          void* scratch, float* out, void* stream) {
    const int pairs = rows * k;
    const size_t at = (size_t) layer * n_expert_;
    kernels::moe_plan(ids, rows, k, n_expert_, d_table_ + at, ptr_, start_, n_groups_, dst_, tok_, stream, d_tally_ + at, nullptr, nullptr,
                      /*tally_once=*/true);   // an expert counts once a call, as the host path's lookup counts it
    kernels::native_expert_grouped(L, ptr_, start_, n_groups_, dst_, tok_, std::min(pairs, n_expert_), pairs, x_q8, scratch,
                                   out, stream);
}

bool ResidentExperts::queue_counts(void* stream, std::string& err) {
    queued_ = ok(cudaMemcpyAsync(h_tally_, d_tally_, counted_.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost,
                                 static_cast<cudaStream_t>(stream)),
                 err);
    return queued_;
}

bool ResidentExperts::collect(ExpertTier& tier, void* stream, std::string& err) {
    if (!queued_) return true;
    queued_ = false;
    if (!ok(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)), err)) return false;
    for (size_t i = 0; i < counted_.size(); ++i) {
        delta_[i] = h_tally_[i] - counted_[i];   // modulo 2^32
        counted_[i] = h_tally_[i];
    }
    tier.note_resident_lookups(delta_);
    return true;
}

}  // namespace basalt::core
