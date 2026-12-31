// src/core/expert_file_stage.cpp - see basalt/core/expert_file_stage.hpp.
#include "basalt/core/expert_file_stage.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/log.hpp"

#include <algorithm>

namespace basalt::core {
namespace {

constexpr size_t kPage = 4096;

// a blob keeps the file offset's own misalignment in its place, so that its whole pages land without a second copy
size_t place_bytes(uint64_t blob_bytes) { return (size_t) (blob_bytes / kPage + 2) * kPage; }

}  // namespace

uint64_t ExpertFileStage::bytes(uint64_t blob_bytes, int places) { return 2ull * places * place_bytes(blob_bytes); }

bool ExpertFileStage::open(const ExpertTier& tier, int places) {
    place_ = place_bytes(tier.max_blob_bytes());
    places_ = places;
    auto reads = std::make_unique<FileReads>();
    std::string why;
    if (tier.open_file_reads(*reads, why) &&
        cudaHostAlloc((void**) &pin_, 2 * (size_t) places * place_, cudaHostAllocDefault) == cudaSuccess &&
        cudaEventCreateWithFlags(&sent_[0], cudaEventDisableTiming) == cudaSuccess &&
        cudaEventCreateWithFlags(&sent_[1], cudaEventDisableTiming) == cudaSuccess) {
        reads_ = std::move(reads);
        return true;
    }
    cudaGetLastError();
    close();
    basalt::log::warn("basalt", "no staging for file experts%s%s: a prompt copies them from the mapped file",
                      why.empty() ? "" : ": ", why.c_str());
    return false;
}

void ExpertFileStage::close() {
    for (cudaEvent_t& e : sent_)
        if (e) {
            cudaEventSynchronize(e);   // its copies read the stage
            cudaEventDestroy(e);
            e = nullptr;
        }
    reads_.reset();
    if (pin_) cudaFreeHost(pin_);
    pin_ = nullptr;
}

bool ExpertFileStage::copy(const ExpertTier& tier, int layer, const std::vector<std::pair<int, uint8_t*>>& want, int places,
                           cudaStream_t copy, std::string& err) {
    if (want.empty()) return true;
    if (!reads_ && !mapped_only_) mapped_only_ = !open(tier, places);
    auto send = [&](uint8_t* dst, const uint8_t* src, uint64_t n) {
        const cudaError_t ce = cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, copy);
        if (ce != cudaSuccess) err = std::string("staging a file expert: ") + cudaGetErrorString(ce);
        return ce == cudaSuccess;
    };
    if (mapped_only_) {
        for (const auto& [e, dst] : want)
            if (!send(dst, tier.host_blob(layer, e), tier.blob_bytes_at(layer, e))) return false;
        return true;
    }
    std::vector<FileReads::Blob> blobs;
    for (size_t at = 0; at < want.size(); at += (size_t) places_) {
        const size_t n = std::min(want.size() - at, (size_t) places_);
        const int set = set_++ & 1;
        cudaEventSynchronize(sent_[set]);
        blobs.clear();
        for (size_t i = 0; i < n; ++i) {
            const int e = want[at + i].first;
            const uint64_t off = tier.blob_off_at(layer, e);
            blobs.push_back({off, tier.blob_bytes_at(layer, e), pin_ + ((size_t) set * places_ + i) * place_ + off % kPage});
        }
        reads_->start(blobs);
        if (!reads_->wait(err)) return false;
        bool sent = true;
        for (size_t i = 0; i < n && sent; ++i) sent = send(want[at + i].second, blobs[i].dst, blobs[i].bytes);
        cudaEventRecord(sent_[set], copy);   // also after a failed copy: close() waits for the ones queued
        if (!sent) return false;
    }
    return true;
}

}  // namespace basalt::core
