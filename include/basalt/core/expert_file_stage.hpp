// include/basalt/core/expert_file_stage.hpp - a prompt path's copies of the experts only the file holds.
//
// A copy from the mapped pack faults the file in a page at a time on the one thread that queues it. This reads the
// experts in parallel around the mapping (core::FileReads) into page-locked places and copies them to the card from
// there.
#pragma once

#include "basalt/core/file_reads.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

class ExpertTier;

class ExpertFileStage {
public:
    /// The page-locked bytes of a stage of `places` experts of up to `blob_bytes`: two sets, one filling while the
    /// copies of the other run.
    static uint64_t bytes(uint64_t blob_bytes, int places);

    ExpertFileStage() = default;
    ~ExpertFileStage() { close(); }
    ExpertFileStage(const ExpertFileStage&) = delete;
    ExpertFileStage& operator=(const ExpertFileStage&) = delete;

    /// Reads each (expert, device place) of `want`, experts of `layer` that only the file holds, and queues its copy on
    /// `copy`. The first call allocates the stage, `places` experts a set; when the host cannot, this and later calls
    /// copy from the mapped file. It waits for the card, so never behind a stream that waits on the host.
    bool copy(const ExpertTier& tier, int layer, const std::vector<std::pair<int, uint8_t*>>& want, int places,
              cudaStream_t copy, std::string& err);

private:
    bool open(const ExpertTier& tier, int places);
    void close();

    std::unique_ptr<FileReads> reads_;
    uint8_t* pin_ = nullptr;
    size_t place_ = 0;
    int places_ = 0, set_ = 0;
    cudaEvent_t sent_[2] = {};
    bool mapped_only_ = false;
};

}  // namespace basalt::core
