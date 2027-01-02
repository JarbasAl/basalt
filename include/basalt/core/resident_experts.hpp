// include/basalt/core/resident_experts.hpp - a decode MoE layer whose experts are all on the card: the grouped experts'
// plan is built on the card from the router's picks and a table of the experts' addresses, with no host wait.
#pragma once

#include "basalt/core/expert_tier.hpp"
#include "basalt/kernels/iq_kernels.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

class ResidentExperts {
public:
    ResidentExperts() = default;
    ResidentExperts(const ResidentExperts&) = delete;
    ResidentExperts& operator=(const ResidentExperts&) = delete;
    ~ResidentExperts();

    /// Device buffers for up to max_pairs (row, slot) pairs a call, over n_layers * n_expert experts.
    bool open(int n_layers, int n_expert, int max_pairs, std::string& err);
    /// Before a window: true when the tier holds every expert on the card, and run() then serves its layers. The table on
    /// the card follows the tier's.
    bool begin(ExpertTier& tier, void* stream);
    /// Layer `layer`'s experts over `rows` rows' picks ids [rows][k] (device), activations x_q8 [rows] as
    /// native_expert_grouped reads them: out row r * k + j is the expert ids[r * k + j] over row r.
    void run(int layer, const kernels::NativeExpertLayout& L, const int32_t* ids, int rows, int k, const void* x_q8,
             void* scratch, float* out, void* stream);
    /// After a window's run() calls: queues the copy of the card's lookup counts.
    bool queue_counts(void* stream, std::string& err);
    /// The queued counts to the tier (waits for `stream`).
    bool collect(ExpertTier& tier, void* stream, std::string& err);

private:
    int n_layers_ = 0, n_expert_ = 0, max_pairs_ = 0;
    std::vector<unsigned long long> table_, seen_table_;   // the tier's addresses, and those on the card
    unsigned long long* d_table_ = nullptr;   // [n_layers][n_expert]
    uint32_t* d_tally_ = nullptr;             // [n_layers][n_expert], running counts
    uint32_t* h_tally_ = nullptr;             // pinned: their last copy
    std::vector<uint32_t> counted_, delta_;   // the counts the tier has, and a copy's news
    bool queued_ = false;
    void* plan_ = nullptr;                    // the five arrays below, one allocation
    unsigned long long* ptr_ = nullptr;
    int32_t *start_ = nullptr, *n_groups_ = nullptr, *dst_ = nullptr, *tok_ = nullptr;
};

}  // namespace basalt::core
