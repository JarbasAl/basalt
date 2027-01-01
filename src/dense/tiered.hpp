// src/dense/tiered.hpp - routed experts that do not all fit on the card: they live in card slots, pinned RAM and the file
// (core::ExpertTier).  A decode window runs the card's and the bus's experts through the tensor-core kernels of the
// all-on-card path and the rest on the CPU pool; a prompt chunk stages the experts off the card and runs the FP4 products
// of the all-on-card path, so its bits are the same.
#pragma once

#include "basalt/core/expert_tier.hpp"
#include "basalt/kernels/expert_sum.hpp"
#include "internal.hpp"

namespace basalt::dense {

class TieredExperts {
public:
    TieredExperts() = default;
    ~TieredExperts();
    TieredExperts(const TieredExperts&) = delete;
    TieredExperts& operator=(const TieredExperts&) = delete;

    /// The buffers, then the tier sized from what the card has left; its experts' reads join `reads`.
    bool open(const Model& m, core::ExpertTierSpec spec, core::LoadPlan& reads, std::string& err);
    bool attach(std::string& err) { return tier_->attach(err); }
    core::ExpertTier& tier() const { return *tier_; }
    /// A decode window of `rows` rows starts.
    /// The kernels a window runs: one conversation's causal window, its tree of drafts, or a batch of conversations.
    enum class Kind { Chain, Tree, Batch };
    void begin_window(int rows, Kind kind) {
        rows_ = rows;
        kind_ = (int) kind;
        tier_->begin_token(rows);
    }
    /// The window is queued to its end.
    void end_window() {
        finish();
        ran_sizes_[kind_] |= 1ull << rows_;
    }
    /// A layer's routed experts of `n` window rows: the router's picks are on m.wmoe.idx and wgt.  `xn` FP32 [n][hidden],
    /// `shared` the shared expert's rows, ready at `shared_ready`.
    void window(Model& m, int layer, uint16_t* resid, const float* xn, const float* shared, int n, cudaStream_t s,
                cudaEvent_t shared_ready);
    /// The same for a prompt chunk, on m.moe.
    void prompt(Model& m, int layer, uint16_t* resid, const float* xn, const float* shared, int n, cudaStream_t s);
    /// The CPU's share of the last window layer, left running while the host queued what follows: waited for, its word
    /// raised, its misses promoted.
    void finish();
    /// False, with the reason, after a tier or CUDA error; the model's output is wrong from then on.
    bool ok(std::string& err) const;

private:
    static constexpr int kRows = core::ExpertTier::kMaxWindow;   // rows of one lookup
    static constexpr int kStaged = 24;                           // experts one set of the prompt's staging holds
    static constexpr int kSets = 2;
    struct Set {
        uint8_t* blobs = nullptr;                 // kStaged blobs
        unsigned long long* table = nullptr;      // device [experts]: a round's blob addresses
        unsigned long long* h_table = nullptr;    // pinned: as uploaded
        int32_t* rel = nullptr;                   // device [experts + 1]: a round's row bounds from 0
        int32_t* h_rel = nullptr;                 // pinned: as uploaded
        cudaEvent_t copied = nullptr, done = nullptr;
    };
    bool fail(const std::string& what);
    bool cuda(cudaError_t e, const char* what);

    std::unique_ptr<core::ExpertTier> tier_;
    std::string error_;
    size_t blob_ = 0;
    int fd_ = -1;
    int32_t* h_ids_ = nullptr;       // pinned: the router's picks of a window or a chunk
    float* h_x_ = nullptr;           // pinned: a window's experts' inputs
    float* h_rows_ = nullptr;        // mapped [kRows * used][hidden]: the CPU's rows
    float* d_rows_ = nullptr;
    uint32_t* h_join_ = nullptr;     // mapped: the word the sum waits on while the pool writes its rows
    uint32_t* d_join_ = nullptr;
    kernels::ExpertPlan* plan_[2] = {nullptr, nullptr};   // device: the held experts' plan, the fetched ones'
    cudaEvent_t ids_ready_ = nullptr;
    struct {
        bool on = false;
        int layer = -1;
        core::ExpertTier::Lookup lk;
        core::JoinWord jw;
    } pend_;
    uint32_t join_seq_ = 0;
    Set set_[kSets];
    uint64_t rounds_ = 0;
    int rows_ = 0;              // of the window under way
    int kind_ = 0;              // and its Kind
    // Window sizes a pass has run, per Kind: their kernels are loaded, so a later one may queue layers behind the join word. A launch
    // that loads a kernel while the stream waits for the host never returns.
    uint64_t ran_sizes_[3] = {};
    cudaStream_t copy_ = nullptr;
};

}  // namespace basalt::dense
