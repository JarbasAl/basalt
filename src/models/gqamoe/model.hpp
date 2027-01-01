// src/models/gqamoe/model.hpp - a loaded gqamoe pack: the dense tensors on the GPU, the gated experts in the shared
// expert tier (core/expert_tier.hpp). Loads through open_pack + the shared loader.
#pragma once

#include "basalt/model/adapter.hpp"
#include "basalt/kernels/iq_kernels.hpp"   // NativeExpertLayout
#include "models/gqamoe/pack.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace basalt::core {
class ExpertTier;
struct ExpertTierSpec;
}  // namespace basalt::core

namespace basalt::models::gqamoe {

struct DevTensor {
    std::string name;
    void* ptr = nullptr;
    int type = 0;
    uint64_t bytes = 0;
    std::vector<uint64_t> shape;
    bool view = false;   ///< rows of another tensor's memory: not freed
};

class GqaMoeModel final : public model::LoadedModel {
public:
    ~GqaMoeModel() override;
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;

    const model::ModelDesc& desc() const override { return desc_; }
    const Pack& pack() const { return pack_; }
    const Geometry& geo() const { return pack_.geo; }
    const DevTensor* tensor(const std::string& name) const;
    int read_fd() const { return read_fd_; }
    core::ExpertTier* tier() const { return tier_.get(); }
    model::PeerHooks* peer() const override;
    /// Pinned rows the CPU pool writes one expert block into (kBlockTokens * n_used rows of the width) and the card's view.
    float* host_rows() const { return h_rows_; }
    float* host_rows_dev() const { return h_rows_dev_; }
    const kernels::NativeExpertLayout& expert_layout(int layer) const { return elayouts_[(size_t) layer]; }
    /// The full layers' inverse rope frequencies, the llama3 factors applied (one per rotated pair).
    const std::vector<float>& full_inv_freq() const { return inv_freq_; }
    int64_t context() const { return context_; }

private:
    bool load(const std::string& path, core::LoadPlan& reads, std::string& err);
    bool load_rope(std::string& err);
    bool check_products(std::string& err) const;
    bool check_expert_layouts(std::string& err);
    /// Ergo's combined QKV weights as the three projections' views.
    bool split_qkv(std::string& err);
    /// The sliding layers' q and k head norms in the order deinterleave_heads puts the heads' values.
    bool reorder_head_norms(std::string& err);
    core::ExpertTierSpec tier_spec() const;
    bool ensure_tier(core::LoadPlan& reads, std::string& err);

    Pack pack_;
    model::ModelDesc desc_;
    std::map<std::string, DevTensor> dev_;
    std::string path_;
    int device_ = 0;
    int read_fd_ = -1;
    model::LoadRequest req_;
    int64_t context_ = 0;
    std::shared_ptr<core::ExpertTier> tier_;
    float* h_rows_ = nullptr;
    float* h_rows_dev_ = nullptr;
    std::vector<kernels::NativeExpertLayout> elayouts_;
    std::vector<float> inv_freq_;
};

}  // namespace basalt::models::gqamoe
