// src/models/mladsa/model.hpp - a loaded mladsa pack: the dense tensors on the GPU and the routed experts in the shared
// expert tier (core/expert_tier.hpp). Loads through open_pack + the shared loader.
#pragma once

#include "basalt/model/adapter.hpp"
#include "basalt/kernels/iq_kernels.hpp"   // NativeExpertLayout
#include "models/mladsa/pack.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace basalt::core {
class ExpertTier;
struct ExpertTierSpec;
}  // namespace basalt::core

namespace basalt::models::mladsa {

struct DevTensor {
    std::string name;
    void* ptr = nullptr;
    int type = 0;
    uint64_t bytes = 0;
    std::vector<uint64_t> shape;
};

class MlaDsaModel final : public model::LoadedModel {
public:
    ~MlaDsaModel() override;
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
    /// Pinned rows the CPU pool writes one expert block into (kBlockTokens * n_used rows), and the card's view of them.
    float* host_rows() const { return h_rows_; }
    float* host_rows_dev() const { return h_rows_dev_; }
    const kernels::NativeExpertLayout& expert_layout(int layer) const { return elayouts_[(size_t) layer]; }
    int64_t context() const { return context_; }

private:
    bool load(const std::string& path, core::LoadPlan& reads, std::string& err);
    bool check_expert_layouts(std::string& err);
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
};

}  // namespace basalt::models::mladsa
