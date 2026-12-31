// include/basalt/prefill/expert_prompt.hpp - a prompt span's routed experts, one batch per expert.
//
// A decode window runs its experts through the tier's lookups, a few tokens a block. A prompt is read a layer at a time
// over a whole span of tokens, and its (token, pick) pairs are grouped by expert: each expert of the layer is staged on
// the card once for the span - from its card slot, its pinned RAM place or the mapped file - and multiplied over all of
// its rows through the MMQ products (up, activation, down). Each expert's rows are then added into their tokens' sums, the
// experts in order.
#pragma once

#include "basalt/core/expert_file_stage.hpp"
#include "basalt/kernels/expert_sum.hpp"
#include "basalt/kernels/iq_kernels.hpp"   // NativeExpertLayout
#include "basalt/prefill/moe_mmq.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {
class ExpertTier;
}

namespace basalt::prefill {

/// Experts staged together for one launch of the products, and the staged sets in flight.
inline constexpr int kPromptStageExperts = 8;
inline constexpr int kPromptStages = 3;

/// What the model's layers of routed experts are. Gated: blob [gate | up | down] (one gate/up type), h = SwiGLU, clamped
/// by the layer's limit (0: none). Not gated: blob [up | down], h = relu(u)^2 (NVFP4: the blob's scale tail applied).
struct ExpertPromptSpec {
    const char* area = "";               ///< the model, for errors
    int n_expert = 0, n_used = 0;
    int64_t width = 0, n_ff = 0;         ///< the experts' input/output width and hidden width
    bool gated = false;
    float norm_eps = 0.0f;               ///< the eps of the layers' out_norm
    struct Layer {
        int gu_type = 0, d_type = 0;
        uint64_t blob_bytes = 0;         ///< 0: the layer has no experts
        kernels::NativeExpertLayout layout;
        float limit = 0.0f;              ///< gated: the SwiGLU clamp
        /// Each expert's output is RMS-normed (spec.norm_eps) and scaled by its own `width` weights, [n_expert][width]
        /// on the device; null: not.
        const float* out_norm = nullptr;
        bool oai = false;                ///< gated: SwiGLU-OAI instead
    };
    std::vector<Layer> layers;           ///< by model layer
};

/// Whether spans of these experts can be read this way: the MMQ path is built and takes every expert format.
bool expert_prompt_usable(const ExpertPromptSpec& s);

class ExpertPrompt final {
public:
    ExpertPrompt(ExpertPromptSpec spec, cudaStream_t stream) : s_(std::move(spec)), stream_(stream) {}
    ~ExpertPrompt();
    ExpertPrompt(const ExpertPrompt&) = delete;
    ExpertPrompt& operator=(const ExpertPrompt&) = delete;

    /// The staging, the buffers for spans of up to `tokens` tokens, the copy stream, and the MMQ tiles readied.
    bool init(int tokens, std::string& err);
    int cap() const { return cap_; }

    /// out[t] = sum over k of w[t][k] * expert(ids[t][k])(x[t]) over T <= cap() tokens of layer `layer`: `x` [T][width]
    /// and `w` [T][n_used] on the device, `ids` [T][n_used] on the host, `out` [T][width] (written, not added to). Queued on
    /// the pass's stream.
    bool routed(core::ExpertTier& tier, int layer, int T, const float* x, const int32_t* ids, const float* w, float* out,
                std::string& err);

private:
    struct Stage {
        uint8_t* blobs = nullptr;    // kPromptStageExperts staged experts, stride_ apart, then a zeroed tail
        float* tails = nullptr;      // device: each staged expert's 16-byte NVFP4 scale tail
        int32_t* bounds = nullptr;   // device: the launch's row bounds
        int32_t* host = nullptr;     // pinned: the bounds as uploaded
        cudaEvent_t copied = nullptr, done = nullptr;
    };

    /// Stages a set's experts, then their tails and the zeros behind them, on the copy stream.
    bool stage_set(core::ExpertTier& tier, int layer, const int* experts, int nb, Stage& s, std::string& err);
    void products(int layer, int T, const Stage& s, int nb, int64_t pos, int64_t rows, int64_t max_rows);

    const ExpertPromptSpec s_;
    cudaStream_t stream_ = nullptr;
    cudaStream_t copy_ = nullptr;
    cudaEvent_t host_done_ = nullptr;
    mmq::Context ctx_;
    Stage stage_[kPromptStages];
    uint64_t launch_ = 0;
    size_t stride_ = 0;
    int cap_ = 0;
    // the span's buffers
    float* rows_ = nullptr;      // [cap][width]: one launch's expert rows
    int32_t* tok_ = nullptr;     // [cap * n_used]: each row's token, rows grouped by expert
    int32_t* pair_ = nullptr;    // [cap * n_used]: each row's (token, pick), the index of its weight
    int32_t* ident_ = nullptr;   // the identity row map, cap + a tile
    float* u_ = nullptr;         // [cap][n_ff] (gated: [cap][2 n_ff]): one launch's gate and up rows
    float* h_ = nullptr;         // not gated: [cap][n_ff]
    void* xq_tok_ = nullptr;     // the span's activations quantized for the up product
    void* xq1_ = nullptr;        // one launch's activations
    void* xq2_ = nullptr;        // one launch's activation rows quantized for the down product
    int32_t* tok_pin_ = nullptr;
    int32_t* pair_pin_ = nullptr;
    // the grouping of the last span
    std::vector<int32_t> start_, fill_, pairs_;
    core::ExpertFileStage files_;
};

}  // namespace basalt::prefill
