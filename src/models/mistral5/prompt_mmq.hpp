// src/models/mistral5/prompt_mmq.hpp - the prompt path's products over weights in a GGUF's types: the routed experts and the Q5_K dense
// matrices stay quantized, their inputs are q8_1 rows and MMQ multiplies them on the int8 tensor cores (basalt/prefill/moe_mmq.hpp).
#pragma once

#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "models/mistral5/model.hpp"
#include "models/mistral5/prompt.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>

namespace basalt::models::mistral5 {

class MmqProducts {
public:
    /// The pairs whose FP32 hidden rows are held at a time: at least a chunk's rows, which one expert can have all of.
    static constexpr int kSlice = 16384;
    static_assert(kSlice >= PromptPath::kMaxChunk);

    explicit MmqProducts(const Geometry& g) : g_(g) {}
    ~MmqProducts();
    MmqProducts(const MmqProducts&) = delete;
    MmqProducts& operator=(const MmqProducts&) = delete;

    /// Checks that MMQ takes every matrix of `m` that needs it, and readies its kernels.
    bool init(const Mistral5Model& m, std::string& err);
    /// The device bytes take() asks for, for chunks of `rows` rows.
    static uint64_t bytes(const Geometry& g, int rows);
    /// The buffers for chunks of `rows` rows, out of `bufs`.
    void take(PromptBuffers& bufs, int rows, bool& ok);

    /// y [rows][m.rows] = x [rows][m.K] . m^T.
    void dense(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st);
    /// y [rows][down.rows] = relu2(x . up^T) . down^T, by runs of rows whose hidden rows fit the experts' buffer.
    void mlp(const Mx8& up, const Mx8& down, const float* x, int rows, float* y, cudaStream_t st);
    /// expert_products() for blobs of the layout `L`, from the FP32 latent rows `lat` [rows][n_latent]: `up` and `dn` are the
    /// layer's device tables [n_expert]. The host waits for the pairs' bounds, then the stream for `staged` (null: nothing).
    void experts(const basalt::kernels::NativeExpertLayout& L, const ExpertBufs& b, const void* const* up, const void* const* dn,
                 const float* lat, const int32_t* ids, int rows, float* out, cudaEvent_t staged, cudaStream_t st);

private:
    void identity(cudaStream_t st);

    Geometry g_;
    prefill::mmq::Context ctx_;
    int32_t* bounds_h_ = nullptr;   // page-locked [n_expert + 1] a layer's bounds, read back to cut the runs
    int32_t* rel_h_ = nullptr;      // page-locked [2 n_expert] each run's bounds from its first pair
    int rows_ = 0;                  // the open buffers' rows
    void* xq_ = nullptr;            // q8_1 rows: the pairs' latents or a dense product's input
    size_t xq_bytes_ = 0;
    float* h_ = nullptr;            // [kSlice][n_ff_exp] hidden rows
    void* hq_ = nullptr;            // the same as q8_1 rows
    int32_t* ident_ = nullptr;      // [rows n_used] 0, 1, 2, ...
    bool ident_ready_ = false;
    int32_t* rel_ = nullptr;        // rel_h_ on the card
    int32_t* one_ = nullptr;        // {0, rows} of a dense product
    int one_rows_ = 0;
};

}  // namespace basalt::models::mistral5
