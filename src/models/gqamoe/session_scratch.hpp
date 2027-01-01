// src/models/gqamoe/session_scratch.hpp - what session.cpp and session_head.cpp share: the CUDA error check and the
// window's device buffers.
#pragma once

#include "models/gqamoe/session.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::gqamoe {

inline bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("gqamoe: ") + what + ": " + cudaGetErrorString(e);
    return false;
}

/// The window's device buffers, each [T][width].
struct GqaMoeSession::Scratch {
    float* x = nullptr;         // the residual stream [T][E]
    float* normed = nullptr;    // [T][E]
    float* mix = nullptr;       // a sublayer's output [T][E]
    float* aux = nullptr;       // the shared expert's output [T][E]
    float* q = nullptr;         // [T][n_head * hd]
    float* qr = nullptr;        // the normed and rotated queries
    float* k = nullptr;         // [T][n_kv * hd]
    float* v = nullptr;
    float* ao = nullptr;        // [T][n_head * hd]
    float* gate = nullptr;      // [T][n_head]
    float* g = nullptr;         // [T][max(n_ff, shared ff)]: a SwiGLU's gate
    float* u = nullptr;         // its up
    float* h = nullptr;         // and their product
    float* esum = nullptr;      // [T][E]
    float* rlogits = nullptr;   // [T][n_expert]
    float* rweights = nullptr;  // [T][n_used]
    int32_t* rids = nullptr;    // [T][n_used]
    int32_t* pos = nullptr;     // [T][3]
    float* iq = nullptr;        // block sparse layers: the indexer's queries [T][H][128]
    float* ik = nullptr;        // and keys before their norm [T][128]
    float* scores = nullptr;    // [T][H][blocks of the context]
    int32_t* picked = nullptr;  // the blocks a row attends [T][H][top_k]
    std::vector<void*> blocks;
};

}  // namespace basalt::models::gqamoe
