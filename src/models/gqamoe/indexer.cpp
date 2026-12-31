// src/models/gqamoe/indexer.cpp - see indexer.hpp.
#include "models/gqamoe/indexer.hpp"

#include "basalt/kernels/gqa_attn.hpp"
#include "models/gqamoe/kernels/indexer.hpp"
#include "models/gqamoe/model.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::models::gqamoe {
namespace {
namespace wg = kernels::wgemm;

constexpr int kF32 = 0, kBF16 = 30;   // ggml types
constexpr int kSelectRows = 32;   // rows a selection and its attention take in one launch: what the scratch holds
constexpr int kSplitsWindow = 64, kSplitsPrompt = 8;

wg::Call bf16_call(int64_t K) {
    wg::Call c;
    c.fmt = wg::Format::Bf16;
    c.K = K;
    return c;
}
void add(wg::Call& c, const void* w, int rows, float* y) {
    wg::Matrix& m = c.m[c.n++];
    m.w = static_cast<const uint8_t*>(w);
    m.rows = rows;
    m.y = y;
    m.ld_y = rows;
}
}  // namespace

Indexer::~Indexer() {
    for (void* p : blocks_) cudaFree(p);
}

int Indexer::dense_rows(int64_t pos, int T) const {
    const int64_t sparse_from = (int64_t) (g_.idx_top_k + 1) * g_.idx_block;
    return (int) std::clamp<int64_t>(sparse_from - pos, 0, T);
}

bool Indexer::init(GqaMoeModel& model, const Geometry& g, int64_t context, int max_rows, cudaStream_t stream, std::string& err) {
    g_ = g;
    stream_ = stream;
    const int H = g.idx_heads, D = g.idx_dim, E = g.n_embd, NH = g.full.n_head, NKV = g.full.n_head_kv;
    auto mem = [&]<typename P>(P*& p, size_t n) {
        void* v = nullptr;
        if (cudaMalloc(&v, n * sizeof(P)) != cudaSuccess) {
            cudaGetLastError();
            err = "gqamoe: out of device memory for the sparse indexer";
            return false;
        }
        blocks_.push_back(v);
        p = static_cast<P*>(v);
        return true;
    };
    max_blocks_ = context / g.idx_block + 1;
    // a session goes back at most one prompt chunk, and a pass writes a chunk: the block that opens then is still here
    cells_ = 2 * (int64_t) max_rows + 2 * g.idx_block;
    stride_ = (int64_t) (g.idx_top_k + 1) * g.idx_block;
    layers_.resize((size_t) g.n_layers);
    for (int l = 0; l < g.n_layers; ++l) {
        if (g.kinds[(size_t) l] != 'F') continue;
        Layer& L = layers_[(size_t) l];
        auto tensor = [&](const char* suffix, int type, uint64_t n) -> const void* {
            const std::string name = "blk." + std::to_string(l) + ".indexer." + suffix;
            const DevTensor* t = model.tensor(name);
            uint64_t have = 1;
            if (t)
                for (uint64_t s : t->shape) have *= s;
            if (!t || !t->ptr || t->type != type || have != n) {
                if (err.empty()) err = "gqamoe: " + name + " is missing or not the indexer's";
                return nullptr;
            }
            return t->ptr;
        };
        L.wq = tensor("q_proj.weight", kBF16, (uint64_t) H * D * E);
        L.wk = tensor("k_proj.weight", kBF16, (uint64_t) D * E);
        L.wz = tensor("z_proj.weight", kBF16, (uint64_t) D * E);
        L.q_norm = (const float*) tensor("q_norm.weight", kF32, D);
        L.k_norm = (const float*) tensor("k_norm.weight", kF32, D);
        L.k_bias = (const float*) tensor("k_norm.bias", kF32, D);
        L.proj = tensor("proj.weight", kF32, (uint64_t) H * E);
        if (!err.empty()) return false;
        if (!mem(L.ww, (size_t) H * E) || !mem(L.ring, (size_t) cells_ * 2 * D) || !mem(L.sum, (size_t) max_blocks_ * D)) return false;
    }
    // the products' split-K scratch, for the groups of rows a whole chunk makes
    size_t partial = 0, tickets = 0;
    for (int which = 0; which < 2; ++which) {
        wg::Call c = bf16_call(E);
        c.n = 0;
        if (which == 0) {
            add(c, nullptr, H * D, nullptr);
        } else {
            add(c, nullptr, D, nullptr);
            add(c, nullptr, D, nullptr);
            add(c, nullptr, H, nullptr);
        }
        size_t p = 0, t = 0;
        wg::workspace_need(c, p, t);
        const size_t groups = (size_t) (max_rows + wg::kRows - 1) / wg::kRows;
        partial = std::max(partial, p * groups);
        tickets = std::max(tickets, t * groups);
    }
    ws_.partial_floats = partial;
    ws_.tickets_n = tickets;
    uint8_t* act = nullptr;
    if (!mem(act, (size_t) max_rows * E * 2) || !mem(iq_, (size_t) max_rows * H * D) || !mem(ik_, (size_t) max_rows * D) ||
        !mem(iz_, (size_t) max_rows * D) || !mem(iw_, (size_t) max_rows * H) || !mem(ws_.partial, std::max<size_t>(partial, 1)) ||
        !mem(ws_.tickets, std::max<size_t>(tickets, 1)) || !mem(scores_, (size_t) kSelectRows * NKV * max_blocks_) ||
        !mem(list_, (size_t) kSelectRows * NKV * stride_) || !mem(count_, (size_t) kSelectRows * NKV) ||
        !mem(att_, kernels::gqa_sparse_scratch_floats(kSelectRows, NH, kSplitsWindow)))
        return false;
    act_ = act;
    if (cudaMemset(ws_.tickets, 0, std::max<size_t>(tickets, 1) * sizeof(int32_t)) != cudaSuccess) {
        err = "gqamoe: cannot clear the indexer's tickets";
        return false;
    }
    return true;
}

// The head weights of every full layer in BF16 (ties to even). The loader fills the weights after the session is made, so
// the first call does it: at the first full layer of the first pass, before any layer leaves the stream waiting on the host
// (a later call must not synchronize).
bool Indexer::round_proj() {
    std::vector<float> host((size_t) g_.idx_heads * g_.n_embd);
    std::vector<uint16_t> half(host.size());
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return false;
    for (Layer& L : layers_) {
        if (!L.proj) continue;
        if (cudaMemcpy(host.data(), L.proj, host.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        for (size_t i = 0; i < host.size(); ++i) {
            uint32_t b;
            std::memcpy(&b, &host[i], 4);
            half[i] = (uint16_t) ((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
        }
        if (cudaMemcpy(L.ww, half.data(), half.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    }
    rounded_ = true;
    return true;
}

bool Indexer::index(int layer, const float* normed, int64_t pos, int T, int q_first) {
    Layer& L = layers_[(size_t) layer];
    if (!rounded_ && !round_proj()) return false;
    const int H = g_.idx_heads, D = g_.idx_dim, E = g_.n_embd, B = g_.idx_block;
    wg::pack(normed, E, E, T, act_, stream_);
    wg::Call keys = bf16_call(E);
    keys.n = 0;
    add(keys, L.wk, D, ik_);
    add(keys, L.wz, D, iz_);
    if (q_first >= 0) add(keys, L.ww, H, iw_);
    wg::gemm(keys, act_, T, ws_, stream_);
    indexer_norm(ik_, T, 1, L.k_norm, L.k_bias, g_.rms_eps, pos, g_.full.theta, g_.idx_rope, stream_);
    indexer_store(ik_, iz_, L.ring, cells_, pos, T, stream_);
    const int64_t first = pos / B, end = (pos + T) / B;
    indexer_summaries(L.ring, cells_, L.sum, first, (int) (end - first), stream_);
    q_first_ = q_first;
    if (q_first < 0) return true;
    wg::Call q = bf16_call(E);
    q.n = 0;
    add(q, L.wq, H * D, iq_);
    wg::gemm(q, act_, T, ws_, stream_);
    indexer_norm(iq_, T, H, L.q_norm, nullptr, g_.rms_eps, pos, g_.full.theta, g_.idx_rope, stream_);
    return true;
}

void Indexer::attend(int layer, const float* q, const uint16_t* k_cache, const uint16_t* v_cache, int64_t cap, int64_t pos,
                     int n, float* out, bool wide) {
    const Layer& L = layers_[(size_t) layer];
    const int H = g_.idx_heads, D = g_.idx_dim, NH = g_.full.n_head, NKV = g_.full.n_head_kv, hd = g_.head_dim;
    for (int off = 0; off < n; off += kSelectRows) {
        const int m = std::min(kSelectRows, n - off), row = q_first_ + off;
        indexer_select(iq_ + (size_t) row * H * D, iw_ + (size_t) row * H, L.sum, pos + off, m, H, NKV, g_.idx_top_k, scores_,
                       max_blocks_, list_, stride_, count_, stream_);
        kernels::gqa_sparse_attn(q + (size_t) off * NH * hd, k_cache, v_cache, NH, NKV, list_, count_, stride_, cap, m, att_,
                                 wide ? kSplitsPrompt : kSplitsWindow, out + (size_t) off * NH * hd, stream_);
    }
}

}  // namespace basalt::models::gqamoe
