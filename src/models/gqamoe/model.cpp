// src/models/gqamoe/model.cpp - loads a gqamoe pack onto the GPU and opens the expert tier, then makes one session.
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "models/gqamoe/model.hpp"

#include "basalt/artifact/gguf_reader.hpp"   // ggml_type_name
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/kernels/expert_sum.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/log.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/program/flag_rules.hpp"
#include "models/gqamoe/session.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <string_view>

namespace basalt::models::gqamoe {

namespace {
constexpr uint64_t kModuleRoom = 1ull << 28;        // kernel modules still to load when the tier opens
constexpr int kScratchReserveMib = 512;             // the card the pass's per-window scratch keeps for itself
constexpr uint64_t kExpertLendSegment = 256ull << 20;
constexpr int kArenaRetries = 8;          // reopenings of an expert arena that did not map
constexpr int kArenaRetryStepMib = 512;   // the reserve each reopening adds
constexpr int kClaimsPerRow = 128;
// Each of the tier's two fetch scratch banks holds this many experts; the tier opens them only above its free floor and
// the headroom it keeps there, so the arena's plan leaves both.
constexpr int kFetchScratch = 24;
constexpr uint64_t kFetchScratchHeadroom = 192ull << 20;
constexpr int kAdmitUses = 2;
constexpr int kVictimHalfLife = 256;
constexpr int kAdmitMargin = 2;
}  // namespace

GqaMoeModel::~GqaMoeModel() {
    tier_.reset();   // the tier writes through the pinned rows
    for (auto& [name, t] : dev_)
        if (t.ptr && !t.view) cudaFree(t.ptr);
    if (h_rows_) cudaFreeHost(h_rows_);
    if (read_fd_ >= 0) platform::close_fd(read_fd_);
}

bool GqaMoeModel::load(const std::string& path, core::LoadPlan& plan, std::string& err) {
    if (!open_pack(path, pack_, err)) return false;
    path_ = path;
    if (cudaGetDevice(&device_) != cudaSuccess) device_ = 0;
    const Geometry& g = pack_.geo;
    desc_.arch = "gqamoe";
    desc_.n_layers = g.n_layers;
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert;
    desc_.n_expert_used = g.n_used;
    desc_.n_ff_exp = g.n_ff_exp;
    desc_.n_expert_shared = 1;
    desc_.context_length = g.context_length;
    for (const ExpertLayer& e : pack_.experts) {
        desc_.expert_gate_up_type.push_back(e.gu_type);
        desc_.expert_down_type.push_back(e.d_type);
    }
    if ((g.head_dim != 128 && g.head_dim != 192) || g.n_embd % 256) {
        err = "gqamoe: heads of " + std::to_string(g.head_dim) + " values over a width of " + std::to_string(g.n_embd) +
              "; the attention takes heads of 128 or 192 and the experts a width of whole 256-value tiles";
        return false;
    }
    read_fd_ = platform::open_fd_utf8(path);
    if (read_fd_ < 0) {
        err = "cannot open " + path;
        return false;
    }
    // every tensor but the token embedding to the device; the embedding is read per token from the file
    uint64_t total = 0;
    const int file = plan.file_fd(read_fd_);
    for (const auto& [name, t] : pack_.tensors) {
        if (name == "token_embd.weight" || name == "rope_freqs.weight") continue;
        DevTensor d;
        d.name = name;
        d.type = t.type;
        d.bytes = t.bytes;
        d.shape = t.shape;
        if (cudaMalloc(&d.ptr, d.bytes) != cudaSuccess) {
            err = "out of device memory loading " + name;
            return false;
        }
        core::LoadItem it;
        it.file = file;
        it.off = t.offset;
        it.bytes = t.bytes;
        it.dev = d.ptr;
        it.device = device_;
        it.conv = core::Conv::Copy;
        plan.add(it);
        total += d.bytes;
        dev_.emplace(name, std::move(d));
    }
    if (!load_rope(err) || !check_expert_layouts(err) || (g.ergo && !split_qkv(err)) || !check_products(err)) return false;
    basalt::log::info("basalt gqamoe", "%d layers (%s), %zu dense tensors, %.2f MiB on the GPU", g.n_layers, g.kinds.c_str(),
                      dev_.size(), (double) total / (1024.0 * 1024.0));
    return true;
}

// Every dense matrix the window pass multiplies has a decode product at its rows: without this the first request
// ends the engine.
bool GqaMoeModel::check_products(std::string& err) const {
    constexpr int kBF16 = 30, kMXFP8 = 46, kBlockRows = 16;
    static constexpr const char* kProducts[] = {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight",
                                                "attn_output.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
                                                "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
                                                "output.weight"};
    for (const auto& [name, t] : dev_) {
        bool product = false;
        for (const char* p : kProducts) product = product || std::string_view(name).ends_with(p);
        if (!product) continue;
        const uint64_t rows = t.bytes && t.shape.size() == 2 ? t.shape[1] : 0;
        const bool blocks = t.type == kBF16 || t.type == kMXFP8;
        if (kernels::native_mmvq_supported(t.type) && (!blocks || rows % kBlockRows == 0)) continue;
        err = "gqamoe: " + name + " is " + ggml_type_name((uint32_t) t.type) + " with " + std::to_string(rows) +
              " rows, which the engine cannot multiply (BF16 and MXFP8 take blocks of 16 rows); convert from a GGUF "
              "that holds this tensor as Q8_0";
        return false;
    }
    return true;
}

// A QKV weight's rows are its outputs: the queries' first, then the keys', then the values'.
bool GqaMoeModel::split_qkv(std::string& err) {
    const Geometry& g = pack_.geo;
    for (int l = 0; l < g.n_layers; ++l) {
        const Attention& a = g.attention(l);
        const std::string prefix = "blk." + std::to_string(l) + ".";
        const auto it = dev_.find(prefix + "attn_qkv.weight");
        const uint64_t q = (uint64_t) a.n_head * g.head_dim, kv = (uint64_t) a.n_head_kv * g.head_dim;
        if (it == dev_.end() || it->second.shape.size() != 2 || it->second.shape[1] != q + 2 * kv) {
            err = "gqamoe: " + prefix + "attn_qkv.weight is not " + std::to_string(q + 2 * kv) + " rows";
            return false;
        }
        const DevTensor w = it->second;
        const uint64_t row = w.bytes / w.shape[1];
        uint64_t first = 0;
        for (const auto& [name, rows] : {std::make_pair("attn_q", q), std::make_pair("attn_k", kv), std::make_pair("attn_v", kv)}) {
            DevTensor v{prefix + name + ".weight", static_cast<uint8_t*>(w.ptr) + first * row, w.type, rows * row, {w.shape[0], rows}, true};
            dev_.emplace(v.name, v);
            first += rows;
        }
    }
    return true;
}

bool GqaMoeModel::reorder_head_norms(std::string& err) {
    const Geometry& g = pack_.geo;
    const int hd = g.head_dim;
    std::vector<float> w((size_t) hd), out((size_t) hd);
    for (int l = 0; l < g.n_layers; ++l) {
        if (g.kinds[(size_t) l] != 'S') continue;
        for (const char* name : {"attn_q_norm.weight", "attn_k_norm.weight"}) {
            const DevTensor* t = tensor("blk." + std::to_string(l) + "." + name);
            if (!t || t->type != 0 || t->bytes != (uint64_t) hd * sizeof(float) ||
                cudaMemcpy(w.data(), t->ptr, t->bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
                err = "gqamoe: layer " + std::to_string(l) + " has no F32 " + name;
                return false;
            }
            for (int i = 0; i < hd; ++i) out[(size_t) (i / 2 + (i & 1) * (hd / 2))] = w[(size_t) i];
            if (cudaMemcpy(t->ptr, out.data(), t->bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "gqamoe: the " + std::string(name) + " upload failed";
                return false;
            }
        }
    }
    return true;
}

// The full layers' inverse frequencies: theta^(-2i/rot) over the llama3 factor of pair i, as ggml's rope divides them.
bool GqaMoeModel::load_rope(std::string& err) {
    const Geometry& g = pack_.geo;
    const TensorRef* t = pack_.find("rope_freqs.weight");
    const int pairs = g.full.rot / 2;
    std::vector<float> factors((size_t) pairs, 1.f);
    if (g.ergo) {   // the full layers do not rotate
        inv_freq_.assign((size_t) pairs, 0.f);
        return true;
    }
    if (g.kinds.find('F') != std::string::npos) {   // Step's llama3 factors
        if (!t || t->type != 0 || t->shape.empty() || (int) t->shape[0] < pairs ||
            !platform::pread_all(read_fd_, factors.data(), (size_t) pairs * sizeof(float), t->offset)) {
            err = "gqamoe: the pack has no " + std::to_string(pairs) + " F32 rope factors (rope_freqs.weight)";
            return false;
        }
    }
    inv_freq_.resize((size_t) pairs);
    for (int i = 0; i < pairs; ++i)
        inv_freq_[(size_t) i] = (float) (std::pow((double) g.full.theta, -2.0 * i / (double) g.full.rot) / factors[(size_t) i]);
    return true;
}

bool GqaMoeModel::check_expert_layouts(std::string& err) {
    const Geometry& g = pack_.geo;
    if (g.n_used > kernels::kMaxExpertsPerToken) {
        err = "gqamoe: the pack routes every token to " + std::to_string(g.n_used) + " experts; the expert sum covers " +
              std::to_string(kernels::kMaxExpertsPerToken);
        return false;
    }
    elayouts_.assign((size_t) g.n_layers, {});
    for (int l = 0; l < g.n_layers; ++l) {
        const ExpertLayer& e = pack_.experts[(size_t) l];
        if (!e.blob_bytes) continue;
        const std::string types = std::string(ggml_type_name((uint32_t) e.gu_type)) + (g.ergo ? " up, " : " gate and up, ") +
                                  ggml_type_name((uint32_t) e.d_type) + " down";
        const float limit = g.clamp_exp[(size_t) l];
        if (g.oai && (kernels::cpu::exl3_supported(e.gu_type) || kernels::cpu::stq_pair_supported(e.gu_type))) {
            err = "gqamoe: layer " + std::to_string(l) + "'s experts (" + types + ") have no SwiGLU-OAI kernel";
            return false;
        }
        if (!kernels::native_expert_supported(e.gu_type, e.d_type, g.n_embd, g.n_ff_exp)) {
            err = "gqamoe: layer " + std::to_string(l) + "'s experts (" + types + ", " + std::to_string(g.n_embd) + " x " +
                  std::to_string(g.n_ff_exp) + ") have no grouped kernel for the card";
            return false;
        }
        kernels::NativeExpertLayout L = kernels::native_expert_layout(e.gu_type, e.d_type, g.n_embd, g.n_ff_exp, limit);
        if (g.ergo) kernels::native_expert_gateless(L, 0.f);
        L.oai = g.oai;
        // the blob may be padded to whole blocks and 16 bytes (the NVFP4 packs are): the rows and the tail are the layout's
        if (e.blob_bytes != L.bytes && e.blob_bytes != kernels::native_expert_stride(e.gu_type, L.bytes)) {
            err = "gqamoe: layer " + std::to_string(l) + "'s expert blob is " + std::to_string(e.blob_bytes) + " bytes; its " +
                  types + " rows at " + std::to_string(g.n_embd) + " x " + std::to_string(g.n_ff_exp) + " come to " +
                  std::to_string(L.bytes);
            return false;
        }
        elayouts_[(size_t) l] = L;
    }
    return true;
}

model::PeerHooks* GqaMoeModel::peer() const { return tier_.get(); }

core::ExpertTierSpec GqaMoeModel::tier_spec() const {
    const Geometry& g = pack_.geo;
    core::ExpertTierSpec s;
    s.area = "basalt gqamoe";
    s.name = "gqamoe";
    s.n_layers = g.n_layers;
    s.n_expert = g.n_expert;
    s.top_k = g.n_used;
    s.n_embd = g.n_embd;
    s.n_ff = g.n_ff_exp;
    for (int l = 0; l < s.n_layers; ++l) {
        const ExpertLayer& e = pack_.experts[(size_t) l];
        core::ExpertTierSpec::Layer L;
        L.gu_type = e.gu_type;
        L.d_type = e.d_type;
        L.offset = e.offset;
        L.blob_bytes = e.blob_bytes;
        L.clamp = g.clamp_exp[(size_t) l];
        L.relu2 = g.ergo;
        L.oai = g.oai;
        s.layers.push_back(L);
    }
    s.path = path_;
    s.fd = read_fd_;
    s.range = pack_.experts_range;
    s.gpus = req_.gpus;
    s.diag_tier_ram = req_.diag_tier_ram;
    s.diag_tier_vram = req_.diag_tier_vram;
    s.diag_tier_frozen = req_.diag_tier_frozen;
    s.route_tail_skip = req_.route.tail_skip;
    s.route_prior = req_.route.prior;
    s.vram_reserve_mib = req_.vram_reserve_mib;
    s.peer_reserve_mib = req_.peer_reserve_mib;
    s.expert_cache = req_.expert_cache;
    s.resident_budget = req_.resident_budget;
    s.pool_workers = req_.pool_workers;
    s.pool_affinity = req_.pool_affinity;
    s.pool_affinity_given = req_.pool_affinity_given;
    // Step 3.5 and 3.7: every miss over the bus writes faster than the learned share where RAM is the slow side (measured
    // on 3.7; 3.5 has the same layers and expert sizes)
    s.bus_share = g.step37() && !req_.bus_share_given ? 1.0f : (float) req_.bus_share;
    s.expert_profile = req_.expert_profile;
    s.lend_segment = kExpertLendSegment;
    s.claims_per_row = kClaimsPerRow;
    s.victim_half_life = kVictimHalfLife;
    s.admit_margin = kAdmitMargin;
    s.admit_uses = kAdmitUses;   // a cold miss goes through the scratch and keeps a hot expert's slot
    s.fetch_scratch = kFetchScratch;   // a miss that takes no slot still crosses the bus
    s.fetch_spill_hits = req_.gpus.cards.size() <= 1;   // and so does a RAM hit while other experts are in the file
    return s;
}

bool GqaMoeModel::ensure_tier(core::LoadPlan& reads, std::string& err) {
    if (tier_) return true;
    // the session (its caches, the window scratch, the prompt path and its MMQ tiles) is on the card already: the tier
    // plans around what is left, beside the kernel modules still to load
    const program::VramReserve reserve = program::resolve_vram_reserve(
        req_.vram_reserve_given, req_.vram_reserve_mib,
        (geo().ergo ? models::kGqamoeErgoReserve : models::kGqamoeReserve).mib, kScratchReserveMib);
    program::log_vram_reserve("basalt gqamoe", reserve);
    req_.vram_reserve_mib = reserve.mib;
    constexpr unsigned kPinned = cudaHostAllocMapped | cudaHostAllocPortable;
    const size_t rows = (size_t) kernels::kBlockTokens * geo().n_used * geo().n_embd * sizeof(float);
    if (cudaHostAlloc(reinterpret_cast<void**>(&h_rows_), rows, kPinned) != cudaSuccess) {
        err = "cannot allocate the pinned expert rows";
        return false;
    }
    if (cudaHostGetDevicePointer(reinterpret_cast<void**>(&h_rows_dev_), h_rows_, 0) != cudaSuccess) {
        err = "cannot map the pinned expert rows for the card";
        return false;
    }
    uint64_t largest = 0;
    for (const ExpertLayer& e : pack_.experts) largest = std::max<uint64_t>(largest, (e.blob_bytes + 255) & ~uint64_t(255));
    const uint64_t scratch_room = 2 * kFetchScratch * largest + kFetchScratchHeadroom;
    core::ExpertTier::Reserve r;
    r.copies = kModuleRoom + scratch_room;
    r.homes = kModuleRoom + scratch_room;
    r.beside_homes = scratch_room;
    r.modules = kModuleRoom;
    // The free VRAM the driver reports can exceed what the arena's segments then map: an arena that does not map
    // opens again with a larger reserve.
    for (int attempt = 0;; ++attempt) {
        tier_ = std::make_shared<core::ExpertTier>(tier_spec());
        core::LoadPlan trial = reads;
        err.clear();
        if (tier_->open(r, h_rows_, trial, err)) {
            reads = std::move(trial);
            return true;
        }
        tier_.reset();
        if (attempt >= kArenaRetries || err.find("cudaMalloc failed") == std::string::npos) return false;
        req_.vram_reserve_mib += kArenaRetryStepMib;
        basalt::log::warn("basalt gqamoe", "expert arena did not map (%s): reserve raised to %d MiB", err.c_str(),
                          req_.vram_reserve_mib);
    }
}

model::Result GqaMoeModel::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                                  std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (req.paths.empty()) return {model::Status::Error, "gqamoe: no model path"};
    std::string err;
    if (!load(req.paths.front(), reads, err)) return {model::Status::Error, "gqamoe: " + err};
    const Geometry& g = geo();
    context_ = req.max_context > 0 ? req.max_context : g.context_length;
    if (context_ <= 0) context_ = 8192;
    req_ = req;
    req_.sessions = 1;
    std::unique_ptr<model::ModelSession> s = make_session(*this, err);
    if (!s) return {model::Status::Error, err};
    if (!ensure_tier(reads, err)) return {model::Status::Error, "gqamoe: " + err};
    sessions.push_back(std::move(s));
    return {};
}

model::Result GqaMoeModel::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>&) {
    std::string err;
    if ((geo().ergo && !reorder_head_norms(err)) || (tier_ && !tier_->attach(err))) return {model::Status::Error, "gqamoe: " + err};
    return {};
}

const DevTensor* GqaMoeModel::tensor(const std::string& name) const {
    auto it = dev_.find(name);
    return it == dev_.end() ? nullptr : &it->second;
}

}  // namespace basalt::models::gqamoe
