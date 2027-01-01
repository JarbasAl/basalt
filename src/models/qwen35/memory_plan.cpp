// src/models/qwen35/memory_plan.cpp - the dry run of a Qwen3.5 start (memory_plan.hpp): plan_load's sizing and its checks,
// and the gpu-mode split's plan, from the pack's tensor table alone.
#include "models/qwen35/loaded.hpp"
#include "models/qwen35/sizing.hpp"
#include "basalt/core/alloc_granule.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/core/start_refusal.hpp"
#include "basalt/core/vmm.hpp"

#include <memory>

namespace basalt::models::qwen35 {

// gpu-mode split (plan_cards, split_spec): the layers cut by the shares over each layer's weights and cells, every card
// keeping its margin and the main card its reserve; no KV pool
static void plan_split_memory(const model::MemoryAsk& ask, const GgufFile& gg, const dense::Geometry& g, dense::Options o,
                       const dense::BlockDrafter& bd, model::MemoryPlan& p) {
    if (o.kv_k8v5) {
        p.why = "gpu-mode split: --kv k8v5 keeps every cell on the main card, and the layer cut moves fp16, int8 and nvfp4 cells; use one card (gpu 0) or --kv int8";
        return;
    }
    o.kv_pool = false;
    const int reserve_mib = vram_reserve(ask.req).mib;
    std::vector<uint64_t> free;
    for (const model::CardRoom& r : ask.cards) free.push_back(r.free);
    const model::SplitSpec spec = plan_pack(gg, g, o, bd, free, reserve_mib);
    const uint64_t slots = (uint64_t) std::max(o.sessions, 1);
    model::SplitKv kv;
    for (int il = 0; il < g.n_layers; ++il) {
        const uint64_t at = slots * dense::session_layer_bytes(g, il, o.max_context, o.kv_format(), o.kv_resident);
        kv.layer.push_back(at);
        kv.layer_full.push_back(at);
        kv.layer_token.push_back((slots * dense::session_layer_bytes(g, il, o.max_context + 1024, o.kv_format(), o.kv_resident) - at) / 1024);
    }
    model::plan_split(ask.req.gpus, ask.cards, spec, kv, p);
    const uint64_t scratch = dense::shared_bytes(g, o, true);
    for (size_t i = 0; i < p.cards.size(); ++i) {
        model::CardMemory& m = p.cards[i];
        m.reserve = split_keep(i, reserve_mib);
        m.workspace = std::min(scratch, m.weights);
        m.weights -= m.workspace;
    }
    if (const TensorInfo* te = gg.find("token_embd.weight")) p.host.pinned += tensor_payload_bytes(*te);
    p.host.available = ask.host_available;
}



// A one-card start: the session's need against what the weights leave and the KV pool's one conversation of the whole
// context (dense::size_kv_pool).  `tiered`: the routed experts stay off the card.  Every refusal here is for card memory.
static void plan_one_card(const GgufFile& gg, const dense::Geometry& g, const dense::Options& o, const dense::BlockDrafter& bd,
                          const model::LoadRequest& req, const model::CardRoom& card, bool tiered, model::MemoryPlan& p) {
    const bool moe = is_moe(gg);
    model::CardMemory c;
    c.device = card.device;
    c.role = "main";
    c.free = card.free;
    c.total = card.total;
    c.reserve = (uint64_t) vram_reserve(req).mib << 20;
    for (const TensorInfo& t : gg.tensors())   // one block (reserve_block)
        if (on_card(t.name, o, 0, g.n_layers)) c.weights += weight_bytes(t);
    c.weights = core::cuda_malloc_bytes(c.weights);
    const bool mtp = o.drafter == dense::Drafter::Mtp;
    uint64_t copies = 0;   // the forms make_model adds once the start's checks below have passed
    if (moe) {
        // every routed expert on the card, in one allocation (plan_experts), and each layer's table of their addresses
        const uint64_t layer = (uint64_t) kernels::moe::blob_bytes(g.n_embd, g.moe_ff) * (uint64_t) g.moe_experts;
        const uint64_t layers = (uint64_t) g.n_layers + (mtp ? 1 : 0);
        p.experts_total = (int64_t) g.n_layers * g.moe_experts;
        p.experts_total_bytes = layer * (uint64_t) g.n_layers;
        if (tiered) {
            // the drafter layer's experts, and the least the tier holds on the card: the experts a row uses in every layer,
            // and the prompt's staging
            c.weights += (mtp ? core::cuda_malloc_bytes(layer) : 0);
            c.expert_bytes = (uint64_t) kernels::moe::blob_bytes(g.n_embd, g.moe_ff) *
                             ((uint64_t) g.n_layers * (uint64_t) g.moe_used + 2 * 24);
            p.host.pinned += p.experts_total_bytes;
            p.host.experts = p.experts_total;
            copies += (mtp ? core::cuda_malloc_bytes((uint64_t) g.moe_experts * 8) : 0);
        } else {
            c.weights += core::cuda_malloc_bytes(layer * layers);
            c.experts = c.experts_full = p.experts_total;
            copies += layers * core::cuda_malloc_bytes((uint64_t) g.moe_experts * 8);
        }
        // the decode windows' Q8_0 planes copies of the layers' projections (decode_planes)
        for (const TensorInfo& t : gg.tensors()) {
            const bool stack = t.name.starts_with("blk.") || (mtp && t.name.starts_with("mtp."));
            if (stack && t.shape.size() == 2 && on_card(t.name, o, 0, g.n_layers) && !t.name.ends_with("ffn_gate_inp.weight") &&
                !t.name.ends_with("ffn_gate_inp_shexp.weight"))
                copies += core::cuda_malloc_bytes(dense::q8_planes_bytes((int) t.type, (int64_t) t.shape[1], (int64_t) t.shape[0]));
        }
        // and the drafter's head as NVFP4 planes of its listed tokens (an F8 head)
        const TensorInfo* head = gg.find("output.weight");
        if (mtp && head && (int) head->type == 44) {
            const int64_t nv = dense::mtp_head_rows(44, (int64_t) head->shape[1], g.n_vocab);
            if (nv < g.n_vocab && kernels::nvfp4p::fits(nv, (int64_t) head->shape[0]))
                copies += core::cuda_malloc_bytes(kernels::nvfp4p::bytes(nv, (int64_t) head->shape[0])) + core::cuda_malloc_bytes(16);
        }
    }
    if (o.drafter == dense::Drafter::Block) {   // the block drafter's copies for decode windows (decode_drafter)
        for (const TensorInfo& t : gg.tensors()) {
            if (t.shape.size() != 2 || !t.name.starts_with("dflash.")) continue;
            const int64_t rows = (int64_t) t.shape[1], cols = (int64_t) t.shape[0];
            if (t.name.starts_with("dflash.fc."))
                copies += core::cuda_malloc_bytes(dense::q8_planes_bytes((int) t.type, rows, cols));
            else if (t.name.ends_with(".attn_k.weight") || t.name.ends_with(".attn_v.weight"))
                copies += kernels::nvfp4p::fits(rows, cols)
                                 ? core::cuda_malloc_bytes(kernels::nvfp4p::bytes(rows, cols)) + core::cuda_malloc_bytes(16)
                                 : core::cuda_malloc_bytes(dense::q8_planes_bytes((int) t.type, rows, cols));
        }
    }
    if (const TensorInfo* te = gg.find("token_embd.weight")) p.host.pinned += tensor_payload_bytes(*te);   // mapped host memory
    const uint64_t full_s = dense::session_bytes(g, o.max_context, mtp, o.kv_format(), o.kv_resident);
    c.workspace = dense::start_scratch_bytes(g, o, bd);
    const uint64_t reserve = c.reserve;
    c.reserve += dense::pool_spare_bytes(o);   // the KV pool leaves it free beside the reserve
    c.kv_per_token = dense::position_bytes(g, o);
    c.kv_full = full_s + (o.drafter == dense::Drafter::Block ? dense::block_session_bytes(g, bd) : 0);
    c.kv = o.kv_pool ? 0 : (uint64_t) o.sessions * full_s;   // the pool maps a conversation's pages as it grows
    if (const uint64_t host_b = dense::session_host_bytes(g, o.max_context, o.kv_format(), o.kv_resident))
        p.host.pinned += (uint64_t) o.sessions * host_b;
    // plan_load's check: the sessions against what the weights leave, past the reserve and a margin
    const uint64_t loaded = c.weights + c.expert_bytes, after_weights = c.free > loaded ? c.free - loaded : 0;
    c.weights += copies;
    const uint64_t need_b = dense::shared_bytes(g, o) +
                            (o.kv_pool ? full_s : (uint64_t) o.sessions * full_s);
    if (loaded + reserve > c.free) {
        p.why = "qwen35: out of device memory for " + std::to_string((unsigned long long) (loaded >> 20)) + " MiB of weights";
    } else if (const auto why = session_refusal(o.sessions, o.max_context, need_b, reserve, after_weights); !why.empty()) {
        p.why = why;
    } else if (o.kv_pool) {
        // the pool's room once the workspaces are placed (dense::size_kv_pool): one conversation of the whole context beside
        // its graphs, then the floor the slots asked hold, the floor's pages alone, beside each one's graphs
        const uint64_t taken = copies + c.workspace + c.reserve;
        const uint64_t room = after_weights > taken ? after_weights - taken : 0;
        const core::KvFloorShape shape = dense::kv_floor_shape(g, o, bd, core::vmm::supported() ? core::vmm::granularity() : 0);
        const core::KvFloorPlan one{1, o.max_context, [&](int64_t q) { return shape.plan.conv(q) + dense::kSessionGraphs; }};
        p.why = core::kv_pool_context_refusal("", one, room);
        std::vector<model::KvFloorLaid> laid;
        if (p.why.empty())
            p.why = model::plan_kv_floor(o.kv_floor, {{shape, room, room, (uint64_t) shape.plan.slots * dense::kSessionGraphs, 0}}, laid);
        if (!laid.empty()) model::lay_kv_floor(c, laid[0]);
    }
    p.cards.push_back(c);
}

bool plan_moe_card(const GgufFile& gg, const dense::Geometry& g, const dense::Options& o, const dense::BlockDrafter& bd,
                   const model::LoadRequest& req, const model::CardRoom& card, model::MemoryPlan& p, std::string& why_off) {
    // a plan that is not taken must not mark the start as refused for its settings
    const bool refused = core::settings_refused().load();
    const bool forced = experts_forced(req);
    model::MemoryPlan all = p;
    if (!forced) {
        plan_one_card(gg, g, o, bd, req, card, false, all);
        if (all.why.empty()) {
            p = std::move(all);
            return false;
        }
    }
    why_off = forced ? "asked by --expert-cache or --resident-budget-gib" : all.why;
    model::MemoryPlan off = p;
    plan_one_card(gg, g, one_conversation(o), bd, req, card, true, off);
    if (off.why.empty()) {
        off.why = tiered_floor_refusal(req.kv_floor, req.sessions, o.max_context);
        if (!off.why.empty() && !forced) {   // where the floor is all that fails with the experts on the card, name that
            dense::Options no_floor = o;
            no_floor.kv_floor = 0;
            model::MemoryPlan but_floor = p;
            plan_one_card(gg, g, no_floor, bd, req, card, false, but_floor);
            if (but_floor.why.empty()) {
                p = std::move(all);
                return false;
            }
        }
    }
    core::settings_refused().store(refused);
    p = std::move(off);
    return true;
}

// The dry run of a start (memory_plan.hpp): plan_load's sizing and its checks, from the pack's tensor table alone.
void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p) {
    const model::LoadRequest& req = ask.req;
    const bool split = ask.cards.size() > 1 && req.gpus.mode == program::GpuMode::Split;
    if (ask.cards.size() != 1 && !split) {
        p.reason = "qwen35: the dry run covers one card and gpu-mode split";
        return;
    }
    if (split && (req.gpus.diag_same || req.gpus.cards.size() != ask.cards.size())) {
        p.reason = "qwen35: the dry run covers the chosen cards, not --diag-gpu-same";
        return;
    }
    std::string err;
    struct Read {
        std::unique_ptr<const GgufFile> gg;
    };
    const GgufFile& gg = *ask.reads->get<Read>([&](Read& r) { r.gg = std::make_unique<const GgufFile>(req.paths.front()); }).gg;
    dense::Geometry g = geometry(gg, err);
    if (!err.empty()) {
        p.reason = err;
        return;
    }
    int64_t longest = 0;
    if (!run_rope(gg, g, req.rope, ask.context, longest, err)) {
        p.reason = err;
        return;
    }
    const bool moe = is_moe(gg);
    dense::Options o = run_options(gg, ask.context, req.sessions, req.spec, req.draft, req.vision, ask.kv, req.kv_resident,
                                   req.diag_mtp_drafter);
    o.kv_pool = o.kv_resident == 0;
    o.kv_floor = o.kv_pool ? req.kv_floor : 0;
    dense::BlockDrafter bd;
    if (o.drafter == dense::Drafter::Block) {
        if (!block_meta(gg, bd, g.n_embd, g.n_layers, err)) {
            p.reason = err;
            return;
        }
        bd.window = (int) std::min<int64_t>(bd.window, ask.context);
    }
    p.kv = ask.kv;
    p.context = ask.context;
    p.longest = longest;
    if (split) {
        plan_split_memory(ask, gg, g, o, bd, p);
        return;
    }
    if (!moe) {
        plan_one_card(gg, g, o, bd, req, ask.cards[0], false, p);
    } else {
        std::string why_off;
        if (plan_moe_card(gg, g, o, bd, req, ask.cards[0], p, why_off) && p.why.empty())   // the tier takes what the start leaves
            p.reason = "qwen35moe: the routed experts stay off the card, and the dry run does not size their tier";
    }
    p.host.available = ask.host_available;
}

}  // namespace basalt::models::qwen35
