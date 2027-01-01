// tests/models/qwen35/tier_plan_test.cpp - where a one-card qwen35moe start puts the routed experts: on the card when the
// whole start fits there, off it with one conversation when only that fits, else refused. The dry run over a pack written
// here, no GPU.
#include "models/qwen35/loaded.hpp"
#include "basalt/core/kv_floor.hpp"
#include "basalt/kernels/window_gemm.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace basalt;

// The one size the dry run asks a card for: a window product's split-K scratch (-Wl,--wrap), a few MiB on any card.
extern "C" void __wrap__ZN6basalt7kernels5wgemm14workspace_needERKNS1_4CallERmS5_(const kernels::wgemm::Call&,
                                                                                std::size_t& partial, std::size_t& tickets) {
    partial = 1 << 20;
    tickets = 64;
}

namespace {
int g_fail = 0;

template <class T> void put(std::vector<uint8_t>& b, T v) {
    const auto n = b.size();
    b.resize(n + sizeof(T));
    std::memcpy(b.data() + n, &v, sizeof(T));
}
void put_str(std::vector<uint8_t>& b, const std::string& s) {
    put<uint64_t>(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}
void kv_str(std::vector<uint8_t>& b, const std::string& k, const std::string& v) {
    put_str(b, k);
    put<uint32_t>(b, 8);
    put_str(b, v);
}
void kv_u32(std::vector<uint8_t>& b, const std::string& k, uint32_t v) {
    put_str(b, k);
    put<uint32_t>(b, 4);
    put<uint32_t>(b, v);
}
void kv_u32s(std::vector<uint8_t>& b, const std::string& k, const std::vector<uint32_t>& v) {
    put_str(b, k);
    put<uint32_t>(b, 9);
    put<uint32_t>(b, 4);
    put<uint64_t>(b, v.size());
    for (const uint32_t x : v) put<uint32_t>(b, x);
}

// Four layers (three GDN, one attention) of 3072 values with 512 routed experts of 1024 each: some 11 GiB of experts, which
// the dry run sizes from the metadata, and one small tensor.
std::filesystem::path write_pack() {
    std::vector<uint8_t> b;
    put<uint32_t>(b, 0x46554747u);   // "GGUF"
    put<uint32_t>(b, 3);
    put<uint64_t>(b, 1);             // tensors
    put<uint64_t>(b, 20);            // metadata
    kv_str(b, "general.architecture", "qwen35moe");
    const std::pair<const char*, uint32_t> keys[] = {
        {"block_count", 4}, {"embedding_length", 3072}, {"expert_count", 512}, {"expert_used_count", 8},
        {"expert_feed_forward_length", 1024}, {"expert_shared_feed_forward_length", 512}, {"attention.head_count", 8},
        {"attention.head_count_kv", 4}, {"attention.key_length", 256}, {"context_length", 8u << 20},
        {"rope.dimension_count", 64}, {"ssm.state_size", 128}, {"ssm.group_count", 16}, {"ssm.time_step_rank", 32},
        {"ssm.conv_kernel", 4}};
    for (const auto& [k, v] : keys) kv_u32(b, std::string("qwen35moe.") + k, v);
    kv_u32(b, "qwen35moe.full_attention_interval", 4);
    put_str(b, "qwen35moe.rope.freq_base");
    put<uint32_t>(b, 6);             // F32
    put<float>(b, 1e6f);
    put_str(b, "tokenizer.ggml.tokens");
    put<uint32_t>(b, 9);
    put<uint32_t>(b, 8);
    put<uint64_t>(b, 256);
    for (int i = 0; i < 256; ++i) put_str(b, "t");
    kv_u32s(b, "qwen35moe.rope.dimension_sections", {16, 8, 8});
    put_str(b, "token_embd.weight");
    put<uint32_t>(b, 2);
    put<uint64_t>(b, 3072);
    put<uint64_t>(b, 256);
    put<uint32_t>(b, 0);             // F32
    put<uint64_t>(b, 0);
    b.resize((b.size() + 31) / 32 * 32 + 3072 * 256 * 4, 0);
    const auto path = std::filesystem::temp_directory_path() / "qwen35_tier_plan_test.gguf";
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(b.data()), (std::streamsize) b.size());
    return path;
}

struct Ask {
    const char* what;
    uint64_t free_gib;
    int64_t context = 8192, kv_resident = 0, kv_floor = 0;
    int sessions = 1;
};

model::MemoryPlan plan(const std::string& pack, const Ask& a, uint64_t free) {
    model::MemoryAsk ask;
    ask.req.paths = {pack};
    ask.req.sessions = a.sessions;
    ask.req.kv_resident = a.kv_resident;
    ask.req.kv_floor = a.kv_floor;
    ask.kv = "fp16";
    ask.context = a.context;
    model::CardRoom card;
    card.free = card.total = free;
    ask.cards = {card};
    ask.host_available = 64ull << 30;
    model::MemoryPlan p;
    models::qwen35::plan_memory(ask, p);
    return p;
}

bool off_card(const model::MemoryPlan& p) { return p.reason.find("stay off the card") != std::string::npos; }

// `tiered`: the plan says that the experts stay off the card; `refused`: a part of the refusal, "" for none
void expect(const std::string& pack, const Ask& a, bool tiered, const std::string& refused) {
    const model::MemoryPlan p = plan(pack, a, a.free_gib << 30);
    const bool off = off_card(p);
    const bool ok = off == tiered && (off || p.reason.empty()) &&
                    (refused.empty() ? p.why.empty() : p.why.find(refused) != std::string::npos);
    std::printf("  %-52s %s\n", a.what, ok ? "ok" : "FAIL");
    if (!ok) {
        std::printf("    experts off the card: %d, refusal: %s%s\n", (int) off, p.why.c_str(), p.reason.c_str());
        ++g_fail;
    }
}
// Free memory in small steps from too little for anything to room for everything: refused, then the experts off the card,
// then on it. A card with more memory never refuses what one with less takes.
void sweep(const std::string& pack, int64_t context) {
    const Ask a{"", 0, context};
    int last = 0, seen = 1;
    uint64_t gap = 0;
    for (uint64_t free = 0; free <= 40ull << 30 && !gap; free += 64ull << 20) {
        const model::MemoryPlan p = plan(pack, a, free);
        const int at = !p.why.empty() ? 0 : off_card(p) ? 1 : 2;
        if (at < last) gap = free;
        last = at;
        seen |= 1 << at;
    }
    const bool ok = !gap && seen == 7;
    std::printf("  context %-44lld %s\n", (long long) context, ok ? "ok" : "FAIL");
    if (!ok) {
        std::printf("    a step back at %llu MiB free (plans seen: %d)\n", (unsigned long long) (gap >> 20), seen);
        ++g_fail;
    }
}
}  // namespace

int main() {
    std::printf("qwen35_tier_plan_test\n");
    const std::filesystem::path path = write_pack();
    const std::string pack = path.string();
    expect(pack, {"experts on the card", 16}, false, "");
    expect(pack, {"experts do not fit: off the card", 5}, true, "");
    expect(pack, {"64 slots of resident K/V do not fit: off the card", 16, 262144, 262144, 0, 64}, true, "");
    expect(pack, {"one conversation does not fit either: refused", 16, 8 << 20}, false, "context 8388608");
    expect(pack, {"--kv-pool full does not fit: refused", 16, 65536, 0, core::kKvFloorFull, 64}, false, "--kv-pool");
    expect(pack, {"experts do not fit and --kv-pool full: refused", 5, 8192, 0, core::kKvFloorFull, 64}, false, "--kv-pool");
    sweep(pack, 8192);
    sweep(pack, 262144);
    std::filesystem::remove(path);
    return g_fail != 0;
}
