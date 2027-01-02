// tests/models/penalty_window.cpp - the draws of a decode window that counts penalties, for tests/models/penalty_request.py,
// which computes the same picks from the rows' logits.
//
//     penalty_window PACK.basalt OUT_DIR [VRAM_EXPERTS]
//
// VRAM_EXPERTS: at most that many experts a layer on the card (--diag-tier-vram).
// A prompt of 24 tokens, then a window of 6 rows whose tokens repeat the first row's likeliest one. Every pass starts over
// from position 0. Writes OUT_DIR/rows.f32 (each window row's logits, decoded one at a time) and OUT_DIR/picks.txt.
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/models/builtin.hpp"
#include "basalt/program/options.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

using namespace basalt;

namespace {

constexpr int kRows = 6, kPrompt = 24, kLastN = 12;

void require(bool ok, const std::string& what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    std::exit(1);
}

}  // namespace

int main(int argc, char** argv) {
    require(argc == 3 || argc == 4, "usage: penalty_window PACK OUT_DIR [VRAM_EXPERTS]");
    const std::string pack_path = argv[1], out = argv[2];
    core::ModelFile pack;
    std::string err;
    require(pack.open(pack_path, err) && pack.load_meta(err) && pack.register_gguf_view(err), "open pack: " + err);
    GgufFile meta(pack_path);
    models::register_builtin_models();
    const auto* adapter = model::adapter_for(meta, err);
    require(adapter != nullptr, err);
    model::LoadRequest request;
    request.paths = {pack_path};
    request.max_context = 512;
    request.sessions = 1;
    if (argc == 4) request.diag_tier_vram = std::atoi(argv[3]);
    require(program::parse_gpu_mode("", request.gpus.mode, err), err);
    model::GpuCards::Card card;
    cudaDeviceProp props{};
    size_t free = 0, total = 0;
    require(cudaGetDeviceProperties(&props, 0) == cudaSuccess && cudaMemGetInfo(&free, &total) == cudaSuccess, "no device");
    card.free = free;
    card.info.name = props.name;
    card.info.cc_major = props.major;
    card.info.cc_minor = props.minor;
    card.info.vram = total;
    card.label = "GPU 0";
    request.gpus.cards.push_back(card);
    model::Started started;
    const model::Result up = adapter->start(request, started);
    require(up.ok(), "start: " + up.message);
    for (auto& session : started.sessions) require(session->prepare().ok(), "prepare session");
    model::ModelSession& s = *started.sessions[0];
    const size_t V = (size_t) started.model->desc().n_vocab;

    std::vector<int32_t> prompt;
    for (int t = 0; t < kPrompt; ++t) prompt.push_back((t * 7) % 100 + 3);
    // one row at a time at `pos`, its logits to `logits` when given
    const auto one = [&](const int32_t& token, int64_t pos, float* logits) {
        model::DecodeRequest r;
        r.tokens = &token;
        r.n_tokens = 1;
        r.pos = pos;
        int32_t next = -1;
        r.next_token = &next;
        r.logits = logits;
        const model::Result res = s.decode_window(r);
        require(res.ok(), "decode: " + res.message);
    };
    const auto start_over = [&] {
        for (int t = 0; t < kPrompt; ++t) one(prompt[(size_t) t], t, nullptr);
    };
    const auto argmax = [&](const float* l) { return (int32_t) (std::max_element(l, l + V) - l); };

    // the window: rows 1, 3 and 4 repeat the first row's likeliest token
    std::vector<int32_t> window = {11, -1, 13, -1, -1, 17}, likeliest((size_t) kRows);
    std::vector<float> rows((size_t) kRows * V);
    start_over();
    for (int t = 0; t < kRows; ++t) {
        if (window[(size_t) t] < 0) window[(size_t) t] = likeliest[0];
        one(window[(size_t) t], kPrompt + t, rows.data() + (size_t) t * V);
        likeliest[(size_t) t] = argmax(rows.data() + (size_t) t * V);
    }
    // the tokens before the window: longer than the penalty window, and it ends in the rows' likeliest tokens
    std::vector<int32_t> tail = prompt;
    std::copy(likeliest.begin(), likeliest.end(), tail.end() - kRows);
    std::vector<int32_t> history((size_t) kRows * kLastN);
    kernels::penalty_rows(tail.data(), (int64_t) tail.size(), window.data(), kRows, kLastN, history.data());

    kernels::SamplerParams greedy;
    greedy.greedy = true;
    greedy.penalty_last_n = kLastN;
    greedy.penalty_repeat = 2.0f;
    greedy.penalty_freq = 0.05f;
    greedy.penalty_present = 0.1f;
    kernels::SamplerParams sampled = greedy;
    sampled.greedy = false;
    sampled.temperature = 1.0f;
    sampled.top_k = 8;
    sampled.seed = 7;
    sampled.counter = 100;

    std::ofstream text(out + "/picks.txt");
    const auto line = [&](const char* name, const std::vector<int32_t>& v) {
        text << name;
        for (const int32_t x : v) text << ' ' << x;
        text << '\n';
    };
    line("window", window);
    line("tail", tail);
    // the window as one pass: every row's pick, then the last row's alone
    const auto pass = [&](const kernels::SamplerParams& sp, bool every_row) {
        start_over();
        std::vector<int32_t> picks((size_t) (every_row ? kRows : 1), -1);
        model::DecodeRequest r;
        r.tokens = window.data();
        r.n_tokens = kRows;
        r.pos = kPrompt;
        (every_row ? r.row_tokens : r.next_token) = picks.data();
        r.sampling = &sp;
        r.history = history.data();
        r.history_len = kLastN;
        const model::Result res = s.decode_window(r);
        require(res.ok(), "window: " + res.message);
        return picks;
    };
    const std::vector<int32_t> picks = pass(greedy, true);
    line("greedy", picks);
    // row 3 again without its pick
    std::vector<uint32_t> allow((V + 31) / 32, ~0u);
    allow[(size_t) picks[3] / 32] &= ~(1u << (picks[3] % 32));
    int32_t again = -1;
    const model::Result redrawn = s.resample_row(3, allow.data(), nullptr, again);
    require(redrawn.ok(), "resample_row: " + redrawn.message);
    line("redraw", {again});
    // the count penalties without the repeat one, which alone would keep every counted token from winning
    kernels::SamplerParams counts = greedy;
    counts.penalty_repeat = 1.0f;
    counts.penalty_freq = 0.2f;
    counts.penalty_present = 0.3f;
    line("counts", pass(counts, true));
    line("greedy_last", pass(greedy, false));
    line("sampled", pass(sampled, true));
    line("sampled_last", pass(sampled, false));
    // the same seeded draws, one row a pass
    start_over();
    std::vector<int32_t> alone;
    for (int t = 0; t < kRows; ++t) {
        kernels::SamplerParams sp = sampled;
        sp.counter += (uint64_t) t;
        model::DecodeRequest r;
        r.tokens = &window[(size_t) t];
        r.n_tokens = 1;
        r.pos = kPrompt + t;
        int32_t next = -1;
        r.next_token = &next;
        r.sampling = &sp;
        r.history = history.data() + (size_t) t * kLastN;
        r.history_len = kLastN;
        const model::Result res = s.decode_window(r);
        require(res.ok(), "row: " + res.message);
        alone.push_back(next);
    }
    line("sampled_alone", alone);
    // penalties without a history are refused before the window runs
    model::DecodeRequest r;
    r.tokens = window.data();
    r.n_tokens = 1;
    r.pos = kPrompt + kRows;
    int32_t next = -1;
    r.next_token = &next;
    r.sampling = &greedy;
    const model::Result bare = s.decode_window(r);
    line("bare", {bare.status == model::Status::Refused && bare.message.rfind("sampling ", 0) == 0 ? 1 : 0});

    std::FILE* f = std::fopen((out + "/rows.f32").c_str(), "wb");
    require(f != nullptr && std::fwrite(rows.data(), sizeof(float), rows.size(), f) == rows.size(), "cannot write the rows");
    std::fclose(f);
    return 0;
}
