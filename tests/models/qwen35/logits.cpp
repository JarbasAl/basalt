// tests/models/qwen35/logits.cpp - the logits a qwen35 pack gives for token ids, to compare a start with routed experts off
// the card against one with all of them on it (a pack: tiny_moe_checkpoint.py).
//
//     qwen35_logits PACK.basalt IDS.txt OUT.f32 MODE [--context N] [--expert-cache N] [--resident-budget MIB]
//                   [--slots N] [--kv-pool on|full|N]
//                   [--vram N] [--reserve-mib N] [--frozen 1] [--window N] [--before OTHER.txt] [--then MORE.txt]
//
// MODE: `tokens` decodes one token a window and writes every position's row; `whole` reads all but the last id in one
// read, decodes the last and writes its row, then decodes the ids of --then (if given) and writes their rows; `chunks`
// does the same in pieces of 17 and 300 ids, writing each piece's last row; `windows` reads all but the last N ids (--window, 2 .. 32), decodes
// those in one window and writes its rows; `repeat` does that 40 times and fails unless every run gives the same rows.
// `--before` reads and decodes another prompt first.
//
// `--vram N` keeps N experts of each layer on the card, `--frozen 1` moves none during the run (the CPU rounds its experts
// differently, so only a frozen placement repeats to the bit). `repeat` with a window past 8 rows (two blocks of experts)
// checks that the second block's CPU share does not overwrite host rows the card still sums for the first.
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/kv_floor.hpp"
#include "basalt/core/model_file.hpp"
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

void require(bool ok, const std::string& what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    std::exit(1);
}

std::vector<int32_t> read_ids(const std::string& path) {
    std::ifstream f(path);
    require((bool) f, "cannot read " + path);
    std::vector<int32_t> ids;
    for (int32_t v; f >> v;) ids.push_back(v);
    return ids;
}

struct Run {
    model::ModelSession& s;
    int64_t n_vocab;
    std::FILE* out;

    std::vector<float> rows(int n) {
        std::vector<float> l((size_t) (n * n_vocab));
        for (int i = 0; i < n; ++i) require(s.copy_logits(i, l.data() + (size_t) (i * n_vocab)).ok(), "copy_logits");
        return l;
    }
    void row(int n = 1) {
        const std::vector<float> l = rows(n);
        std::fwrite(l.data(), sizeof(float), l.size(), out);
    }
    void window(const std::vector<int32_t>& ids, int n) {
        const int at = (int) ids.size() - n;
        read(ids, 0, at);
        model::DecodeRequest r;
        r.tokens = ids.data() + at;
        r.n_tokens = n;
        r.pos = at;
        const model::Result res = s.decode_window(r);
        require(res.ok(), "window: " + res.message);
    }
    void decode(const std::vector<int32_t>& ids, int64_t pos, bool write) {
        for (size_t i = 0; i < ids.size(); ++i) {
            model::DecodeRequest r;
            r.tokens = ids.data() + i;
            r.n_tokens = 1;
            r.pos = pos + (int64_t) i;
            const model::Result res = s.decode_window(r);
            require(res.ok(), "decode: " + res.message);
            if (write) row();
        }
    }
    void read(const std::vector<int32_t>& ids, int64_t pos, int n) {
        model::PrefillRequest r;
        r.tokens = ids.data() + pos;
        r.n_tokens = r.total_tokens = n;
        r.pos = pos;
        const model::Result res = s.prefill_chunk(r);
        require(res.ok(), "prefill: " + res.message);
        s.end_prompt();
    }
};

}  // namespace

int main(int argc, char** argv) {
    require(argc >= 5, "usage: qwen35_logits PACK IDS OUT tokens|whole|chunks|windows|repeat [options]");
    const std::string pack_path = argv[1], mode = argv[4];
    int64_t context = 4096;
    int expert_cache = 0, window = 16, slots = 1;
    int64_t kv_floor = 0;
    uint64_t budget_mib = 0;
    int vram = -1, reserve_mib = -1;
    bool frozen = false;
    std::string before, then;
    for (int i = 5; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--context") context = std::atoll(argv[i + 1]);
        else if (a == "--expert-cache") expert_cache = std::atoi(argv[i + 1]);
        else if (a == "--slots") slots = std::atoi(argv[i + 1]);
        else if (a == "--kv-pool") {
            std::string why;
            require(core::parse_kv_floor(argv[i + 1], kv_floor, why), why);
        } else if (a == "--resident-budget") budget_mib = std::strtoull(argv[i + 1], nullptr, 10);
        else if (a == "--vram") vram = std::atoi(argv[i + 1]);
        else if (a == "--frozen") frozen = std::atoi(argv[i + 1]) != 0;
        else if (a == "--reserve-mib") reserve_mib = std::atoi(argv[i + 1]);
        else if (a == "--window") window = std::atoi(argv[i + 1]);
        else if (a == "--before") before = argv[i + 1];
        else if (a == "--then") then = argv[i + 1];
        else require(false, "unknown option " + a);
    }
    const std::vector<int32_t> ids = read_ids(argv[2]);
    core::ModelFile pack;
    std::string err;
    require(pack.open(pack_path, err) && pack.load_meta(err) && pack.register_gguf_view(err), "open pack: " + err);
    GgufFile meta(pack_path);
    models::register_builtin_models();
    const auto* adapter = model::adapter_for(meta, err);
    require(adapter != nullptr, err);
    model::LoadRequest request;
    request.paths = {pack_path};
    request.max_context = context;
    request.sessions = slots;
    request.kv_floor = kv_floor;
    request.expert_cache = expert_cache;
    request.resident_budget = budget_mib << 20;
    request.spec = window;
    request.diag_tier_vram = vram;
    if (reserve_mib >= 0) {
        request.vram_reserve_given = true;
        request.vram_reserve_mib = reserve_mib;
    }
    request.diag_tier_frozen = frozen;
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
    std::FILE* out = std::fopen(argv[3], "wb");
    require(out != nullptr, "cannot write");
    Run run{*started.sessions[0], started.model->desc().n_vocab, out};
    if (!before.empty()) {
        const std::vector<int32_t> other = read_ids(before);
        run.read(other, 0, (int) other.size());
        run.decode({other.front(), other.back()}, (int64_t) other.size(), false);
    }
    if (mode == "tokens") {
        run.decode(ids, 0, true);
    } else if (mode == "whole") {
        run.read(ids, 0, (int) ids.size() - 1);
        run.decode({ids.back()}, (int64_t) ids.size() - 1, true);
        if (!then.empty()) run.decode(read_ids(then), (int64_t) ids.size(), true);
    } else if (mode == "chunks") {
        for (size_t at = 0, k = 0; at < ids.size(); ++k) {
            const int n = (int) std::min<size_t>(k % 2 ? 300 : 17, ids.size() - at);
            run.read(ids, (int64_t) at, n - 1);
            run.decode({ids[at + (size_t) n - 1]}, (int64_t) (at + (size_t) n - 1), true);
            at += (size_t) n;
        }
    } else if (mode == "windows") {
        run.window(ids, window);
        run.row(window);
    } else if (mode == "repeat") {
        std::vector<std::vector<float>> seen;
        for (int i = 0; i < 40; ++i) {
            run.window(ids, window);
            std::vector<float> l = run.rows(window);
            if (std::find(seen.begin(), seen.end(), l) == seen.end()) seen.push_back(std::move(l));
        }
        std::fwrite(seen[0].data(), sizeof(float), seen[0].size(), out);
        require(seen.size() == 1, "40 runs of one window gave " + std::to_string(seen.size()) + " different sets of rows");
    } else {
        require(false, "unknown mode " + mode);
    }
    std::fclose(out);
    std::printf("ok %zu\n", ids.size());
    return 0;
}
