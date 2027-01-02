// DIAGNOSTIC BRANCH ONLY: mladsa_probe PACK OUTDIR LENGTHS NAME=IDS...
// For each text and length: the last row's logits of the prompt path under each kernel set, and of token-by-token
// decoding up to 1,000 tokens; the indexer's picks of the prompt path's sampled rows.
#include "models/mladsa/kernels/mla.hpp"
#include "basalt/artifact/gguf_reader.hpp"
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

    void row() {
        std::vector<float> l((size_t) n_vocab);
        require(s.copy_logits(0, l.data()).ok(), "copy_logits");
        std::fwrite(l.data(), sizeof(float), l.size(), out);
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

namespace basalt::kernels {
extern bool g_idx_generic;
}

int main(int argc, char** argv) {
    require(argc >= 5, "usage: mladsa_probe PACK OUTDIR LENGTHS NAME=IDS...");
    namespace mla = basalt::models::mladsa;
    const std::string pack_path = argv[1], outdir = argv[2];
    std::vector<int> lens;
    for (const char* p = argv[3]; *p;) {
        lens.push_back(std::atoi(p));
        while (*p && *p != ',') ++p;
        if (*p) ++p;
    }
    const int64_t context = 8192 + 512;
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
    request.sessions = 1;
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
    const int64_t n_vocab = started.model->desc().n_vocab;
    Run run{*started.sessions[0], n_vocab, nullptr};
    const auto save = [&](const std::string& file) {
        std::FILE* f = std::fopen(file.c_str(), "wb");
        require(f != nullptr, "cannot write " + file);
        run.out = f;
        run.row();
        std::fclose(f);
    };
    struct Mode { const char* name; bool fp32, round, split, old_idx; };
    const Mode modes[] = {{"a", true, false, false, true}, {"b", false, false, false, false},
                          {"h", false, false, true, false}, {"q", true, true, false, true}};
    for (int t = 4; t < argc; ++t) {
        const std::string arg = argv[t];
        const std::string name = arg.substr(0, arg.find('='));
        const std::vector<int32_t> ids = read_ids(arg.substr(arg.find('=') + 1));
        const std::string base = outdir + "/" + name;
        for (const int len : lens) {
            if (len > (int) ids.size()) continue;
            const std::string stem = base + "." + std::to_string(len);
            for (const Mode& m : modes) {
                mla::g_probe = {};
                mla::g_probe.fp32_att = m.fp32;
                mla::g_probe.round_q = m.round;
                mla::g_probe.split_q = m.split;
                basalt::kernels::g_idx_generic = m.old_idx;
                mla::g_probe.last = len - 1;
                run.read(ids, 0, len);
                save(stem + "." + m.name);
                std::FILE* f = std::fopen((stem + "." + m.name + ".sel").c_str(), "wb");
                require(f != nullptr, "cannot write picks");
                for (const auto& r : mla::g_probe.rows) {
                    const int64_t h[4] = {r.layer, r.pos, (int64_t) r.picks.size(), (int64_t) r.scores.size()};
                    std::fwrite(h, 8, 4, f);
                    std::fwrite(r.picks.data(), 4, r.picks.size(), f);
                    std::fwrite(r.scores.data(), 4, r.scores.size(), f);
                }
                std::fclose(f);
                if (len == lens.front() && t == 4 && m.name[0] == 'a') {   // the same read twice: the control
                    run.read(ids, 0, len);
                    save(stem + ".a2");
                }
            }
            std::printf("%s %d read\n", name.c_str(), len);
            std::fflush(stdout);
        }
        // token-by-token decoding gives every position up to the longest short length at once
        mla::g_probe = {};
        basalt::kernels::g_idx_generic = false;
        int longest = 0;
        for (const int len : lens)
            if (len <= 1000 && len <= (int) ids.size()) longest = std::max(longest, len);
        for (int p = 0; p < longest; ++p) {
            model::DecodeRequest r;
            r.tokens = ids.data() + p;
            r.n_tokens = 1;
            r.pos = p;
            const model::Result res = run.s.decode_window(r);
            require(res.ok(), "decode: " + res.message);
            if (std::find(lens.begin(), lens.end(), p + 1) != lens.end()) save(base + "." + std::to_string(p + 1) + ".c");
        }
        std::printf("%s decoded %d\n", name.c_str(), longest);
        std::fflush(stdout);
    }
    return 0;
}
