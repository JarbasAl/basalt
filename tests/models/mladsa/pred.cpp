// DIAGNOSTIC BRANCH ONLY: mladsa_pred PACK OUT READ WRITE IDS...
// For each file of token ids: reads the first READ tokens on the prompt path, then decodes the next WRITE one at a time
// with every router's logits and the early predictions of the next layer's written to OUT.
#include "models/mladsa/session.hpp"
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

int main(int argc, char** argv) {
    require(argc >= 6, "usage: mladsa_pred PACK OUT READ WRITE IDS...");
    const std::string pack_path = argv[1];
    const int n_read = std::atoi(argv[3]), n_write = std::atoi(argv[4]);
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
    Run run{*started.sessions[0], started.model->desc().n_vocab, nullptr};
    std::FILE* out = std::fopen(argv[2], "wb");
    require(out != nullptr, "cannot write");
    for (int t = 5; t < argc; ++t) {
        const std::vector<int32_t> ids = read_ids(argv[t]);
        require((int) ids.size() >= n_read + n_write, std::string("too short: ") + argv[t]);
        run.read(ids, 0, n_read);
        basalt::models::mladsa::g_pred = {out, (t - 5) * 100000};
        for (int p = n_read; p < n_read + n_write; ++p) {
            model::DecodeRequest r;
            r.tokens = ids.data() + p;
            r.n_tokens = 1;
            r.pos = p;
            const model::Result res = run.s.decode_window(r);
            require(res.ok(), "decode: " + res.message);
        }
        basalt::models::mladsa::g_pred = {};
        std::fflush(out);
        std::printf("%s done\n", argv[t]);
        std::fflush(stdout);
    }
    std::fclose(out);
    return 0;
}
