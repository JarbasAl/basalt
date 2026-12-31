// tests/models/glm5next/decode_logits.cpp - the logits of one prompt and of tokens decoded after it, for determinism.py.
//
//     glm5next_decode_logits PACK.basalt PROMPT.ids NEXT.ids OUT.f32
//
// The model starts through its adapter, as the server starts it. The card's expert cache is small and frozen, so the CPU
// pool computes the experts that miss it.
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/models/builtin.hpp"
#include "basalt/program/options.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;

namespace {

std::vector<int32_t> read_ids(const char* path) {
    std::ifstream f(path);
    std::vector<int32_t> ids;
    for (int32_t v; f >> v;) ids.push_back(v);
    return ids;
}

int fail(const std::string& what) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    return 1;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 5) return fail("usage: glm5next_decode_logits PACK PROMPT NEXT OUT");
    const std::vector<int32_t> prompt = read_ids(argv[2]), next = read_ids(argv[3]);
    if (prompt.empty()) return fail("no prompt ids");

    core::ModelFile pack;
    std::string err;
    if (!pack.open(argv[1], err) || !pack.load_meta(err) || !pack.register_gguf_view(err)) return fail("open: " + err);
    GgufFile meta(argv[1]);
    models::register_builtin_models();
    const auto* adapter = model::adapter_for(meta, err);
    if (!adapter) return fail(err);
    model::LoadRequest req;
    req.paths = {argv[1]};
    req.max_context = 4096;
    req.sessions = 1;
    req.expert_cache = 12;
    req.diag_tier_frozen = true;
    if (!program::parse_gpu_mode("", req.gpus.mode, err)) return fail(err);
    cudaDeviceProp props{};
    size_t free_bytes = 0, total = 0;
    if (cudaGetDeviceProperties(&props, 0) != cudaSuccess || cudaMemGetInfo(&free_bytes, &total) != cudaSuccess)
        return fail("no device");
    model::GpuCards::Card card;
    card.free = free_bytes;
    card.info.name = props.name;
    card.info.cc_major = props.major;
    card.info.cc_minor = props.minor;
    card.info.vram = total;
    card.label = "GPU 0";
    req.gpus.cards.push_back(card);
    model::Started started;
    const model::Result up = adapter->start(req, started);
    if (!up.ok()) return fail("start: " + up.message);
    model::ModelSession& s = *started.sessions[0];
    if (!s.prepare().ok()) return fail("prepare");
    model::Result res;

    std::FILE* out = std::fopen(argv[4], "wb");
    if (!out) return fail("cannot write the output");
    std::vector<float> logits((size_t) started.model->desc().n_vocab);
    const auto row = [&] {
        if (!s.copy_logits(0, logits.data()).ok()) return false;
        return std::fwrite(logits.data(), sizeof(float), logits.size(), out) == logits.size();
    };

    model::PrefillRequest read;
    read.tokens = prompt.data();
    read.n_tokens = read.total_tokens = (int) prompt.size();
    res = s.prefill_chunk(read);
    if (!res.ok()) return fail("prefill: " + res.message);
    s.end_prompt();
    if (!row()) return fail("the prompt's logits");
    for (size_t i = 0; i < next.size(); ++i) {
        model::DecodeRequest r;
        r.tokens = &next[i];
        r.n_tokens = 1;
        r.pos = (int64_t) (prompt.size() + i);
        res = s.decode_window(r);
        if (!res.ok()) return fail("decode: " + res.message);
        if (!row()) return fail("a decoded token's logits");
    }
    return std::fclose(out) == 0 ? 0 : fail("cannot write the output");
}
