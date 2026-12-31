// tests/models/glm5next/decode_logits.cpp - the logits of one prompt and of tokens decoded after it, for determinism.py.
//
//     glm5next_decode_logits PACK.basalt PROMPT.ids NEXT.ids OUT.f32
//
// The card's expert cache is small and frozen, so the CPU pool computes the experts that miss it.
#include "models/glm5next/model.hpp"
#include "models/glm5next/session.hpp"

#include "basalt/core/loader.hpp"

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

    models::glm5next::GlmModel model;
    core::LoadPlan reads;
    std::vector<std::unique_ptr<model::ModelSession>> sessions;
    model::LoadRequest req;
    req.paths = {argv[1]};
    req.max_context = 4096;
    req.expert_cache = 12;
    req.diag_tier_frozen = true;
    model::Result res = model.plan(req, reads, sessions);
    if (!res.ok()) return fail("plan: " + res.message);
    std::string err;
    core::Loader loader;
    if (!loader.run(reads, err)) return fail("load: " + err);
    res = model.attach(req, sessions);
    if (!res.ok() || sessions.size() != 1) return fail("attach: " + res.message);
    model::ModelSession& s = *sessions[0];
    if (!s.prepare().ok()) return fail("prepare");

    std::FILE* out = std::fopen(argv[4], "wb");
    if (!out) return fail("cannot write the output");
    std::vector<float> logits((size_t) model.desc().n_vocab);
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
