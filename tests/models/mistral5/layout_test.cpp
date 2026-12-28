// tests/models/mistral5/layout_test.cpp - the experts.layout sections open_pack takes: every layer once, in types the kernels run,
// each blob the bytes of its up and down matrices. No device.
#include "models/mistral5/pack.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace basalt::models::mistral5;

int main() {
    int failures = 0;
    const auto check = [&](bool ok, const std::string& what) {
        std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
        failures += ok ? 0 : 1;
    };
    Geometry base;
    base.n_ff_exp = 7168, base.n_latent = 1536, base.n_expert = 512, base.n_used = 10, base.n_moe = 2, base.mtp_layers = 1;
    std::vector<ExpertLayer> experts;
    std::string err;
    const auto reads = [&](const std::string& text, Geometry& g) {
        g = base;
        err.clear();
        return read_experts_layout(text, g, experts, err);
    };
    // 7168 x 1536 values a matrix: 17 bytes per 32 in MXFP4, 66 and 74 per 256 in IQ2_XXS and IQ2_XS
    const long long mxfp4 = 7168LL * 1536 / 32 * 17, xxs = 7168LL * 1536 / 256 * 66, xs = 7168LL * 1536 / 256 * 74;
    const auto line = [](int layer, int up, int down, long long bytes) {
        return std::to_string(layer) + " " + std::to_string(up) + " " + std::to_string(down) + " 0 " + std::to_string(bytes) + "\n";
    };
    Geometry g;
    check(reads("# a comment\n" + line(0, 39, 39, 2 * mxfp4) + line(1, 39, 39, 2 * mxfp4) + line(2, 39, 39, 2 * mxfp4), g) && !g.gguf_types,
          "MXFP4 experts " + err);
    check(reads(line(0, 16, 16, 2 * xxs) + line(1, 39, 17, mxfp4 + xs) + line(2, 39, 39, 2 * mxfp4), g) && g.gguf_types,
          "2-bit experts and a layer of two types " + err);
    const auto L = expert_layout(g, 39, 17);
    check((long long) L.down_off == mxfp4, "the down matrix follows the up");
    check(!reads(line(0, 16, 16, 2 * xs) + line(1, 39, 39, 2 * mxfp4) + line(2, 39, 39, 2 * mxfp4), g), "a blob of another size");
    check(!reads(line(0, 39, 39, 2 * mxfp4) + line(2, 39, 39, 2 * mxfp4), g), "a layer left out");
    check(!reads(line(0, 39, 39, 2 * mxfp4) + line(0, 39, 39, 2 * mxfp4) + line(1, 39, 39, 2 * mxfp4), g), "a layer twice");
    check(!reads(line(0, 1, 1, 2 * xxs) + line(1, 39, 39, 2 * mxfp4) + line(2, 39, 39, 2 * mxfp4), g), "a type without kernels");
    check(!reads(line(0, 40, 40, (long long) expert_layout(base, 40, 40).bytes) + line(1, 39, 39, 2 * mxfp4) + line(2, 39, 39, 2 * mxfp4), g),
          "NVFP4 experts, whose scales the prompt's products leave out");
    return failures ? 1 : 0;
}
