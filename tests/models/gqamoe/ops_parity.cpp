// tests/models/gqamoe/ops_parity.cpp - the gqamoe kernels against double CPU references at Step 3.7 Flash's geometry (the
// positions, the head gate, the clamped and unclamped SwiGLU), and the rotation with the frequencies given by the caller
// against the same rotation computed from theta, and MiniMax M3's block sparse attention: the block scores, the blocks
// picked and the attention over them.
#include "basalt/kernels/dense_ops.hpp"
#include "models/gqamoe/kernels/ops.hpp"
#include "models/gqamoe/kernels/sparse_attn.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace basalt::models::gqamoe;

namespace {

int failures = 0;
std::mt19937 rng(7);

std::vector<float> rnd(size_t n, float scale = 1.f) {
    std::normal_distribution<float> nd(0.f, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = nd(rng);
    return v;
}

float* dev(const std::vector<float>& h) {
    float* d = nullptr;
    cudaMalloc((void**) &d, std::max<size_t>(h.size(), 1) * 4);
    cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
    return d;
}

std::vector<float> host(const float* d, size_t n) {
    std::vector<float> h(n);
    cudaDeviceSynchronize();
    cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost);
    return h;
}

void report(const char* what, const std::vector<float>& got, const std::vector<double>& ref, double tol) {
    double num = 0, den = 0, mx = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = got[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
        mx = std::max(mx, std::fabs(d));
    }
    const double rel = std::sqrt(num / std::max(den, 1e-300));
    const bool ok = rel < tol && std::isfinite(rel);
    std::printf("%-44s rel %.2e  max abs %.2e  %s\n", what, rel, mx, ok ? "ok" : "FAIL");
    failures += !ok;
}

double sig(double x) { return 1.0 / (1.0 + std::exp(-x)); }

void check_positions() {
    const int T = 700;
    int32_t* d = nullptr;
    cudaMalloc((void**) &d, (size_t) T * 3 * 4);
    fill_positions(d, 100000, T, nullptr);
    std::vector<int32_t> got((size_t) T * 3);
    cudaDeviceSynchronize();
    cudaMemcpy(got.data(), d, got.size() * 4, cudaMemcpyDeviceToHost);
    int bad = 0;
    for (int t = 0; t < T; ++t)
        for (int a = 0; a < 3; ++a) bad += got[(size_t) t * 3 + a] != 100000 + t;
    std::printf("%-44s %d wrong  %s\n", "fill_positions 700 rows", bad, bad ? "FAIL" : "ok");
    failures += bad != 0;
    cudaFree(d);
}

void check_gate() {
    const int T = 9, H = 96, HD = 128;
    auto x = rnd((size_t) T * H * HD), g = rnd((size_t) T * H, 2.f);
    float *dx = dev(x), *dg = dev(g);
    head_gate(dx, dg, T, H, HD, nullptr);
    std::vector<double> ref(x.size());
    for (size_t i = 0; i < x.size(); ++i) ref[i] = x[i] * sig(g[i / HD]);
    report("head_gate 9 x 96 heads of 128", host(dx, ref.size()), ref, 1e-6);
}

void check_swiglu(float limit) {
    const size_t n = 9 * 11264;
    auto g = rnd(n, 6.f), u = rnd(n, 12.f);
    float *dg = dev(g), *du = dev(u), *dh = dev(std::vector<float>(n));
    swiglu(dg, du, limit, dh, (int64_t) n, nullptr);
    std::vector<double> ref(n);
    for (size_t i = 0; i < n; ++i) {
        double a = g[i] * sig(g[i]), v = u[i];
        if (limit > 0) {
            a = std::min(a, (double) limit);
            v = std::max(std::min(v, (double) limit), -(double) limit);
        }
        ref[i] = a * v;
    }
    report(limit > 0 ? "swiglu 9 x 11264, limit 7" : "swiglu 9 x 11264, no limit", host(dh, n), ref, 1e-6);
}

// attn_qk_prepare with inv_freq_given against the same call with theta: the same spec must rotate the same way
void check_given_frequencies() {
    const int T = 8, H = 4, KV = 2, HD = 128, ROT = 64;
    auto q = rnd((size_t) T * H * HD), k = rnd((size_t) T * KV * HD), v = rnd((size_t) T * KV * HD), norm = std::vector<float>(HD, 1.f);
    basalt::kernels::RopeSpec by_theta;
    by_theta.rot = ROT;
    by_theta.theta = 5e6f;
    basalt::kernels::RopeSpec given = by_theta;
    given.inv_freq_given = true;
    for (int i = 0; i < ROT / 2; ++i) given.inv_freq[i] = (float) std::pow(5e6, -2.0 * i / ROT);
    float *dq = dev(q), *dk = dev(k), *dv = dev(v), *dn = dev(norm);
    int32_t* pos = nullptr;
    cudaMalloc((void**) &pos, (size_t) T * 3 * 4);
    fill_positions(pos, 4000, T, nullptr);
    std::vector<float> out[2];
    const basalt::kernels::RopeSpec* specs[2] = {&by_theta, &given};
    for (int s = 0; s < 2; ++s) {
        float* qo = dev(std::vector<float>(q.size()));
        uint16_t *kc = nullptr, *vc = nullptr;
        cudaMalloc((void**) &kc, (size_t) 16 * KV * HD * 2);
        cudaMalloc((void**) &vc, (size_t) 16 * KV * HD * 2);
        basalt::kernels::attn_qk_prepare(dq, dk, dv, dn, dn, 1e-5f, *specs[s], pos, T, H, KV, qo, kc, vc, 0, nullptr, HD, false, 16);
        out[s] = host(qo, q.size());
    }
    report("attn_qk_prepare given inv_freq vs theta", out[1], std::vector<double>(out[0].begin(), out[0].end()), 1e-5);
}

// Position p in cell p; `local` 2, so the block before the row's own is forced too. The rows start at pos0, past
// top_k blocks, and cross a block boundary.
void check_sparse(int block, int top_k, int group) {
    const int T = 6, KV = 2, H = group * KV, HD = 128, local = 2;
    const int64_t pos0 = (int64_t) block * (top_k + 3) - 3, cells = pos0 + T;
    const int n_blocks = (int) ((cells - 1) / block) + 1;
    auto q = rnd((size_t) T * H * HD), iq = rnd((size_t) T * KV * HD);
    std::vector<uint16_t> k((size_t) cells * KV * HD), v(k.size()), idx((size_t) cells * HD);
    std::vector<float> kf(k.size()), vf(v.size()), ix(idx.size());
    std::normal_distribution<float> nd(0.f, 0.5f);
    auto fill = [&](std::vector<uint16_t>& h, std::vector<float>& f) {
        for (size_t i = 0; i < h.size(); ++i) {
            const __half x = __float2half_rn(nd(rng));
            h[i] = __half_as_ushort(x);
            f[i] = __half2float(x);
        }
    };
    fill(k, kf);
    fill(v, vf);
    fill(idx, ix);
    auto dev16 = [](const std::vector<uint16_t>& h) {
        uint16_t* d = nullptr;
        cudaMalloc((void**) &d, h.size() * 2);
        cudaMemcpy(d, h.data(), h.size() * 2, cudaMemcpyHostToDevice);
        return d;
    };
    uint16_t *dk = dev16(k), *dv = dev16(v), *di = dev16(idx);
    float *dq = dev(q), *diq = dev(iq), *ds = dev(std::vector<float>((size_t) T * KV * n_blocks));
    float* dout = dev(std::vector<float>(q.size()));
    int32_t* dids = nullptr;
    cudaMalloc((void**) &dids, (size_t) T * KV * top_k * 4);
    block_scores(diq, di, pos0, T, KV, block, n_blocks, ds, nullptr);
    select_blocks(ds, pos0, T, KV, block, n_blocks, top_k, local, dids, nullptr);
    sparse_attend(dq, dk, dv, dids, pos0, T, H, KV, block, top_k, dout, nullptr);
    std::vector<int32_t> ids((size_t) T * KV * top_k);
    cudaDeviceSynchronize();
    cudaMemcpy(ids.data(), dids, ids.size() * 4, cudaMemcpyDeviceToHost);

    std::vector<float> scores = host(ds, (size_t) T * KV * n_blocks);
    std::vector<double> sref(scores.size()), oref(q.size());
    std::vector<float> sgot;
    std::vector<double> swant;
    int bad = 0;
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < KV; ++h) {
            const int64_t pos = pos0 + t;
            const int own = (int) (pos / block);
            std::vector<std::pair<double, int>> order;
            for (int b = 0; b <= own; ++b) {
                double best = -1e300;
                for (int64_t c = (int64_t) b * block; c <= std::min<int64_t>(pos, (int64_t) (b + 1) * block - 1); ++c) {
                    double dot = 0;
                    for (int d = 0; d < HD; ++d) dot += (double) iq[((size_t) t * KV + h) * HD + d] * ix[(size_t) c * HD + d];
                    best = std::max(best, dot);
                }
                sgot.push_back(scores[((size_t) t * KV + h) * n_blocks + b]);
                swant.push_back(best);
                if (b <= own - local) order.push_back({-best, b});
            }
            std::sort(order.begin(), order.end());
            std::vector<int> want = {own - 1, own};
            for (int i = 0; i < top_k - local; ++i) want.push_back(order[(size_t) i].second);
            std::sort(want.begin(), want.end());
            for (int i = 0; i < top_k; ++i) bad += ids[((size_t) t * KV + h) * top_k + i] != want[(size_t) i];
            for (int g = 0; g < group; ++g) {
                const size_t at = ((size_t) t * H + h * group + g) * HD;
                std::vector<double> logit, out((size_t) HD, 0.0);
                std::vector<int64_t> seen;
                for (int b : want)
                    for (int64_t c = (int64_t) b * block; c <= std::min<int64_t>(pos, (int64_t) (b + 1) * block - 1); ++c) {
                        double dot = 0;
                        for (int d = 0; d < HD; ++d) dot += (double) q[at + d] * kf[((size_t) c * KV + h) * HD + d];
                        logit.push_back(dot / std::sqrt((double) HD));
                        seen.push_back(c);
                    }
                const double mx = *std::max_element(logit.begin(), logit.end());
                double sum = 0;
                for (size_t i = 0; i < logit.size(); ++i) {
                    const double p = std::exp(logit[i] - mx);
                    sum += p;
                    for (int d = 0; d < HD; ++d) out[(size_t) d] += p * vf[((size_t) seen[i] * KV + h) * HD + d];
                }
                for (int d = 0; d < HD; ++d) oref[at + d] = out[(size_t) d] / sum;
            }
        }
    char what[96];
    std::snprintf(what, sizeof what, "block_scores, blocks of %d", block);
    report(what, sgot, swant, 1e-6);
    std::printf("%-44s %d wrong  %s\n", "select_blocks", bad, bad ? "FAIL" : "ok");
    failures += bad != 0;
    std::snprintf(what, sizeof what, "sparse_attend, %d x %d, %d heads a KV head", top_k, block, group);
    report(what, host(dout, oref.size()), oref, 1e-5);
    for (void* d : {(void*) dk, (void*) dv, (void*) di, (void*) dq, (void*) diq, (void*) ds, (void*) dout, (void*) dids}) cudaFree(d);
}

}  // namespace

int main() {
    check_positions();
    check_gate();
    check_swiglu(0.f);
    check_swiglu(7.f);
    check_given_frequencies();
    check_sparse(32, 4, 4);
    check_sparse(128, 16, 16);
    std::printf("%s\n", failures ? "FAILED" : "PASSED");
    return failures ? 1 : 0;
}
