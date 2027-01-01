// tests/models/gqamoe/ops_parity.cpp - the gqamoe kernels against double CPU references at Step 3.7 Flash's geometry (the
// positions, the head gate, the clamped and unclamped SwiGLU), and the rotation with the frequencies given by the caller
// against the same rotation computed from theta.
#include "basalt/kernels/dense_ops.hpp"
#include "models/gqamoe/kernels/ops.hpp"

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

}  // namespace

int main() {
    check_positions();
    check_gate();
    check_swiglu(0.f);
    check_swiglu(7.f);
    check_given_frequencies();
    std::printf("%s\n", failures ? "FAILED" : "PASSED");
    return failures ? 1 : 0;
}
