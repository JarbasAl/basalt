// tests/models/glm5next/kernels/ling_parity.cpp - the kernels Ling 3.3 Flash (bailingmoe3) adds, against host
// references: the rotary dims, the per-head output gate, the grouped expert choice, and the sparse read with rotary rows.
#include "models/glm5next/kernels/ling.hpp"
#include "models/glm5next/kernels/mla_sparse.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <utility>
#include <vector>

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_failures;
    }
}

struct Lcg {
    unsigned long long s = 88172645463325252ull;
    float operator()() {  // [-1, 1)
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        const unsigned long long r = s >> 11;
        return (float) (double) r / 9007199254740992.0f * 2.0f - 1.0f;
    }
};

float* d_alloc(size_t bytes) {
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        std::printf("FAIL: cudaMalloc\n");
        std::exit(1);
    }
    return (float*) p;
}

template <class T>
T* up(const std::vector<T>& x) {
    T* p = (T*) d_alloc(x.size() * sizeof(T));
    cudaMemcpy(p, x.data(), x.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}

template <class T>
std::vector<T> down(const T* p, size_t n) {
    std::vector<T> x(n);
    cudaDeviceSynchronize();
    cudaMemcpy(x.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost);
    return x;
}

double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

}  // namespace

int main() {
    // the engine kernels are built for the engine's own architecture: take the first card that runs them, and skip
    // where there is none rather than fail a build that has no such card attached
    int n_gpus = 0;
    if (cudaGetDeviceCount(&n_gpus) != cudaSuccess) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    bool have_device = false;
    for (int d = 0; d < n_gpus; ++d) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, d) != cudaSuccess) continue;
        if (prop.major == 12) {
            if (cudaSetDevice(d) != cudaSuccess) continue;
            have_device = true;
            break;
        }
    }
    if (!have_device) {
        std::printf("SKIP: no device the engine kernels are built for\n");
        return 77;
    }

    namespace g = basalt::models::glm5next;
    Lcg rng;
    // rope_rows: rows of a padded stride, several rows to one position, far positions, the dims around them untouched
    for (const auto& [per, halves] : {std::pair{1, false}, std::pair{4, false}, std::pair{1, true}}) {
        const int rows = 12, stride = 96, offset = 16, step = per == 1 ? 1 : 4;
        const long long pos0 = 100003;
        std::vector<float> x(rows * stride);
        for (auto& v : x) v = rng();
        float* d = up(x);
        g::rope_rows(d, stride, offset, rows, per, pos0, step, 2e7f, halves, 0);
        const auto got = down(d, x.size());
        double worst = 0;
        for (int r = 0; r < rows; ++r) {
            const double pos = (double) (pos0 + (r / per) * step);
            for (int i = 0; i < stride; ++i) {
                const size_t at = (size_t) r * stride + i;
                double want = x[at];
                if (i >= offset && i < offset + g::kRope) {
                    const int at_rot = i - offset, half = g::kRope / 2;
                    const int p = halves ? at_rot % half : at_rot / 2;
                    const bool first = halves ? at_rot < half : at_rot % 2 == 0;
                    const int ia = offset + (halves ? p : 2 * p), ib = ia + (halves ? half : 1);
                    const double th = pos * std::pow(2e7, -2.0 * p / g::kRope);
                    const double a = x[(size_t) r * stride + ia], b = x[(size_t) r * stride + ib];
                    want = first ? a * std::cos(th) - b * std::sin(th) : b * std::cos(th) + a * std::sin(th);
                } else {
                    check(got[at] == x[at], "rope_rows leaves the other dims");
                }
                worst = std::max(worst, std::fabs(want - got[at]));
            }
        }
        check(worst < 2e-2, "rope_rows");   // fp32 angles at a position of 1e5
        std::printf("rope_rows rows/position %d halves %d: max |d| %.2e\n", per, (int) halves, worst);
        cudaFree(d);
    }
    // gate_heads
    {
        const int T = 3, H = 8, V = 128;
        std::vector<float> x(T * H * V), gate(T * H);
        for (auto& v : x) v = rng();
        for (auto& v : gate) v = 4 * rng();
        float *dx = up(x), *dg = up(gate);
        g::gate_heads(dx, dg, T, H, V, 0);
        const auto got = down(dx, x.size());
        double worst = 0;
        for (int i = 0; i < T * H * V; ++i) worst = std::max(worst, std::fabs(x[i] * sigmoid(gate[i / V]) - got[i]));
        check(worst < 1e-6, "gate_heads");
        cudaFree(dx);
        cudaFree(dg);
    }
    // group_route: the release's shape (512 in 8 groups, 4 used, 8 picked), a small one, and every group used
    struct R { int T, n, groups, used, k; };
    for (const R& c : {R{5, 512, 8, 4, 8}, R{1, 64, 8, 4, 8}, R{3, 64, 8, 8, 8}, R{2, 64, 16, 1, 4}}) {
        std::vector<float> logit((size_t) c.T * c.n), bias(c.n);
        for (auto& v : logit) v = 3 * rng();
        for (auto& v : bias) v = 0.2f * rng();
        float *dl = up(logit), *db = up(bias), *dw = d_alloc((size_t) c.T * c.k * 4);
        int32_t* di = (int32_t*) d_alloc((size_t) c.T * c.k * 4);
        g::group_route(dl, db, c.T, c.n, c.groups, c.used, c.k, 2.5f, di, dw, 0);
        const auto ids = down(di, (size_t) c.T * c.k);
        const auto w = down(dw, (size_t) c.T * c.k);
        const int per = c.n / c.groups;
        for (int t = 0; t < c.T; ++t) {
            std::vector<float> s(c.n), key(c.n), score(c.groups);
            for (int e = 0; e < c.n; ++e) {
                s[e] = 1.0f / (1.0f + std::exp(-logit[(size_t) t * c.n + e]));
                key[e] = s[e] + bias[e];
            }
            for (int gr = 0; gr < c.groups; ++gr) {
                std::vector<float> v(key.begin() + gr * per, key.begin() + (gr + 1) * per);
                std::partial_sort(v.begin(), v.begin() + 2, v.end(), std::greater<float>());
                score[gr] = v[0] + v[1];
            }
            std::vector<int> order(c.groups);
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return score[a] > score[b]; });
            std::vector<int> cand;
            for (int u = 0; u < c.used; ++u)
                for (int e = order[u] * per; e < (order[u] + 1) * per; ++e) cand.push_back(e);
            std::sort(cand.begin(), cand.end());
            std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return key[a] > key[b]; });
            double sum = 0;
            for (int r = 0; r < c.k; ++r) sum += s[cand[r]];
            for (int r = 0; r < c.k; ++r) {
                check(ids[(size_t) t * c.k + r] == cand[r], "group_route picks");
                check(std::fabs(w[(size_t) t * c.k + r] - s[cand[r]] / (sum + 1e-20) * 2.5) < 1e-5, "group_route weights");
            }
        }
        cudaFree(dl); cudaFree(db); cudaFree(dw); cudaFree(di);
    }
    // mla_sparse with rotary rows: 576-wide queries and latent rows, the value being the leading 512
    for (const int H : {64, 8}) {
        const int T = 2, cells = 300, sel = 40, L = 512, W = 576;
        std::vector<float> q((size_t) T * H * W), lat((size_t) cells * W);
        for (auto& v : q) v = 0.2f * rng();
        for (auto& v : lat) v = rng();
        std::vector<int32_t> ids((size_t) T * sel), len(T, cells);   // a token's cache length masks the later ids
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < sel; ++i) ids[(size_t) t * sel + i] = i * 7 % cells;
        len[1] = 150;
        float *dq = up(q), *dl = up(lat), *dout = d_alloc((size_t) T * H * L * 4);
        float* ws = d_alloc(g::mla_sparse_workspace_floats(T, H, sel) * 4);
        int32_t *di = up(ids), *dn = up(len);
        const float scale = 0.07f;
        g::mla_sparse(dq, dl, di, dn, dout, scale, T, H, sel, ws, 0, g::kRope);
        const auto got = down(dout, (size_t) T * H * L);
        double worst = 0;
        for (int t = 0; t < T; ++t)
            for (int h = 0; h < H; ++h) {
                std::vector<int> row;
                for (int i = 0; i < sel; ++i)
                    if (ids[(size_t) t * sel + i] < len[t]) row.push_back(ids[(size_t) t * sel + i]);
                std::vector<double> sc(row.size());
                double top = -1e300, den = 0;
                for (size_t i = 0; i < row.size(); ++i) {
                    double d = 0;
                    for (int k = 0; k < W; ++k) d += (double) q[((size_t) t * H + h) * W + k] * lat[(size_t) row[i] * W + k];
                    sc[i] = d * scale;
                    top = std::max(top, sc[i]);
                }
                for (double& v : sc) den += (v = std::exp(v - top));
                for (int k = 0; k < L; ++k) {
                    double o = 0;
                    for (size_t i = 0; i < row.size(); ++i) o += sc[i] * lat[(size_t) row[i] * W + k];
                    worst = std::max(worst, std::fabs(o / den - got[((size_t) t * H + h) * L + k]));
                }
            }
        check(worst < 2e-4, "mla_sparse with rotary rows");
        std::printf("mla_sparse rotary rows, %d heads: max |d| %.2e\n", H, worst);
        cudaFree(dq); cudaFree(dl); cudaFree(dout); cudaFree(ws); cudaFree(di); cudaFree(dn);
    }
    if (g_failures != 0) {
        std::printf("LING PARITY: %d FAILURES\n", g_failures);
        return 1;
    }
    std::printf("LING PARITY: ok\n");
    return 0;
}
