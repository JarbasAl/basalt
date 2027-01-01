// tests/models/gqamoe/ops_parity.cpp - the gqamoe kernels against double CPU references at Step 3.7 Flash's geometry (the
// positions, the head gate, the clamped and unclamped SwiGLU), and the rotation with the frequencies given by the caller
// against the same rotation computed from theta. Step 5's sparse indexer kernels and the attention over a list of cells
// against CPU references, with a time for one selection and attention at a 100,000-token context.
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/platform/clock.hpp"
#include "models/gqamoe/kernels/indexer.hpp"
#include "models/gqamoe/kernels/ops.hpp"

#include <cuda_bf16.h>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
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

template <class T>
T* dev_of(const std::vector<T>& h) {
    T* d = nullptr;
    cudaMalloc((void**) &d, std::max<size_t>(h.size(), 1) * sizeof(T));
    cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}

template <class T>
std::vector<T> host_of(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaDeviceSynchronize();
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

float bf16f(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

float e4m3f(float x) {
    const float a = std::fabs(x);
    if (a == 0.f) return x;
    int e;
    std::frexp(a, &e);
    const float step = std::ldexp(1.f, std::max(e - 4, -9));
    return std::copysign(std::min(448.f, std::nearbyint(a / step) * step), x);
}

void check_indexer_norm(bool key) {
    const int T = 40, H = key ? 1 : 16, D = kIdxDim, ROPE = 32;
    auto x = rnd((size_t) T * H * D), w = rnd(D, 0.1f), b = rnd(D, 0.1f);
    float* dx = dev(x);
    indexer_norm(dx, T, H, dev(w), key ? dev(b) : nullptr, 1e-5f, 5000, 1e7f, ROPE, nullptr);
    std::vector<double> ref(x.size());
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < H; ++h) {
            const float* in = x.data() + ((size_t) t * H + h) * D;
            double sum = 0, sq = 0;
            for (int d = 0; d < D; ++d) {
                sum += bf16f(in[d]);
                sq += (double) bf16f(in[d]) * bf16f(in[d]);
            }
            const double mean = key ? sum / D : 0, rs = 1.0 / std::sqrt(sq / D - mean * mean + 1e-5);
            std::vector<float> y(D);
            for (int d = 0; d < D; ++d)
                y[(size_t) d] = bf16f((float) ((bf16f(in[d]) - mean) * rs * (bf16f(w[(size_t) d]) + (key ? 0 : 1)) +
                                               (key ? bf16f(b[(size_t) d]) : 0)));
            for (int d = 0; d < D; ++d) {
                float v = y[(size_t) d];
                if (d < ROPE) {
                    const int half = ROPE / 2, i = d % half;
                    const double ang = (5000 + t) * std::pow(1e7, -(double) i / half);
                    const float c = bf16f((float) std::cos(ang)), sn = bf16f((float) std::sin(ang));
                    v = bf16f(d < half ? v * c - y[(size_t) (d + half)] * sn : y[(size_t) (d - half)] * sn + v * c);
                }
                ref[((size_t) t * H + h) * D + d] = key ? v : e4m3f(v);
            }
        }
    // a sine or cosine whose BF16 rounding differs moves a rotated value by one step
    report(key ? "indexer_norm keys 40 rows" : "indexer_norm queries 40 x 16 (E4M3)", host(dx, ref.size()), ref, 3e-3);
}

void check_summaries() {
    const int T = 240, D = kIdxDim, CELLS = 256, FIRST = 100;
    auto k = rnd((size_t) T * D), z = rnd((size_t) T * D, 2.f);
    float* ring = dev(std::vector<float>((size_t) CELLS * 2 * D));
    uint16_t* sum = dev_of(std::vector<uint16_t>((size_t) 200 * D));
    indexer_store(dev(k), dev(z), ring, CELLS, (int64_t) FIRST * kIdxBlock, T, nullptr);
    indexer_summaries(ring, CELLS, sum, FIRST, T / kIdxBlock, nullptr);
    const auto got = host_of(sum, (size_t) 200 * D);
    std::vector<float> g;
    std::vector<double> ref;
    for (int b = 0; b < T / kIdxBlock; ++b) {
        float m = -INFINITY;
        for (int i = 0; i < kIdxBlock * D; ++i) m = std::max(m, bf16f(z[(size_t) b * kIdxBlock * D + i]));
        for (int d = 0; d < D; ++d) {
            double num = 0, den = 0;
            for (int t = 0; t < kIdxBlock; ++t) {
                const size_t at = (size_t) (b * kIdxBlock + t) * D + d;
                const double w = std::exp((double) bf16f(z[at]) - m);
                num += w * k[at];
                den += w;
            }
            ref.push_back(e4m3f(bf16f((float) (num / den))));
            const uint16_t h = got[(size_t) (FIRST + b) * D + d];
            g.push_back(__half2float(__ushort_as_half(h)));
        }
    }
    report("indexer_summaries 30 blocks", g, ref, 3e-3);
}

// lists and counts against a stable sort of the scores, with blocks of equal score
void check_select(int top_k) {
    const int T = 20, NKV = 4, H = 16, D = kIdxDim, HPG = H / NKV, BLOCKS = 900, B = kIdxBlock;
    const int64_t pos0 = 6001, stride = (int64_t) (top_k + 1) * B;
    std::uniform_int_distribution<int> level(-3, 3);
    std::vector<float> q((size_t) T * H * D), w((size_t) T * H), s((size_t) BLOCKS * D);
    for (auto& v : q) v = level(rng) * 0.25f;
    for (auto& v : w) v = 0.5f * level(rng);
    for (int b = 0; b < BLOCKS; ++b)
        for (int d = 0; d < D; ++d) s[(size_t) b * D + d] = b % 3 ? s[(size_t) (b - b % 3) * D + d] : level(rng) * 0.25f;
    std::vector<uint16_t> sh(s.size());
    for (size_t i = 0; i < s.size(); ++i) sh[i] = __half_as_ushort(__float2half_rn(s[i]));
    float* scores = dev(std::vector<float>((size_t) T * NKV * BLOCKS));
    int32_t* list = dev_of(std::vector<int32_t>((size_t) T * NKV * stride, -1));
    int32_t* count = dev_of(std::vector<int32_t>((size_t) T * NKV));
    indexer_select(dev(q), dev(w), dev_of(sh), pos0, T, H, NKV, top_k, scores, BLOCKS, list, stride, count, nullptr);
    const auto got = host_of(list, (size_t) T * NKV * stride);
    const auto n = host_of(count, (size_t) T * NKV);
    int bad = 0;
    for (int t = 0; t < T; ++t)
        for (int g = 0; g < NKV; ++g) {
            const int64_t pos = pos0 + t;
            const int before = (int) (pos / B);
            std::vector<float> score((size_t) before);
            for (int r = 0; r < before; ++r)
                for (int h = g * HPG; h < (g + 1) * HPG; ++h) {
                    float dot = 0;
                    for (int d = 0; d < D; ++d) dot += q[((size_t) t * H + h) * D + d] * s[(size_t) r * D + d];
                    score[(size_t) r] += std::max(dot, 0.f) * (w[(size_t) t * H + h] * 0.5f);
                }
            std::vector<int> order((size_t) before);
            for (int r = 0; r < before; ++r) order[(size_t) r] = r;
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return score[(size_t) a] > score[(size_t) b]; });
            order.resize((size_t) std::min(before, top_k));
            std::sort(order.begin(), order.end());
            std::vector<int32_t> want;
            for (int r : order)
                for (int j = 0; j < B; ++j) want.push_back(r * B + j);
            for (int64_t p = before * B; p <= pos; ++p) want.push_back((int32_t) p);
            const int32_t* have = got.data() + (size_t) (t * NKV + g) * stride;
            bad += n[(size_t) t * NKV + g] != (int) want.size() || !std::equal(want.begin(), want.end(), have);
        }
    std::printf("indexer_select top %-4d of %-4d blocks         %d of %d lists wrong  %s\n", top_k, (int) (pos0 / B), bad, T * NKV,
                bad ? "FAIL" : "ok");
    failures += bad != 0;
}

// the attention over a list against a double reference on the cache's fp16 values, the cache a ring
void check_sparse_attention(bool all) {
    const int T = 7, NKV = 2, NH = 16 * NKV, HD = 192, CAP = 1500, STRIDE = 1200, END = 2000;
    auto q = rnd((size_t) T * NH * HD), k = rnd((size_t) CAP * NKV * HD), v = rnd((size_t) CAP * NKV * HD);
    std::vector<uint16_t> kh(k.size()), vh(v.size());
    for (size_t i = 0; i < k.size(); ++i) {
        kh[i] = __half_as_ushort(__float2half_rn(k[i]));
        vh[i] = __half_as_ushort(__float2half_rn(v[i]));
    }
    std::vector<int32_t> list((size_t) T * NKV * STRIDE), count((size_t) T * NKV);
    std::uniform_int_distribution<int> coin(0, 2);
    for (int i = 0; i < T * NKV; ++i) {
        int n = 0;
        for (int p = END - STRIDE; p < END; ++p)
            if (all || !coin(rng)) list[(size_t) i * STRIDE + n++] = p;
        count[(size_t) i] = all ? n - i : n;
    }
    float* out = dev(std::vector<float>(q.size()));
    float* scratch = dev(std::vector<float>(basalt::kernels::gqa_sparse_scratch_floats(T, NH, 64)));
    basalt::kernels::gqa_sparse_attn(dev(q), dev_of(kh), dev_of(vh), NH, NKV, dev_of(list), dev_of(count), STRIDE, CAP, T,
                                     scratch, 64, out, nullptr);
    std::vector<double> ref(q.size());
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < NH; ++h) {
            const int g = h / 16, i = t * NKV + g, n = count[(size_t) i];
            std::vector<double> s((size_t) n);
            double m = -1e300, sum = 0;
            for (int c = 0; c < n; ++c) {
                const int cell = list[(size_t) i * STRIDE + c] % CAP;
                double dot = 0;
                for (int d = 0; d < HD; ++d)
                    dot += (double) q[((size_t) t * NH + h) * HD + d] * __half2float(__ushort_as_half(kh[((size_t) cell * NKV + g) * HD + d]));
                s[(size_t) c] = dot / std::sqrt((double) HD);
                m = std::max(m, s[(size_t) c]);
            }
            for (int c = 0; c < n; ++c) sum += s[(size_t) c] = std::exp(s[(size_t) c] - m);
            for (int c = 0; c < n; ++c) {
                const int cell = list[(size_t) i * STRIDE + c] % CAP;
                for (int d = 0; d < HD; ++d)
                    ref[((size_t) t * NH + h) * HD + d] +=
                        s[(size_t) c] / sum * __half2float(__ushort_as_half(vh[((size_t) cell * NKV + g) * HD + d]));
            }
        }
    report(all ? "gqa_sparse_attn every cell, 7 x 32 of 192" : "gqa_sparse_attn a third of the cells", host(out, ref.size()), ref, 5e-3);
}

// the bits of a row's choice and attention do not depend on the rows beside it
void check_width() {
    const int T = 40, NKV = 4, NH = 64, H = 16, HD = 192, TOPK = 512, CTX = 12000, B = kIdxBlock;
    const int64_t stride = (int64_t) (TOPK + 1) * B, blocks = CTX / B, pos0 = CTX - T;
    auto q = rnd((size_t) T * H * kIdxDim), w = rnd((size_t) T * H), qh = rnd((size_t) T * NH * HD);
    auto k = rnd((size_t) CTX * NKV * HD), v = rnd((size_t) CTX * NKV * HD);
    std::vector<uint16_t> sum((size_t) blocks * kIdxDim), kh(k.size()), vh(v.size());
    for (auto& x : sum) x = __half_as_ushort(__float2half_rn((float) (rng() % 100) * 0.01f - 0.5f));
    for (size_t i = 0; i < k.size(); ++i) {
        kh[i] = __half_as_ushort(__float2half_rn(k[i]));
        vh[i] = __half_as_ushort(__float2half_rn(v[i]));
    }
    float *dq = dev(q), *dw = dev(w), *dqh = dev(qh), *scores = dev(std::vector<float>((size_t) T * NKV * blocks));
    uint16_t *dsum = dev_of(sum), *dk = dev_of(kh), *dvv = dev_of(vh);
    int32_t *list = dev_of(std::vector<int32_t>((size_t) T * NKV * stride)), *count = dev_of(std::vector<int32_t>((size_t) T * NKV));
    float* scratch = dev(std::vector<float>(basalt::kernels::gqa_sparse_scratch_floats(T, NH, 64)));
    float *out = dev(std::vector<float>((size_t) T * NH * HD)), *one = dev(std::vector<float>((size_t) T * NH * HD));
    for (int splits : {64, 8}) {
        indexer_select(dq, dw, dsum, pos0, T, H, NKV, TOPK, scores, blocks, list, stride, count, nullptr);
        basalt::kernels::gqa_sparse_attn(dqh, dk, dvv, NH, NKV, list, count, stride, CTX, T, scratch, splits, out, nullptr);
        for (int t = 0; t < T; ++t) {
            indexer_select(dq + (size_t) t * H * kIdxDim, dw + (size_t) t * H, dsum, pos0 + t, 1, H, NKV, TOPK, scores, blocks,
                           list, stride, count, nullptr);
            basalt::kernels::gqa_sparse_attn(dqh + (size_t) t * NH * HD, dk, dvv, NH, NKV, list, count, stride, CTX, 1, scratch,
                                             splits, one + (size_t) t * NH * HD, nullptr);
        }
        const auto a = host(out, (size_t) T * NH * HD), b = host(one, (size_t) T * NH * HD);
        size_t bad = 0, nan = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            bad += std::memcmp(&a[i], &b[i], 4) != 0;
            nan += std::isnan(a[i]);
        }
        std::printf("select and attend, 40 rows vs 1, splits %-3d %zu of %zu differ, %zu NaN  %s\n", splits, bad, a.size(), nan,
                    bad || nan ? "FAIL" : "ok");
        failures += bad || nan;
    }
}

// the window attention of 192-wide heads against a double reference on the cache's fp16 values, the cache a ring
void check_window_192(int64_t window, bool wide) {
    const int T = 7, NKV = 2, NH = 16 * NKV, HD = 192, CAP = 600;
    const int64_t pos0 = 1000, cells = window + basalt::kernels::kGqaMaxWindow;
    auto q = rnd((size_t) T * NH * HD), k = rnd((size_t) CAP * NKV * HD), v = rnd((size_t) CAP * NKV * HD);
    std::vector<uint16_t> kh(k.size()), vh(v.size());
    for (size_t i = 0; i < k.size(); ++i) {
        kh[i] = __half_as_ushort(__float2half_rn(k[i]));
        vh[i] = __half_as_ushort(__float2half_rn(v[i]));
    }
    basalt::kernels::GqaWindowSeg seg;
    seg.k_cache = dev_of(kh);
    seg.v_cache = dev_of(vh);
    seg.pos0 = pos0;
    seg.T = T;
    seg.hi = pos0 + T;
    seg.window = window;
    seg.cap = CAP;
    seg.causal = true;
    float* out = dev(std::vector<float>(q.size()));
    float* scratch = dev(std::vector<float>(basalt::kernels::gqa_decode_scratch_floats(cells, T, NH, HD)));
    basalt::kernels::gqa_window_attn_segs(dev(q), NH, NKV, HD, &seg, 1, scratch, cells, out, nullptr, wide);
    std::vector<double> ref(q.size());
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < NH; ++h) {
            const int64_t last = pos0 + t, first = last - window + 1;
            const int g = h / 16, n = (int) (last - first + 1);
            std::vector<double> s((size_t) n);
            double m = -1e300, sum = 0;
            for (int c = 0; c < n; ++c) {
                const int cell = (int) ((first + c) % CAP);
                double dot = 0;
                for (int d = 0; d < HD; ++d)
                    dot += (double) q[((size_t) t * NH + h) * HD + d] * __half2float(__ushort_as_half(kh[((size_t) cell * NKV + g) * HD + d]));
                s[(size_t) c] = dot / std::sqrt((double) HD);
                m = std::max(m, s[(size_t) c]);
            }
            for (int c = 0; c < n; ++c) sum += s[(size_t) c] = std::exp(s[(size_t) c] - m);
            for (int c = 0; c < n; ++c) {
                const int cell = (int) ((first + c) % CAP);
                for (int d = 0; d < HD; ++d)
                    ref[((size_t) t * NH + h) * HD + d] +=
                        s[(size_t) c] / sum * __half2float(__ushort_as_half(vh[((size_t) cell * NKV + g) * HD + d]));
            }
        }
    report(wide ? "gqa_window_attn_segs 7 x 32 of 192, wide" : "gqa_window_attn_segs 7 x 32 of 192", host(out, ref.size()), ref, 5e-3);
}

void time_sparse() {
    const int T = 32, NKV = 4, NH = 64, H = 16, HD = 192, TOPK = 512, CTX = 100000;
    const int64_t stride = (int64_t) (TOPK + 1) * kIdxBlock, blocks = CTX / kIdxBlock;
    auto q = rnd((size_t) T * H * kIdxDim), w = rnd((size_t) T * H), qh = rnd((size_t) T * NH * HD);
    std::vector<uint16_t> sum((size_t) blocks * kIdxDim), kv((size_t) CTX * NKV * HD);
    for (auto& v : sum) v = __half_as_ushort(__float2half_rn((float) (rng() % 100) * 0.01f - 0.5f));
    float *dq = dev(q), *dw = dev(w), *dqh = dev(qh), *scores = dev(std::vector<float>((size_t) T * NKV * blocks));
    uint16_t *dsum = dev_of(sum), *dk = dev_of(kv);
    int32_t *list = dev_of(std::vector<int32_t>((size_t) T * NKV * stride)), *count = dev_of(std::vector<int32_t>((size_t) T * NKV));
    float* out = dev(std::vector<float>((size_t) T * NH * HD));
    float* scratch = dev(std::vector<float>(basalt::kernels::gqa_sparse_scratch_floats(T, NH, 64)));
    double ms[2] = {1e9, 1e9};
    for (int rep = 0; rep < 8; ++rep)
        for (int part = 0; part < 2; ++part) {
            cudaDeviceSynchronize();
            const auto a = std::chrono::steady_clock::now();
            if (part == 0)
                indexer_select(dq, dw, dsum, CTX - T, T, H, NKV, TOPK, scores, blocks, list, stride, count, nullptr);
            else
                basalt::kernels::gqa_sparse_attn(dqh, dk, dk, NH, NKV, list, count, stride, CTX, T, scratch, 64, out, nullptr);
            cudaDeviceSynchronize();
            ms[part] = std::min(ms[part], std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count());
        }
    std::printf("32 rows at 100000 tokens: indexer_select %.3f ms, gqa_sparse_attn %.3f ms\n", ms[0], ms[1]);
}

}  // namespace

int main() {
    check_positions();
    check_gate();
    check_swiglu(0.f);
    check_swiglu(7.f);
    check_given_frequencies();
    check_indexer_norm(false);
    check_indexer_norm(true);
    check_summaries();
    check_select(5);
    check_select(512);
    check_sparse_attention(true);
    check_sparse_attention(false);
    check_width();
    check_window_192(512, false);
    check_window_192(512, true);
    time_sparse();
    std::printf("%s\n", failures ? "FAILED" : "PASSED");
    return failures ? 1 : 0;
}
