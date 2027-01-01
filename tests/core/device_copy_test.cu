// tests/core/device_copy_test.cu - device_copy's promise: its bytes are on the card when it returns, so a kernel launched
// at once on a non-blocking stream reads them.  A 1 MiB pageable copy is long enough to still be on its way when a bare
// cudaMemcpy returns.
#include "basalt/core/device_copy.hpp"

#include <cstdio>
#include <vector>

namespace {
__global__ void peek(const unsigned* p, unsigned* out) { *out = __ldcg(p); }
}

int main() {
    constexpr size_t kWords = size_t(1) << 18;
    constexpr int kTries = 200;
    cudaStream_t st = nullptr;
    unsigned *dev = nullptr, *out = nullptr;
    if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess ||
        cudaMalloc(&dev, kWords * 4) != cudaSuccess || cudaHostAlloc(&out, 4, cudaHostAllocMapped) != cudaSuccess) {
        std::printf("setup failed\n");
        return 1;
    }
    std::vector<unsigned> h(kWords, 0);
    int stale = 0;
    for (unsigned t = 1; t <= kTries; ++t) {
        h.back() = t;
        if (basalt::core::device_copy(dev, h.data(), kWords * 4, cudaMemcpyHostToDevice) != cudaSuccess) return 1;
        peek<<<1, 1, 0, st>>>(dev + kWords - 1, out);
        if (cudaStreamSynchronize(st) != cudaSuccess) return 1;
        stale += *out != t;
        if (cudaDeviceSynchronize() != cudaSuccess) return 1;
    }
    std::printf("device_copy then a non-blocking kernel: %d of %d read the old word\n", stale, kTries);
    cudaFree(dev);
    cudaFreeHost(out);
    cudaStreamDestroy(st);
    return stale != 0;
}
