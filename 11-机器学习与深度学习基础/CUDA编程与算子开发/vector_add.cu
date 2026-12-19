// One vector per process. CPU_ONLY checks indexing without calling CUDA.
#include <charconv>
#include <cstdio>
#include <cstring>
#include <system_error>
#include <vector>
#ifndef CPU_ONLY
#include <cuda_runtime.h>
#endif

constexpr unsigned block = 256;
constexpr unsigned max_n = 1u << 22;  // keep 3*i+1 exact in FP32
static_assert(sizeof(float) == 4);

#ifdef CPU_ONLY
bool run(const float* a, const float* b, float* c, unsigned n, unsigned grid) {
    std::vector<unsigned> writes(n, 0);
    for (unsigned k = 0; k < grid; ++k) {
        for (unsigned t = 0; t < block; ++t) {
            unsigned i = k * block + t;
            if (i >= n) continue;
            ++writes[i];
            c[i] = a[i] + b[i];
        }
    }
    for (unsigned i = 0; i < n; ++i) {
        if (writes[i] != 1) {
            std::fprintf(stderr, "index=%u writes=%u\n", i, writes[i]);
            return false;
        }
    }
    return true;
}
#else
__global__ void vector_add(const float* a, const float* b, float* c, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    c[i] = a[i] + b[i];
}

bool check(cudaError_t status, const char* call, int line) {
    if (status == cudaSuccess) return true;
    std::fprintf(stderr, "line %d: %s: %s (%s)\n", line, call,
                 cudaGetErrorName(status), cudaGetErrorString(status));
    return false;
}
#define CHECK(call) check((call), #call, __LINE__)

bool run(const float* a, const float* b, float* c, unsigned n, unsigned grid) {
    cudaDeviceProp prop{};
    if (!CHECK(cudaSetDevice(0)) || !CHECK(cudaGetDeviceProperties(&prop, 0)))
        return false;
    std::printf("visible_device=0 gpu=%s cc=%d.%d\n", prop.name, prop.major, prop.minor);

    const std::size_t bytes = n * sizeof(float);
    float *da = nullptr, *db = nullptr, *dc = nullptr;
    // Stop on the first error. Still attempt to release each acquired allocation.
    bool ok = CHECK(cudaMalloc(&da, bytes)) &&
              CHECK(cudaMalloc(&db, bytes)) &&
              CHECK(cudaMalloc(&dc, bytes)) &&
              CHECK(cudaMemcpy(da, a, bytes, cudaMemcpyHostToDevice)) &&
              CHECK(cudaMemcpy(db, b, bytes, cudaMemcpyHostToDevice)) &&
              CHECK(cudaMemset(dc, 0, bytes));
    if (ok) {
        vector_add<<<grid, block>>>(da, db, dc, n);
        ok = CHECK(cudaGetLastError()) &&
             CHECK(cudaDeviceSynchronize()) &&
             CHECK(cudaMemcpy(c, dc, bytes, cudaMemcpyDeviceToHost));
    }
    if (dc && !CHECK(cudaFree(dc))) ok = false;
    if (db && !CHECK(cudaFree(db))) ok = false;
    if (da && !CHECK(cudaFree(da))) ok = false;
    return ok;
}
#endif

int main(int argc, char** argv) {
    unsigned n = 1003;
    if (argc == 2) {
        const char* end = argv[1] + std::strlen(argv[1]);
        const auto parsed = std::from_chars(argv[1], end, n);
        if (parsed.ec != std::errc{} || parsed.ptr != end || n > max_n) {
            std::fprintf(stderr, "n must be an integer in [0, %u]\n", max_n);
            return 2;
        }
    } else if (argc != 1) {
        std::fprintf(stderr, "usage: %s [n]\n", argv[0]);
        return 2;
    }
    if (n == 0) {
        std::puts("n=0: skipped (no allocation or launch)");
        return 0;
    }
    const unsigned grid = n / block + (n % block != 0);
    std::vector<float> a(n), b(n), c(n);
    for (unsigned i = 0; i < n; ++i) {
        a[i] = static_cast<float>(i);
        b[i] = static_cast<float>(2 * i + 1);
    }
    if (!run(a.data(), b.data(), c.data(), n, grid)) return 1;
    for (unsigned i = 0; i < n; ++i) {
        const float expected = static_cast<float>(3 * i + 1);
        if (c[i] != expected) {
            std::fprintf(stderr, "index=%u expected=%.0f got=%g\n", i, expected, c[i]);
            return 1;
        }
    }
#ifdef CPU_ONLY
    const char* mode = "CPU_INDEX_CHECK";
#else
    const char* mode = "CUDA";
#endif
    std::printf("%s PASS n=%u block=%u grid=%u skipped=%u first=%.0f last=%.0f\n",
                mode, n, block, grid, grid * block - n, c.front(), c.back());
    return 0;
}
