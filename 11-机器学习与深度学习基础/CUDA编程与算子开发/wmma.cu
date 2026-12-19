// One 16x16x16 row-major product. c++ builds just the CPU layout test.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
namespace wm = nvcuda::wmma;
using Input = __half;
#else
using Input = float;  // All sample inputs are exactly representable in FP16.
#endif

constexpr int T = 16;
constexpr int Count = T*T;

#ifdef __CUDACC__
void check(cudaError_t err, int line) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA line %d: %s\n", line, cudaGetErrorString(err));
        std::exit(2);
    }
}
#define CHECK(call) check((call), __LINE__)

__global__ void one_tile(const Input* a, const Input* b, float* out) {
    wm::fragment<wm::matrix_a, T, T, T, Input, wm::row_major> fa;
    wm::fragment<wm::matrix_b, T, T, T, Input, wm::row_major> fb;
    wm::fragment<wm::accumulator, T, T, T, float> acc;
    wm::fill_fragment(acc, 0.0f);
    wm::load_matrix_sync(fa, a, T);
    wm::load_matrix_sync(fb, b, T);
    wm::mma_sync(acc, fa, fb, acc);
    wm::store_matrix_sync(out, acc, T, wm::mem_row_major);
}
#endif

int main() {
    Input a[Count], b[Count];
    float ref[Count], out[Count];
    for (int i = 0; i < T; ++i) {
        for (int j = 0; j < T; ++j) {
            a[i*T+j] = float(2*(j == i) - (j == (i+1)%T));
            b[i*T+j] = float(i*T+j);
        }
    }
    for (int i = 0; i < T; ++i) {
        for (int j = 0; j < T; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < T; ++k)
                sum += float(a[i*T+k]) * float(b[k*T+j]);
            ref[i*T+j] = sum;
            float exact = float(2*(i*T+j) - (((i+1)%T)*T+j));
            if (sum != exact) {
                std::fprintf(stderr, "CPU reference mismatch at %d,%d\n", i, j);
                return 1;
            }
        }
    }
#ifdef __CUDACC__
    Input *da, *db;
    float *dc;
    CHECK(cudaMalloc(&da, sizeof(a)));
    CHECK(cudaMalloc(&db, sizeof(b)));
    CHECK(cudaMalloc(&dc, sizeof(out)));
    CHECK(cudaMemcpy(da, a, sizeof(a), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(db, b, sizeof(b), cudaMemcpyHostToDevice));
    CHECK(cudaMemset(dc, 0xff, sizeof(out)));  // Unwritten FP32 entries stay NaN.
    one_tile<<<1, 32>>>(da, db, dc);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(out, dc, sizeof(out), cudaMemcpyDeviceToHost));
    CHECK(cudaFree(dc));
    CHECK(cudaFree(db));
    CHECK(cudaFree(da));
    const char* mode = "GPU WMMA";
#else
    for (int t = 0; t < Count; ++t) out[t] = ref[t];
    const char* mode = "CPU layout only";
#endif
    for (int t = 0; t < Count; ++t) {
        if (!std::isfinite(out[t]) || out[t] != ref[t]) {
            std::fprintf(stderr, "D[%d,%d]: got %g expected %g\n",
                         t/T, t%T, out[t], ref[t]);
            return 1;
        }
    }
    std::printf("%s: PASS 256  D[0,0]=%g D[2,3]=%g D[15,15]=%g\n",
                mode, out[0], out[2*T+3], out[Count-1]);
    return 0;
}
