// Row-major FP32 C[M,N] = A[M,K] * B[K,N]. Arguments: M N K.
// c++ -x c++ builds the portable block-by-block checker only.
// nvcc adds one-GPU kernels. Set the visible device through the job launcher.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define BOTH __host__ __device__
#else
#define BOTH
#endif

constexpr int T = 16;
constexpr int limit = 4096;
using Buffer = std::vector<float>;

int dimension(const char* arg) {
    char* end = nullptr;
    long v = std::strtol(arg, &end, 10);
    if (arg == end || *end != '\0' || v < 1 || v > limit) {
        std::fprintf(stderr, "M, N, K must each be an integer in [1, %d]\n", limit);
        std::exit(2);
    }
    return static_cast<int>(v);
}

void prepare(Buffer& a, Buffer& b, Buffer& ref, int m, int n, int k) {
    // Multiples of 1/8. Every partial sum has numerator <= 4096*8*9 in units of 1/64.
    for (int i = 0; i < m; ++i)
        for (int p = 0; p < k; ++p)
            a[i*k+p] = ((7*i + 3*p) % 17 - 8) / 8.0f;
    for (int p = 0; p < k; ++p)
        for (int j = 0; j < n; ++j)
            b[p*n+j] = ((5*p + 11*j) % 19 - 9) / 8.0f;
    // Double-precision CPU reference, independent of all tile addressing.
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j) {
            double acc = 0.0;
            for (int p = 0; p < k; ++p)
                acc += double(a[i*k+p]) * b[p*n+j];
            ref[i*n+j] = static_cast<float>(acc);
        }
}

void verify(const char* name, const Buffer& got, const Buffer& ref, int n) {
    for (std::size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i]) || got[i] != ref[i]) {
            std::fprintf(stderr, "%s mismatch at (%zu,%zu): got %.9g expected %.9g\n",
                         name, i/n, i%n, got[i], ref[i]);
            std::exit(1);
        }
    }
    std::printf("%s checked=%zu first=%.7g last=%.7g\n",
                name, got.size(), got.front(), got.back());
}

BOTH inline float load_or_zero(const float* data, int row, int col, int height, int width) {
    return row < height && col < width ? data[row*width+col] : 0.0f;
}

#ifndef __CUDACC__
void simulate(const Buffer& a, const Buffer& b, Buffer& c, int m, int n, int k) {
    for (int r = 0; r < m; r += T)
        for (int s = 0; s < n; s += T) {
            float sums[T][T] = {};
            for (int p = 0; p < k; p += T) {
                float left[T][T], right[T][T];
                for (int y = 0; y < T; ++y)
                    for (int x = 0; x < T; ++x) {
                        left[y][x] = load_or_zero(a.data(), r+y, p+x, m, k);
                        right[y][x] = load_or_zero(b.data(), p+y, s+x, k, n);
                    }
                for (int y = 0; y < T; ++y)
                    for (int x = 0; x < T; ++x)
                        for (int t = 0; t < T; ++t)
                            sums[y][x] += left[y][t] * right[t][x];
            }
            for (int y = 0; y < T && r+y < m; ++y)
                for (int x = 0; x < T && s+x < n; ++x)
                    c[(r+y)*n+s+x] = sums[y][x];
        }
}
#else
__global__ void naive(const float* a, const float* b, float* c, int m, int n, int k) {
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m || j >= n) return;
    float acc = 0.0f;
    for (int p = 0; p < k; ++p)
        acc += a[i*k+p] * b[p*n+j];
    c[i*n+j] = acc;
}

__global__ void tiled(const float* a, const float* b, float* c, int m, int n, int k) {
    __shared__ float left[T][T], right[T][T];
    const int x = threadIdx.x, y = threadIdx.y;
    const int i = blockIdx.y*T + y, j = blockIdx.x*T + x;
    float acc = 0.0f;
    for (int p = 0; p < k; p += T) {
        left[y][x] = load_or_zero(a, i, p+x, m, k);
        right[y][x] = load_or_zero(b, p+y, j, k, n);
        __syncthreads();
        #pragma unroll
        for (int t = 0; t < T; ++t)
            acc += left[y][t] * right[t][x];
        __syncthreads();
    }
    if (i < m && j < n) c[i*n+j] = acc;
}

void checked(cudaError_t result, int line) {
    if (result == cudaSuccess) return;
    std::fprintf(stderr, "CUDA error at line %d: %s\n", line, cudaGetErrorString(result));
    std::exit(1);
}
#define CUDA_CHECK(call) checked((call), __LINE__)

void benchmark(const Buffer& a, const Buffer& b, Buffer& c, const Buffer& ref,
               int m, int n, int k) {
    constexpr int warmup = 5, repeats = 50;
    const dim3 block(T, T), grid((n+T-1)/T, (m+T-1)/T);
    const auto sa = a.size()*sizeof(float), sb = b.size()*sizeof(float);
    const auto sc = c.size()*sizeof(float);
    float *da = nullptr, *db = nullptr, *dc = nullptr;
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaMalloc(&da, sa));
    CUDA_CHECK(cudaMalloc(&db, sb));
    CUDA_CHECK(cudaMalloc(&dc, sc));
    CUDA_CHECK(cudaMemcpy(da, a.data(), sa, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(db, b.data(), sb, cudaMemcpyHostToDevice));
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    for (int kind = 0; kind != 2; ++kind) {
        const char* name = kind ? "tiled" : "naive";
        auto launch = [&]() {
            if (kind) tiled<<<grid, block>>>(da, db, dc, m, n, k);
            else naive<<<grid, block>>>(da, db, dc, m, n, k);
            CUDA_CHECK(cudaGetLastError());
        };
        // Poison C before each implementation. Check an isolated launch before timing.
        CUDA_CHECK(cudaMemset(dc, 0xff, sc));
        launch();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(c.data(), dc, sc, cudaMemcpyDeviceToHost));
        verify(name, c, ref, n);
        for (int t = 0; t < warmup; ++t) launch();
        CUDA_CHECK(cudaEventRecord(start));
        for (int t = 0; t < repeats; ++t) launch();
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        CUDA_CHECK(cudaMemcpy(c.data(), dc, sc, cudaMemcpyDeviceToHost));
        verify(name, c, ref, n);
        std::printf("%s launches=%d mean_ms=%.7g", name, repeats, ms/repeats);
        if (ms > 0)
            std::printf(" useful_GFLOP/s=%.7g", 2.0*m*n*k*repeats/(ms*1e6));
        std::puts("");
    }
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaFree(dc));
    CUDA_CHECK(cudaFree(db));
    CUDA_CHECK(cudaFree(da));
}
#endif

int main(int argc, char** argv) {
    if (argc != 1 && argc != 4) {
        std::fprintf(stderr, "usage: gemm [M N K]\n");
        return 2;
    }
    const int m = argc == 1 ? 37 : dimension(argv[1]);
    const int n = argc == 1 ? 53 : dimension(argv[2]);
    const int k = argc == 1 ? 29 : dimension(argv[3]);
    Buffer a(m*k), b(k*n), ref(m*n);
    Buffer c(m*n, std::numeric_limits<float>::quiet_NaN());
    prepare(a, b, ref, m, n, k);
    std::printf("M=%d N=%d K=%d grid=%dx%d useful_FLOP=%.0f\n",
                m, n, k, (n+T-1)/T, (m+T-1)/T, 2.0*m*n*k);
#ifdef __CUDACC__
    benchmark(a, b, c, ref, m, n, k);
#else
    simulate(a, b, c, m, n, k);
    verify("cpu_tile", c, ref, n);
#endif
    return 0;
}
