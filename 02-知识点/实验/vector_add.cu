// K03. Build only on a CUDA test machine: nvcc -O2 vector_add.cu -o vector_add
#include <cuda_runtime.h>
#include <cstdlib>
#include <cstdio>
#include <vector>

static void check(cudaError_t err) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(err));
        std::exit(EXIT_FAILURE);
    }
}

__global__ void add(const float* x, const float* y, float* z, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) z[i] = x[i] + y[i];
}

int main() {
    constexpr int n = 1000, width = 256;
    const size_t bytes = n * sizeof(float);
    std::vector<float> x(n), y(n, 2), z(n);
    for (int i=0; i<n; ++i) x[i] = i;
    float *a, *b, *c;
    check(cudaMalloc(&a, bytes));
    check(cudaMalloc(&b, bytes));
    check(cudaMalloc(&c, bytes));
    check(cudaMemcpy(a, x.data(), bytes, cudaMemcpyHostToDevice));
    check(cudaMemcpy(b, y.data(), bytes, cudaMemcpyHostToDevice));
    add<<<(n+width-1)/width, width>>>(a, b, c, n);
    check(cudaGetLastError());
    check(cudaMemcpy(z.data(), c, bytes, cudaMemcpyDeviceToHost));
    check(cudaFree(a));
    check(cudaFree(b));
    check(cudaFree(c));
    for (int i=0; i<n; ++i) if (z[i] != x[i]+y[i]) return EXIT_FAILURE;
    std::printf("n=%d first=%.0f last=%.0f\n", n,z.front(),z.back());
}
