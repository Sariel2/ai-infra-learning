// Standalone teaching kernel. No implicit device runs. Requires an assigned test GPU.
// The compiler-only commands in the lesson do not run the program.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

constexpr int M = 5, K = 4, N = 35, PITCH = 48;

// B has K rows, N logical columns and physical element stride "step".
// With step=1 this is the 5x4 times 4x35 example in the course.
extern "C" __global__ void trace_tile(const float* A, const float* B, float* C, int step) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;
    float acc = 0.0f;
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        acc += A[row * K + k] * B[(k * N + col) * step];
    }
    C[row * PITCH + col] = acc;
}

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

int main(int argc, char** argv) {
    if (argc != 3 || std::strcmp(argv[1], "--run") ||
        (std::strcmp(argv[2], "1") && std::strcmp(argv[2], "8"))) {
        std::fprintf(stderr, "Choose --run 1 or --run 8 only on an assigned GPU.\n");
        return 2;
    }
    const int step = std::atoi(argv[2]);
    std::vector<float> a(M*K), b(K*N*step, -1.0f), c(M*PITCH, -1.0f);
    for (int i = 0; i < M*K; ++i) a[i] = float(i + 1);
    for (int k = 0; k < K; ++k)
        for (int j = 0; j < N; ++j) b[(k*N+j)*step] = float(k+j+1);
    const size_t ab = sizeof(float)*a.size(), bb = sizeof(float)*b.size(), cb = sizeof(float)*c.size();
    float *A = nullptr, *B = nullptr, *C = nullptr;
    check(cudaMalloc(&A, ab));
    check(cudaMalloc(&B, bb));
    check(cudaMalloc(&C, cb));
    check(cudaMemcpy(A, a.data(), ab, cudaMemcpyHostToDevice));
    check(cudaMemcpy(B, b.data(), bb, cudaMemcpyHostToDevice));
    check(cudaMemcpy(C, c.data(), cb, cudaMemcpyHostToDevice));
    trace_tile<<<dim3(3,2), dim3(16,4)>>>(A,B,C,step);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(c.data(), C, cb, cudaMemcpyDeviceToHost));
    check(cudaFree(A));
    check(cudaFree(B));
    check(cudaFree(C));
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < PITCH; ++j) {
            int want = -1;
            if (j < N) {
                want = 0;
                for (int k = 0; k < K; ++k) want += (i*K+k+1)*(k+j+1);
            }
            if (c[i*PITCH+j] != float(want)) {
                std::fprintf(stderr, "Mismatch at (%d,%d): %.8g vs %d\n", i,j,c[i*PITCH+j],want);
                return 1;
            }
        }
    }
    std::printf("PASS step=%d valid=%d guards=%d last=%.0f\n",
                step, M*N, M*(PITCH-N), c[(M-1)*PITCH+N-1]);
    return 0;
}
