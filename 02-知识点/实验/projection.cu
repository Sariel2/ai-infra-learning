// 只由projection.py在获分配的测试作业中编译。输入在当前流上，由调用方分配并保持存活。
#include <cuda_runtime.h>

constexpr int T = 16;

__global__ void direct_mm(const float* A, const float* B, float* C, int M, int K, int N) {
    const int row = blockIdx.y * T + threadIdx.y;
    const int col = blockIdx.x * T + threadIdx.x;
    if (row >= M || col >= N) return;
    float acc = 0;
    for (int k = 0; k < K; ++k)
        acc += A[row * K + k] * B[k * N + col];
    C[row * N + col] = acc;
}

__global__ void tiled_mm(const float* A, const float* B, float* C, int M, int K, int N) {
    __shared__ float left[T][T], right[T][T];
    const int x = threadIdx.x, y = threadIdx.y;
    const int row = blockIdx.y * T + y, col = blockIdx.x * T + x;
    float acc = 0;
    for (int p = 0; p < K; p += T) {
        left[y][x]  = (row < M && p+x < K) ? A[row*K + p+x] : 0.f;
        right[y][x] = (p+y < K && col < N) ? B[(p+y)*N + col] : 0.f;
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < T; ++j)
            acc += left[y][j] * right[j][x];
        __syncthreads();
    }
    if (row < M && col < N) C[row*N + col] = acc;
}

extern "C" int launch_projection(int tiled, const float* A, const float* B, float* C,
                                 int M, int K, int N, cudaStream_t stream) {
    const dim3 block(T, T), grid((N+T-1)/T, (M+T-1)/T);
    if (tiled) tiled_mm<<<grid,block,0,stream>>>(A,B,C,M,K,N);
    else direct_mm<<<grid,block,0,stream>>>(A,B,C,M,K,N);
    return static_cast<int>(cudaGetLastError());
}
