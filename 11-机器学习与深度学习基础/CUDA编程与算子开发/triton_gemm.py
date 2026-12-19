"""One GPU, row-major A[M,K] and B[K,N] in FP16, C[M,N] in FP32."""
import argparse

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

BM, BN, BK = 32, 32, 16

if triton is not None:
    @triton.jit
    def gemm_kernel(A, B, C, M, N, K,
                    TM: tl.constexpr, TN: tl.constexpr, TK: tl.constexpr):
        i = tl.program_id(0) * TM + tl.arange(0, TM)
        j = tl.program_id(1) * TN + tl.arange(0, TN)
        acc = tl.zeros((TM, TN), dtype=tl.float32)
        for block in range(0, tl.cdiv(K, TK)):
            k = block * TK + tl.arange(0, TK)
            a = tl.load(A + i[:, None] * K + k[None, :],
                        mask=(i[:, None] < M) & (k[None, :] < K), other=0.0)
            b = tl.load(B + k[:, None] * N + j[None, :],
                        mask=(k[:, None] < K) & (j[None, :] < N), other=0.0)
            acc = tl.dot(a, b, acc)
        tl.store(C + i[:, None] * N + j[None, :], acc,
                 mask=(i[:, None] < M) & (j[None, :] < N))

def inputs(m, n, k):
    i = torch.arange(m)[:, None]
    j = torch.arange(n)[None, :]
    p = torch.arange(k)
    a = ((7 * i + 3 * p[None, :]) % 17 - 8) / 8
    b = ((5 * p[:, None] + 11 * j) % 19 - 9) / 8
    return a.half().contiguous(), b.half().contiguous()

def cpu_tiles(a, b):
    m, k = a.shape
    n = b.shape[1]
    c = torch.full((m, n), float("nan"), dtype=torch.float32)
    for i in range(0, m, BM):
        for j in range(0, n, BN):
            acc = torch.zeros((BM, BN), dtype=torch.float32)
            for p in range(0, k, BK):
                rows, cols, q = min(m-i, BM), min(n-j, BN), min(k-p, BK)
                x = torch.zeros((BM, BK), dtype=torch.float32)
                y = torch.zeros((BK, BN), dtype=torch.float32)
                x[:rows, :q] = a[i:i+rows, p:p+q]
                y[:q, :cols] = b[p:p+q, j:j+cols]
                acc += x @ y
            c[i:i+rows, j:j+cols] = acc[:rows, :cols]
    return c

def verify(c, ref, mode):
    got = c.cpu()
    torch.testing.assert_close(got, ref, rtol=0, atol=0)
    print(mode, "PASS", got.numel(), "first", got[0, 0].item(),
          "last", got[-1, -1].item())

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dims", type=int, nargs="*", metavar="DIM")
    parser.add_argument("--cpu", action="store_true", help="check tiling only")
    parser.add_argument("--iters", type=int, default=100)
    args = parser.parse_args()
    dims = args.dims or [37, 53, 29]
    if len(dims) != 3 or not all(1 <= d <= 4096 for d in dims):
        parser.error("supply M N K, each in [1, 4096]")
    if args.iters < 1:
        parser.error("--iters must be positive")
    if not args.cpu and (triton is None or not torch.cuda.is_available()):
        parser.error("need Triton and CUDA, or select --cpu for a CPU layout check")
    m, n, k = dims
    a, b = inputs(m, n, k)
    ref = a.float() @ b.float()  # CPU reference from the actual half inputs.
    print("M N K", *dims, "tiles", BM, BN, BK, "torch", torch.__version__)
    if args.cpu:
        verify(cpu_tiles(a, b), ref, "CPU tiles only")
        return

    a, b = a.cuda(), b.cuda()
    c = torch.full((m, n), float("nan"), device="cuda", dtype=torch.float32)
    grid = (triton.cdiv(m, BM), triton.cdiv(n, BN))

    def launch():
        gemm_kernel[grid](a, b, c, m, n, k, BM, BN, BK, num_warps=4)

    launch()
    verify(c, ref, "GPU Triton")
    print(torch.cuda.get_device_name(), "CUDA", torch.version.cuda,
          "Triton", triton.__version__, "grid", grid)
    for _ in range(10):
        launch()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(args.iters):
        launch()
    end.record()
    end.synchronize()
    ms = start.elapsed_time(end) / args.iters
    print("iterations", args.iters, "mean_ms", ms)
    verify(c, ref, "GPU after timing")

if __name__ == "__main__":
    main()
