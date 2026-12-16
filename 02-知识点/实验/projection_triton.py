"""仅由projection.py的Triton实机分支导入。连续行主序，不支持任意切片。"""
import triton
import triton.language as tl


@triton.jit
def tile_dot(a, b, c, M: tl.constexpr, K: tl.constexpr, N: tl.constexpr, T: tl.constexpr):
    row = tl.program_id(0) * T + tl.arange(0, T)
    col = tl.program_id(1) * T + tl.arange(0, T)
    acc = tl.full((T, T), 0., tl.float32)
    for p in range(0, tl.cdiv(K, T)):
        k = p * T + tl.arange(0, T)
        x = tl.load(a + row[:, None]*K + k[None, :],
                    mask=(row[:, None] < M) & (k[None, :] < K), other=0.)
        y = tl.load(b + k[:, None]*N + col[None, :],
                    mask=(k[:, None] < K) & (col[None, :] < N), other=0.)
        acc = tl.dot(x, y, acc, input_precision="ieee")
    tl.store(c + row[:, None]*N + col[None, :], acc,
             mask=(row[:, None] < M) & (col[None, :] < N))


def prepare(a, b, c):
    m, k = a.shape
    n = b.shape[1]
    launch = tile_dot[(triton.cdiv(m, 16), triton.cdiv(n, 16))]
    return lambda: launch(a, b, c, m, k, n, 16, num_warps=1)
