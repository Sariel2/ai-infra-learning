"""K03: Optional CUDA/Triton exercise. Compare with the local Torch implementation."""
import torch
import triton
import triton.language as tl


@triton.jit
def plus(x, y, out, n, width: tl.constexpr):
    i = tl.program_id(0) * width + tl.arange(0, width)
    valid = i < n
    a = tl.load(x+i, mask=valid, other=0.)
    b = tl.load(y+i, mask=valid, other=0.)
    tl.store(out+i, a+b, mask=valid)


def main():
    if not torch.cuda.is_available():
        raise SystemExit("需要独立CUDA测试设备")
    for n in (255, 256, 257, 1000, 1_048_576):
        x = torch.arange(n, device="cuda", dtype=torch.float32)
        y = torch.full_like(x, 2)
        ref = x + y
        for width in (128, 256, 512):
            out = torch.full_like(x, float("nan"))
            def launch():
                plus[(triton.cdiv(n, width),)](x, y, out, n, width=width)
            launch()
            torch.testing.assert_close(out, ref, rtol=0, atol=0)
            for _ in range(10):
                launch()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(100):
                launch()
            end.record()
            end.synchronize()
            print(n, width, "单次流内平均毫秒", start.elapsed_time(end)/100)


if __name__ == "__main__":
    main()
