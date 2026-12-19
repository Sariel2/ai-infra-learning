"""One FP32 vector operator. CPU registration exercise by default; one GPU per process."""
import argparse
import statistics
import time

import torch

CUDA_IMPL = False
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--device", type=int, default=0, help="logical index within the visible GPUs")
    parser.add_argument("--compile", action="store_true", help="Also check the compiled CUDA path")
    parser.add_argument("--bench", action="store_true", help="Time forward calls after validation")
    parser.add_argument("--n", type=int, default=1003)
    args = parser.parse_args()
    if not 1 <= args.n <= 4194304:
        parser.error("n must be between 1 and 4194304")
    if (args.compile or args.bench) and not args.cuda:
        parser.error("--compile and --bench require --cuda")
    if args.cuda and not torch.cuda.is_available():
        parser.error("CUDA unavailable, GPU experiment did not run")
    if args.cuda:
        if not 0 <= args.device < torch.cuda.device_count():
            parser.error("requested logical device is not visible")
        torch.cuda.set_device(args.device)
        CUDA_IMPL = True
        import triton
        import triton.language as tl

        @triton.jit
        def add_kernel(X, Y, Out, N, BLOCK: tl.constexpr):
            i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            valid = i < N
            x = tl.load(X+i, mask=valid, other=0.0)
            y = tl.load(Y+i, mask=valid, other=0.0)
            tl.store(Out+i, x+y, mask=valid)


def validate(x, y):
    if not (x.device == y.device and x.ndim == y.ndim == 1 and x.shape == y.shape
            and x.dtype == y.dtype == torch.float32 and x.is_contiguous() and y.is_contiguous()):
        raise ValueError("expected two matching contiguous FP32 vectors on one device")
    if x.numel() > 4194304:
        raise ValueError("input exceeds the exercise limit")


@torch.library.triton_op("course_cuda::vector_add", mutates_args={})
def vector_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    validate(x, y)
    if x.device.type == "cpu":
        return torch.add(x, y)
    if x.device.type != "cuda" or not CUDA_IMPL:
        raise RuntimeError("run the program with --cuda for the GPU implementation")
    out = torch.empty_like(x)
    n = x.numel()
    if n:
        grid = (triton.cdiv(n, 256),)
        torch.library.wrap_triton(add_kernel)[grid](x, y, out, n, BLOCK=256)
    return out


def backward(ctx, grad):
    # d(x+y)/dx = d(x+y)/dy = 1. No saved tensors needed.
    return grad, grad


vector_add.register_autograd(backward)


def verify(op, n, device):
    i = torch.arange(n, device=device, dtype=torch.float32)
    x, y = i.clone().requires_grad_(), (2*i+1).requires_grad_()
    expected = 3*i+1
    output = op(x, y)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    # A non-uniform upstream gradient catches a backward that always returns ones.
    upstream = i.remainder(7)-3
    grads = torch.autograd.grad(output, (x, y), grad_outputs=upstream)
    for grad in grads:
        torch.testing.assert_close(grad, upstream, rtol=0, atol=0)
    return output[-1].item() if n else None


def timing(name, op, n):
    x = torch.randn(n, device="cuda")
    y = torch.randn_like(x)
    torch.testing.assert_close(op(x, y), x+y)
    for _ in range(20):
        op(x, y)
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    a.record()
    b.record()
    b.synchronize()
    calls = 100
    gpu, wall = [], []
    for _ in range(9):
        a.record()
        for _ in range(calls):
            op(x, y)
        b.record()
        b.synchronize()
        gpu.append(a.elapsed_time(b)*1000/calls)
        start = time.perf_counter()
        for _ in range(calls):
            op(x, y)
        torch.cuda.current_stream().synchronize()
        wall.append((time.perf_counter()-start)*1e6/calls)
    med = statistics.median(gpu)
    print(name, "device_us min/median/max", min(gpu), med, max(gpu),
          "wall_us median", statistics.median(wall), "logical_GB/s", 12*n/(med*1000))


def main(options):
    device = "cuda" if options.cuda else "cpu"
    print("torch", torch.__version__, "target", device, "n", options.n)
    if options.cuda:
        print("triton", triton.__version__, "CUDA build", torch.version.cuda,
              "capability", torch.cuda.get_device_capability())
    for size in (0, 1, 255, 256, 257, options.n):
        print("n", size, "last", verify(vector_add, size, device))
    inputs = tuple(torch.randn(257, device=device, requires_grad=True) for _ in range(2))
    print("opcheck", torch.library.opcheck(vector_add, inputs))
    for invalid in (torch.zeros(256, device=device),
                    torch.zeros(514, device=device)[::2], inputs[1].double()):
        try:
            vector_add(inputs[0], invalid)
        except ValueError:
            continue
        raise AssertionError("an invalid input was accepted")
    implementations = [("torch.add", torch.add), ("registered", vector_add)]
    if options.compile:
        compiled = torch.compile(vector_add, fullgraph=True)
        print("compiled last", verify(compiled, options.n, device))
        implementations.append(("compiled", compiled))
    if options.bench:
        for name, op in implementations:
            timing(name, op, options.n)


if __name__ == "__main__":
    main(args)
