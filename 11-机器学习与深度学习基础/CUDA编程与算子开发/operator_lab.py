"""One FP32 vector operator. CPU registration exercise by default; one GPU per process."""
import argparse
import json
import math
from pathlib import Path
import statistics
import sys
import time


RESULT = "BENCH_OK "


def read_pair(path, device):
    # A completion record is emitted only after all checks and both timed runs.
    with path.open(encoding="utf-8") as log:
        lines = [line[len(RESULT):] for line in log if line.startswith(RESULT)]
    if len(lines) != 1:
        raise ValueError("必须恰好有一条完整的BENCH_OK记录")
    row = json.loads(lines[0])
    if not isinstance(row, dict) or type(row.get("device")) is not int or row["device"] != device:
        raise ValueError("逻辑卡号与文件名不符")
    if type(row.get("n")) is not int or row["n"] != 4194304 or row.get("capability") not in ([8, 0], [9, 0]):
        raise ValueError("请核对4194304项输入和A100或H200的计算能力")
    versions = [row.get(k) for k in ("torch", "triton", "cuda")]
    if not all(isinstance(v, str) and v.strip() for v in versions):
        raise ValueError("缺少软件版本")
    times = row.get("device_us")
    if not isinstance(times, dict) or set(times) != {"torch.add", "registered"}:
        raise ValueError("需要原生和注册两组计时，请按八卡示例运行")
    native, registered = times["torch.add"], times["registered"]
    if not all(type(t) in (float, int) and math.isfinite(t) and t > 0 for t in times.values()):
        raise ValueError("计时必须是有限正数")
    ratio = native / registered
    if not math.isfinite(ratio) or ratio <= 0:
        raise ValueError("计时比值无效")
    return (row["capability"], *versions), (native, registered, ratio)


def summarize(directory):
    rows, errors = [], []
    reference = None
    for device in range(8):
        path = directory / f"{device}.log"
        try:
            env, pair = read_pair(path, device)
            if reference is None:
                reference = env
            if env != reference:
                raise ValueError("计算能力或软件版本与本轮其他卡不一致")
            rows.append(pair)
        except (ValueError, OSError, OverflowError) as exc:
            errors.append(f"{path.name} {exc}")
    if errors:
        raise ValueError("\n".join(errors))
    print("逻辑卡  原生(微秒)  注册(微秒)  原生/注册")
    for device, (native, registered, ratio) in enumerate(rows):
        print(f"{device:6d} {native:11.3f} {registered:11.3f} {ratio:10.3f}")
    print(f"八张卡配对比值的中位数 {statistics.median(r[2] for r in rows):.3f}")
    print("注册算子用时最长的逻辑卡", max(range(8), key=lambda i: rows[i][1]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summarize", type=Path, metavar="DIR", help="只读八份日志，不需要PyTorch或GPU")
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--device", type=int, help="logical index within the visible GPUs (default 0)")
    parser.add_argument("--compile", action="store_true", help="Also check the compiled CUDA path")
    parser.add_argument("--bench", action="store_true", help="Time forward calls after validation")
    parser.add_argument("--train", action="store_true", help="Compare four complete SGD steps")
    parser.add_argument("--n", type=int, help="vector length (default 1003, or 4 with --train)")
    args = parser.parse_args()
    if args.summarize is not None:
        if args.cuda or args.compile or args.bench or args.train or args.device is not None or args.n is not None:
            parser.error("--summarize DIR must be used alone")
        try:
            summarize(args.summarize)
        except ValueError as exc:
            parser.error(str(exc))
        sys.exit(0)
    if args.n is None:
        args.n = 4 if args.train else 1003
    if args.device is None:
        args.device = 0
    if not 1 <= args.n <= 4194304:
        parser.error("n must be between 1 and 4194304")
    if args.train and (args.bench or args.n % 4):
        parser.error("--train needs a multiple of 4 and cannot be combined with --bench")
    if (args.compile or args.bench) and not args.cuda:
        parser.error("--compile and --bench require --cuda")


# Offline reports use only the Python standard library.
import torch

CUDA_IMPL = False
if __name__ == "__main__":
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
    return med


def make_objective(add):
    # Both compiled variants expose the prediction and loss to their caller.
    def objective(x, r, target, w, v):
        pred = add(w*x, v*r)
        return pred, (pred-target).square().mean()
    return objective


def train_step(objective, data, w, v):
    pred, loss = objective(*data, w, v)
    dw, dv = torch.autograd.grad(loss, (w, v))
    with torch.no_grad():
        w.add_(dw, alpha=-0.125)
        v.add_(dv, alpha=-0.125)
    return pred.detach(), loss.detach(), dw, dv


def initial_parameters(x):
    return x.new_tensor(1., requires_grad=True), x.new_tensor(0., requires_grad=True)


def check_training(name, objective, data):
    x, r, _ = data
    w, v = initial_parameters(x)
    # x and r are orthogonal. Both parameter errors shrink by 5/8 per step.
    for i in range(4):
        pred, loss, dw, dv = train_step(objective, data, w, v)
        d = (5/8)**i
        after = d * 5/8
        torch.testing.assert_close(pred, (2-d)*x + (1-d)*r, rtol=2e-5, atol=2e-6)
        actual = torch.stack((loss, dw, dv, w.detach(), v.detach()))
        expected = x.new_tensor([3*d*d, -3*d, -3*d, 2-after, 1-after])
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
        if i == 0:
            print(name, "prediction[:4]", pred[:4].tolist())
            print(name, "step 1 loss/dw/dv/w/v", actual.tolist())
        if i == 1:
            print(name, "next_loss", loss.item())
    _, final_loss = objective(*data, w, v)
    torch.testing.assert_close(final_loss, x.new_tensor(3*after*after), rtol=2e-5, atol=2e-6)


def compare_training(n, device, compile_graph):
    x = torch.tensor([1., 2., -1., 0.], device=device).repeat(n//4)
    r = torch.tensor([0., 1., 2., 1.], device=device).repeat(n//4)
    data = x, r, 2*x + r
    methods = [("torch.add", make_objective(torch.add)), ("registered", make_objective(vector_add))]
    if compile_graph:
        methods += [("compiled."+name, torch.compile(fn, fullgraph=True)) for name, fn in methods]

    for name, objective in methods:
        check_training(name, objective, data)
        w, v = initial_parameters(x)
        for _ in range(4):
            train_step(objective, data, w, v)

    times = {name: [] for name, _ in methods}
    stream = torch.cuda.current_stream() if x.is_cuda else None
    print("train rounds 9 steps/round 4")
    for i in range(9):
        for name, objective in (methods if i % 2 == 0 else reversed(methods)):
            w, v = initial_parameters(x)
            if stream is not None:
                stream.synchronize()
            start = time.perf_counter()
            for _ in range(4):
                train_step(objective, data, w, v)
            if stream is not None:
                stream.synchronize()
            times[name].append((time.perf_counter()-start)*1e6/4)
    for name, samples in times.items():
        print(name, "train_wall_us/step min/median/max", min(samples), statistics.median(samples), max(samples))
    for prefix in (["", "compiled."] if compile_graph else [""]):
        native, registered = prefix+"torch.add", prefix+"registered"
        ratios = [a/b for a, b in zip(times[native], times[registered])]
        print(native+"/"+registered, "paired median", statistics.median(ratios))


def main(options):
    device = "cuda" if options.cuda else "cpu"
    print("torch", torch.__version__, "target", device, "n", options.n)
    if options.cuda:
        print("triton", triton.__version__, "CUDA build", torch.version.cuda,
              "capability", torch.cuda.get_device_capability())
    if options.train:
        compare_training(options.n, device, options.compile)
        return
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
        times = {name: timing(name, op, options.n) for name, op in implementations}
        print(RESULT + json.dumps({
            "device": torch.cuda.current_device(), "n": options.n,
            "capability": torch.cuda.get_device_capability(),
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "triton": triton.__version__, "device_us": times,
        }, allow_nan=False))


if __name__ == "__main__":
    main(args)
