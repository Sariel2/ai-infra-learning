"""矩阵分块课。默认在CPU核对小例子，只有--live分支使用已分配的CUDA设备。"""
import argparse
import ctypes as ct
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import gpu_probe as probe

T = 16
CASES = {"corner": (5, 4, 35), "tail": (17, 19, 33),
         **{str(m): (m, 4096, 4096) for m in (1, 128, 192, 256, 512)}}
BACKENDS = ("direct", "tiled", "triton", "triton-bf16", "torch-bf16")


def cpu_inputs(m, k, n):
    return ([[i*k+j+1 for j in range(k)] for i in range(m)],
            [[i+j+1 for j in range(n)] for i in range(k)])


def dot(a, b):
    cols = list(zip(*b))
    return [[sum(x*y for x, y in zip(row, col)) for col in cols] for row in a]


def blocked(a, b, tile=T, skip_tail=False):
    """把一块输出的加载、乘加和写回分开。单线程顺序执行，不模拟硬件调度。"""
    m, k, n = len(a), len(b), len(b[0])
    c = [[None]*n for _ in range(m)]
    for r in range(0, m, tile):
        for s in range(0, n, tile):
            acc = [[0]*tile for _ in range(tile)]
            stop = k - k % tile if skip_tail else k
            for p in range(0, stop, tile):
                left = [[a[r+i][p+j] if r+i < m and p+j < k else 0
                         for j in range(tile)] for i in range(tile)]
                right = [[b[p+i][s+j] if p+i < k and s+j < n else 0
                          for j in range(tile)] for i in range(tile)]
                for y in range(tile):
                    for x in range(tile):
                        acc[y][x] += sum(left[y][j]*right[j][x] for j in range(tile))
            for i in range(min(tile, m-r)):
                for j in range(min(tile, n-s)):
                    c[r+i][s+j] = acc[i][j]
    return c


def corner_reference(case, use_bf16):
    from tensor_math import to_bf16
    a, b = cpu_inputs(*CASES[case])
    if use_bf16:
        return to_bf16(dot(to_bf16(a), to_bf16(b)))
    return dot(a, b)


def practice():
    print("CPU整数验算，不提供GPU计时。")
    for name in ("corner", "tail"):
        m, k, n = CASES[name]
        a, b = cpu_inputs(m, k, n)
        ref, got, bad = dot(a, b), blocked(a, b), blocked(a, b, skip_tail=True)
        if got != ref or bad == ref:
            raise ValueError("分块结果或预期反例不符")
        print(f"{name} M={m} K={k} N={n} 全部{m*n}项一致，"
              f"右下角={got[-1][-1]}，漏掉K尾块时={bad[-1][-1]}")


def cuda_launcher(torch, a, b, c, tiled, directory):
    nvcc = shutil.which("nvcc")
    if not nvcc:
        raise ValueError("当前测试环境没有nvcc，未运行CUDA C++内核")
    lib = Path(directory) / "projection.so"
    source = Path(__file__).resolve().with_suffix(".cu")
    arch = "sm_%d%d" % torch.cuda.get_device_capability(0)
    subprocess.run([nvcc, "-O3", "-lineinfo", "-arch=" + arch, "-shared", "-Xcompiler",
                    "-fPIC", str(source), "-o", str(lib)], check=True, timeout=180)
    launch = ct.CDLL(str(lib)).launch_projection
    ptr, num = ct.c_void_p, ct.c_int
    launch.argtypes = [num, ptr, ptr, ptr, num, num, num, ptr]
    launch.restype = num
    args = (int(tiled), a.data_ptr(), b.data_ptr(), c.data_ptr(),
            a.shape[0], a.shape[1], b.shape[1], torch.cuda.current_stream().cuda_stream)

    def run():
        if launch(*args):
            raise RuntimeError("内核发射失败")
    return run


def device_inputs(torch, case, dtype):
    m, k, n = CASES[case]
    if case in ("corner", "tail"):
        a, b = cpu_inputs(m, k, n)
        a = torch.tensor(a, dtype=dtype, device="cuda")
        b = torch.tensor(b, dtype=dtype, device="cuda")
    else:
        # 小整数使FP32参考点积中间值精确。每个进程固定同一随机种子。
        g = torch.Generator(device="cuda").manual_seed(41)
        def matrix(rows, cols):
            return torch.randint(-3, 4, (rows, cols), generator=g, device="cuda",
                                 dtype=torch.int32).to(dtype)
        a, b = matrix(m, k), matrix(k, n)
    return a, b


def live(backend, case, expected):
    import torch
    probe.check_device(torch.cuda, expected, os.environ.get("CUDA_VISIBLE_DEVICES"))
    if torch.version.cuda is None or sys.platform != "linux":
        raise ValueError("实机练习使用Linux CUDA环境")
    dtype = torch.bfloat16 if backend.endswith("bf16") else torch.float32
    # 独立实验进程，避免参考实现将BF16中间和提前舍入。
    if dtype == torch.bfloat16:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    with torch.inference_mode(), TemporaryDirectory(prefix="k10-") as directory:
        a, b = device_inputs(torch, case, dtype)
        ref = torch.mm(a.float(), b.float()).to(dtype)
        if case in ("corner", "tail"):
            exact = torch.tensor(corner_reference(case, dtype == torch.bfloat16),
                                 dtype=dtype, device="cuda")
            if not torch.equal(ref, exact):
                raise ValueError("参考输出与CPU结果不一致")
        c = torch.empty_like(ref)
        print(expected, "PyTorch", torch.__version__, "CUDA", torch.version.cuda,
              "计算能力", torch.cuda.get_device_capability(0), backend, dtype, CASES[case])
        if backend in ("direct", "tiled"):
            op = cuda_launcher(torch, a, b, c, backend == "tiled", directory)
        elif backend.startswith("triton"):
            import triton
            from projection_triton import prepare
            print("Triton", triton.__version__)
            op = prepare(a, b, c)
        else:
            def op():
                torch.mm(a, b, out=c)
        totals = probe.time_groups(torch.cuda, op, lambda: c.fill_(float("nan")),
                                   lambda: torch.equal(c, ref))
        times = probe.summary(totals)
        print("全量核对通过，右下角", c[-1, -1].item())
        print("每10次总耗时（毫秒）", *totals)
        print("单次平均最小、中位、最大（微秒）", *(round(t*1000, 3) for t in times))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--expect", choices=("A100", "H200"))
    parser.add_argument("--backend", choices=BACKENDS)
    parser.add_argument("--case", choices=CASES)
    args = parser.parse_args(argv)
    if not args.live:
        if args.expect or args.backend or args.case:
            parser.error("默认仅CPU练习，无需指定设备、实现或形状")
        practice()
    elif not (args.expect and args.backend and args.case):
        parser.error("实机模式需完整指定--live、--expect、--backend、--case")
    else:
        live(args.backend, args.case, args.expect)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, probe.ProbeError) as exc:
        sys.exit(str(exc))
    except (ImportError, RuntimeError, OSError, subprocess.SubprocessError):
        sys.exit("实验未完成，请核对环境、编译器、设备及本地错误。没有使用合成耗时替代。")
