"""K03单GPU实验。默认只演算虚构计时，不导入PyTorch。"""

import argparse
import math
import os
import re
import statistics
import sys


COPY_BYTES = 128 * 2**20
K = N = 4096
ROWS = (1, 128, 512)
WARMUPS, GROUPS, REPEATS = 5, 9, 10

# 每个数都是10次操作的总毫秒数。用几组不同的波动练习读表。
EXAMPLE = {
    "copy": [2.70, 2.40, 2.45, 2.60, 2.55, 2.50, 2.35, 2.50, 3.80],
    1:      [0.44, 0.38, 0.40, 0.41, 0.40, 0.39, 0.40, 0.37, 0.49],
    128:    [0.82, 0.79, 0.80, 0.81, 0.80, 0.78, 0.85, 0.76, 0.79],
    512:    [1.59, 1.57, 1.63, 1.61, 1.60, 1.57, 1.60, 1.56, 1.78],
}


class ProbeError(Exception):
    """只显示本实验编写的提示，不回显设备标识或驱动错误。"""


def summary(totals):
    if len(totals) != GROUPS or not all(math.isfinite(t) and t > 0 for t in totals):
        raise ProbeError("计时缺失或无效，不能计算速率。")
    samples = [t / REPEATS for t in totals]
    return min(samples), statistics.median(samples), max(samples)


def copy_gbs(size, ms):
    return 2 * size / (ms / 1000) / 1e9


def mm_tflops(m, k, n, ms):
    return 2 * m * k * n / (ms / 1000) / 1e12


def report(data):
    stats = {task: summary(data[task]) for task in ("copy", *ROWS)}
    print(f"每组{REPEATS}次，共{GROUPS}组。用每组的单次平均时间做统计。")
    print("复制各组总毫秒", " ".join(f"{t:.4f}" for t in data["copy"]))
    print("任务 | 最小、中位、最大（毫秒） | 按中位时间计算")
    for task, (low, mid, high) in stats.items():
        if task == "copy":
            label = f"卡内复制{COPY_BYTES // 2**20}MiB"
            rate = f"{copy_gbs(COPY_BYTES, mid):.2f} GB/s"
        else:
            label = f"BF16 [{task},{K}]×[{K},{N}]"
            rate = f"{mm_tflops(task, K, N, mid):.2f} TFLOPS"
        print(f"{label} | {low:.5f} {mid:.5f} {high:.5f} | {rate}")


def check_device(cuda, expected, visible):
    if visible is not None and (not visible.strip() or "," in visible or
                                visible.strip().upper().startswith("MIG-")):
        raise ProbeError("设备列表为空、含多项或指向MIG。请核对测试作业的整卡分配。")
    if not cuda.is_available() or cuda.device_count() != 1:
        raise ProbeError("要求CUDA恰好可见1张已分配的测试卡。未开始实验。")
    name = cuda.get_device_name(0).upper()
    if "MIG" in name or not re.search(r"\b" + expected + r"\b", name):
        raise ProbeError("设备为MIG实例或型号与预期不符。未开始实验。")
    if cuda.get_device_capability(0)[0] < 8 or not cuda.is_bf16_supported():
        raise ProbeError("当前环境不满足本实验的BF16要求。未开始实验。")


def time_groups(cuda, operation, reset, correct):
    """当前流上反复记录同一对事件，清空输出和检查结果都放在计时外。"""
    start = cuda.Event(enable_timing=True)
    end = cuda.Event(enable_timing=True)
    reset()
    start.record()
    for _ in range(WARMUPS):
        operation()
    end.record()
    end.synchronize()
    if not correct():
        raise ProbeError("预热结果与预期不符，停止计时。")
    totals = []
    for _ in range(GROUPS):
        reset()
        start.record()
        for _ in range(REPEATS):
            operation()
        end.record()
        end.synchronize()
        totals.append(start.elapsed_time(end))
        if not correct():
            raise ProbeError("本组最后一次输出与预期不符，不报告速率。")
    return totals


def bench_copy(torch):
    # int32每项4字节。不同下标的值不同，便于核对完整复制。
    source = torch.arange(COPY_BYTES // 4, dtype=torch.int32, device="cuda:0")
    target = torch.empty_like(source)
    return time_groups(torch.cuda, lambda: target.copy_(source),
                       lambda: target.fill_(-1), lambda: torch.equal(source, target))


def bench_mm(torch, m):
    # A每行取同一符号，B每列取同一符号，点积可直接算出±K。
    def signs(size):
        values = torch.arange(size, device="cuda:0", dtype=torch.int32)
        return (1 - 2 * (values % 2)).to(torch.bfloat16)

    rows, cols = signs(m)[:, None], signs(N)[None, :]
    left = rows.expand(m, K).contiguous()
    right = cols.expand(K, N).contiguous()
    expected = (rows * cols) * K
    target = torch.empty_like(expected)
    return time_groups(torch.cuda, lambda: torch.mm(left, right, out=target),
                       lambda: target.zero_(), lambda: torch.equal(target, expected))


def live(expected):
    import torch

    check_device(torch.cuda, expected, os.environ.get("CUDA_VISIBLE_DEVICES"))
    print(f"单GPU实测 {expected}，PyTorch {torch.__version__}，"
          f"PyTorch编译时CUDA {torch.version.cuda}。每项先预热{WARMUPS}次。")
    with torch.inference_mode():
        results = {"copy": bench_copy(torch)}
        for m in ROWS:
            results[m] = bench_mm(torch, m)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--live", action="store_true",
                        help="确认已获单张完整测试卡，运行本机GPU实验")
    parser.add_argument("--expect", choices=["A100", "H200"], type=str.upper,
                        help="与--live同时给出，核对目标型号")
    args = parser.parse_args(argv)
    if args.live != bool(args.expect):
        parser.error("真机实验需要同时给出--live和--expect A100或--expect H200。")
    try:
        if args.live:
            measured = live(args.expect)
            report(measured)
            print("预热及每组最后一次输出均通过逐元素核对。")
        else:
            print("教学样本，全部计时均为虚构。没有运行GPU或验证GPU输出。")
            report(EXAMPLE)
    except ProbeError as error:
        print(error, file=sys.stderr)
        return 1
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError):
        print("实验未完成。请核对现有PyTorch、CUDA、BF16支持和设备可用空间。"
              "没有用教学样本代替实测。", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
