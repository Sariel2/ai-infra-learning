"""K09单机AllReduce练习。默认只生成教学样本，--live才导入PyTorch。"""
import argparse
from datetime import timedelta
import os
import re
import sys
from time import perf_counter_ns


GROUPS = (2, 4, 8)
SIZES = {"8KiB": 8192, "1MiB": 2**20, "64MiB": 64 * 2**20}
WARMUP, ROUNDS = 5, 20


def expected_sum(n):
    return n * (n + 1) // 2


def paper_sum(n):
    """每个进程只画出四个位置，用Python逐列相加。"""
    rows = [[rank + 1] * 4 for rank in range(n)]
    output = [sum(column) for column in zip(*rows)]
    if output != [expected_sum(n)] * 4:
        raise ValueError("合成示例的逐列求和有误。")
    return output[0]


def sample(n, label):
    """构造每轮各进程的虚构耗时，轮流让一个进程最慢。单位为纳秒。"""
    base_us = {
        2: {"8KiB": 8, "1MiB": 32, "64MiB": 1024},
        4: {"8KiB": 12, "1MiB": 48, "64MiB": 1536},
        8: {"8KiB": 20, "1MiB": 64, "64MiB": 2048},
    }[n][label]
    warm = [400, 300, 200, 150, 125]
    recorded = [100, 90, 88, 110, 104, 103, 99, 125, 90, 105,
                100, 98, 100, 101, 99, 92, 95, 97, 150, 100]
    result = []
    for i, pct in enumerate(warm + recorded):
        slow = base_us * 1000 * pct // 100
        result.append(max(slow if rank == i % n else slow * 9 // 10 for rank in range(n)))
    return result


def stats(n, size, times):
    """先丢弃预热轮次，再用最近秩法取分位数。字节/纳秒等于十进制GB/s。"""
    if n not in GROUPS or size <= 0 or len(times) != WARMUP + ROUNDS:
        raise ValueError("检查进程数、消息字节数和采样轮数。")
    if any(type(t) is not int or t <= 0 for t in times):
        raise ValueError("每轮耗时必须为正整数纳秒。")
    ordered = sorted(times[WARMUP:])
    p50 = ordered[(ROUNDS * 50 + 99) // 100 - 1]
    p95 = ordered[(ROUNDS * 95 + 99) // 100 - 1]
    algbw = size / p50
    busbw = algbw * 2 * (n - 1) / n
    return p50 / 1000, p95 / 1000, ordered[-1] / 1000, algbw, busbw


def launch_rank(env, cards, local_rank=None):
    """只接受本机静态torchrun。可见性和进程参数不能代替作业分配记录。"""
    if cards not in GROUPS or env.get("MASTER_ADDR") != "127.0.0.1":
        raise ValueError("只支持本机torchrun，使用127.0.0.1和2、4或8张独占测试卡。")
    try:
        port = int(env["MASTER_PORT"])
        rank = int(env["LOCAL_RANK"])
        valid = (1 <= port <= 65535 and 0 <= rank < cards
                 and int(env["RANK"]) == rank
                 and int(env["WORLD_SIZE"]) == int(env["LOCAL_WORLD_SIZE"]) == cards
                 and int(env.get("GROUP_RANK", "0")) == 0
                 and local_rank in (None, rank))
    except (KeyError, ValueError):
        valid = False
    if not valid:
        raise ValueError("检查torchrun进程环境。只允许单机，每个可见设备对应一个进程。")
    visible = env.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        tokens = [t.strip() for t in visible.split(",")]
        if (len(set(tokens)) != cards or len(tokens) != cards
                or any(not t or t == "-1" or "MIG" in t.upper() for t in tokens)):
            raise ValueError("可见设备与整卡实验不符。请核对作业分配，保留原设备映射。")
    return rank


def check_devices(cuda, cards, expected):
    if not cuda.is_available() or cuda.device_count() != cards:
        raise ValueError("CUDA实际可见设备数应恰好等于--cards，请核对隔离环境。")
    for index in range(cards):
        name = cuda.get_device_name(index).upper()
        if "MIG" in name or not re.search(r"\b" + re.escape(expected) + r"\b", name):
            raise ValueError("可见设备型号或实例类型不符，停止实验。")


def measure(torch, dist, n, rank, size):
    """每轮只测一次SUM。最后用一次MAX汇总各轮耗时和校验标志。"""
    device = torch.device("cuda", rank)
    buf = torch.empty(size // 4, dtype=torch.float32, device=device)
    times = []
    failed = False
    for _ in range(WARMUP + ROUNDS):
        buf.fill_(rank + 1)
        torch.cuda.synchronize(rank)
        dist.barrier(device_ids=[rank])
        torch.cuda.synchronize(rank)
        start = perf_counter_ns()
        dist.all_reduce(buf, op=dist.ReduceOp.SUM)
        torch.cuda.synchronize(rank)
        times.append(perf_counter_ns() - start)
        # 每轮都检查全部元素。等所有进程汇总后再报错，避免只有一方提前退出。
        if buf.ne(expected_sum(n)).any().item():
            failed = True
    packet = torch.tensor([int(failed)] + times, dtype=torch.int64, device=device)
    dist.all_reduce(packet, op=dist.ReduceOp.MAX)
    error, *slowest = packet.tolist()
    if error:
        raise ValueError("至少一个进程的求和结果有误，整次实验不输出性能结果。")
    return slowest


def run_live(cards, expected, local_rank):
    rank = launch_rank(os.environ, cards, local_rank)
    try:
        import torch
        import torch.distributed as dist
    except ImportError:
        raise ValueError("当前环境缺少可用的PyTorch分布式组件。") from None
    if not dist.is_available() or not dist.is_nccl_available():
        raise ValueError("当前PyTorch环境没有可用的NCCL后端。")
    check_devices(torch.cuda, cards, expected)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method="env://", timeout=timedelta(seconds=90))
    try:
        runs = [(cards, label, measure(torch, dist, cards, rank, size))
                for label, size in SIZES.items()]
    finally:
        dist.destroy_process_group()
    return runs if rank == 0 else []


def report(runs, expected, samples):
    if expected:
        print(f"单机实测 {expected} · PyTorch NCCL · 所有进程每轮逐元素求和校验通过")
    else:
        print("合成示例 · 未调用GPU或NCCL · 用Python校验四个位置，耗时为虚构数据")
    print(f"FP32，每个进程一份消息。每档预热{WARMUP}轮，统计{ROUNDS}轮，取每轮最慢进程。")
    print("卡数 消息 求和 p50(μs) p95(μs) max(μs) algbw(GB/s) busbw(GB/s)")
    for n, label, times in runs:
        values = stats(n, SIZES[label], times)
        total = expected_sum(n) if expected else paper_sum(n)
        print(n, label, total, *(f"{x:.3f}" for x in values))
        if samples:
            print("  预热(ns)", *times[:WARMUP])
            print("  计时(ns)", *times[WARMUP:])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--live", action="store_true", help="只在已获分配的独占测试环境使用")
    parser.add_argument("--cards", type=int, choices=GROUPS, help="本次参与的整卡数")
    parser.add_argument("--expect", choices=("A100", "H200"), help="实测时指定本机型号")
    parser.add_argument("--samples", action="store_true", help="另显逐轮纳秒值")
    parser.add_argument("--local-rank", "--local_rank", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.live:
        if not args.cards or not args.expect:
            parser.error("--live还需要显式指定--cards和--expect。")
        runs = run_live(args.cards, args.expect, args.local_rank)
    else:
        if args.expect or args.local_rank is not None:
            parser.error("默认是合成示例，不需要指定机型或进程编号。")
        groups = (args.cards,) if args.cards else GROUPS
        runs = [(n, label, sample(n, label)) for n in groups for label in SIZES]
    if runs:
        report(runs, args.expect, args.samples)


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        sys.exit(f"未通过。{exc}")
    except (RuntimeError, OSError):
        sys.exit("未通过。检查作业分配、运行环境、各进程状态和本机NCCL日志。")
