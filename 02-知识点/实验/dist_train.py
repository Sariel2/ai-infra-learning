"""K13。默认用标准库推演64条合成样本。--cpu使用本机Gloo，--live才使用GPU。"""
import argparse
from contextlib import nullcontext
from copy import deepcopy
from datetime import timedelta
import math
import os
import sys
from time import perf_counter

BATCH = 64
WORKERS = (1, 2, 4, 8)
LR, MOMENTUM = 0.1, 0.5
WARMUP, STEPS = 5, 20


def accumulation(workers, micro):
    if workers not in WORKERS or micro < 1 or BATCH % (workers * micro):
        raise ValueError("进程数取1/2/4/8，进程数乘以微批大小须整除64。")
    return BATCH // (workers * micro)


def partitions(workers):
    accumulation(workers, 1)
    return [list(range(rank, BATCH, workers)) for rank in range(workers)]


def verify_ids(rows):
    numbers = [i for row in rows for i in row]
    if sorted(numbers) != list(range(BATCH)):
        raise ValueError("全局样本编号缺失或重复。")
    if rows != partitions(len(rows)):
        raise ValueError("与本课规定的按进程编号交错取样不一致。")


def offline_step(workers, micro, weight, velocity):
    """独立于PyTorch的分片、前向、链式求导、微批累积和带动量更新。"""
    count = accumulation(workers, micro)
    rows = partitions(workers)
    verify_ids(rows)
    gradients, losses = [], []
    for ids in rows:
        gradient = loss = 0.0
        for start in range(0, len(ids), micro):
            for i in ids[start:start + micro]:
                x = 1 + i % 4
                error = weight * x - 2 * x
                loss += error ** 2 / (2 * micro * count)
                gradient += error * x / (micro * count)
        gradients.append(gradient)
        losses.append(loss)
    gradient = sum(gradients) / workers
    velocity = MOMENTUM * velocity + gradient
    return sum(losses) / workers, gradient, velocity, weight - LR * velocity


def expected(workers, micro):
    first = offline_step(workers, micro, 1.0, 0.0)
    second = offline_step(workers, micro, first[3], first[2])
    weights_only = offline_step(workers, micro, first[3], 0.0)
    return first, second, second, weights_only


def report(workers, micro, rows):
    print(f"进程={workers} 每进程样本={BATCH // workers} 微批={micro} "
          f"累积={accumulation(workers, micro)} 全局={BATCH}")
    for label, (loss, gradient, velocity, weight) in zip(
            ("第1步", "连续第2步", "恢复第2步", "仅权重第2步"), rows):
        print(f"{label} 损失={loss:g} 梯度={gradient:g} 动量={velocity:g} 权重={weight:g}")


def local_rank(env, workers, rank_arg, live):
    """单节点静态启动，进程数必须与实验请求相符。"""
    try:
        rank = int(env["LOCAL_RANK"])
        valid = (workers in WORKERS and rank_arg in (None, rank)
                 and 0 <= rank < workers and int(env["RANK"]) == rank
                 and int(env["WORLD_SIZE"]) == int(env["LOCAL_WORLD_SIZE"]) == workers
                 and int(env.get("GROUP_RANK", 0)) == 0
                 and env["MASTER_ADDR"] == "127.0.0.1"
                 and 1 <= int(env["MASTER_PORT"]) <= 65535)
    except (ValueError, KeyError):
        valid = False
    if not valid:
        raise ValueError("请用单机torchrun启动，检查本机回环地址、进程数和rank。")
    if live and "CUDA_VISIBLE_DEVICES" in env:
        ids = [s.strip() for s in env["CUDA_VISIBLE_DEVICES"].split(",")]
        if (len(ids) != workers or len(set(ids)) != workers
                or any(not s or s == "-1" or "MIG" in s.upper() for s in ids)):
            raise ValueError("请核对本次作业的整卡数量和可见设备。")
    return rank


def collect(torch, dist, value, workers):
    output = [torch.empty_like(value) for _ in range(workers)]
    dist.all_gather(output, value)
    return [item.tolist() for item in output]


def backward(ddp, optimizer, batches):
    optimizer.zero_grad(set_to_none=True)
    loss = 0
    for i, (x, y) in enumerate(batches):
        context = nullcontext() if i == len(batches) - 1 else ddp.no_sync()
        with context:
            part = 0.5 * (ddp(x) - y).square().mean() / len(batches)
            part.backward()
            loss = loss + part.detach()
    return loss


def verify_steps(torch, dist, device, workers, micro, ids):
    linear = torch.nn.Linear(1, 1, bias=False).to(device=device, dtype=torch.float64)
    with torch.no_grad():
        linear.weight.fill_(1.0)
    ddp = torch.nn.parallel.DistributedDataParallel(
        linear, device_ids=[device.index] if device.type == "cuda" else None)
    optimizer = torch.optim.SGD(ddp.parameters(), lr=LR, momentum=MOMENTUM)
    x = (ids % 4 + 1).double().reshape(-1, 1)
    batches = [(z, z * 2) for z in x.split(micro)]

    def step():
        loss = backward(ddp, optimizer, batches)
        param = linear.weight
        grad = param.grad.detach().clone()
        optimizer.step()
        velocity = optimizer.state[param]["momentum_buffer"]
        # 仅额外汇总损失。默认DDP的梯度已经按进程平均。
        dist.all_reduce(loss)
        return torch.stack((loss / workers, grad.squeeze(),
                            velocity.squeeze(), param.detach().squeeze()))

    first = step()
    snapshot = deepcopy((linear.state_dict(), optimizer.state_dict()))
    second = step()
    linear.load_state_dict(snapshot[0])
    optimizer.load_state_dict(snapshot[1])
    resumed = step()
    linear.load_state_dict(snapshot[0])
    optimizer = torch.optim.SGD(ddp.parameters(), lr=LR, momentum=MOMENTUM)
    missing = step()
    results = collect(torch, dist, torch.stack((first, second, resumed, missing)), workers)
    reference = expected(workers, micro)
    for rank, records in enumerate(results):
        for name, obs, ref in zip(("第一步", "连续", "完整恢复", "仅权重"), records, reference):
            if any(not math.isclose(v, w, rel_tol=0, abs_tol=1e-9) for v, w in zip(obs, ref)):
                raise ValueError(f"进程{rank}在{name}时与手算结果不符。")
    return results[0]


def measure(torch, dist, device, workers, micro, ids):
    """一个独立FP32小网络，仅比较本机同环境稳态训练步骤，数据已在计算设备上。"""
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    torch.manual_seed(13)
    block = torch.nn.Sequential(torch.nn.Linear(512, 1024), torch.nn.ReLU(),
                                torch.nn.Linear(1024, 64)).to(device=device, dtype=torch.float32)
    ddp = torch.nn.parallel.DistributedDataParallel(
        block, device_ids=[device.index] if device.type == "cuda" else None)
    optimizer = torch.optim.SGD(ddp.parameters(), lr=0.01, momentum=0.5)
    x = (ids.float()[:, None] + torch.arange(512, device=device)[None, :]).remainder(31) / 31
    batches = [(z, z[:, :64]) for z in x.split(micro)]

    def train():
        value = backward(ddp, optimizer, batches)
        optimizer.step()
        return value

    for _ in range(WARMUP):
        train()
    sync()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    dist.barrier()
    sync()
    start = perf_counter()
    for _ in range(STEPS):
        last = train()
    sync()
    elapsed = perf_counter() - start
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    obs = torch.tensor([elapsed, float(last), peak], device=device, dtype=torch.float64)
    rows = collect(torch, dist, obs, workers)
    if any(r[0] <= 0 or not all(math.isfinite(v) for v in r) for r in rows):
        raise ValueError("有进程耗时或最终损失无效，请先排查。")
    wall = max(r[0] for r in rows)
    loss = sum(r[1] for r in rows) / workers
    peak = max(r[2] for r in rows) / 2**20
    return wall, loss, peak


def distributed(args):
    rank = local_rank(os.environ, args.workers, args.local_rank, args.live)
    try:
        import torch
        import torch.distributed as dist
    except ImportError:
        raise ValueError("需要已有可用的PyTorch分布式环境。") from None
    if not dist.is_available():
        raise ValueError("当前PyTorch没有分布式组件。")
    if args.live:
        from collective_probe import check_devices
        if not dist.is_nccl_available():
            raise ValueError("当前环境不支持NCCL。")
        check_devices(torch.cuda, args.workers, args.expect)
        torch.cuda.set_device(rank)
        backend, device = "nccl", torch.device("cuda", rank)
    else:
        if not dist.is_gloo_available():
            raise ValueError("当前环境不支持Gloo。")
        backend, device = "gloo", torch.device("cpu")
        torch.set_num_threads(1)
    dist.init_process_group(backend=backend, init_method="env://", timeout=timedelta(seconds=90))
    try:
        sampler = torch.utils.data.distributed.DistributedSampler(
            range(BATCH), num_replicas=args.workers, rank=rank, shuffle=False)
        ids = torch.tensor(list(sampler), device=device, dtype=torch.long)
        verify_ids(collect(torch, dist, ids, args.workers))
        results = verify_steps(torch, dist, device, args.workers, args.micro, ids)
        if rank == 0:
            print(f"单机DDP {args.expect or 'CPU'} PyTorch={torch.__version__} 后端={backend} "
                  "64个编号与所有进程四组数值校验通过")
            report(args.workers, args.micro, results)
        if args.measure:
            seconds, loss, peak = measure(torch, dist, device, args.workers, args.micro, ids)
            if rank == 0:
                print(f"独立小网络 预热={WARMUP} 计时步数={STEPS} 最慢进程秒数={seconds:.6f} "
                      f"样本每秒={BATCH * STEPS / seconds:.2f} 最后一步更新前损失={loss:.8f}")
                if args.live:
                    print(f"各进程张量分配峰值中的最大值={peak:.2f}MiB")
    finally:
        dist.destroy_process_group()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--cpu", action="store_true", help="单机torchrun CPU与Gloo")
    group.add_argument("--live", action="store_true", help="仅限独占测试作业，单机torchrun与NCCL")
    parser.add_argument("--expect", choices=("A100", "H200"), help="仅实机指定设备型号")
    parser.add_argument("--workers", type=int, choices=WORKERS, help="本次进程数，GPU每卡一个")
    parser.add_argument("--micro", type=int, default=4, help="每个微批的样本数，默认4")
    parser.add_argument("--measure", action="store_true", help="另计一个FP32小网络的更新耗时")
    parser.add_argument("--local-rank", "--local_rank", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.live != bool(args.expect):
        parser.error("--live与--expect必须同时使用。")
    if args.live or args.cpu:
        if not args.workers:
            parser.error("单机torchrun还需显式指定--workers。")
        accumulation(args.workers, args.micro)
        return distributed(args)
    if args.measure or args.local_rank is not None:
        parser.error("请先选择--cpu或--live。")
    workers = (args.workers,) if args.workers else WORKERS
    for n in workers:
        accumulation(n, args.micro)
    print("合成推演 · 未调用PyTorch、GPU或集合通信")
    for n in workers:
        report(n, args.micro, expected(n, args.micro))


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        sys.exit(f"未通过。{exc}")
    except (RuntimeError, OSError):
        sys.exit("未通过。请按首个报错进程检查环境、后端与可见设备。")
