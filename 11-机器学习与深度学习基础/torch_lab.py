"""对照手算、PyTorch自动求导和DDP。单进程默认CPU，仅处理合成样本。"""
import argparse
from datetime import timedelta
import os

BATCH = 64


def partition(world, rank, skew):
    """每条样本有自己的编号。可按输入排序，检验本地梯度不等时的归约。"""
    if world not in (1, 2, 4, 8, 16) or rank not in range(world):
        raise ValueError("进程数应为1、2、4、8或16，进程编号从0开始")
    ids = list(range(BATCH))
    if skew:
        ids.sort(key=lambda i: (1, 2, 2, 3)[i % 4])
    size = BATCH // world
    return ids[rank * size:(rank + 1) * size]


def reference(step):
    """以更新前的步数为下标，返回权重、偏置、全局损失及两个梯度。"""
    dw, db = -2 * 0.75 ** step, -4 * 0.5 ** step
    return [2 + dw, 4 + db, dw ** 2 / 4 + db ** 2 / 2, dw / 2, db]


def train(use_cuda, skew, steps):
    import torch
    from torch import nn
    from torch import distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    ids = partition(world, rank, skew)
    device = torch.device("cpu")
    if use_cuda:
        index = int(os.environ["LOCAL_RANK"]) if world > 1 else 0
        if not torch.cuda.is_available() or index not in range(torch.cuda.device_count()):
            raise RuntimeError("请核对分配给当前进程的可见设备和本机进程编号")
        torch.cuda.set_device(index)
        device = torch.device("cuda", index)
    if world > 1:
        dist.init_process_group("nccl" if use_cuda else "gloo", timeout=timedelta(minutes=3))
    try:
        # 全局样本按编号切分。模型和目标都保留列维度，避免无意的广播。
        sample_ids = torch.tensor(ids, device=device)
        n = torch.tensor([1., 2., 2., 3.], device=device)[sample_ids % 4].view(-1, 1)
        x, y = n - 2, 2 * n
        base = nn.Linear(1, 1).to(device)
        with torch.no_grad():
            base.weight.zero_()
            base.bias.zero_()
        model = base
        if world > 1:
            model = DDP(base, device_ids=[device.index] if use_cuda else None)
            parts = [torch.empty_like(sample_ids) for _ in range(world)]
            dist.all_gather(parts, sample_ids)
            if sorted(torch.cat(parts).tolist()) != list(range(BATCH)):
                raise ValueError("合并后的样本编号有重复或遗漏")
        opt = torch.optim.SGD(model.parameters(), lr=0.5)
        if rank == 0:
            print(f"world={world} local_batch={len(ids)} skew={skew}")
            print("step w b loss grad_w grad_b  (更新前)")
        # 最后一行只检查最终状态和梯度，不再更新。
        for step in range(steps + 1):
            opt.zero_grad(set_to_none=True)
            prediction = model(x)
            if prediction.shape != y.shape:
                raise ValueError("预测与目标的形状必须完全一致")
            loss = (prediction - y).square().mean() / 2
            loss.backward()
            metric = loss.detach().clone()
            if world > 1:
                # DDP已归约梯度，下面只为报告损失。这里各进程样本数相等。
                dist.all_reduce(metric)
                metric.div_(world)
            state = torch.cat([a.detach().reshape(1) for a in (
                base.weight, base.bias, metric, base.weight.grad, base.bias.grad
            )]).cpu()
            torch.testing.assert_close(
                state, torch.tensor(reference(step)), rtol=1e-5, atol=2e-6
            )
            if rank == 0:
                print(step, *(f"{v:.8g}" for v in state.tolist()))
            if step < steps:
                opt.step()
    finally:
        if world > 1:
            dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true", help="显式在已分配的GPU上运行")
    parser.add_argument("--skew", action="store_true", help="按批块数排序后再分配")
    parser.add_argument("--steps", type=int, default=12, help="更新次数，1至32")
    parser.add_argument("--local-rank", "--local_rank", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 1 <= args.steps <= 32:
        parser.error("--steps 取1至32")
    train(args.cuda, args.skew, args.steps)


if __name__ == "__main__":
    main()
