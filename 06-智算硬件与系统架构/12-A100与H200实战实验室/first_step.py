"""双机教学检查，仅供获分配的两个八卡worker由torchrun调用。

不下载数据或模型。每个进程只训练一个标量权重，验证一次DDP平均与更新。
"""
import math
import os
from datetime import timedelta


def identity(env):
    world, local_world, node, local, rank = (
        int(env[key]) for key in
        ("WORLD_SIZE", "LOCAL_WORLD_SIZE", "VC_TASK_INDEX", "LOCAL_RANK", "RANK")
    )
    if (world, local_world) != (16, 8):
        raise ValueError("需要2个worker，每个worker启动8个进程")
    if node not in (0, 1) or not 0 <= local < local_world or rank != node * local_world + local:
        raise ValueError("当前进程编号与固定双机启动约定不符")
    return rank, local


def check_rows(rows):
    if len(rows) != 16 or {r for r, _, _ in rows} != set(range(16)):
        raise ValueError("没有收齐0到15号进程")
    for rank, grad, weight in rows:
        if not (math.isclose(grad, 8.5, rel_tol=0, abs_tol=1e-6)
                and math.isclose(weight, 1.915, rel_tol=0, abs_tol=1e-6)):
            raise ValueError(f"第{rank}号进程的梯度或更新结果异常")


def main():
    rank, local = identity(os.environ)
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel

    if torch.cuda.device_count() != 8:
        raise RuntimeError("这个练习要求每个worker中的进程都能看到8张卡")
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    print(f"rank={rank} local_rank={local} 准备初始化", flush=True)
    dist.init_process_group("nccl", init_method="env://", timeout=timedelta(seconds=120))
    try:
        print(f"rank={rank} 进程组初始化返回", flush=True)
        layer = torch.nn.Linear(1, 1, bias=False, device=device, dtype=torch.float32)
        with torch.no_grad():
            layer.weight.fill_(2.0)
        model = DistributedDataParallel(layer, device_ids=[local])
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        optimizer.zero_grad(set_to_none=True)
        # 对于损失 w*x，本地对w的导数为x，默认DDP在反向时平均梯度。
        loss = model(torch.tensor([[rank + 1.0]], device=device, dtype=torch.float32)).sum()
        loss.backward()
        grad = layer.weight.grad.item()
        optimizer.step()
        weight = layer.weight.item()
        record = torch.tensor([rank, grad, weight], device=device, dtype=torch.float32)
        all_rows = [torch.empty_like(record) for _ in range(dist.get_world_size())]
        dist.all_gather(all_rows, record)
        check_rows([row.tolist() for row in all_rows])
        print(f"rank={rank} 梯度={grad:.3f} 参数={weight:.3f} 全组16份结果一致", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
