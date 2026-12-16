"""K13 分片对照。无参数只做数学推演。--cpu 或 --gpu 必须由单机 torchrun 启动。"""
import argparse
from datetime import timedelta
import math
import os

BATCH = 64
WIDTH = 8
RANKS = (1, 2, 4, 8)
METHODS = ("ddp", "zro", "zero1", "zero2", "zero3", "fsdp", "keep")
TARGETS = (2., .5)
LR = .1
EPS = 1e-8
TOL = 2e-5


def expected():
    """两层权重都为 aI，每个对角坐标每步收到8条，除数为64。"""
    a, m, v = 1., 0., 0.
    rows = []
    for step, y in enumerate(TARGETS, 1):
        e = a*a - y
        loss, g = 3.75*e*e, 7.5/WIDTH*e*a
        m, v = .9*m + .1*g, .999*v + .001*g*g
        a -= LR*(m/(1-.9**step))/(math.sqrt(v/(1-.999**step))+EPS)
        rows.append((loss, g, a))
    return rows


def owner_states(n, params):
    """按整张参数张量贪心分配优化器，返回各进程拥有的参数元素数。"""
    if n not in RANKS or any(type(x) is not int or x < 1 for x in params):
        raise ValueError("请检查分片数和参数张量形状")
    owned = [0] * n
    for size in sorted(params, reverse=True):
        i = min(range(n), key=owned.__getitem__)
        owned[i] += size
    return owned


def budget(n, count=7_000_000_000):
    """沿用课程16字节假设，返回常驻四项合计的GiB。不模拟实际运行峰值。"""
    if n not in RANKS or type(count) is not int or count <= 0 or count % n:
        raise ValueError("只计算能均分的正整数参数量")
    return [count * b / 2**30 for b in (16, 4+12/n, 2+14/n, 16/n)]


def batch(rank, n):
    if n not in RANKS or rank not in range(n):
        raise ValueError("进程编号超出范围")
    return list(range(rank, BATCH, n))


def check_rows(rows, step):
    ref_loss, _, ref_a = expected()[step-1]
    # 每行存本地损失、首个对角元素、两张矩阵相对参考矩阵的最大绝对误差。
    if not rows or not all(len(row) == 3 and all(math.isfinite(v) for v in row) for row in rows):
        raise ValueError("检查每个进程的数值和形状")
    loss = sum(row[0] for row in rows)/len(rows)
    err = max(max(abs(row[1]-ref_a), abs(row[2])) for row in rows)
    if abs(loss-ref_loss) > TOL or err > TOL:
        raise ValueError(f"第{step}步不一致，损失={loss:.8f}，参数最大误差={err:.3g}")
    return loss, err


def check_gradients(errors):
    if not errors or any(not math.isfinite(e) or e < 0 or e > TOL for e in errors):
        raise ValueError(f"更新前梯度有误，请查平均分母和归约 {errors}")
    return max(errors)


def full_gradients(model, mode):
    """必须在反向完成后、执行更新前由全部进程按相同顺序调用。"""
    if mode.startswith("zero"):
        from deepspeed.utils import safe_get_full_grad
        return [safe_get_full_grad(p) for p in model.parameters()]
    if mode in ("fsdp", "keep"):
        return [p.grad.full_tensor() for p in model.parameters()]
    return [p.grad for p in model.parameters()]


def config(stage, n):
    if stage not in (1, 2, 3) or n not in RANKS:
        raise ValueError("不支持此阶段或进程数")
    zero = dict(stage=stage, overlap_comm=False, reduce_bucket_size=65536,
                allgather_bucket_size=65536, contiguous_gradients=True)
    if stage == 3:
        zero.update(stage3_param_persistence_threshold=0, stage3_prefetch_bucket_size=1024)
    return dict(train_batch_size=BATCH, train_micro_batch_size_per_gpu=BATCH//n,
                gradient_accumulation_steps=1, gradient_clipping=0., zero_optimization=zero,
                fp16=dict(enabled=False), bf16=dict(enabled=False))


def launch_rank(args, env):
    n = args.ranks
    rank = int(env.get("RANK", -1))
    if n not in RANKS or int(env.get("WORLD_SIZE", -1)) != n or int(env.get("LOCAL_WORLD_SIZE", -1)) != n:
        raise ValueError("请用单机torchrun，--ranks须与本机进程数一致")
    if rank not in range(n) or rank != int(env.get("LOCAL_RANK", -1)):
        raise ValueError("本课仅用一台机器，检查RANK与LOCAL_RANK")
    if args.cpu and args.mode not in ("ddp", "zro"):
        raise ValueError("CPU对照只支持ddp和zro")
    return rank


def full_weights(model, mode):
    """只供两张8×8小权重验收。所有进程一起执行，不能只在rank 0收集。"""
    if mode == "zero3":
        from deepspeed import zero
        params = list(model.parameters())
        with zero.GatheredParameters(params, modifier_rank=None):
            return [p.detach().clone() for p in params]
    if mode in ("fsdp", "keep"):
        return [p.detach().full_tensor() for p in model.parameters()]
    return [p.detach() for p in model.parameters()]


def run(args):
    n, mode = args.ranks, args.mode
    rank = launch_rank(args, os.environ)
    import torch
    import torch.distributed as dist
    from torch import nn
    if args.gpu:
        if not torch.cuda.is_available() or torch.cuda.device_count() != n:
            raise ValueError("需要每进程都能看到本作业分配的全部设备，数量应与进程数一致")
        if not all(args.gpu in torch.cuda.get_device_name(i).upper() for i in range(n)):
            raise ValueError("当前可见设备与指定型号不符")
        torch.cuda.set_device(rank)
        torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cpu" if args.cpu else f"cuda:{rank}")
    torch.set_num_threads(1)
    dist.init_process_group("gloo" if args.cpu else "nccl", timeout=timedelta(seconds=120))
    try:
        def collect(t):
            out = [torch.empty_like(t) for _ in range(n)]
            dist.all_gather(out, t)
            return torch.stack(out).cpu().tolist()

        ids = torch.tensor(batch(rank, n), device=dev)
        if collect(ids) != [batch(i, n) for i in range(n)]:
            raise ValueError("样本分配错误")
        eye = torch.eye(WIDTH, device=dev)
        x = eye[torch.div(ids, WIDTH, rounding_mode="floor")] * ((ids % 4)+1).float()[:, None]
        model = nn.Sequential(*(nn.Linear(WIDTH, WIDTH, bias=False) for _ in range(2))).to(dev)
        with torch.no_grad():
            for p in model.parameters():
                p.copy_(eye)
        kw = dict(lr=LR, betas=(.9, .999), eps=EPS, weight_decay=0.)
        ds = mode.startswith("zero")
        if mode in ("ddp", "zro"):
            net = nn.parallel.DistributedDataParallel(model, device_ids=None if args.cpu else [rank])
            if mode == "zro":
                from torch.distributed.optim import ZeroRedundancyOptimizer
                opt = ZeroRedundancyOptimizer(net.parameters(), optimizer_class=torch.optim.AdamW, **kw)
            else:
                opt = torch.optim.AdamW(net.parameters(), **kw)
        elif ds:
            import deepspeed
            opt = torch.optim.AdamW(model.parameters(), **kw)
            net, opt, _, _ = deepspeed.initialize(model=model, optimizer=opt, dist_init_required=False,
                                                   config=config(int(mode[-1]), n))
            if rank == 0:
                print("DeepSpeed", deepspeed.__version__)
        else:
            from torch.distributed.fsdp import fully_shard
            for layer in model:
                fully_shard(layer, reshard_after_forward=mode == "fsdp")
            fully_shard(model)
            net = model
            opt = torch.optim.AdamW(model.parameters(), **kw)
        if rank == 0:
            print("PyTorch", torch.__version__, mode, "进程", n, "样本编号0至63通过")
        for step, target in enumerate(TARGETS, 1):
            if not ds:
                opt.zero_grad(set_to_none=True)
            loss = ((net(x) - target*x)**2).sum(dim=1).mean() / 2
            if ds:
                net.backward(loss)
            else:
                loss.backward()
            # Adam对等比例缩放不敏感。这里另验每个元素，不能只对最后权重。
            grads = full_gradients(model, mode)
            if len(grads) != 2 or any(g is None or g.shape != eye.shape for g in grads):
                raise RuntimeError("未取得两张完整梯度，请检查当前后端和版本")
            target_grad = eye * expected()[step-1][1]
            delta = torch.stack([(g.detach()-target_grad).abs().max() for g in grads]).max()
            grad_peak = check_gradients([x[0] for x in collect(delta.view(1))])
            del grads
            if ds:
                net.step()
            else:
                opt.step()
            weights = full_weights(model, mode)
            if len(weights) != 2 or any(w.shape != eye.shape for w in weights):
                raise RuntimeError("权重未完整收集")
            ref = eye * expected()[step-1][2]
            err = torch.stack([(w-ref).abs().max() for w in weights]).max()
            rows = collect(torch.stack((loss.detach(), weights[0][0,0], err)))
            avg, peak = check_rows(rows, step)
            if rank == 0:
                print(f"step={step} loss={avg:.7f} a={rows[0][1]:.7f} grad_err={grad_peak:.3g} max_err={peak:.3g}")
            if mode in ("ddp", "zro"):
                local = opt.optim if mode == "zro" else opt
                owned = sum(st["exp_avg"].numel() for st in local.state.values())
                owners = [row[0] for row in collect(torch.tensor([owned], device=dev))]
                if sorted(owners) != sorted(owner_states(n, [64, 64]) if mode == "zro" else [128]*n):
                    raise ValueError(f"请核对优化器实际分配策略 {owners}")
                if rank == 0:
                    print("各进程一阶矩元素数", owners)
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--cpu", action="store_true")
    group.add_argument("--gpu", choices=["A100", "H200"])
    parser.add_argument("--mode", choices=METHODS)
    parser.add_argument("--ranks", type=int, choices=RANKS)
    parser.add_argument("--local-rank", "--local_rank", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.cpu and not args.gpu:
        if args.mode or args.ranks or "RANK" in os.environ:
            parser.error("多进程实验须明确指定--cpu或--gpu")
        print("纸面推演，不访问设备。两层8×8，AdamW，FP32参考值")
        for i, (loss, g, a) in enumerate(expected(), 1):
            print(f"step={i} loss={loss:.7f} grad={g:.7f} a={a:.7f}")
        for n in RANKS:
            print(n, "整张量分配", owner_states(n, [64, 64]), "另算70亿参数四档GiB",
                  " ".join(f"{v:.2f}" for v in budget(n)))
        return
    if not args.ranks or not args.mode:
        parser.error("提供--mode与--ranks")
    run(args)


if __name__ == "__main__":
    main()
