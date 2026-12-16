"""Offline K03/K06/K09 arithmetic. It never imports a GPU library or queries a machine."""
from dataclasses import dataclass
import argparse

GIB = 2**30
MIB = 2**20
GB = 10**9


@dataclass(frozen=True)
class Plan:
    tp: int
    replicas: int
    weight: int
    kv: int
    overhead: int
    capacity: int

    @property
    def need(self):
        return self.weight + self.kv + self.overhead

    @property
    def margin(self):
        return self.capacity - self.need


def estimate(tp, budget_mib, requests=16, tokens=8192, replicated_gb=8,
             kv_layout="split", devices=8):
    """One replica on equal cards. All sizes returned as bytes, using integer comparisons."""
    vals = [tp, budget_mib, requests, tokens, devices]
    if any(type(v) is not int or v <= 0 for v in vals):
        raise ValueError("卡数、预算、并发和长度都需为正整数")
    if type(replicated_gb) is not int or not 0 <= replicated_gb <= 96:
        raise ValueError("每卡复制的权重须在0至96GB之间")
    if devices > 8 or tp not in (1, 2, 4, 8) or devices % tp:
        raise ValueError("每组卡数须为1、2、4、8之一，且能均分已分配的至多8张卡")
    if kv_layout not in ("split", "copy"):
        raise ValueError("KV布局只接受split或copy")
    # This example has 32 layers, 8 KV heads, 128 elements/head and 2 bytes/element.
    # The 96 GB total and the 4 GiB per-device overhead are teaching assumptions.
    kv_heads = 8 // tp if kv_layout == "split" else 8
    kv = requests * tokens * 32 * 2 * kv_heads * 128 * 2
    weight = replicated_gb * GB + (96 - replicated_gb) * GB // tp
    return Plan(tp, devices // tp, weight, kv, 4 * GIB, budget_mib * MIB)


def main():
    ap = argparse.ArgumentParser(description="离线容量题，不会读取GPU或发起网络请求。")
    ap.add_argument("--budget-mib", type=int, help="每张卡允许用于权重、KV和工作区的统一预算，单位MiB")
    ap.add_argument("--devices", type=int, default=8, help="已分配的同型设备数量")
    ap.add_argument("--requests", type=int, default=16, help="每个完整模型副本的并发请求数")
    ap.add_argument("--tokens", type=int, default=8192, help="每条请求保留的总词元数")
    ap.add_argument("--replicated-gb", type=int, default=8, help="96GB中每个分片都必须复制的部分")
    ap.add_argument("--kv-layout", choices=["split", "copy"], default="split")
    args = ap.parse_args()
    budgets = [args.budget_mib] if args.budget_mib is not None else [34*1024, 70*1024, 120*1024]
    print("纸笔模型 | 96GB总权重 | 每卡4GiB工作区 | 同组预算相同 | 未读实机")
    print("每副本并发",args.requests,"每请求词元",args.tokens,"每卡复制GB",args.replicated_gb,"KV",args.kv_layout)
    print("预算GiB 每组卡数 可分组数 权重GB KV_GiB 总计GiB 余量GiB 预算判断")
    if not 1 <= args.devices <= 8:
        ap.error("分配设备数为1到8")
    for b in budgets:
        for tp in (1, 2, 4, 8):
            if args.devices % tp:
                continue
            try:
                g = estimate(tp, b, args.requests, args.tokens, args.replicated_gb,
                             args.kv_layout, args.devices)
            except ValueError as e:
                ap.error(str(e))
            note = "不足" if g.margin < 0 else ("恰好用完" if not g.margin else "有余量")
            print(f"{b/1024:.3f} {g.tp} {g.replicas} {g.weight/GB:.2f} {g.kv/GIB:.4f} "
                  f"{g.need/GIB:.4f} {g.margin/GIB:+.4f} {note}")


if __name__ == "__main__":
    main()
