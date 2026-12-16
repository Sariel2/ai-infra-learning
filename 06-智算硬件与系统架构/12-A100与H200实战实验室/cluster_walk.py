"""双机任务离线推演。只处理合成输入，不访问集群、设备或网络。"""
import argparse
from dataclasses import dataclass, replace

from first_step import check_rows, identity


@dataclass(frozen=True)
class Node:
    name: str
    healthy: int = 8       # 已上报且可分配的资源单位，不扣现有请求
    claimed: int = 0       # 其他工作负载的已分配请求
    dedicated: bool = True
    cpu: int = 32          # 已扣除其他请求
    memory: int = 256      # 主机内存，GiB
    numa: tuple = (4, 4)   # 课堂假设，设备归属提示完整
    allowed: bool = True

    def __post_init__(self):
        if not 0 <= self.claimed <= self.healthy or min(self.cpu, self.memory) < 0:
            raise ValueError("只接受本课中已分配请求未超过可分配资源的快照")
        if self.dedicated and (not self.numa or min(self.numa) < 0
                               or self.healthy > sum(self.numa)):
            raise ValueError("独占整卡数超过教学拓扑范围")

    @property
    def free(self):
        return self.healthy - self.claimed


@dataclass(frozen=True)
class Snapshot:
    nodes: tuple = (Node("A"), Node("H"))
    queue_ready: bool = True
    quota: int = 16         # 命名空间剩余GPU请求额度
    single_numa: bool = False
    launch_local: tuple = (8, 8)
    node_ranks: tuple = (0, 1)
    discovery: bool = True
    first_collective: bool = True
    swap: bool = False


BASE = Snapshot()
CASES = {
    "ok": BASE,
    "busy": replace(BASE, nodes=(Node("A"), Node("H", claimed=1))),
    "unhealthy": replace(BASE, nodes=(Node("A"), Node("H", healthy=7))),
    "mig": replace(BASE, nodes=(Node("A", healthy=56, dedicated=False), Node("H"))),
    "label": replace(BASE, nodes=(Node("A", allowed=False), Node("H"))),
    "cpu": replace(BASE, nodes=(Node("A"), Node("H", cpu=12))),
    "queue": replace(BASE, queue_ready=False),
    "quota": replace(BASE, quota=8),
    "numa": replace(BASE, single_numa=True),
    "dns": replace(BASE, discovery=False),
    "duplicate": replace(BASE, node_ranks=(0, 0)),
    "missing": replace(BASE, launch_local=(8, 7)),
    "collective": replace(BASE, first_collective=False),
    "swap": replace(BASE, swap=True),
}


@dataclass(frozen=True)
class Result:
    stop: str
    lines: tuple
    records: tuple = ()


def walk(snapshot):
    """按约定的观察顺序找第一个不满足的前提，不模拟Kubernetes事件时钟。"""
    log = ["合成作业，2个Pod，每个请求8整卡、16 CPU、96GiB主存。"]
    nodes = snapshot.nodes
    if len(nodes) != 2 or len({n.name for n in nodes}) != 2:
        raise ValueError("本课只接受两个不同节点")
    if len(snapshot.launch_local) != 2 or len(snapshot.node_ranks) != 2:
        raise ValueError("每台节点均需一份启动信息")

    def stop(stage, reason):
        return Result(stage, tuple(log + [reason]))

    if not snapshot.queue_ready:
        return stop("queue", "队列未放行，先核对队列和PodGroup的准入条件。")
    if snapshot.quota < 16:
        return stop("quota", "命名空间剩余额度不够创建两个八卡Pod，查控制器事件。")

    feasible = []
    for node in nodes:
        log.append(f"{node.name} 可分配单位 {node.healthy}，已占 {node.claimed}，"
                   f"余 {node.free}，独占整卡 {node.dedicated}，"
                   f"CPU {node.cpu}，主存 {node.memory}GiB，标签符合 {node.allowed}")
        if node.allowed and node.free >= 8 and node.cpu >= 16 and node.memory >= 96:
            feasible.append(node)
    if any(not n.dedicated for n in feasible):
        return stop("unit", "课前检查发现共享或切分单位。仅按资源名和数量筛选可能误放行。")
    if len(feasible) < 2:
        return stop("gang", f"只找到{len(feasible)}个合格位置，门槛为2，本轮不提交绑定。")

    ordered = nodes[::-1] if snapshot.swap else nodes
    log.append(f"成组通过，假定两个Pod已经绑定。副本0在{ordered[0].name}，副本1在{ordered[1].name}。")
    if snapshot.single_numa and any(max(n.numa) < 8 for n in nodes):
        return stop("numa", "本例GPU提示覆盖两个NUMA节点，单域放不下，节点拒绝。")
    log.append("假定设备已交付，两个容器均已启动。")
    if not snapshot.discovery:
        return stop("discovery", "0号副本的会合地址不可解析，检查主机列表、Service和端点。")
    if set(snapshot.node_ranks) != {0, 1}:
        return stop("identity", "两个启动器的节点序号必须是0和1各一次。")
    if snapshot.launch_local != (8, 8):
        return stop("members", f"本地进程数为{snapshot.launch_local}，未满足固定的两组八人。")

    # 对照静态启动约定生成记录。只推演本地梯度的平均与SGD更新。
    ranks = []
    for worker, machine in zip(snapshot.node_ranks, ordered):
        for local in range(8):
            rank, local_id = identity(dict(WORLD_SIZE=16, LOCAL_WORLD_SIZE=8, VC_TASK_INDEX=worker,
                                           LOCAL_RANK=local, RANK=worker * 8 + local))
            ranks.append(rank)
            if rank == 12:
                log.append(f"全局12号在{machine.name}，本地{local_id}号。")
    if not snapshot.first_collective:
        return stop("collective", "16人都已登记，集合操作未完成。先核对退出记录、操作次序和实际传输路径。")
    gradient = sum(rank + 1 for rank in ranks) / len(ranks)
    rows = tuple((rank, gradient, 2 - 0.01 * gradient) for rank in ranks)
    check_rows(rows)
    log.append(f"收到{len(rows)}份推演结果，梯度 {gradient:.1f}，更新后 {rows[0][2]:.3f}。")
    log.append("假设两组进程已退出，扣除本次请求后两机各余8张整卡。")
    return Result("complete", tuple(log), rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=tuple(CASES) + ("all",), default="ok")
    args = parser.parse_args()
    for name in CASES if args.case == "all" else (args.case,):
        result = walk(CASES[name])
        print(f"[{name}] {result.stop}")
        print(*result.lines, sep="\n")


if __name__ == "__main__":
    main()
