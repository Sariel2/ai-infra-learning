"""纯离线推演。固定两份四卡推理副本，随后检查双机训练的放置条件。"""
import argparse
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Pod:
    version: str
    node: str
    state: str

    @property
    def ready(self):
        return self.state == "ready"


def step(message, pods):
    """只数已绑定且尚未释放的请求。Pending的申请另外写进说明。"""
    free = {n: 8 - 4 * sum(p.node == n for p in pods) for n in "AH"}
    if min(free.values()) < 0:
        raise AssertionError("不能超分整卡")
    return dict(message=message, free=free, ready=sum(p.ready for p in pods),
                pods=[vars(p).copy() for p in pods],
                fits=all(v >= 8 for v in free.values()))


def replay(allow_a=False, unavailable=0, fault="ok", end_service=False):
    """选择一条合法的示例次序，忽略控制器时延和额外约束，不模拟实际控制器。"""
    if unavailable not in (0, 1) or fault not in ("ok", "mount", "probe"):
        raise ValueError("检查发布预算和故障类型")
    pods = [Pod("旧", "H", "ready") for _ in range(2)]
    rows = [step("旧版占满H机，两份都可接流量。", pods)]
    nodes = "HA" if allow_a else "H"

    def retire(old):
        pods[old] = replace(pods[old], state="drain")
        rows.append(step("一份旧副本退出新请求路径，已有请求尚在收尾，四张卡仍被占用。", pods))
        pods.pop(old)
        rows.append(step("旧副本释放四张卡。", pods))

    for i in range(2):
        pick = next((n for n in nodes if rows[-1]["free"][n] >= 4), None)
        old = next(j for j, p in enumerate(pods) if p.version == "旧")
        if not pick:
            rows.append(step("新版申请四张卡，找不到符合条件的节点，Pod尚未绑定。", pods))
            if sum(p.ready for p in pods) <= 2 - unavailable:
                rows.append(step("可用副本不能低于两份，旧版也不能缩减。发布停在这里。", pods))
                return rows
            retire(old)
            pick = "H"
            old = None
        pods.append(Pod("新", pick, "mount"))
        rows.append(step("新版已绑定，等待挂载模型卷。", pods))
        if fault == "mount":
            rows.append(step("卷没有挂上，容器尚未开始读权重。查挂载事件。", pods))
            return rows
        pods[-1] = replace(pods[-1], state="warm")
        rows.append(step("容器已运行，等待模型就绪。", pods))
        if fault == "probe":
            rows.append(step("应用仍未就绪，核对探针路径、启动日志与实际监听端口。", pods))
            return rows
        pods[-1] = replace(pods[-1], state="ready")
        rows.append(step(f"第{i+1}份新版可接请求，假定立即满足可用条件。", pods))
        if old is not None:
            retire(old)
    rows.append(step("两份新版均已可用。检查训练任务还缺哪些卡。", pods))
    if end_service:
        rows.append(step("另设一个独立训练时段，推理已全部交接并释放资源。", []))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-a", action="store_true", help="假定新版也适配A100")
    parser.add_argument("--unavailable", type=int, choices=(0, 1), default=0)
    parser.add_argument("--fault", choices=("ok", "mount", "probe"), default="ok")
    parser.add_argument("--end-service", action="store_true", help="发布通过后切换到独立训练时段")
    for i, row in enumerate(replay(**vars(parser.parse_args()))):
        print(f"{i:02d}  A空{row['free']['A']}  H空{row['free']['H']}  可接流量{row['ready']}  "
              f"双机卡数{'足' if row['fits'] else '不足'}  {row['message']}")
