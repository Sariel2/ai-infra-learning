"""两台八卡的合成推演。只使用标准库，不启动服务，也不访问网络或设备。"""
import argparse
from dataclasses import dataclass, field
from fractions import Fraction
from math import ceil


def placement(a, h):
    """同一副本限定单机，假设所有空卡满足显存和拓扑要求。"""
    if any(type(n) is not int or not 0 <= n <= 8 for n in (a, h)):
        raise ValueError("每节点空卡数应在0到8之间")
    return a // 4 + h // 4


def backlog(rate, delay):
    """持续稳定到达，无放弃，新增副本瞬间从0切到12。"""
    if min(rate, delay) < 0:
        raise ValueError("负荷和时间不能为负数")
    queued = max(rate - 20, 0) * delay
    if rate > 32:
        return queued, "继续增长"
    if not queued:
        return 0, "没有积压"
    if rate == 32:
        return queued, "积压不减"
    return queued, f"第{delay + ceil(queued / (32 - rate))}秒清空"


@dataclass
class Pool:
    # 示例以一个受控的控制器串行处理事件，不实现真实的并发存储。
    generation: int = 41
    target: str = "r7"
    owner: str = "batch-sum"
    ready: bool = False
    weight: int = 0
    streams: int = 0
    # 同一个实例在发现记录里出现两次。
    slices: dict = field(default_factory=lambda: {"X": {"A7", "H7"}, "Y": {"H7"}})

    def capacity(self):
        unique = set().union(*self.slices.values())
        return sum({"A7": 8, "H7": 12}[x] for x in unique)

    def submit(self, expected, revision):
        if expected != self.generation or revision not in ("r7", "r8"):
            return False
        self.generation += 1
        self.target = revision
        return True

    def release(self, name, confirmed):
        if name != self.owner or not confirmed or self.streams or self.weight:
            return False
        self.owner = ""
        self.ready = False
        return True

    def reserve(self, name):
        if not name or self.owner:
            return False
        self.owner = name
        return True

    def observe(self, generation, name, ranks, probe):
        if (generation, name, self.owner, self.target) != (self.generation, "H8", "H8", "r8"):
            return False
        self.ready = set(ranks) == {0, 1, 2, 3} and probe
        if not self.ready:
            self.weight = 0
        return self.ready

    def route(self, rate, pct, protect=True):
        if rate < 0 or not 0 <= pct <= 100:
            raise ValueError("请检查流量和比例")
        new = Fraction(rate * pct, 100)
        old = rate - new
        problems = []
        if pct and (not self.ready or self.target != "r8" or self.owner != "H8"):
            problems.append("新版未获准接流")
        if pct > 10:
            problems.append("超过首批10%")
        if new > 12:
            problems.append("新版容量不足")
        if old > self.capacity():
            problems.append("旧版容量不足")
        if protect and pct and rate > self.capacity():
            problems.append("回退容量不足")
        if not problems:
            self.weight = pct
        return f"r7={float(old):g} r8={float(new):g} " + ("、".join(problems) or "可执行")

    def request(self, alias, output_limit):
        if alias != "help-chat" or type(output_limit) is not int or not 1 <= output_limit <= 8:
            raise ValueError("示例只接受help-chat和1到8的输出上限")
        if not self.weight or self.owner != "H8" or not self.ready or self.target != "r8":
            raise RuntimeError("不可向灰度副本派单")
        # 这里传入一条已被划入灰度组的请求，不模拟随机抽样。
        self.streams += 1
        return self.generation, "support-r8-h", "H8"


def rollout(rate=18, pct=10, lost="none", protect=True):
    if rate <= 0 or not 1 <= pct <= 100:
        raise ValueError("发布演练需要正流量和1到100之间的灰度百分比")
    p = Pool()
    yield f"41代 r7 去重后容量={p.capacity()} A空2 H空0 可新增={placement(2,0)}"
    p.submit(41, "r8")
    yield f"42代 旧提交被拒={not p.submit(41,'r7')} 批任务在场可抢占={p.reserve('H8')}"
    p.release("batch-sum", confirmed=True)
    p.reserve("H8")
    yield f"H8占4卡 同时扩r7成功={p.reserve('extra-r7')}"
    p.observe(42, "H8", [0,1,2], True)
    yield "三进程 " + p.route(rate, pct, protect)
    p.observe(42, "H8", range(4), True)
    yield "已预热 " + p.route(rate, pct, protect)
    if not p.weight:
        yield "停止放量，检查旧版余量及新请求限额"
        return
    yield f"灰度组的一条流固定到 {p.request('help-chat', 8)}"
    if lost != "none":
        for members in p.slices.values():
            members.discard(lost)
    # 发现语义回归。先阻止新版承接新请求，再核验旧版可接回多少。
    p.submit(42, "r7")
    p.weight = 0
    late = p.observe(42, "H8", range(4), True)
    allowed = min(rate, p.capacity())
    yield f"43代 迟到事件被拒={not late} r7接回={allowed} 每秒需另行处置={rate-allowed}"
    yield f"仍有流时释放={p.release('H8', True)}"
    p.streams -= 1
    p.release("H8", confirmed=True)
    yield f"流已结束，设备归还后恢复批任务={p.reserve('batch-sum')}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["rollout","scale","place"], nargs="?", default="rollout")
    parser.add_argument("--rate", type=int, help="每秒请求，发布默认18，扩容默认26")
    parser.add_argument("--pct", type=int, default=10, help="灰度百分比")
    parser.add_argument("--lost", choices=["none","A7","H7"], default="none", help="回退前不可用的旧端点")
    parser.add_argument("--delay", type=int, default=60, help="扩容生效前的秒数")
    parser.add_argument("--free", type=int, nargs=2, default=(2,0), help="两机空卡数")
    parser.add_argument("--omit-rollback-check", action="store_true", help="仅在合成反例里演示遗漏回退容量检查")
    args = parser.parse_args()
    try:
        if args.mode == "place":
            print("可新增TP4副本", placement(*args.free))
        elif args.mode == "scale":
            q, status = backlog(26 if args.rate is None else args.rate, args.delay)
            print("生效时积压", q, status)
        else:
            for row in rollout(18 if args.rate is None else args.rate, args.pct, args.lost, not args.omit_rollback_check):
                print(row)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
