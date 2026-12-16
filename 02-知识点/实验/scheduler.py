"""K08: step through a tiny scheduler. No weights, token generation or GPU needed."""
from dataclasses import dataclass
from typing import Optional
import argparse


@dataclass
class Request:
    name: str
    prompt: int
    output: int
    arrived: int
    cached: int = 0
    generated: int = 0
    first: Optional[int] = None
    end: Optional[int] = None


def run(jobs, budget=4, slots=2, block=4, capacity=4, limit=64):
    """Consume input positions. Completing prefill yields output #1 in the same round."""
    if min(budget, slots, block, capacity, limit) <= 0 or len({j.name for j in jobs}) != len(jobs):
        raise ValueError("参数须为正且请求名不能重复")
    def blocks(n):
        return (n+block-1)//block
    for j in jobs:
        if min(j.prompt,j.output,j.arrived) < 1 or j.cached or j.generated:
            raise ValueError("需要尚未调度的有效请求")
        if blocks(j.prompt+j.output-1)>capacity:
            raise ValueError(f"{j.name}单条就超出总容量")
    log = []
    for turn in range(1,limit+1):
        active = [j for j in jobs if j.end is None and j.cached]
        waiting = sorted([j for j in jobs if j.arrived<=turn and not j.cached], key=lambda j:j.arrived)
        used = sum(blocks(j.cached) for j in active)
        left = budget
        actions = []
        for j in sorted(active, key=lambda j: not j.generated) + waiting:
            if not left:
                break
            if not j.cached and len(active)>=slots:
                break
            decode = bool(j.generated)
            want = 1 if decode else min(j.prompt-j.cached, left)
            available = (capacity-used+blocks(j.cached))*block-j.cached
            n = min(want,available)
            if not n:
                actions.append(f"{j.name}:缺块")
                continue
            if not j.cached:
                active.append(j)
            used += blocks(j.cached+n)-blocks(j.cached)
            left -= n
            j.cached += n
            actions.append(f"{j.name}:{'D' if decode else 'P'}{n}")
            if j.cached>=j.prompt:
                j.generated += 1
                j.first = j.first or turn
                if j.generated==j.output:
                    j.end = turn
        log.append((turn,actions,used))
        if all(j.end for j in jobs):
            return log
        if (active or waiting) and left==budget:
            raise RuntimeError(f"第{turn}轮无进展，需要预留、抢占或拒绝策略")
    raise RuntimeError("达到轮数上限")


def sample():
    return [Request("A",5,3,1),Request("B",2,2,1),Request("C",3,1,2)]


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget",type=int,default=4)
    parser.add_argument("--capacity",type=int,default=4)
    args=parser.parse_args()
    jobs=sample()
    for turn, actions, used in run(jobs,budget=args.budget,capacity=args.capacity):
        print(turn," ".join(actions),"释放前块数",used)
    print("首个输出轮/完成轮",[(j.name,j.first,j.end) for j in jobs])
