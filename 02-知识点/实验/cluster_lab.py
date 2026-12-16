"""K15/K16: two fictional eight-GPU nodes. Offline only, no cluster access."""
import argparse
from dataclasses import dataclass, replace
from typing import FrozenSet

@dataclass(frozen=True)
class Node:
    name: str
    model: str
    held: FrozenSet[int]
    blocked: FrozenSet[int]
    quiet: FrozenSet[int]
    cpu: int                       # whole cores left after reservations
    taints: FrozenSet[str] = frozenset()

    def __post_init__(self):
        if self.cpu < 0 or not (self.held | self.blocked | self.quiet) <= set(range(8)):
            raise ValueError("invalid resource inventory")

    @property
    def free(self):
        return sorted(set(range(8)) - self.held - self.blocked)


def snapshot(released=False):
    a = Node("A", "a100", frozenset(range(4)), frozenset({7}), frozenset(range(3,7)), 16)
    h = Node("H", "h200", frozenset(range(4 if released else 5)), frozenset(),
             frozenset(range(4 if released else 5,8)), 6, frozenset({"lab"}))
    return [a,h]


def delays(ready, tail):
    if not ready or any(t < 0 for t in ready) or tail < 0:
        raise ValueError("missing or negative observation")
    end = max(ready) + tail
    return end, [end - t for t in ready]


def decide(nodes, count, model="any", cpu=0, tolerates=(), quota=None):
    """Simplified admission + filters. No scoring, preemption, binding or gang semantics."""
    if type(count) is not int or count < 1 or cpu < 0 or (quota is not None and quota < 0):
        raise ValueError("resource request or quota out of bounds")
    if quota is not None and count > quota:
        return {"admission": ["quota"]}
    result = {}
    for n in nodes:
        reasons = []
        if model not in ("any",n.model):
            reasons.append("model")
        if len(n.free) < count:
            reasons.append("gpu")
        if n.cpu < cpu:
            reasons.append("cpu")
        if n.taints.difference(tolerates):
            reasons.append("taint")
        result[n.name] = reasons
    return result


def run(released=False, schedule=False):
    nodes = snapshot(released)
    for n in nodes:
        print(n.name, "held", len(n.held), "blocked", len(n.blocked),
              "quiet", len(n.quiet), "free", ",".join(n.name+str(i) for i in n.free))
    print("single-node 4 GPU, count only:", ",".join(n.name for n in nodes if len(n.free)>=4) or "none")
    if not schedule:
        for late, tail in [(70,20),(10,20),(70,10)]:
            end, times = delays([100]*7+[late+90],tail)
            print("step_ms",end,"rank0_ms",times[0],"rank7_ms",times[7])
        return
    for title,ns,cpu,tol,quota in [
        ("quota",nodes,8,(),3),
        ("base",nodes,8,(),4),
        ("tolerate",nodes,8,("lab",),4),
        ("cpu-returned",[nodes[0],replace(nodes[1],cpu=8)],8,("lab",),4)
    ]:
        result=decide(ns,4,"h200",cpu,tol,quota)
        print(title,*(k+"="+(",".join(v) or "fit") for k,v in result.items()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--release-h4",action="store_true")
    p.add_argument("--schedule",action="store_true")
    args=p.parse_args()
    run(args.release_h4,args.schedule)
