"""用合成请求在本地重放准入、轮转和双机选路。只依赖Python标准库。"""
import argparse
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class Tenant:
    name: str
    offered: int
    prompt: int
    output: int
    requests: int
    tokens: int
    slots: int
    quantum: int
    deadline: int

    @property
    def cost(self):
        return (self.prompt + 255) // 256 + (self.output + 63) // 64

    def admit(self):
        # 同一瞬间，空队列、桶满且无退款或回补。拒绝不扣款。
        return min(self.offered, self.requests, self.tokens // (self.prompt + self.output),
                   self.slots)


CHAT = Tenant('交互', 800, 256, 128, 600, 153600, 300, 12, 250)
BATCH = Tenant('归档', 200, 4096, 512, 120, 368640, 100, 6, 30000)
GROUPS = (CHAT, BATCH)
# 每个副本用一个虚拟服务台近似。两个速率分别为预填充和首段后占用的词元/毫秒。
RATES = {'A': (16, 2), 'H': (32, 4)}


def dispatch(groups=GROUPS):
    left = [g.admit() for g in groups]
    credit = [0] * len(groups)
    if any(g.quantum <= 0 or g.cost <= 0 for g in groups):
        raise ValueError('轮转额度与消耗必须为正')
    turn = 0
    while any(left):
        turn += 1
        for i, g in enumerate(groups):
            if left[i]:
                credit[i] += g.quantum
                while left[i] and credit[i] >= g.cost:
                    left[i] -= 1
                    credit[i] -= g.cost
                    yield turn, g, g.admit() - left[i]


def first_ms(machine, wait, prompt, hit):
    if not 0 <= hit < prompt or hit % 16 or wait < 0:
        raise ValueError('本题需保留至少一个待算词元，命中须为整块，等待非负')
    return wait + 10 + (prompt - hit) / RATES[machine][0]


def replay(policy='预计首段', warm='A', active='AH', guard=False):
    """一次性排完所有请求。等待值是先前预留的结束时刻，单位毫秒。"""
    if active not in ('A', 'H', 'AH') or warm not in ('A', 'H', 'AH', '无'):
        raise ValueError('未知副本或缓存配置')
    if policy not in ('预计首段', '轮询', '优先命中'):
        raise ValueError('未知分流策略')
    free = dict.fromkeys(active, 0)
    rows = []
    for index, (turn, g, number) in enumerate(dispatch()):
        hits = {m: 3072 if g == BATCH and m in warm else 0 for m in active}
        first = {m: first_ms(m, free[m], g.prompt, hits[m]) for m in active}
        if policy == '轮询':
            target = active[index % len(active)]
        elif policy == '优先命中':
            target = min(active, key=lambda m: (-hits[m], first[m], m))
        else:
            target = min(active, key=lambda m: (first[m], m))
        t = first[target]
        result = '按时' if t <= g.deadline else '迟到'
        if guard and result == '迟到':
            # 按本次策略选出的目标预判，不重新尝试其他机器。
            result = '退回'
            target = '-'
        else:
            free[target] = t + g.output / RATES[target][1]
        rows.append((turn, g.name, number, target, t, result))
    return rows


def totals(rows):
    return Counter((name, result) for _, name, _, _, _, result in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', choices=['预计首段', '轮询', '优先命中'], default='预计首段')
    parser.add_argument('--warm', choices=['A', 'H', 'AH', '无'], default='A')
    parser.add_argument('--active', choices=['AH', 'A', 'H'], default='AH')
    parser.add_argument('--guard', action='store_true', help='预判迟到的请求不派发')
    parser.add_argument('--show', type=int, default=0, help='按顺序打印前几条获准入队的记录')
    args = parser.parse_args()
    if args.show < 0:
        parser.error('展示数量不得为负')
    rows = replay(args.policy, args.warm, args.active, args.guard)
    counts = totals(rows)
    print('合成重放，仅考察首段。在线', args.active, '预热', args.warm, args.policy)
    for g in GROUPS:
        stats = [counts[g.name, k] for k in ('按时', '迟到', '退回')]
        print(g.name, '到达', g.offered, '入口拒绝', g.offered - g.admit(),
              '入队', g.admit(), '按时/迟到/退回', *stats)
    for m in args.active:
        assigned = [r for r in rows if r[3] == m]
        print(m, '派发', len(assigned), '其中归档', sum(r[1] == BATCH.name for r in assigned))
    if args.show:
        print('轮次 类别 类内序号 去向 预计首段毫秒 结果')
        for row in rows[:args.show]:
            print(*row)


if __name__ == '__main__':
    main()
