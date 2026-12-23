"""专题07。离线演算前缀命中和路由，无需GPU或网络。所有时长都是题设。"""
import argparse
import json
from math import ceil

PROMPT = 4096
MANUAL = 3072
NODES = ("A1", "A2", "A3", "A4", "H1", "H2", "H3", "H4")
RATES = (16,) * 4 + (32,) * 4
POLICIES = ("off", "round", "prefix", "time")
COUNT = 32


def reusable(old, new, page=4):
    """已通过共享权限检查，旧序列全部驻留。新输入至少留末位重算。"""
    if not isinstance(page, int) or page < 1 or not new:
        raise ValueError("请输入正整数页长和非空新序列")
    same = 0
    for a, b in zip(old, new):
        if a != b:
            break
        same += 1
    return min(same, len(new) - 1) // page * page


def replay(policy, interval=10, cold=False):
    """32份问题共用一版手册。每副本串行，第一次完成后才对外报告前缀。"""
    if policy not in POLICIES or interval not in (0, 10, 40):
        raise ValueError("请使用本课给定的策略与到达间隔")
    free_at = [0] * 8
    # 同一副本第一次完成后一直有缓存，题内不发生驱逐或迁移。
    visible_at = [None] * 8
    if not cold and policy != "off":
        visible_at[0] = 0
    rows = []
    for i in range(COUNT):
        now = i * interval
        # 路由器只能使用此刻已收到的通告。队尾可用时刻由调度器提供。
        hints = [MANUAL if tick is not None and tick <= now else 0 for tick in visible_at]
        estimates = [max(0, free_at[j] - now) + (PROMPT - hints[j]) // RATES[j] + 10
                     for j in range(8)]
        if policy in ("off", "round"):
            worker = i % 8
        else:
            worker = min(range(8), key=lambda j: (
                -hints[j] if policy == "prefix" else 0, estimates[j], j))
        start = max(now, free_at[worker])
        tick = visible_at[worker]
        actual = MANUAL if tick is not None and tick <= start else 0
        prefill = (PROMPT - actual) // RATES[worker]
        # 固定的10毫秒在设备外。设备完成后，下一条才能开始。
        free_at[worker] = start + prefill + 80
        if tick is None and policy != "off":
            visible_at[worker] = free_at[worker]
        first = start - now + prefill + 10
        end = first + 80
        rows.append(dict(number=i + 1, arrival=now, worker=NODES[worker], hint=hints[worker],
                         estimate=estimates[worker], hit=actual, wait=start - now, prefill=prefill,
                         ttft=first, end=end, passed=first <= 500 and end <= 2000))
    # 统一用5秒窗口。时限相对每次发出算，窗口末尾按绝对时刻核对。
    assert max(r["arrival"] + r["end"] for r in rows) <= 5000
    passed = sum(r["passed"] for r in rows)
    return dict(policy=policy, hits=sum(r["hit"] > 0 for r in rows),
                token_rate=sum(r["hit"] for r in rows) / (COUNT * PROMPT),
                ttft_p95=sorted(r["ttft"] for r in rows)[ceil(0.95 * COUNT) - 1],
                passed=passed, goodput=passed / 5, rows=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--interval-ms", type=int, choices=(0, 10, 40), default=10)
    p.add_argument("--cold", action="store_true", help="所有副本从冷态开始")
    p.add_argument("--detail", choices=POLICIES, help="另列指定策略的逐条结果")
    args = p.parse_args()
    old = list(range(1, 13))
    new = old[:10] + [91, 92]
    print("页长4和1的可复用词元数", reusable(old, new), reusable(old, new, 1))
    print("策略     有命中请求   词元命中率    首段P95毫秒   达标条数   达标条/秒")
    for policy in POLICIES:
        result = replay(policy, args.interval_ms, args.cold)
        print("{policy:8} {hits:6} {token_rate:14.2%} {ttft_p95:12} {passed:10} {goodput:11.1f}".format(**result))
        if args.detail == policy:
            for row in result["rows"]:
                print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
