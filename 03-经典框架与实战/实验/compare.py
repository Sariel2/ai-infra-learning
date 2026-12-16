"""K11–K12. Replay a deterministic synthetic workload. Standard library only."""
import argparse
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path

COLUMNS = ("case request replica tokens cached sent queued scheduled produced first done deadline status").split()
DEFAULT = Path(__file__).with_name("requests.csv")
WINDOW_MS = 20000
CASES = "ABCD"


def generate():
    """One slot per replica, independent warmed caches, one five-request burst per second."""
    for case in CASES:
        free = [0, 0]
        for batch in range(20):
            primary = batch % 2
            routes = {
                "A": [0] * 5,
                "B": [int(batch % 5 == 4)] * 5,
                "C": [primary, 1-primary, primary, 1-primary, primary],
                "D": [primary, 1-primary, primary, primary, 1-primary],
            }[case]
            for slot, replica in enumerate(routes):
                long = slot == 4
                tokens = 4096 if long else 64
                hit = batch % 2 if long else slot % 2
                cached = (2048 if long else 32) if hit else 0
                sent = batch * 1000
                queued = sent + 30
                scheduled = max(queued, free[replica])
                produced = scheduled + ((110 if hit else 220) if long else (70 if hit else 100))
                # A short request occupies a slot for 125 ms including its decode.
                free[replica] = produced + 25 if long else scheduled + 125
                first, done = produced + 50, free[replica] + 50
                deadline = 750 if long and batch in (0, 10) else 1000
                status = "ok" if done-sent <= deadline else "timeout"
                if status == "timeout":
                    first = "" if first-sent > deadline else first
                    done = sent + deadline
                yield [case, f"r{5*batch+slot:03}", replica, tokens, cached, sent, queued,
                       scheduled, produced, first, done, deadline, status]


def load(path):
    result = defaultdict(list)
    seen = {}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != COLUMNS:
            raise ValueError("列名或顺序有误")
        for line, row in enumerate(reader, 2):
            if None in row or None in row.values():
                raise ValueError(f"第{line}行缺列或多列")
            for k in COLUMNS[2:-1]:
                row[k] = None if k == "first" and not row[k] else int(row[k])
            case, req = row["case"], row["request"]
            first, done = row["first"], row["done"]
            times = [row[k] for k in ("sent", "queued", "scheduled", "produced")]
            if first is not None:
                times.append(first)
            times.append(done)
            if not (case in list(CASES) and req and (case, req) not in seen
                    and row["replica"] in range(1 if case == "A" else 2)
                    and 0 <= row["cached"] < row["tokens"]
                    and times == sorted(times) and 0 <= times[0] <= done <= WINDOW_MS
                    and row["deadline"] > 0
                    and ((row["status"] == "ok" and first is not None and done-times[0] <= row["deadline"])
                         or (row["status"] == "timeout" and done-times[0] == row["deadline"]))):
                raise ValueError(f"第{line}行请核对请求、时序与状态")
            seen[case, req] = tuple(row[k] for k in ("sent", "tokens", "cached", "deadline"))
            result[case].append(row)
    baseline = {r["request"]: seen["A", r["request"]] for r in result["A"]}
    for case in CASES:
        batch = {r["request"]: seen[case, r["request"]] for r in result[case]}
        if len(batch) != 100 or batch != baseline:
            raise ValueError(f"{case}组记录缺失或负载不匹配")
    return result


def p95(values):
    return sorted(values)[math.ceil(.95 * len(values)) - 1] if values else None


def summary(rows, target=500):
    successes = [r for r in rows if r["status"] == "ok"]
    delays = [r["first"] - r["sent"] for r in successes]
    good = sum(d <= target for d in delays)
    queue = [r["scheduled"] - r["queued"] for r in rows]
    return (len(successes), len(rows)-len(successes), p95(delays), p95(queue),
            good, good/(WINDOW_MS/1000))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT)
    parser.add_argument("--generate", type=Path, help="另存合成样本，不覆盖已有文件")
    parser.add_argument("--target", type=int, default=500)
    parser.add_argument("--groups", action="store_true")
    args = parser.parse_args()
    if args.target <= 0:
        parser.error("--target 应为正毫秒数")
    if args.generate:
        with args.generate.open("x", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(COLUMNS)
            writer.writerows(generate())
        return
    data = load(args.input)
    print("合成数据  成功 超时 成功首段P95(ms) 全部排队P95(ms) 达标 达标/秒 各副本请求数")
    for case in CASES:
        rows = data[case]
        print(case, *summary(rows, args.target), dict(sorted(Counter(r["replica"] for r in rows).items())))
        if args.groups:
            groups = defaultdict(list)
            for row in rows:
                groups[row["replica"], row["tokens"], row["cached"]].append(row)
            for key, subset in sorted(groups.items()):
                print("  副本/输入/命中数量", key, "样本", len(subset),
                      "成功首段P95", summary(subset, args.target)[2],
                      "全部排队P95", summary(subset, args.target)[3])


if __name__ == "__main__":
    main()
