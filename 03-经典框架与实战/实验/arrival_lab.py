"""定时到达的16条请求。默认离线推演，--live仅用于本机独立测试服务。"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from math import ceil
import time

import stream_bench as bench

# 顺序为首轮本地、首轮额外等待、后续每轮本地、后续每轮额外等待，单位ms。
STAGES = {2: (48, 8, 7, 1), 4: (28, 12, 4, 2), 8: (16, 16, 3, 3)}
COUNT = 16
FIRST_LIMIT, TOTAL_LIMIT = 120, 200


def simulate(tp, interval_ms, local_speed=1, comm_speed=1):
    """一个副本一次只接一条。时间均为假设，第一轮已经给出第一个词元。"""
    front, wait, step, gap = STAGES[tp]
    first = front / local_speed + wait / comm_speed
    cost = first + 8 * (step / local_speed + gap / comm_speed)
    available = [0.] * (8 // tp)
    rows = []
    for i in range(COUNT):
        arrival = i * interval_ms
        group = i % len(available)
        queued = max(0, available[group] - arrival)
        available[group] = arrival + queued + cost
        rows.append(dict(index=i + 1, group=group + 1, scheduled_ms=arrival,
                         dispatch_lag_ms=0, queue_ms=queued, first_ms=queued + first,
                         total_ms=queued + cost, status="ok"))
    return rows


def summarize(rows):
    """只在正常结束的请求中取首段分位数，所有计划请求进达标率分母。"""
    success = [r for r in rows if r["status"] == "ok"]
    first = sorted(r["first_ms"] for r in success)
    return dict(planned=len(rows), status=dict(Counter(r["status"] for r in rows)),
                first_p95_ms=first[ceil(.95 * len(first)) - 1] if first else None,
                timing_pass=sum(r["first_ms"] <= FIRST_LIMIT and r["total_ms"] <= TOTAL_LIMIT
                                for r in success),
                worst_lag_ms=max(r["dispatch_lag_ms"] for r in rows))


def dispatch(i, port, interval_ms, epoch):
    planned = i * interval_ms
    target = epoch + planned / 1000
    while True:
        lag = time.monotonic() - target
        if lag >= 0:
            break
        time.sleep(-lag)
    # 客户端已经错过一整个间隔就跳过，单独记录，不把积压的请求一起补发。
    if lag * 1000 >= interval_ms:
        return dict(index=i + 1, scheduled_ms=planned, dispatch_lag_ms=lag * 1000,
                    status="missed", first_ms=None, total_ms=None)
    row = bench.request(port, "repeat", i + 1, epoch, 30)
    row.update(scheduled_ms=planned, dispatch_lag_ms=row["start_s"] * 1000 - planned,
               total_ms=(row["end_s"] - row["start_s"]) * 1000)
    return row


def live(port, interval_ms):
    with ThreadPoolExecutor(max_workers=COUNT) as pool:
        epoch = time.monotonic() + 0.25
        return list(pool.map(lambda i: dispatch(i, port, interval_ms, epoch), range(COUNT)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--interval-ms", type=int, default=25)
    parser.add_argument("--local-speed", choices=(1, 2), type=int)
    parser.add_argument("--comm-speed", choices=(1, 2), type=int)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--port", type=int)
    parser.add_argument("--output", help="本机实验另存为新JSON文件")
    args = parser.parse_args()
    if not 10 <= args.interval_ms <= 200:
        parser.error("间隔应为10到200毫秒")
    if not args.live:
        if args.port is not None or args.output is not None:
            parser.error("离线推演无需端口或输出文件")
        print("离线推演，合成时间。每%d毫秒一条，共16条。" % args.interval_ms)
        for tp in STAGES:
            rows = simulate(tp, args.interval_ms, args.local_speed or 1, args.comm_speed or 1)
            summary = summarize(rows)
            print("TP%d  第5条排队 %g ms  首段P95 %g ms  时间达标 %d/16" %
                  (tp, rows[4]["queue_ms"], summary["first_p95_ms"], summary["timing_pass"]))
        return 0
    if args.local_speed or args.comm_speed or not args.port or not 1 <= args.port <= 65535 or not args.output:
        parser.error("本机实验需要--port和--output，不能指定假设的加速倍数")
    try:
        output = open(args.output, "x", encoding="utf-8")
    except OSError as error:
        parser.error(str(error))
    with output:
        rows = live(args.port, args.interval_ms)
        summary = summarize(rows)
        report = dict(mode="loopback", model=bench.MODEL, layout="repeat",
                      first_limit_ms=FIRST_LIMIT, total_limit_ms=TOTAL_LIMIT,
                      interval_ms=args.interval_ms, summary=summary, requests=rows)
        json.dump(report, output, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(summary, indent=2))
    if summary["worst_lag_ms"] >= args.interval_ms:
        print("客户端出现整段迟到，不能按计划间隔比较。")
        return 1
    return int(summary["status"] != {"ok": COUNT})


if __name__ == "__main__":
    raise SystemExit(main())
