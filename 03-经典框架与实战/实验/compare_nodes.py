"""离线核对两份stream_bench.py样本。无参数时只用合成数据。"""
import argparse
import json
import math
from pathlib import Path

from stream_bench import summarize

FIELDS = ("model", "layout", "concurrency")
IDENTITY = FIELDS + ("port", "started_utc")


def duration(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def check_concurrency(batch, limit):
    if type(limit) is not int or not 1 <= limit <= len(batch):
        raise ValueError("并发数异常")
    # 请求占用区间为左闭右开。同一时刻先减去结束的请求，再加上新请求。
    events = [(r["start_s"], 1) for r in batch] + [(r["end_s"], -1) for r in batch]
    active = 0
    for _, change in sorted(events):
        active += change
        if active > limit:
            raise ValueError("同时在途的请求数超过记录的并发上限")


def read_groups(records):
    groups = {}
    batch, identity = [], None
    samples = errors = 0
    for row in records:
        key = tuple(row[k] for k in FIELDS)
        timeout = row.get("timeout_s")
        if "timeout_s" in row and not (duration(timeout) and timeout > 0):
            raise ValueError("套接字超时设置异常")
        stamp = tuple(row[k] for k in IDENTITY) + (timeout,)
        if identity is not None and identity != stamp:
            raise ValueError("同组记录混入其他实验或缺少汇总行")
        identity = stamp
        if row["kind"] == "metrics":
            samples += 1
            errors += int("error" in row)
            continue
        if row["kind"] == "request":
            if not (duration(row["start_s"]) and duration(row["end_s"])
                    and row["end_s"] > row["start_s"] and type(row["index"]) is int):
                raise ValueError("请求时间或编号异常")
            if row["status"] == "ok":
                if not (duration(row["first_ms"]) and row["finish"] == "stop" and row["http"] == 200
                        and row["first_ms"] <= 1000 * (row["end_s"] - row["start_s"]) + 1e-6):
                    raise ValueError("成功请求缺少有效首段或结束标记")
            batch.append(row)
            continue
        if row["kind"] != "summary" or not batch or key in groups:
            raise ValueError("未知记录、空组或同一条件有多轮，请分文件比较")
        if sorted(r["index"] for r in batch) != list(range(len(batch))):
            raise ValueError("请求编号重复或有缺口")
        result = summarize(batch)
        if any(result[k] != row[k] for k in ("success", "total", "statuses")):
            raise ValueError("逐条状态与汇总不符")
        if not duration(row["wall_s"]) or not math.isclose(result["wall_s"], row["wall_s"]):
            raise ValueError("逐条请求的时间窗口与汇总不符")
        check_concurrency(batch, row["concurrency"])
        for field, count in (("metrics_samples", samples), ("metrics_errors", errors)):
            if type(row.get(field)) is not int or row[field] != count:
                raise ValueError("指标采样次数或错误次数与汇总不符")
        result["metrics_samples"] = samples
        groups[key] = (sorted(batch, key=lambda r: r["index"]), result, errors)
        batch, identity = [], None
        samples = errors = 0
    if identity is not None or not groups:
        raise ValueError("缺少末尾汇总行或文件为空")
    return groups


def compare(left, right, target):
    a, b = read_groups(left), read_groups(right)
    if a.keys() != b.keys():
        raise ValueError("模型名、输入布局或并发组不同")
    lines = []
    for key in a:
        x, y = a[key][0], b[key][0]
        if len(x) != len(y):
            raise ValueError("两边请求数不同")
        t1, t2 = x[0].get("timeout_s"), y[0].get("timeout_s")
        header = f"{key[0]}  {key[1]}  并发{key[2]}  首段上限{target:g}ms"
        if t1 is None or t2 is None:
            header += "  有采样未记录套接字超时，请手工核对"
        elif t1 != t2:
            raise ValueError("两边的套接字超时设置不同")
        if bool(a[key][1]["metrics_samples"]) != bool(b[key][1]["metrics_samples"]):
            header += "  两边指标采样开关不同"
        lines.append(header)
        missing = False
        for i, j in zip(x, y):
            if i.get("prompt_tokens") is None or j.get("prompt_tokens") is None:
                missing = True
            elif i["prompt_tokens"] != j["prompt_tokens"]:
                raise ValueError(f"第{i['index']}号输入token数不同，请先核对模板和分词器")
        if missing:
            lines.append("部分输入用量缺失，无法逐条证实输入等长")
        for label, (rows, summary, errors) in (("左", a[key]), ("右", b[key])):
            good = sum(r["status"] == "ok" and r["first_ms"] <= target for r in rows)
            p95, rate = summary["first_p95_ms"], summary["output_tokens_per_s"]
            first = "未知" if p95 is None else f"{p95:.1f}ms"
            throughput = "未知" if rate is None else f"{rate:.1f}"
            samples = summary["metrics_samples"]
            metrics = f"指标采样{samples}次，错误{errors}次" if samples else "指标未采样"
            failed = [r["index"] for r in rows if r["status"] != "ok"]
            indices = f"  未成功编号 {failed[:10]}" if failed else ""
            if len(failed) > 10:
                indices += "（只列前10条）"
            lines.append(f"{label}  {summary['statuses']}  成功首段P95 {first}  "
                         f"达标 {good}/{len(rows)}  达标/秒 {good / summary['wall_s']:.2f}  "
                         f"输出token/秒 {throughput}  {metrics}{indices}")
    return lines


def demo(fail):
    # 两组均为20条、窗口10秒，串行。右组最后两条断流。
    info = dict(model="教学样本", layout="repeat", concurrency=1, port=0, started_utc="demo", timeout_s=30)
    rows = []
    for i in range(20):
        lost = fail and i >= 18
        first = 80 if fail else 110 if i < 18 else 120
        rows.append(dict(info, kind="request", index=i, start_s=i/2, end_s=(i+1)/2, http=200,
                         first_ms=first, status="missing_done" if lost else "ok", finish="stop",
                         prompt_tokens=24, completion_tokens=10))
    return rows + [dict(info, metrics_samples=0, metrics_errors=0, **summarize(rows))]


def load(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", type=Path, nargs="*", metavar="采样.jsonl")
    p.add_argument("--target-ms", type=float, default=120)
    args = p.parse_args()
    if not math.isfinite(args.target_ms) or args.target_ms <= 0 or len(args.files) not in (0, 2):
        p.error("请给出正数毫秒值和两份采样文件，或不传文件运行教学样本")
    try:
        if args.files:
            inputs = [load(path) for path in args.files]
        else:
            print("合成样本，左右两组不代表具体设备")
            inputs = [demo(False), demo(True)]
        print(*compare(*inputs, args.target_ms), sep="\n")
    except (ValueError, KeyError, OSError, TypeError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
