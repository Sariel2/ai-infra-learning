"""本机教学用闭环流式采样，Python 3.9+。仅发送内置的合成对话。"""
import argparse
import collections
import concurrent.futures
import datetime
import hashlib
import http.client
import json
import math
import socket
import threading
import time


MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
METRICS = {
    "vllm:num_requests_waiting", "vllm:kv_cache_usage_perc",
    "vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total",
    "vllm:request_queue_time_seconds_sum", "vllm:request_queue_time_seconds_count",
    "sglang:num_queue_reqs", "sglang:cache_hit_rate",
    "sglang:queue_time_seconds_sum", "sglang:queue_time_seconds_count",
}


def prompt(index, layout):
    if layout == "repeat":
        return "请用一句话解释数据库索引。"
    material = "材料：表中有订单号、商品名和日期。订单号有唯一索引。\n" * 16
    question = f"问题{index}：请用一句话说明哪一列有唯一索引。\n"
    return material + question if layout == "material-first" else question + material


def events(response):
    """SSE以空行结束一个事件。忽略注释，把同一事件的多个data行拼在一起。"""
    data = []
    for raw in response:
        line = raw.decode("utf-8").rstrip("\r\n")
        if line.startswith("data:"):
            data.append(line[5:].lstrip(" "))
        elif not line and data:
            yield "\n".join(data)
            data.clear()


def read_stream(response, row, start):
    for data in events(response):
        if data == "[DONE]":
            if row["first_ms"] is None:
                return "empty"
            if row["finish"] != "stop":
                return "length" if row["finish"] == "length" else "bad_finish"
            return "ok"
        event = json.loads(data)
        if event.get("error"):
            return "stream_error"
        if event.get("id"):
            row["response_id"] = event["id"]
        usage = event.get("usage")
        if usage:
            row["prompt_tokens"] = usage.get("prompt_tokens")
            row["completion_tokens"] = usage.get("completion_tokens")
            details = usage.get("prompt_tokens_details") or {}
            row["cached_tokens"] = details.get("cached_tokens")
        for choice in event.get("choices", []):
            content = (choice.get("delta") or {}).get("content")
            if content and content.strip():
                now_ms = (time.monotonic() - start) * 1000
                if row["first_ms"] is None:
                    row["first_ms"] = now_ms
                if row["last_ms"] is not None:
                    gap = now_ms - row["last_ms"]
                    row["max_gap_ms"] = max(row["max_gap_ms"] or 0, gap)
                row["last_ms"] = now_ms
            if choice.get("finish_reason"):
                row["finish"] = choice["finish_reason"]
    return "missing_done"


def request(port, layout, index, epoch, timeout):
    body = json.dumps({
        "model": MODEL, "temperature": 0, "max_tokens": 48, "stream": True,
        "stream_options": {"include_usage": True},
        "messages": [{"role": "user", "content": prompt(index, layout)}],
    }).encode()
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    row = dict(kind="request", index=index, http=None, finish=None, first_ms=None,
               last_ms=None, max_gap_ms=None, prompt_tokens=None,
               completion_tokens=None, cached_tokens=None, response_id=None)
    start = time.monotonic()
    row["start_s"] = start - epoch
    try:
        connection.request("POST", "/v1/chat/completions", body,
                           {"Content-Type": "application/json"})
        with connection.getresponse() as response:
            row["http"] = response.status
            if response.status != 200:
                row["status"] = f"http_{response.status}"
            else:
                row["status"] = read_stream(response, row, start)
    except (TimeoutError, socket.timeout):
        row["status"] = "timeout"
    except (OSError, http.client.HTTPException) as error:
        row["status"] = type(error).__name__
    except (ValueError, TypeError, AttributeError):
        row["status"] = "invalid_event"
    finally:
        row["end_s"] = time.monotonic() - epoch
        connection.close()
    return row


def snapshot(port, epoch):
    """仅记录选定指标，标签用摘要区分序列，保留同实例多引擎的分界。"""
    sample = {"kind": "metrics", "start_s": time.monotonic() - epoch, "values": {}}
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        conn.request("GET", "/metrics")
        with conn.getresponse() as response:
            if response.status != 200:
                sample["error"] = f"http_{response.status}"
                return sample
            for raw in response:
                line = raw.decode().strip()
                name = line.split("{", 1)[0].split(" ", 1)[0]
                if name not in METRICS:
                    continue
                series, value = line.rsplit(None, 1)
                number = float(value)
                if math.isfinite(number):
                    key = name + "/" + hashlib.sha256(series[len(name):].encode()).hexdigest()[:12]
                    sample["values"][key] = number
            if not sample["values"]:
                sample["error"] = "no_matching_metrics"
    except (OSError, http.client.HTTPException, ValueError) as error:
        sample["error"] = type(error).__name__
    finally:
        conn.close()
    return sample


def summarize(rows):
    ok = [r for r in rows if r["status"] == "ok"]
    first = sorted(r["first_ms"] for r in ok)
    window = max(r["end_s"] for r in rows) - min(r["start_s"] for r in rows)
    counts = [r["completion_tokens"] for r in ok]
    measured = bool(ok) and all(type(n) is int and n >= 0 for n in counts)
    return dict(kind="summary", total=len(rows), success=len(ok),
                statuses=dict(collections.Counter(r["status"] for r in rows)),
                first_p50_ms=first[math.ceil(.50*len(ok))-1] if ok else None,
                first_p95_ms=first[math.ceil(.95*len(ok))-1] if ok else None,
                wall_s=window,
                success_per_s=len(ok)/window if window else None,
                output_tokens_per_s=sum(counts)/window if measured and window else None)


def run_group(port, concurrency, count, layout="repeat", timeout=30, metrics=False):
    epoch = time.monotonic()
    info = dict(concurrency=concurrency, layout=layout, port=port, model=MODEL, timeout_s=timeout,
                started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    samples = []
    stop = threading.Event()

    def watch():
        while not stop.wait(.5):
            samples.append(snapshot(port, epoch))

    if metrics:
        samples.append(snapshot(port, epoch))
        thread = threading.Thread(target=watch)
        thread.start()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            rows = list(pool.map(lambda i: request(port, layout, i, epoch, timeout), range(count)))
    finally:
        if metrics:
            stop.set()
            thread.join()
    if metrics:
        samples.append(snapshot(port, epoch))
    summary = summarize(rows)
    summary["metrics_samples"] = len(samples)
    summary["metrics_errors"] = sum("error" in s for s in samples)
    return [{**info, **row} for row in rows + samples + [summary]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True, help="本机独立测试服务端口")
    parser.add_argument("--requests", type=int, default=8, help="每组请求数")
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--layout", choices=["repeat", "material-first", "question-first"],
                        default="repeat")
    parser.add_argument("--timeout", type=float, default=30, help="单次套接字操作超时秒数")
    parser.add_argument("--metrics", action="store_true", help="额外采样同端口的/metrics")
    parser.add_argument("--output", required=True, help="新建JSONL文件，不覆盖已有数据")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or not 0 < args.timeout <= 600:
        parser.error("检查端口和超时秒数（0到600之间）")
    if not 1 <= args.requests <= 10000 or not all(
            1 <= c <= min(args.requests, 32) for c in args.concurrency):
        parser.error("每组1至10000条，并发1至32且不能超过请求数")
    try:
        output = open(args.output, "x", encoding="utf-8")
    except OSError as error:
        parser.error(str(error))
    failed = False
    with output:
        for concurrency in args.concurrency:
            records = run_group(args.port, concurrency, args.requests, args.layout,
                                args.timeout, args.metrics)
            for row in records:
                print(json.dumps(row), file=output)
            output.flush()
            summary = records[-1]
            print(json.dumps(summary, indent=2))
            failed |= summary["success"] != args.requests or summary["metrics_errors"] > 0
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
