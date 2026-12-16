"""两副本流式故障实验。默认只启动两个临时的本机模拟服务。"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import http.server
import json
import math
from pathlib import Path
import threading
import time

import stream_bench as client


class Demo(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        with self.server.lock:
            self.server.count += 1
            n = self.server.count
        self.wfile.write(b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n')
        self.wfile.flush()
        time.sleep(.165 if self.server.slow else .015)
        self.wfile.write(b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n')
        self.wfile.flush()
        time.sleep(.005)
        self.wfile.write(b'data: {"choices":[{"delta":{"content":"b"},"finish_reason":"stop"}]}\n\n')
        if not (self.server.slow and n % 5 == 0):
            self.wfile.write(b'data: [DONE]\n\n')
        self.wfile.flush()


@contextmanager
def replica(slow=False):
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Demo) as server:
        server.slow, server.count, server.lock = slow, 0, threading.Lock()
        thread = threading.Thread(target=server.serve_forever, args=(.02,), daemon=True)
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join()


def play(ports, count, gap_ms, phase):
    """按原定时刻提交。记录客户端落后时间，不拿未发出的等待冒充引擎耗时。"""
    def one(idx):
        slot = idx % len(ports)
        row = client.request(ports[slot], "repeat", idx, epoch, timeout=15)
        scheduled = idx * gap_ms
        return dict(phase=phase, index=idx, replica="AB"[slot], scheduled_ms=scheduled,
                    lag_ms=round(max(0, row["start_s"] * 1000 - scheduled), 3),
                    http=row["http"], status=row["status"], finish=row["finish"],
                    first_ms=None if row["first_ms"] is None else round(row["first_ms"], 3),
                    total_ms=round((row["end_s"] - row["start_s"]) * 1000, 3),
                    prompt_tokens=row["prompt_tokens"], completion_tokens=row["completion_tokens"],
                    cached_tokens=row["cached_tokens"])

    with ThreadPoolExecutor(max_workers=16) as pool:
        tasks = []
        epoch = time.monotonic()
        for idx in range(count):
            time.sleep(max(0, epoch + idx * gap_ms / 1000 - time.monotonic()))
            tasks.append(pool.submit(one, idx))
        return [t.result() for t in tasks]


def report(rows, target):
    ok = [r for r in rows if r["status"] == "ok"]
    times = sorted(r["first_ms"] for r in ok)
    return dict(sent=len(rows), http200=sum(r["http"] == 200 for r in rows), ok=len(ok),
                on_time=sum(t <= target for t in times),
                p95_ms=times[math.ceil(.95 * len(times)) - 1] if times else None,
                max_lag_ms=max(r["lag_ms"] for r in rows),
                errors=dict(Counter(r["status"] for r in rows if r["status"] != "ok")))


def run(args):
    if args.ports:
        yield play(args.ports, args.requests, args.gap_ms, "local")
        return
    for phase in ("baseline", "incident", "recovery"):
        with replica() as a, replica(phase == "incident") as b:
            yield play([a, b], args.requests, args.gap_ms, phase)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ports", nargs="+", type=int, help="显式选用1或2个已获授权的本机测试服务端口")
    p.add_argument("--requests", type=int, default=30, help="每轮请求数")
    p.add_argument("--gap-ms", type=int, default=40, help="计划发起间隔，毫秒")
    p.add_argument("--target-ms", type=int, default=120, help="成功首段的达标时限，毫秒")
    p.add_argument("--output", type=Path, help="另存JSONL，不覆盖已有文件")
    args = p.parse_args()
    if args.ports and (len(args.ports) not in (1, 2) or len(set(args.ports)) != len(args.ports)
                       or not all(1 <= n <= 65535 for n in args.ports)):
        p.error("请填1或2个不同的有效端口")
    if not (10 <= args.requests <= 240 and args.requests % 10 == 0
            and 10 <= args.gap_ms <= 2000 and args.target_ms > 0):
        p.error("请求数取10到240之间的10的倍数，间隔取10到2000毫秒，首段时限须为正")
    try:
        output = args.output.open("x", encoding="utf-8") if args.output else None
    except OSError as error:
        p.error(str(error))
    failed = False
    try:
        for rows in run(args):
            if output:
                for row in rows:
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
                output.flush()
            print(rows[0]["phase"], "首段时限", args.target_ms, "ms")
            for name in ("A", "B", "all"):
                sample = [r for r in rows if name == "all" or r["replica"] == name]
                if sample:
                    print(name, json.dumps(report(sample, args.target_ms)))
            if any(r["lag_ms"] >= args.gap_ms for r in rows):
                print("发压端落后至少一个间隔，请检查实际到达节奏")
            if args.ports:
                failed |= any(r["status"] != "ok" for r in rows)
    finally:
        if output:
            output.close()
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
