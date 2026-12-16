"""本机合成流测试。--demo打印一次完整请求与两组统计，不接触真实模型。"""
import contextlib
import http.server
import io
import json
import sys
import threading
import time
import unittest
from unittest.mock import mock_open, patch
from pathlib import Path

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import stream_bench as bench


ROLE = b': ping\r\n\r\ndata: {"choices":[{"delta":{"role":"assistant"}}]}\r\n\r\n'
TEXT = b'data: {"id":"demo-01","choices":[{"delta":{"content":"a"}}]}\n\n'
STOP = b'data: {"choices":[{"delta":{"content":"b"},"finish_reason":"stop"}]}\n\n'
USAGE = (b'data: {"choices":[],\n'
         b'data: "usage":{"prompt_tokens":16,"completion_tokens":2,'
         b'"prompt_tokens_details":{"cached_tokens":8}}}\n\n')
DONE = b'data: [DONE]\n\n'
FULL = ROLE + TEXT + STOP + USAGE + DONE


class Fake(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path != "/metrics":
            self.send_error(404)
            return
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'vllm:num_requests_waiting{engine="0"} 0.0\n'
                         b'sglang:cache_hit_rate{instance="test name"} 0.5\n'
                         b'ignored_value 10\n')

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path != "/v1/chat/completions" or not data["stream_options"]["include_usage"]:
            self.send_error(400)
            return
        self.send_response(self.server.status)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for event in self.server.frames:
            self.wfile.write(event)
            self.wfile.flush()
            time.sleep(.003)


@contextlib.contextmanager
def local_service(frames=(ROLE, TEXT, STOP, USAGE, DONE), status=200):
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Fake) as server:
        server.frames = frames
        server.status = status
        worker = threading.Thread(target=server.serve_forever, args=(.01,))
        worker.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            worker.join()


def parse(payload):
    row = dict(first_ms=None, last_ms=None, max_gap_ms=None, finish=None)
    row["status"] = bench.read_stream(io.BytesIO(payload), row, time.monotonic())
    return row


class StreamTests(unittest.TestCase):
    def test_first_is_nonblank_and_usage_arrives_later(self):
        empty = b'data: {"choices":[{"delta":{"content":" "}}]}\n\n'
        with patch.object(bench.time, "monotonic", side_effect=[2, 2.25, 2.5]):
            row = parse(empty + FULL)
        self.assertEqual((row["first_ms"], row["max_gap_ms"]), (250, 250))
        self.assertEqual((row["prompt_tokens"], row["completion_tokens"], row["cached_tokens"]),
                         (16, 2, 8))
        self.assertEqual(row["status"], "ok")

    def test_incomplete_or_rejected(self):
        for payload, status in [(ROLE + DONE, "empty"), (TEXT + STOP, "missing_done"),
                                (TEXT + DONE, "bad_finish"), (FULL.replace(b"stop", b"length"), "length"),
                                (b'data: {"error":"bad"}\n\n', "stream_error")]:
            with self.subTest(status=status):
                self.assertEqual(parse(payload)["status"], status)

    def test_loopback(self):
        with local_service() as port:
            for concurrency in (1, 4):
                records = bench.run_group(port, concurrency, 8, metrics=True)
                summary = records[-1]
                self.assertEqual(summary["success"], 8)
                self.assertGreater(summary["output_tokens_per_s"], 0)
                self.assertEqual(summary["metrics_errors"], 0)
                self.assertEqual(len(records[8]["values"]), 2)
                self.assertNotIn("test name", str(records))
                self.assertNotIn(bench.prompt(0, "repeat"), str(records))

    def test_request_failures_count_in_total(self):
        for code, frames, reason in [(400, (), "http_400"), (200, [b"data: bad\n\n"], "invalid_event")]:
            with local_service(frames, code) as port:
                summary = bench.run_group(port, 1, 2)[-1]
                self.assertEqual(summary["total"], 2)
                self.assertEqual(summary["statuses"], {reason: 2})
                self.assertIsNone(summary["first_p95_ms"])
                self.assertIsNone(summary["output_tokens_per_s"])

    def test_aggregate_includes_failed_wall_time(self):
        rows = [dict(status="ok", start_s=0, end_s=1, first_ms=i, completion_tokens=2)
                for i in range(1, 21)]
        rows.append(dict(status="timeout", start_s=.2, end_s=4))
        summary = bench.summarize(rows)
        self.assertEqual(summary["first_p50_ms"], 10)
        self.assertEqual(summary["first_p95_ms"], 19)
        self.assertEqual(summary["success_per_s"], 5)
        self.assertEqual(summary["output_tokens_per_s"], 10)
        rows[0]["completion_tokens"] = None
        self.assertIsNone(bench.summarize(rows)["output_tokens_per_s"])

    def test_cli_writes_json_lines_and_reports_failures(self):
        for frames, expected_exit in [([FULL], 0), ([TEXT, STOP], 1)]:
            with local_service(frames) as port:
                sink = mock_open()
                args = ["stream_bench.py", "--port", str(port), "--requests", "4",
                        "--metrics", "--output", "demo.jsonl"]
                with patch.object(sys, "argv", args), patch("builtins.open", sink):
                    with contextlib.redirect_stdout(io.StringIO()):
                        self.assertEqual(bench.main(), expected_exit)
                sink.assert_called_once_with("demo.jsonl", "x", encoding="utf-8")
                lines = "".join(c.args[0] for c in sink().write.call_args_list)
                records = [json.loads(line) for line in lines.splitlines()]
                summaries = [r for r in records if r["kind"] == "summary"]
                self.assertEqual([r["concurrency"] for r in summaries], [1, 4])
                self.assertEqual([r["success"] for r in summaries],
                                 [4, 4] if not expected_exit else [0, 0])
                self.assertEqual(sum(r["kind"] == "request" for r in records), 8)

    def test_layouts(self):
        a = bench.prompt(1, "material-first")
        b = bench.prompt(2, "material-first")
        self.assertEqual(a[:100], b[:100])
        self.assertNotEqual(a, b)
        self.assertNotEqual(bench.prompt(1, "question-first")[:100],
                            bench.prompt(2, "question-first")[:100])


def demo():
    print("本机合成流，耗时随系统调度变化，不能据此判断真实模型性能。")
    with local_service() as port:
        for concurrency in (1, 4):
            records = bench.run_group(port, concurrency, 8, metrics=True)
            for row in [records[0], records[8], records[-1]]:
                print(json.dumps(row, indent=2))
    with local_service(frames=(ROLE, TEXT, STOP)) as port:
        print(json.dumps(bench.run_group(port, 1, 1)[-1], indent=2))


if __name__ == "__main__":
    if sys.argv[1:] == ["--demo"]:
        demo()
    else:
        unittest.main()
