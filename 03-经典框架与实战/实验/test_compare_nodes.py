import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import compare_nodes as nodes
import stream_bench as bench


class NodeTest(unittest.TestCase):
    def setUp(self):
        self.a, self.b = nodes.demo(False), nodes.demo(True)

    def test_tail_and_losses(self):
        lines = nodes.compare(self.a, self.b, 120)
        self.assertIn("未成功编号 [18, 19]", lines[-1])
        self.assertIn("120.0ms  达标 20/20  达标/秒 2.00", lines[-2])
        self.assertIn("80.0ms  达标 18/20  达标/秒 1.80", lines[-1])
        self.assertIn("达标 18/20", nodes.compare(self.a, self.b, 119)[-2])

    def test_unknown_counts(self):
        self.b[1].update(prompt_tokens=None, completion_tokens=None)
        lines = nodes.compare(self.a, self.b, 120)
        self.assertIn("部分输入用量缺失", lines[1])
        self.assertIn("输出token/秒 未知", lines[-1])

    def test_no_success(self):
        for row in self.a[:-1]:
            row.update(status="timeout", first_ms=None, http=None, finish=None)
        self.a[-1].update(bench.summarize(self.a[:-1]))
        self.assertIn("P95 未知  达标 0/20", nodes.compare(self.a, self.b, 120)[-2])

    def test_validate(self):
        for bad in [self.b[:-1], self.b[1:], self.b * 2, [], [self.b[0]] * 20 + self.b[-1:]]:
            with self.assertRaises(ValueError):
                nodes.compare(self.a, bad, 120)
        for key, val in [("http", 500), ("end_s", -1), ("first_ms", None), ("status", "timeout"),
                         ("started_utc", "mix"), ("prompt_tokens", 23), ("first_ms", 510)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                nodes.compare(self.a, [{**self.b[0], key: val}] + self.b[1:], 120)

    def test_workload(self):
        for key in nodes.FIELDS:
            with self.assertRaises(ValueError):
                nodes.compare(self.a, [{**r, key:"other"} for r in self.b], 120)
        self.b.pop(-2)
        self.b[-1].update(bench.summarize(self.b[:-1]))
        with self.assertRaises(ValueError):
            nodes.compare(self.a, self.b, 120)

    def test_wall_time_and_concurrency(self):
        self.b[-1]["wall_s"] = .5
        with self.assertRaisesRegex(ValueError, "时间窗口"):
            nodes.compare(self.a, self.b, 120)
        self.b[-1]["wall_s"] = 10
        self.b[1]["start_s"] = .45
        with self.assertRaisesRegex(ValueError, "并发"):
            nodes.compare(self.a, self.b, 120)
        # 并发2允许两条重叠。下一条恰在上一条结束时开始，不算重叠。
        for row in self.a + self.b:
            row["concurrency"] = 2
        self.assertIn("达标 18/20", nodes.compare(self.a, self.b, 120)[-1])

    def test_socket_timeout_and_legacy_records(self):
        for row in self.b:
            row["timeout_s"] = .01
        with self.assertRaisesRegex(ValueError, "超时"):
            nodes.compare(self.a, self.b, 120)
        for row in self.b:
            row.pop("timeout_s")
        self.assertIn("未记录", nodes.compare(self.a, self.b, 120)[0])
        self.b[0]["timeout_s"] = 30
        with self.assertRaises(ValueError):
            nodes.compare(self.a, self.b, 120)
        for row in self.b:
            row["timeout_s"] = float("nan")
        with self.assertRaisesRegex(ValueError, "超时"):
            nodes.compare(self.a, self.b, 120)

    def test_metrics_match_raw_samples(self):
        sample = {k: self.b[0][k] for k in nodes.IDENTITY}
        sample.update(kind="metrics", timeout_s=self.b[0]["timeout_s"])
        self.b[-1].update(metrics_samples=2, metrics_errors=1)
        self.b[-1:-1] = [sample, dict(sample, error="http_500")]
        lines = nodes.compare(self.a, self.b, 120)
        self.assertIn("指标采样开关不同", lines[0])
        self.assertIn("未采样", lines[-2])
        self.assertIn("指标采样2次，错误1次", lines[-1])
        self.b[-1]["metrics_errors"] = 0
        with self.assertRaisesRegex(ValueError, "指标"):
            nodes.compare(self.a, self.b, 120)
        del self.b[-3:-1]
        with self.assertRaisesRegex(ValueError, "指标"):
            nodes.compare(self.a, self.b, 120)

    def test_stream_bench_json_roundtrip(self):
        def request(port, layout, index, epoch, timeout):
            return {k: v for k, v in self.a[index].items() if k not in nodes.IDENTITY + ("timeout_s",)}
        with patch.object(bench, "request", request), patch.object(bench, "snapshot", return_value={"kind":"metrics"}):
            a = bench.run_group(8000, 1, 3, timeout=2.5, metrics=True) + bench.run_group(8000, 2, 4)
            b = bench.run_group(30000, 2, 4) + bench.run_group(30000, 1, 3, timeout=2.5)
        self.assertTrue(all(r["timeout_s"] == (2.5 if r["concurrency"] == 1 else 30) for r in a+b))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"sample.jsonl"
            p.write_text("".join(json.dumps(r)+"\n" for r in a), encoding="utf-8")
            lines = nodes.compare(nodes.load(p), b, 120)
        self.assertEqual(6, len(lines))
        self.assertIn("达标 3/3", lines[2])
        self.assertIn("达标 4/4", lines[5])


if __name__ == "__main__":
    unittest.main()
