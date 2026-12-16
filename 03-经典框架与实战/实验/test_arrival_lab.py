"""定时到达练习。实发路径只访问本次测试创建的环回模拟服务。"""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arrival_lab as lab
from test_stream_bench import local_service


class ArrivalTests(unittest.TestCase):
    def test_busy(self):
        for tp, wait, first, passed in ((2, 20, 116, 16), (4, 76, 306, 6), (8, 220, 857, 2)):
            rows = lab.simulate(tp, 25)
            self.assertEqual(rows[4]["queue_ms"], wait)
            s = lab.summarize(rows)
            self.assertEqual((s["first_p95_ms"], s["timing_pass"]), (first, passed))
            self.assertEqual(len({r["group"] for r in rows}), 8 // tp)

    def test_idle_and_faster(self):
        for tp, first in ((2, 56), (4, 40), (8, 32)):
            rows = lab.simulate(tp, 100)
            self.assertTrue(all(r["queue_ms"] == 0 and r["first_ms"] == first for r in rows))
        self.assertEqual(lab.summarize(lab.simulate(4, 25, 2))["first_p95_ms"], 82)
        self.assertEqual(lab.summarize(lab.simulate(4, 25, 1, 2))["timing_pass"], 8)

    def test_missed(self):
        with patch.object(lab.time, "monotonic", return_value=.101), patch.object(lab.bench, "request") as send:
            miss = lab.dispatch(1, 1, 25, 0)
            self.assertEqual(miss["status"], "missed")
            send.assert_not_called()
        self.assertIsNone(lab.summarize([miss])["first_p95_ms"])
        rows = [miss] + [dict(status="ok", dispatch_lag_ms=0, first_ms=a, total_ms=b)
                         for a,b in [(120, 200), (121, 140), (50, 201)]]
        self.assertEqual(lab.summarize(rows)["timing_pass"], 1)

    def run_cli(self, *args):
        with patch.object(sys, "argv", ["arrival_lab", *args]), redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
            return lab.main()

    def test_guard(self):
        with patch.object(lab, "live") as live:
            self.assertEqual(self.run_cli(), 0)
            for args in (["--port", "8000"], ["--live"], ["--interval-ms", "0"],
                         ["--liv", "--port", "8000", "--output", "x"],
                         ["--live", "--port", "8000", "--output", "x", "--local-speed", "2"]):
                with self.assertRaises(SystemExit):
                    self.run_cli(*args)
            live.assert_not_called()

    def test_loopback(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temp, local_service() as port:
            path = Path(temp) / "record.json"
            args = ["--live", "--port", str(port), "--interval-ms", "100", "--output", str(path)]
            self.assertEqual(self.run_cli(*args), 0)
            report = json.loads(path.read_text())
            self.assertEqual(report["summary"]["status"], {"ok": 16})
            self.assertEqual([r["scheduled_ms"] for r in report["requests"]], list(range(0, 1600, 100)))
            self.assertTrue(all(r["completion_tokens"] == 2 for r in report["requests"]))
            with self.assertRaises(SystemExit), patch.object(lab,"live",side_effect=AssertionError):
                self.run_cli(*args)
            self.assertEqual(json.loads(path.read_text()), report)


if __name__ == "__main__":
    unittest.main()
