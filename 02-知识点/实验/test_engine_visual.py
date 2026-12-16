"""核对离线图里六条轨迹及讲解所依赖的边界条件。"""
import json
from pathlib import Path
import unittest

from tiny_engine import demo


class EngineVisualTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        html = Path(__file__).resolve().parents[2] / "引擎逐轮推演.html"
        data = html.read_text(encoding="utf-8").split(
            '<script id="traces" type="application/json">', 1)[1]
        cls.traces = json.loads(data.split("</script>", 1)[0])

    def test_all_six_runs_match_engine(self):
        runs = {"base": (32, 4), "short": (31, 4), "extra": (32, 5)}
        self.assertEqual(set(self.traces), set(runs))
        for case, (a, cap) in runs.items():
            self.assertEqual(set(self.traces[case]), {"yield", "preempt"})
            for policy, rows in self.traces[case].items():
                with self.subTest(case=case, policy=policy):
                    actual = demo(policy=policy, a=a, capacity=cap)
                    self.assertEqual(rows, actual)
                    for req in rows[-1]["requests"].values():
                        self.assertTrue(req["done"])
                        self.assertEqual(req["outputs"], [2, 2])

    def test_identical_snapshots_shown_once(self):
        for case, pair in self.traces.items():
            # 第1轮共用一张图；两个变式直到完成也不分叉。
            self.assertEqual(pair["yield"][0], pair["preempt"][0])
            if case != "base":
                self.assertEqual(pair["yield"], pair["preempt"])
                self.assertEqual(len(pair["yield"]), 2)
        shorter = self.traces["short"]["yield"]
        self.assertEqual([r["work"] for r in shorter], [48, 2])
        self.assertEqual(shorter[1]["requests"]["A"]["blocks"], [0, 1])
        extra = self.traces["extra"]["yield"]
        self.assertEqual([r["work"] for r in extra], [49, 2])
        self.assertEqual(extra[1]["requests"]["A"]["blocks"], [0, 1, 4])

    def test_token_identity_survives_eviction(self):
        left, right = (self.traces["base"][key] for key in ("yield", "preempt"))
        self.assertEqual([r["work"] for r in left], [49, 1, 1])
        self.assertEqual([r["work"] for r in right], [49, 1, 18])
        self.assertEqual(left[1]["requests"]["B"]["outputs"], [2, 2])
        self.assertEqual(right[1]["requests"]["B"]["cached"], 0)
        self.assertEqual(right[1]["requests"]["B"]["outputs"], [2])
        self.assertEqual(right[2]["requests"]["B"]["replay"], 17)
        self.assertEqual(right[2]["requests"]["B"]["cached"], 18)


if __name__ == "__main__":
    unittest.main()
