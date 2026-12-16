"""课文里的数来自独立的手算，测试同时检查来源、方向和轮次。"""
import math
import unittest

from collective_step import (FULL, combine, hierarchical, queue_bytes, ring,
                             schedule, totals, tree, value)


class TestCollectiveStep(unittest.TestCase):
    def test_no_missing_or_double_counting(self):
        self.assertEqual(value(FULL), 136)
        self.assertEqual(value(FULL) / 16, 8.5)
        with self.assertRaises(ValueError):
            combine(0b101, 0b011)
        for alternate in (False, True):
            state, events = ring(alternate)
            self.assertEqual(state, [[FULL] * 16] * 16)
            self.assertEqual(len(events), 480)
            for event in events:
                self.assertEqual(bin(event.after).count('1'),
                                 event.step + 1 if event.phase == "归约" else 16)

    def test_round_and_block(self):
        _, events = ring()
        self.assertEqual([(h.dst, h.block) for h in events[:16]],
                         [((r + 1) % 16, r) for r in range(16)])
        self.assertEqual({(h.dst, h.block) for h in events if h.phase == "归约" and h.step == 15},
                         {(r, (r + 1) % 16) for r in range(16)})
        self.assertEqual([(h.phase, h.step, h.src, h.dst, value(h.before), value(h.after))
                          for h in events if h.block == 0 and h.src in (7, 15)],
                         [("归约", 8, 7, 8, 36, 45), ("收集", 1, 15, 0, 136, 136),
                          ("收集", 9, 7, 8, 136, 136)])

    def test_crossing_edges(self):
        for layout, per_direction in ((False, 120), (True, 960)):
            _, events = ring(layout)
            self.assertEqual(totals(events), (per_direction,) * 2)
            for rank in range(16):
                self.assertEqual(sum(e.mib for e in events if e.src == rank), 120)

    def test_tree_dependencies(self):
        state, events = tree()
        self.assertEqual(state, [FULL] * 16)
        self.assertEqual(totals(events), (64, 64))
        self.assertEqual([(e.src, e.dst, value(e.before)) for e in events
                          if e.src // 8 != e.dst // 8], [(8, 0, 100), (0, 8, 136)])
        self.assertEqual(len(events), 30)

    def test_hierarchical_pairs(self):
        state, events = hierarchical()
        self.assertEqual(state, [[FULL] * 8] * 16)
        self.assertEqual(totals(events), (64, 64))
        self.assertEqual({(h.src, h.dst, h.mib, value(h.before)) for h in events},
                         {(r, (r + 8) % 16, 8, 36 if r < 8 else 100) for r in range(16)})

    def test_queue_growth_and_drain(self):
        self.assertEqual(queue_bytes(), 500000)
        self.assertEqual(queue_bytes(320, 200, 8, 300000), 420000)
        self.assertEqual(queue_bytes(0, 200, 25, 500000), 0)
        self.assertEqual(queue_bytes(200, 200, 20, 200), 200)

    def test_three_buckets(self):
        self.assertEqual(schedule(), ([(10, 16), (16, 22), (22, 28)], 6))
        self.assertEqual(schedule(service=(6, 9, 6)), ([(10, 16), (16, 25), (25, 31)], 9))
        self.assertEqual(schedule(h=(2, 7, 10)), schedule())
        self.assertEqual(schedule(a=(10, 16, 25)), ([(10, 16), (16, 22), (25, 31)], 6))

    def test_invalid_data(self):
        for x in (math.nan, math.inf, -1):
            with self.assertRaises(ValueError):
                queue_bytes(duration_us=x)
            with self.assertRaises(ValueError):
                schedule(service=(6, x, 6))
        with self.assertRaises(ValueError):
            schedule(h=(1, 2))


if __name__ == "__main__":
    unittest.main()
