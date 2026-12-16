"""只校验手算、环上每一步和离线命令。"""
import contextlib
import io
import itertools
import unittest

import rdma_lab as lab


class QueueTests(unittest.TestCase):
    def test_write_does_not_consume_a_receive(self):
        h = lab.Receiver()
        self.assertIn("没有通知", h.write("H0", 7, False))
        self.assertEqual((h.credits, h.slots), (1, {"H0": 7}))
        self.assertIn("未提交", h.write("H0", 8, True))
        with self.assertRaises(ValueError):
            h.release("H0", 6)
        self.assertEqual((h.credits, h.slots), (1, {"H0": 7}))

    def test_independent_credit_and_slot(self):
        h = lab.Receiver()
        h.write("H0", 8, True)
        self.assertIn("等待", h.write("H1", 9, True))
        self.assertEqual(h.slots, {"H0": 8})
        h.repost()
        self.assertIn("收到通知", h.write("H1", 9, True))
        self.assertEqual(h.slots, {"H0": 8, "H1": 9})
        h.release("H0", 8)
        self.assertEqual((h.credits, h.slots), (0, {"H1": 9}))


class ArithmeticTests(unittest.TestCase):
    def test_one_way(self):
        d = lab.link(64, 200, 4194.304)
        self.assertAlmostEqual(d["GBps"], 16)
        self.assertAlmostEqual(d["Gbps"], 128)
        self.assertAlmostEqual(d["ratio"], 0.64)
        self.assertAlmostEqual(d["floor_ms"], 2.68435456)
        self.assertAlmostEqual(lab.link(64, 200, 2000)["Gbps"], 268.435456)
        self.assertAlmostEqual(lab.link(4 / 1024, 200, 1)["floor_ms"], 0.00016384)

    def test_reduce_and_gather_trace(self):
        d = lab.ring(4)
        self.assertEqual([row[2] for row in d["trace"]], [
            (1, 3, 3, 4), (1, 3, 6, 4), (1, 3, 6, 10),
            (10, 3, 6, 10), (10, 10, 6, 10), (10, 10, 10, 10)])
        self.assertAlmostEqual(d["busbw"], 24)

    def test_ring_volume_and_layout(self):
        for ranks, layout, size in itertools.product(lab.RANKS, ("grouped", "alternating"), (1 / 128, 1, 64)):
            with self.subTest(ranks=ranks, layout=layout, size=size):
                d = lab.ring(ranks, layout, size)
                self.assertEqual(d["sum"], sum(range(1, ranks + 1)))
                self.assertEqual(len(d["trace"]), 2 * (ranks - 1))
                total = int(size * lab.MIB * 2 * (ranks - 1) / ranks)
                self.assertEqual(d["sent_bytes"], [total] * ranks)
                edges = 1 if layout == "grouped" else ranks // 2
                self.assertEqual(d["cross_bytes"], {"AH": edges * total, "HA": edges * total})
        self.assertAlmostEqual(lab.ring(16)["cross_gbps"], 240)
        self.assertAlmostEqual(lab.ring(16, "alternating")["cross_gbps"], 1920)
        self.assertAlmostEqual(lab.ring(16, time_us=6291.456)["busbw"], 20)

    def test_synchronous_step(self):
        d = lab.training_step(40, 24, 12)
        self.assertEqual((d["h_wait"], d["a_wait"], d["step_ms"]), (16, 0, 52))
        self.assertAlmostEqual(d["samples_s"], 64 / 0.052)
        self.assertEqual(lab.training_step(40, 12, 12)["step_ms"], 52)
        self.assertEqual(lab.training_step(24, 40, 12)["a_wait"], 16)
        self.assertEqual(lab.training_step(40, 24, 6)["step_ms"], 46)

    def test_bad_inputs(self):
        for bad in (0, -1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                lab.link(64, 200, bad)
            with self.assertRaises(ValueError):
                lab.ring(4, size_mib=bad)
        for args in [(3,), (32,), (2, "unknown"), (16, "grouped", 1 / lab.MIB)]:
            with self.assertRaises(ValueError):
                lab.ring(*args)

    def test_cli(self):
        for argv, marker in [([], "第9轮"), (["link", "--time-us", "2000"], "268.44"),
                             (["ring", "--ranks", "16"], "超过题设"),
                             (["step", "--tail-ms", "6"], "1391.30")]:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                lab.main(argv)
            self.assertIn(marker, out.getvalue())


if __name__ == "__main__":
    unittest.main()
