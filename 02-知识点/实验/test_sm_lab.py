import contextlib
import io
import unittest

import sm_lab as lab


class SmLabTests(unittest.TestCase):
    def test_vector_boundaries(self):
        self.assertEqual(lab.vector(1000, 256), (4, 24, 7, 7))
        self.assertEqual(lab.vector(255, 256), (1, 1, 7, 30))
        self.assertEqual(lab.vector(256, 256), (1, 0, 7, 31))
        self.assertEqual(lab.vector(257, 256), (2, 255, 0, 0))
        self.assertEqual(lab.vector(33, 33), (1, 0, 1, 0))
        self.assertEqual(lab.vector(34, 33), (2, 32, 0, 0))

    def test_six_blocks(self):
        writers, counts = lab.matrix(16, 4)
        self.assertEqual(writers[4, 34], [lab.Owner(2, 1, 2, 0, 0, 2)])
        self.assertEqual(writers[1, 0], [lab.Owner(0, 0, 0, 1, 0, 16)])
        self.assertEqual(writers[2, 0], [lab.Owner(0, 0, 0, 2, 1, 0)])
        self.assertEqual([counts[x, y, w] for y in range(2) for x in range(3)
                          for w in range(2)], [32, 32, 32, 32, 6, 6, 16, 0, 16, 0, 3, 0])
        self.assertIn((2, 1, 1), counts)

    def test_shapes_cover_all_positions_exactly_once(self):
        for width, height in [(1, 1), (35, 5), (16, 4), (8, 8), (32, 2), (64, 16)]:
            writers, counts = lab.matrix(width, height)
            self.assertEqual(len(writers), 175)
            self.assertEqual(sum(counts.values()), 175)
            self.assertTrue(all(len(v) == 1 for v in writers.values()))
            for (r, c), (who,) in writers.items():
                self.assertEqual(divmod(c, width), (who.bx, who.tx))
                self.assertEqual(divmod(r, height), (who.by, who.ty))
                self.assertEqual(who.warp * 32 + who.lane, who.ty * width + who.tx)

    def test_all_dot_products(self):
        a = [list(range(i, i + 4)) for i in range(1, 21, 4)]
        b = [list(range(i, i + 35)) for i in range(1, 5)]
        for r, left in enumerate(a):
            for c, right in enumerate(zip(*b)):
                self.assertEqual(sum(lab.products(r, c)), sum(x*y for x, y in zip(left, right)))
        self.assertEqual(lab.products(4, 34), [595, 648, 703, 760])
        self.assertEqual(sum(lab.products(4, 34)), 2706)

    def test_stride_bug_counts_positions_not_extra_writes(self):
        writers, counts = lab.matrix(16, 4, bug=True)
        self.assertEqual(sum(not v for v in writers.values()), 55)
        self.assertEqual(sum(len(v) > 1 for v in writers.values()), 80)
        self.assertEqual(len(writers[0, 4]), 2)
        self.assertEqual(len(writers[0, 8]), 3)
        self.assertFalse(writers[4, 34])
        self.assertEqual(sum(counts.values()), 240)
        self.assertEqual(lab.matrix(8, 8), lab.matrix(8, 8, bug=True))

    def test_occupancy_bounds(self):
        self.assertEqual(lab.limits("SM80", 256, 32, 32), ((32, 8, 8, 8, 4), 32))
        self.assertEqual(lab.limits("SM90", 256, 32, 32), ((32, 8, 8, 8, 6), 48))
        for arch in lab.SM_KIB:
            self.assertEqual(lab.limits(arch, 256, 64, 32)[1], 32)
            self.assertEqual(lab.limits(arch, 256, 32, 0)[1], 64)
            self.assertEqual(lab.limits(arch, 1024, 65, 0)[1], 0)
            self.assertEqual(lab.limits(arch, 33, 32, 0)[1], 64)
            self.assertEqual(lab.limits(arch, 1, 32, 0)[1], 32)

    def test_one_kib_reservation(self):
        for arch, capacity in (("SM80", 164), ("SM90", 228)):
            self.assertEqual(lab.limits(arch, 32, 32, capacity - 1)[1], 1)
            self.assertEqual(lab.limits(arch, 32, 32, capacity)[1], 0)

    def test_out_of_range(self):
        for args in [(0, 1), (1, 0), (-5, 1), (33, 32)]:
            with self.assertRaises(ValueError):
                lab.matrix(*args)
        for args in [("SM80", 0, 1, 1), ("SM90", 1025, 1, 1), ("SM90", 64, 0, 0),
                     ("SM90", 1, 256, 0), ("SM80", 1, 1, -1), ("SM99", 1, 1, 1)]:
            with self.assertRaises(ValueError):
                lab.limits(*args)
        with self.assertRaises(ValueError):
            lab.vector(0, 32)
        for row, col in [(-1, 0), (0, 35), (5, 0)]:
            with self.assertRaises(ValueError):
                lab.products(row, col)

    def test_cli_outcomes(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            self.assertEqual(lab.main([]), 0)
            self.assertEqual(lab.main(["--bug"]), 1)
            self.assertEqual(lab.main(["--shared-kib", "164"]), 0)
            with self.assertRaises(SystemExit) as error:
                lab.main(["--threads", "1025"])
            self.assertEqual(error.exception.code, 2)
        self.assertIn("不能按此配置启动", out.getvalue())
        self.assertIn("占用率上界75.00%", out.getvalue())
        self.assertIn("争写80个位置", out.getvalue())


if __name__ == "__main__":
    unittest.main()
