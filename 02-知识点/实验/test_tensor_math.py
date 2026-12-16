import unittest

import tensor_math as tm


class PrecisionTest(unittest.TestCase):
    def test_even_ties_and_neighbors(self):
        u = 1 / 256
        for sign in (-1, 1):
            self.assertEqual(tm.bf16(sign * (1 + u)), sign)
            self.assertEqual(tm.bf16(sign * (1 + 3*u)), sign * (1 + 4*u))
            self.assertEqual(tm.bf16(sign * (1 + u + 2**-22)), sign * (1 + 2*u))
            self.assertEqual(tm.bf16(sign * (1 + u - 2**-22)), sign)
        self.assertEqual(tm.bf16(0), 0)
        self.assertEqual(tm.bf16(2 - u), 2)
        self.assertEqual(tm.fp32(1 + 2**-25), 1)
        for x in (float("nan"), float("inf"), -float("inf")):
            with self.assertRaises(ValueError):
                tm.bf16(x)

    def test_matrix_rounding(self):
        full = tm.multiply(tm.A, tm.B, tm.fp32)
        self.assertEqual(full, [[1.015625, 2.0546875], [0, -2]])
        a, b = tm.to_bf16(tm.A), tm.to_bf16(tm.B)
        result = tm.multiply(a, b, tm.fp32)
        self.assertEqual(result, [[1.01171875, 2.046875], [0, -2]])
        self.assertEqual(tm.to_bf16(result), [[1.015625, 2.046875], [0, -2]])

    def test_round_after_each_step(self):
        first = tm.to_bf16(tm.A)[0]
        self.assertEqual(tm.partials(first, [1]*4, tm.bf16), [1]*4)
        self.assertEqual(tm.partials(first, [1]*4, tm.fp32),
                         [1, 1.00390625, 1.0078125, 1.01171875])
        self.assertEqual(tm.partials(first[::-1], [1]*4, tm.bf16)[-1], 1.015625)

    def test_reject_bad_shape(self):
        for a, b in (([], tm.B), (tm.A, []), ([[1]], tm.B), ([[1, 2]], [[1], [1, 2]])):
            with self.assertRaises(ValueError):
                tm.multiply(a, b, tm.fp32)


class LayoutTest(unittest.TestCase):
    def test_chapter_one_score(self):
        row = [17, 18, 19, 20] + [0] * 12
        col = [35, 36, 37, 38] + [0] * 12
        self.assertEqual(tm.to_bf16([row, col]), [row, col])
        score = tm.partials(row, col, tm.fp32)[-1]
        self.assertEqual(score, 2706)
        self.assertEqual(tm.bf16(score), 2704)
        self.assertIn((4, 34 - 32), tm.output_positions(17))

    def test_all_accumulators_covered_once(self):
        positions = [p for i in range(32) for p in tm.output_positions(i)]
        self.assertCountEqual(positions, [(r, c) for r in range(16) for c in range(8)])
        self.assertEqual(tm.output_positions(5), [(1, 2), (1, 3), (9, 2), (9, 3)])
        for bad in (-1, 32, 1.5):
            with self.assertRaises(ValueError):
                tm.output_positions(bad)

    def test_work(self):
        self.assertEqual(tm.work(1), (33554432, 33570816))
        self.assertEqual(tm.work(128), (4294967296, 34 * 2**20))
        self.assertEqual(tm.work(512), (17179869184, 40 * 2**20))
        self.assertEqual(tm.work(16, 16, 8), (4096, 1024))
        with self.assertRaises(ValueError):
            tm.work(0)


if __name__ == "__main__":
    unittest.main()
