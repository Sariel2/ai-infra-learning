import math
import random
import unittest

from online_attention import causal


def reference(q, k, v):
    scores = [[sum(a*b for a, b in zip(x, y)) / math.sqrt(len(x))
               for y in k] for x in q]
    output = []
    for i, row in enumerate(scores):
        valid = row[:i+1]
        peak = max(valid)
        p = [math.exp(s - peak) for s in valid]
        output.append([sum(w*x for w, x in zip(p, col))/sum(p) for col in zip(*v)])
    return output


class CausalTest(unittest.TestCase):
    def test_against_materialized_matrix(self):
        rng = random.Random(5)
        for n in (1, 3, 8, 17):
            def inputs(d):
                return [[rng.uniform(-5, 5) for _ in range(d)] for _ in range(n)]
            q, k, v = inputs(4), inputs(4), inputs(3)
            expected = reference(q, k, v)
            for block in (1, 2, 3, 4, 16, 32):
                got = causal(q, k, v, block)
                self.assertEqual(len(got), n)
                for a, b in zip(got, expected):
                    self.assertEqual(len(a), 3)
                    for x, y in zip(a, b):
                        self.assertAlmostEqual(x, y, places=12)

    def test_large_common_offset(self):
        for base in (-1000, 0, 1000):
            q = [[1.]] * 4
            k = [[base]] * 2 + [[base + math.log(2)]] * 2
            v = [[2.], [4.], [8.], [10.]]
            for block in (1, 2, 3, 4):
                rows = causal(q, k, v, block)
                for i, target in enumerate([2., 3., 5.5, 7.]):
                    self.assertAlmostEqual(rows[i][0], target, places=12)

    def test_causal_and_visible_change(self):
        q, k = [[1.]] * 4, [[0.]] * 4
        a = causal(q, k, [[2], [4], [8], [10]], 3)
        b = causal(q, k[:3]+[[1000.]], [[2], [4], [8], [100]], 3)
        self.assertEqual(a[:3], b[:3])
        self.assertEqual(b[-1], [100.])
        self.assertNotEqual(a[-1], b[-1])

    def test_invalid(self):
        for q, k, v, b in [([], [], [], 1), ([[1]], [[2]], [[3]], 0),
                           ([[1]], [[1, 2]], [[3]], 1), ([[1]], [], [[3]], 1),
                           ([[1]], [[2]], [[math.nan]], 1)]:
            with self.assertRaises(ValueError):
                causal(q, k, v, b)


if __name__ == "__main__":
    unittest.main()
