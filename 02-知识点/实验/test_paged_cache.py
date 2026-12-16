from unittest import TestCase

from mini_decoder import forward, step
from paged_cache import Pool


class PageTests(TestCase):
    def test_crossing_blocks_preserves_logits(self):
        pool = Pool(capacity=3, block_size=2)
        a, b = pool.cache(), pool.cache()
        expected = forward([0, 1, 2, 2, 2])
        self.assertEqual(step(0, a), expected[0])
        self.assertEqual(step(1, a), expected[1])
        step(3, b)
        self.assertEqual(step(2, a), expected[2])
        self.assertEqual((a.blocks, b.blocks), ((0, 2), (1,)))
        self.assertEqual([a.address(i) for i in range(3)], [(0, 0), (0, 1), (2, 0)])
        self.assertEqual((pool.free_count, a.extra(1), a.extra(2)), (0, 0, 1))
        wrong = step(2, list(a)[:2] + list(b))
        self.assertEqual(step(2, a), expected[3])
        self.assertNotEqual(wrong, expected[3])
        self.assertEqual(wrong.index(max(wrong)), expected[3].index(max(expected[3])))
        before = (a.blocks, list(a), b.blocks, list(b))
        with self.assertRaises(MemoryError):
            step(2, a)
        self.assertEqual(before, (a.blocks, list(a), b.blocks, list(b)))
        self.assertEqual(pool.free_count, 0)
        b.clear()
        b.clear()
        self.assertEqual(pool.free_count, 1)
        self.assertEqual(step(2, a), expected[4])
        self.assertEqual(a.blocks, (0, 2, 1))
        self.assertEqual(a.address(4), (1, 0))
        a.clear()
        self.assertEqual((pool.free_count, len(a), list(a), a.blocks), (3, 0, [], ()))
        self.assertEqual(step(1, b), forward([1])[0])
        self.assertEqual(b.blocks, (0,))

    def test_estimate_does_not_reserve(self):
        for size in (1, 2, 3, 16):
            pool = Pool(4, size)
            a = pool.cache()
            for length in range(4 * size + 1):
                old = len(a.blocks)
                for n in (0, 1, 2, size, size + 1, 6 * size):
                    new = len(range(0, length + n, size))
                    self.assertEqual(a.extra(n), new - old)
                self.assertEqual(len(a), length)
                self.assertEqual(pool.free_count, 4 - old)
                if length < 4 * size:
                    a.append((length, -length))
            self.assertEqual(list(a), [(i, -i) for i in range(4 * size)])

    def test_rebuild_after_preemption(self):
        pool = Pool(4, 16)
        a, b = pool.cache(), pool.cache()
        for token in [0, 1, 2, 3] * 8:
            step(token, a)
        ids = [2, 1] * 8 + [0]
        for token in ids:
            scores = step(token, b)
        self.assertEqual((a.extra(1), b.extra(1), pool.free_count), (1, 0, 0))
        chosen = scores.index(max(scores))
        b.clear()
        step(2, a)
        self.assertEqual(pool.free_count, 1)
        a.clear()
        for token in ids + [chosen]:
            restored = step(token, b)
        self.assertEqual(restored, forward(ids + [chosen])[-1])
        b.clear()
        self.assertEqual(pool.free_count, 4)

    def test_invalid_parameters_and_positions(self):
        for value in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                Pool(value, 2)
            with self.assertRaises(ValueError):
                Pool(2, value)
        a = Pool(1, 2).cache()
        a.append((0, 1))
        for value in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                a.extra(value)
        for position in (-1, 1):
            with self.assertRaises(IndexError):
                a.address(position)
