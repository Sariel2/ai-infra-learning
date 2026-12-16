import unittest
from trace_memory import banks, rounding, sectors, trace, PITCH


class TraceExamples(unittest.TestCase):
    def test_all_valid_and_padding(self):
        expected = []
        for row in range(5):
            # Expand sum((4r + k + 1)(k + c + 1)) using sum(k)=6 and sum(k*k)=14.
            for col in range(35):
                expected.append(4*(4*row+1)*(col+1) + 6*(4*row+col+2) + 14)
            expected.extend([-1]*(PITCH-35))
        for step in (1,8):
            counts, tail, out = trace(step)
            self.assertEqual(out, expected)
            self.assertEqual([r[-1] for r in tail], [595,1243,1946,2706])
            self.assertEqual(out.count(-1), 65)
            self.assertEqual((counts["active"],counts["warps"],counts["fma"]), (175,9,700))

    def test_tile_counts(self):
        # One warp touches the first 16 columns, the next group of blocks
        # covers the next 16, the last group covers the final three.
        for step, b in ((1, (11+11+5)*3), (8, 35*4*3)):
            counts, tail, _ = trace(step)
            self.assertEqual(counts["a_sectors"], 36)
            self.assertEqual(counts["b_sectors"], b)
            self.assertEqual(counts["c_sectors"], 25)
            self.assertEqual(tail[-1][1:3], (19,139*step))
        self.assertEqual(trace(1)[1][2][3], (12,13))

    def test_examples(self):
        for offset, stride, total in [(0,1,4), (1,1,5), (0,2,8), (0,8,32), (0,0,1)]:
            self.assertEqual(len(sectors(offset+i*stride for i in range(32))), total)
        self.assertEqual(rounding(), (0.0, -2**-26))

    def test_column_loads(self):
        self.assertEqual(banks(32),(1,32))
        self.assertEqual(banks(33),(32,1))
        self.assertEqual(banks(40),(4,8))
        self.assertEqual(banks(0),(1,1))

    def test_invalid_layout(self):
        for step in [0,9,True,1.0]:
            with self.assertRaises(ValueError):
                trace(step)


if __name__ == "__main__":
    unittest.main()
