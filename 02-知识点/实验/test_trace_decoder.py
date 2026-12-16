import subprocess
import sys
import unittest
from itertools import product
from pathlib import Path

from mini_decoder import forward
from trace_decoder import trace, rounded


class TraceTests(unittest.TestCase):
    def test_all_short_prefixes(self):
        for length in range(1, 5):
            for ids in product(range(4), repeat=length):
                with self.subTest(ids=ids):
                    row = trace(ids)
                    self.assertEqual(len(row["cache"]), length)
                    self.assertAlmostEqual(sum(row["weights"]), 1)
                    self.assertEqual(len(row["logits"]), 4)
                    for a, b in zip(row["logits"], forward(ids)[-1]):
                        self.assertAlmostEqual(a, b, delta=1e-12)

    def test_same_winner_can_hide_reset(self):
        good = trace([0, 1, 2])
        wrong = trace([0, 1, 2], reset_last=True)
        self.assertEqual(good["cache"][:2], wrong["cache"][:2])
        self.assertEqual(good["cache"][2][1], wrong["cache"][2][1])
        self.assertNotEqual(good["cache"][2][0], wrong["cache"][2][0])
        self.assertAlmostEqual(good["dots"][-1], wrong["dots"][-1])
        self.assertEqual(rounded(good["weights"]), [0.007, 0.4472, 0.5458])
        self.assertEqual(rounded(wrong["weights"]), [0.2205, 0.103, 0.6765])
        self.assertEqual(rounded(good["logits"]), [1.3629, 0.3777, 1.7405, -1.3629])
        self.assertEqual(rounded(wrong["logits"]), [1.3727, 0.34, 1.7128, -1.3727])
        for row in (good, wrong):
            self.assertEqual(row["logits"].index(max(row["logits"])), 2)

    def test_reset_changes_winner(self):
        for reset, expected in [(False, 3), (True, 1)]:
            row = trace([1, 2, 3], reset_last=reset)["logits"]
            self.assertEqual(row.index(max(row)), expected)

    def test_repeat_token_at_new_position(self):
        start = trace([0, 1, 2])
        next_step = trace([0, 1, 2, 2])
        cache = next_step["cache"]
        self.assertEqual(cache[:-1], start["cache"])
        self.assertEqual(cache[2][1], cache[3][1])
        self.assertNotEqual(cache[2][0], cache[3][0])
        self.assertEqual(rounded(next_step["logits"]), [1.3712, 0.3461, 1.7173, -1.3712])

    def test_invalid_ids(self):
        for ids in ([], [1, -1], [4], [1.25], [True]):
            with self.assertRaises(ValueError):
                trace(ids)

    def test_cli_default(self):
        path = Path(__file__).with_name("trace_decoder.py")
        output = subprocess.check_output([sys.executable, "-B", str(path)], text=True)
        self.assertIn("[0, 1, 2] 末尾位置 2", output)
        self.assertIn("末尾误用位置0", output)


if __name__ == "__main__":
    unittest.main()
