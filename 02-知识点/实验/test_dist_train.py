"""K13默认实验和分布式入口保护，只用Python标准库。"""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import os
import sys
import unittest
from unittest.mock import Mock, patch

import dist_train as train


class TrainTest(unittest.TestCase):
    def test_all_layouts_independently_against_hand_calculation(self):
        cases = 0
        for workers in (1, 2, 4, 8):
            for micro in (1, 2, 4, 8, 16, 32, 64):
                if workers * micro > 64:
                    continue
                with self.subTest(workers=workers, micro=micro):
                    cases += 1
                    self.assertEqual(train.accumulation(workers, micro) * micro * workers, 64)
                    first, second, restored, missing = train.expected(workers, micro)
                    self.assertEqual(first, (3.75, -7.5, -7.5, 1.75))
                    self.assertEqual(second, (0.234375, -1.875, -5.625, 2.3125))
                    self.assertEqual(restored, second)
                    self.assertEqual(missing, (0.234375, -1.875, -1.875, 1.9375))
        self.assertEqual(cases, 22)

    def test_different_sample_numbers_can_hide_behind_equal_gradients(self):
        rows = train.partitions(8)
        train.verify_ids(rows)
        self.assertEqual(rows[0], list(range(0, 64, 8)))
        rows[4] = rows[0][:]
        self.assertEqual(sum((i % 4 + 1)**2 for row in rows for i in row) / 64, 7.5)
        with self.assertRaisesRegex(ValueError, "缺失或重复"):
            train.verify_ids(rows)
        with self.assertRaisesRegex(ValueError, "交错取样"):
            train.verify_ids(train.partitions(2)[::-1])

    def test_reject_partial_updates(self):
        for dims in [(0, 8), (3, 1), (1, 0), (8, 3), (8, 16), (4, -1)]:
            with self.assertRaises(ValueError):
                train.accumulation(*dims)

    def test_default_never_imports_torch(self):
        with patch.dict(sys.modules, {"torch": None}), redirect_stdout(StringIO()) as out:
            train.main([])
        self.assertIn("合成推演", out.getvalue())
        self.assertEqual(out.getvalue().count("全局=64"), 4)
        self.assertIn("进程=8 每进程样本=8 微批=4 累积=2", out.getvalue())

    def test_explicit_execution(self):
        with patch.object(train, "distributed") as real, redirect_stderr(StringIO()):
            for args in (["--li"], ["--live"], ["--live", "--workers", "1"],
                         ["--expect", "H200"], ["--live", "--expect", "A100"],
                         ["--cpu"], ["--measure"], ["--cpu", "--live", "--workers", "1"]):
                with self.assertRaises(SystemExit):
                    train.main(args)
            real.assert_not_called()
        with patch.dict(os.environ, {}, clear=True), patch.dict(sys.modules, {"torch": None}):
            with self.assertRaisesRegex(ValueError, "torchrun"):
                train.main(["--live", "--expect", "A100", "--workers", "8"])

    def test_local_only(self):
        env = dict(RANK="1", WORLD_SIZE="2", LOCAL_RANK="1", LOCAL_WORLD_SIZE="2",
                   MASTER_ADDR="127.0.0.1", MASTER_PORT="29501", CUDA_VISIBLE_DEVICES="3,4")
        self.assertEqual(train.local_rank(env, 2, None, True), 1)
        for key, value in [("LOCAL_WORLD_SIZE", "1"), ("WORLD_SIZE", "4"),
                           ("RANK", "0"), ("GROUP_RANK", "1"), ("MASTER_ADDR", "example.org"),
                           ("MASTER_PORT", "0"), ("CUDA_VISIBLE_DEVICES", "3,3"),
                           ("CUDA_VISIBLE_DEVICES", "MIG-1,MIG-2")]:
            with self.assertRaises(ValueError):
                train.local_rank(dict(env, **{key: value}), 2, None, True)
        with self.assertRaises(ValueError):
            train.local_rank(env, 2, 0, True)

    def test_no_sync_covers_both_forward_and_backward(self):
        events = []

        class Context:
            def __enter__(self):
                events.append("pause")

            def __exit__(self, *args):
                events.append("resume")

        class Part(float):
            def square(self):
                return self

            def mean(self):
                return self

            def __sub__(self, other):
                return self

            def __rmul__(self, n):
                return Part(float(self) * n)

            def __truediv__(self, n):
                return Part(float(self) / n)

            def backward(self):
                events.append("backward")

            def detach(self):
                return float(self)

        def forward(_):
            events.append("forward")
            return Part(8)

        model = Mock(side_effect=forward)
        model.no_sync.side_effect = Context
        opt = Mock()
        self.assertEqual(train.backward(model, opt, [(0, 0)] * 3), 4.0)
        self.assertEqual(events, ["pause", "forward", "backward", "resume"] * 2
                         + ["forward", "backward"])
        opt.zero_grad.assert_called_once_with(set_to_none=True)
        opt.step.assert_not_called()


if __name__ == "__main__":
    unittest.main()
