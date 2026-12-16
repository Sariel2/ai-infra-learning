"""全部使用标准库。CUDA对象由测试替身提供，不导入PyTorch或访问设备。"""

import contextlib
import io
import math
import os
import sys
import unittest
from unittest.mock import Mock, call, patch

import gpu_probe as probe


def fake_cuda():
    cuda = Mock()
    cuda.is_available.return_value = True
    cuda.device_count.return_value = 1
    cuda.get_device_name.return_value = "NVIDIA A100-SXM4-80GB"
    cuda.get_device_capability.return_value = (8, 0)
    cuda.is_bf16_supported.return_value = True
    return cuda


class ProbeTests(unittest.TestCase):
    def invoke(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = probe.main(args)
        return code, out.getvalue()

    def test_demo_never_loads_torch(self):
        with patch.dict(sys.modules, {"torch": None}), patch.object(probe, "live") as live:
            code, out = self.invoke()
            live.assert_not_called()
        self.assertEqual(code, 0)
        for label in ("虚构", "1073.74 GB/s", "0.84 TFLOPS", "53.69 TFLOPS", "107.37 TFLOPS"):
            self.assertIn(label, out)
        self.assertNotIn("均通过", out)

    def test_live_requires_both_options(self):
        with patch.object(probe, "live") as live:
            for args in [("--live",), ("--expect", "A100"), ("--li", "--expect", "A100"),
                         ("--live", "--expect", "H100")]:
                with self.assertRaises(SystemExit) as error:
                    self.invoke(*args)
                self.assertEqual(error.exception.code, 2)
            live.assert_not_called()

    def test_units_and_work(self):
        self.assertEqual(probe.copy_gbs(500_000_000, 1), 1000)
        self.assertEqual(probe.mm_tflops(1000, 1000, 1000, 2), 1)
        self.assertAlmostEqual(probe.mm_tflops(128, 4096, 4096, .08), 53.6870912)

    def test_median_of_group_averages_and_outlier(self):
        low, mid, high = probe.summary(probe.EXAMPLE["copy"])
        self.assertAlmostEqual(low, .235)
        self.assertEqual(mid, .25)
        self.assertAlmostEqual(high, .38)
        self.assertEqual(probe.summary([1] * 8 + [9999])[1], .1)

    def test_invalid_timing(self):
        for t in (0, -1, math.nan, math.inf):
            with self.assertRaises(probe.ProbeError):
                probe.summary([t] + [1] * 8)
        with self.assertRaises(probe.ProbeError):
            probe.summary([1] * 8)

    def test_device_guards(self):
        for field, value in [
                ("is_available", False), ("device_count", 0), ("device_count", 8),
                ("get_device_name", "NVIDIA H200"), ("get_device_name", "NVIDIA A1000"),
                ("get_device_name", "NVIDIA A100 MIG 1g.10gb"),
                ("get_device_capability", (7, 5)), ("is_bf16_supported", False)]:
            cuda = fake_cuda()
            getattr(cuda, field).return_value = value
            with self.assertRaises(probe.ProbeError):
                probe.check_device(cuda, "A100", None)
        for value in ("", "2,3", "MIG-private"):
            with self.assertRaises(probe.ProbeError):
                probe.check_device(fake_cuda(), "A100", value)

    def test_allocation_checked_before_work(self):
        torch = Mock(cuda=fake_cuda())
        torch.cuda.device_count.return_value = 2
        with patch.dict(sys.modules, {"torch": torch}), patch.dict(os.environ, {}, clear=True):
            code, out = self.invoke("--live", "--expect", "A100")
        self.assertEqual(code, 1)
        self.assertIn("恰好可见1张", out)
        torch.inference_mode.assert_not_called()
        torch.arange.assert_not_called()

    def test_both_models_allow_single_visible_device(self):
        cuda = fake_cuda()
        probe.check_device(cuda, "A100", "3")
        cuda.get_device_name.return_value = "NVIDIA H200 NVL"
        cuda.get_device_capability.return_value = (9, 0)
        probe.check_device(cuda, "H200", None)

    def test_event_order_and_counts(self):
        events = Mock()
        start, end = events.start, events.end
        cuda = fake_cuda()
        cuda.Event.side_effect = [start, end]
        start.elapsed_time.return_value = 2.50
        result = probe.time_groups(cuda, events.work, events.reset, events.verify)
        self.assertEqual(result, [2.50] * 9)
        self.assertEqual(cuda.Event.call_args_list, [call(enable_timing=True)] * 2)
        warmup = ([call.reset(), call.start.record()] + [call.work()] * 5 +
                  [call.end.record(), call.end.synchronize(), call.verify()])
        group = ([call.reset(), call.start.record()] + [call.work()] * 10 +
                 [call.end.record(), call.end.synchronize(), call.start.elapsed_time(end),
                  call.verify()])
        self.assertEqual(events.mock_calls, warmup + group * 9)

    def test_broken_results_stop_sampling(self):
        for checks, count in [([False], 5), ([True, False], 15)]:
            work = Mock()
            with self.assertRaises(probe.ProbeError):
                probe.time_groups(fake_cuda(), work, Mock(), Mock(side_effect=checks))
            self.assertEqual(work.call_count, count)

    def test_missing_dependency_or_gpu_error_has_no_fake_scores(self):
        with patch.dict(sys.modules, {"torch": None}):
            code, out = self.invoke("--live", "--expect", "H200")
        self.assertEqual(code, 1)
        self.assertNotIn("TFLOPS", out)
        with patch.object(probe, "live", side_effect=RuntimeError("GPU-private")):
            code, out = self.invoke("--live", "--expect", "H200")
        self.assertEqual(code, 1)
        self.assertNotIn("private", out)
        self.assertNotIn("GB/s", out)


if __name__ == "__main__":
    unittest.main()
