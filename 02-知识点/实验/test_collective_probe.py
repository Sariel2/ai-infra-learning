"""只用标准库核对通信练习和模拟的调用顺序，不需要也不初始化GPU。"""
from pathlib import Path
import re
import subprocess
import sys
import unittest
from unittest.mock import Mock, call, patch

import collective_probe as probe


class ExampleTest(unittest.TestCase):
    def test_default_works_without_site_packages(self):
        cmd = [sys.executable, "-I", "-S", "-B", str(Path(probe.__file__))]
        out = subprocess.run(cmd, text=True, capture_output=True, check=True, timeout=5)
        self.assertIn("合成示例", out.stdout)
        self.assertIn("未调用GPU或NCCL", out.stdout)
        rows = [s for s in out.stdout.splitlines() if s[:1].isdigit()]
        self.assertEqual(len(rows), 9)
        self.assertIn("4 64MiB 10 1536.000 1920.000 2304.000 43.691 65.536", rows)
        few = subprocess.run(cmd + ["--cards", "2", "--samples"], text=True,
                             capture_output=True, check=True, timeout=5)
        self.assertEqual(few.stdout.count("计时(ns)"), 3)
        self.assertNotIn("4 64MiB", few.stdout)

    def test_all_groups_and_message_sizes(self):
        for n, total, medians in ((2, 3, [8, 32, 1024]), (4, 10, [12, 48, 1536]),
                                  (8, 36, [20, 64, 2048])):
            self.assertEqual(probe.paper_sum(n), total)
            for (label, size), median in zip(probe.SIZES.items(), medians):
                with self.subTest(cards=n, label=label):
                    result = probe.stats(n, size, probe.sample(n, label))
                    self.assertEqual(result[:3], (median, median * 1.25, median * 1.5))
                    self.assertAlmostEqual(result[3], size / (median / 1e6) / 1e9)
                    self.assertAlmostEqual(result[4], result[3] * {2: 1, 4: 1.5, 8: 1.75}[n])

    def test_lesson_table_matches_the_offline_run(self):
        page = Path(probe.__file__).resolve().parents[1] / "K09-测一次多卡通信.md"
        lines = re.findall(r"^\|[248]\|.*\|$", page.read_text(encoding="utf-8"), re.M)
        self.assertEqual(len(lines), 9)
        seen = set()
        for line in lines:
            group, label, p50, p95, alg, bus = line.strip("|").split("|")
            n = int(group)
            seen.add((n, label))
            values = probe.stats(n, probe.SIZES[label], probe.sample(n, label))
            self.assertEqual([float(x) for x in (p50, p95, alg, bus)],
                             [round(values[i], 3) for i in (0, 1, 3, 4)])
        self.assertEqual(len(seen), 9)

    def test_nearest_rank_excludes_warmup_before_sorting(self):
        raw = [10**9] * 5 + list(range(20000, 0, -1000))
        self.assertEqual(probe.stats(4, 10000, raw), (10, 19, 20, 1, 1.5))
        for bad in (raw[:-1], raw + [1], raw[1:] + [0], raw[1:] + [-1]):
            with self.assertRaises(ValueError):
                probe.stats(4, 10000, bad)


class GuardTest(unittest.TestCase):
    env = dict(MASTER_ADDR="127.0.0.1", MASTER_PORT="29500", LOCAL_RANK="1", RANK="1",
               LOCAL_WORLD_SIZE="2", WORLD_SIZE="2", GROUP_RANK="0")

    def test_single_node_and_device_mapping(self):
        for n in (2, 4, 8):
            env = dict(self.env, WORLD_SIZE=str(n), LOCAL_WORLD_SIZE=str(n))
            self.assertEqual(probe.launch_rank(env, n), 1)
        self.assertEqual(probe.launch_rank(dict(self.env, CUDA_VISIBLE_DEVICES="5,2"), 2), 1)
        for key, value in (("MASTER_ADDR", "example.invalid"), ("MASTER_PORT", "0"),
                           ("WORLD_SIZE", "4"), ("LOCAL_WORLD_SIZE", "8"),
                           ("GROUP_RANK", "1"), ("RANK", "0"), ("LOCAL_RANK", "-1"),
                           ("CUDA_VISIBLE_DEVICES", ""), ("CUDA_VISIBLE_DEVICES", "0,0"),
                           ("CUDA_VISIBLE_DEVICES", "MIG-aaa,MIG-bbb")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                probe.launch_rank(dict(self.env, **{key: value}), 2)
        with self.assertRaises(ValueError):
            probe.launch_rank(self.env, 2, local_rank=0)
        with self.assertRaises(ValueError):
            probe.launch_rank({}, 2)

    def test_live_requires_explicit_flags_before_import(self):
        with patch.object(probe, "run_live") as live, patch("sys.stderr"):
            for args in (["--li"], ["--live"], ["--live", "--cards", "2"],
                         ["--live", "--expect", "A100"], ["--expect", "H200"],
                         ["--live", "--cards", "3", "--expect", "A100"]):
                with self.assertRaises(SystemExit):
                    probe.main(args)
            live.assert_not_called()
        with patch.dict(probe.os.environ, {}, clear=True), patch.dict(sys.modules, {"torch": None}):
            with self.assertRaisesRegex(ValueError, "torchrun"):
                probe.main(["--live", "--cards", "2", "--expect", "A100"])

    def test_actual_visible_count_model_and_mig(self):
        cuda = Mock()
        cuda.is_available.return_value = True
        cuda.device_count.return_value = 2
        for model, name in (("A100", "NVIDIA A100-SXM4-80GB"), ("H200", "NVIDIA H200 NVL")):
            cuda.get_device_name.return_value = name
            probe.check_devices(cuda, 2, model)
            with self.assertRaises(ValueError):
                probe.check_devices(cuda, 4, model)
        for name in ("NVIDIA H200", "NVIDIA A100 MIG 1g.5gb", "A1000"):
            cuda.get_device_name.return_value = name
            with self.assertRaises(ValueError):
                probe.check_devices(cuda, 2, "A100")

    def test_process_group_cleanup_on_error(self):
        torch = Mock()
        torch.cuda.device_count.return_value = 2
        torch.cuda.get_device_name.return_value = "NVIDIA H200"
        modules = {"torch": torch, "torch.distributed": torch.distributed}
        with patch.dict(sys.modules, modules), patch.dict(probe.os.environ, self.env, clear=True), \
                patch.object(probe, "measure", side_effect=ValueError("模拟校验失败")):
            with self.assertRaisesRegex(ValueError, "模拟校验失败"):
                probe.run_live(2, "H200", None)
        torch.cuda.set_device.assert_called_once_with(1)
        torch.distributed.init_process_group.assert_called_once()
        torch.distributed.destroy_process_group.assert_called_once()


class ProtocolTest(unittest.TestCase):
    def setUp(self):
        self.torch, self.dist = Mock(), Mock()
        self.buf = self.torch.empty.return_value
        self.bad = self.buf.ne.return_value.any.return_value.item
        self.bad.return_value = False
        self.packet = self.torch.tensor.return_value
        self.packet.tolist.return_value = [0] + list(range(20, 45))

    def test_timing_excludes_barrier_and_reduction_metadata(self):
        clock = [0]
        def spend(ns):
            clock[0] += ns

        self.dist.barrier.side_effect = lambda **kw: spend(500)
        self.torch.cuda.synchronize.side_effect = lambda rank: spend(2)
        self.dist.all_reduce.side_effect = lambda tensor, op: spend(17)
        with patch.object(probe, "perf_counter_ns", side_effect=lambda: clock[0]):
            times = probe.measure(self.torch, self.dist, 2, 1, 8192)
        self.assertEqual(times, list(range(20, 45)))  # 采用跨进程最大值
        self.assertEqual(self.torch.tensor.call_args.args[0], [0] + [19] * 25)
        self.assertEqual(self.torch.empty.call_args.args[0], 2048)
        self.assertEqual(self.buf.fill_.call_args_list, [call(2)] * 25)
        self.assertEqual(self.buf.ne.call_args_list, [call(3)] * 25)
        self.assertEqual(self.dist.barrier.call_count, 25)
        self.assertEqual(self.dist.all_reduce.call_args_list,
                         [call(self.buf, op=self.dist.ReduceOp.SUM)] * 25
                         + [call(self.packet, op=self.dist.ReduceOp.MAX)])

    def test_even_one_failure_on_any_rank_blocks_results(self):
        for local in (True, False):
            self.bad.side_effect = [local] + [False] * 24
            self.packet.tolist.return_value = [1] + [1000] * 25
            with self.assertRaisesRegex(ValueError, "求和结果有误"):
                probe.measure(self.torch, self.dist, 2, 0, 8192)
            self.assertEqual(self.torch.tensor.call_args.args[0][0], int(local))


if __name__ == "__main__":
    unittest.main()
