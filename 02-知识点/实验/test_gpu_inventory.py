import contextlib
import io
import os
import subprocess
import unittest
from unittest.mock import patch

import gpu_inventory as inventory


class InventoryTest(unittest.TestCase):
    def setUp(self):
        self.csv, self.topo = inventory.example()

    def invoke(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            status = inventory.main(args)
        return status, out.getvalue()

    def offline(self, csv, topo=""):
        with patch.object(inventory.Path, "read_text", side_effect=[csv, topo]), \
                patch("gpu_inventory.subprocess.run") as run:
            result = self.invoke("--csv", "cards.csv", "--topo", "matrix.txt")
            run.assert_not_called()
            return result

    def test_demo_is_independent_of_environment(self):
        with patch("gpu_inventory.subprocess.run") as run, \
                patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-private"}):
            code, out = self.invoke()
            self.assertEqual(code, 0)
            self.assertIn("教学样本", out)
            self.assertIn("GPU0 X NV12 PHB PHB SYS SYS SYS SYS 0", out)
            self.assertNotIn("private", out)
            self.assertEqual(self.invoke("--expect", "H200")[0], 1)
            run.assert_not_called()
        cards = inventory.parse_cards(self.csv)
        self.assertEqual([card.free // 1024 for card in cards[:4]], [35, 18, 32, 30])

    def test_csv_quotes_and_non_contiguous_ids_with_nic(self):
        csv = '4, "NVIDIA A100-SXM4-80GB", 81000, 0, 560.20.01, Disabled\n' \
              '2, NVIDIA A100-SXM4-80GB, 81000, 1, 560.20.01, Disabled'
        topo = """GPU4 GPU2 NIC0 CPU Affinity NUMA Affinity GPU NUMA ID
        GPU4 X NV12 SYS 0-11,48-59 0 N/A
        GPU2 NV12 X NODE 12-23,60-71 1 N/A
        NIC0 SYS NODE X
        Legend:
        NIC0 private-device
        """
        code, out = self.offline(csv, topo)
        self.assertEqual(code, 1)
        self.assertIn("可见2张", out)
        self.assertIn("整机8卡", out)
        self.assertIn("GPU2 X NV12 1", out)
        self.assertIn("GPU4 NV12 X 0", out)
        self.assertNotIn("private", out)

    def test_missing_or_unrecognized_topology(self):
        for topo in ("", self.topo.replace("NV12", "unknown", 1),
                     self.topo.replace("GPU1", "GPU9", 1),
                     self.topo.replace("0-15 0", "0-15 N/A", 1),
                     self.topo.rsplit("\n", 1)[0]):
            code, out = self.offline(self.csv, topo)
            self.assertEqual(code, 1)
            self.assertIn("拓扑或NUMA", out)

    def test_mixed_cards_missing_fields_and_mig(self):
        csv = self.csv.replace("A100, 40960", "H200 NVL, 144000", 1)
        csv = csv.replace("Disabled", "Enabled", 1).replace("Disabled", "N/A", 1)
        csv = csv.replace("35840", "[Not Supported]", 1)
        code, out = self.offline(csv, self.topo)
        self.assertEqual(code, 1)
        for expected in ("型号混合", "总显存不同", "MIG已开启", "未知字段"):
            self.assertIn(expected, out)

    def test_malformed_data_and_duplicate_indices(self):
        for csv in ("", "0, private", self.csv + "\n" + self.csv,
                    self.csv.replace("35840", "50000")):
            code, out = self.offline(csv)
            self.assertEqual(code, 2)
            self.assertNotIn("private", out)

    def test_unknown_fields_are_redacted(self):
        csv = self.csv.replace("A100", "A100 GPU-private-uuid", 1)
        csv = csv.replace("555.00", "192.0.2.10", 1).replace("Disabled", "host-private", 1)
        code, out = self.offline(csv, self.topo)
        self.assertEqual(code, 1)
        self.assertIn("未知字段", out)
        self.assertNotIn("private", out)
        self.assertNotIn("192.0.2.10", out)

    def test_mock_live_readonly_commands_and_visibility(self):
        csv = self.csv.replace("A100", "H200")
        for setting, expected, status in [("GPU-private", "已设置", 0), ("", "空字符串", 1)]:
            responses = [subprocess.CompletedProcess([], 0, s) for s in (csv, self.topo)]
            with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": setting}), \
                    patch("gpu_inventory.subprocess.run", side_effect=responses) as run:
                code, out = self.invoke("--live", "--expect", "H200")
            self.assertEqual(code, status)
            self.assertIn(expected, out)
            self.assertNotIn("private", out)
            self.assertEqual([c.args[0] for c in run.call_args_list], [
                ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free,"
                 "driver_version,mig.mode.current", "--format=csv,noheader,nounits"],
                ["nvidia-smi", "topo", "-m"]])

    def test_live_failure_does_not_print_command_errors_or_demo(self):
        for err in (FileNotFoundError("private"), subprocess.TimeoutExpired("private", 10),
                    subprocess.CalledProcessError(1, "private")):
            with patch("gpu_inventory.subprocess.run", side_effect=err):
                code, out = self.invoke("--live")
            self.assertEqual(code, 2)
            self.assertNotIn("private", out)
            self.assertNotIn("教学样本", out)


if __name__ == "__main__":
    unittest.main()
