"""手算检查单warp地址、共享内存和16×16矩阵块。只用标准库。"""
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import subprocess
import sys
import unittest

import memory_path as mp


class MemoryPathTest(unittest.TestCase):
    def test_global_read_counts_sectors_per_instruction(self):
        self.assertEqual(mp.global_read(list(range(32))), (32, 4))
        self.assertEqual(mp.global_read(list(range(31, -1, -1))), (32, 4))
        self.assertEqual(mp.global_read(list(range(1, 33))), (32, 5))
        self.assertEqual(mp.global_read([4096 * i for i in range(32)]), (32, 32))
        self.assertEqual(mp.global_read([3] * 32), (32, 1))
        self.assertEqual(mp.global_read([7, 8]), (2, 2))
        self.assertEqual(mp.global_read([]), (0, 0))

    def test_bf16_sector_boundaries(self):
        self.assertEqual(mp.global_read(list(range(32)), 2), (32, 2))
        self.assertEqual(mp.global_read(list(range(1, 33)), 2), (32, 3))
        self.assertEqual(mp.global_read([15, 16], 2), (2, 2))

    def test_pad_and_broadcast(self):
        for pitch, expected in ((1, (32, 1)), (32, (1, 32)), (33, (32, 1)),
                                (34, (16, 2)), (0, (1, 1))):
            with self.subTest(pitch=pitch):
                self.assertEqual(mp.shared_read([pitch * i for i in range(32)]), expected)
        # 同一bank里16人读第0个字，另16人读第32个字，只需要两份不同数据。
        self.assertEqual(mp.shared_read([0, 32] * 16), (1, 2))

    def test_two_half_rows_of_each_warp(self):
        for p in range(16):
            a = [p] * 16 + [p + 16] * 16
            b = [16 * p + x for x in range(16)] * 2
            self.assertEqual(mp.shared_read(a), (2, 1))
            self.assertEqual(mp.shared_read(b), (16, 1))

    def test_only_valid_global_loads(self):
        for m in (128, 512):
            self.assertEqual(mp.tile_reads(m), ((8192, 512), (512, 64)))
            self.assertEqual(mp.tile_reads(m, 2), ((8192, 384), (512, 32)))
        self.assertEqual(mp.tile_reads(1), ((512, 48), (272, 34)))
        self.assertEqual(mp.tile_reads(1, 2), ((512, 32), (272, 17)))
        for m in range(1, 17):
            a, b = mp.tile_reads(m)
            # m行A，每读一项B时，相邻两行的线程可以共享同一对扇区。
            warps = (m + 1) // 2
            self.assertEqual(a, (m * 16 * 16 * 2, 16 * (m + 2 * warps)))
            self.assertEqual(b, (m * 16 + 256, m * 2 + 32))

    def test_both_barriers_protect_the_same_slot(self):
        write, read, overwrite = "本轮写入", "读取", "下一轮覆盖"
        self.assertEqual(mp.staged_product([write, read, overwrite]), 6)
        self.assertEqual(mp.staged_product([read, write, overwrite]), 14)
        self.assertEqual(mp.staged_product([write, overwrite, read]), 10)

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            mp.global_read([0] * 33)
        with self.assertRaises(ValueError):
            mp.global_read([-1])
        with self.assertRaises(ValueError):
            mp.shared_read([0] * 33)
        with self.assertRaises(ValueError):
            mp.tile_reads(0)
        for args in (["--pitch", "31"], ["--stride", "-1"], ["--offset", "-1"]):
            with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                mp.main(args)

    def test_cli_and_lesson_are_consistent(self):
        script = Path(mp.__file__).resolve()
        cmd = [sys.executable, "-I", "-S", "-B", str(script)]
        out = subprocess.run(cmd, text=True, capture_output=True, check=True, timeout=5).stdout
        lesson = (script.parents[1] / "K03-从显存到寄存器.md").read_text(encoding="utf-8")
        for line in ("1 512 272 48 34", "128 8192 512 512 64", "512 8192 512 512 64"):
            self.assertIn(line, out)
            self.assertIn(line, lesson)
        trace = subprocess.run(cmd + ["--pitch", "34", "--offset", "1", "--trace"],
                               text=True, capture_output=True, check=True, timeout=5).stdout
        self.assertIn("自选列读 16 2", trace)
        self.assertIn("31 32 128 4 1054 30", trace)


if __name__ == "__main__":
    unittest.main()
