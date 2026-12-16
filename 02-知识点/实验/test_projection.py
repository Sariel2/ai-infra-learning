"""离线核对分块、输入精度、命令行和CUDA指针传递，不需要CUDA。"""
import contextlib
import io
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).parent.resolve()))
import projection as lesson


class ProjectionTests(unittest.TestCase):
    def test_offline(self):
        run = subprocess.run([sys.executable, "-BS", lesson.__file__], capture_output=True,
                             text=True, check=True)
        for text in ("175项一致", "561项一致", "右下角=2706", "右下角=251142", "=202840"):
            self.assertIn(text, run.stdout)

    def test_boundary(self):
        for m, k, n in [(1, 1, 1), (15, 15, 16), (16, 16, 16), (17, 16, 31),
                        (17, 19, 33), (5, 4, 35), (33, 32, 1)]:
            a, b = lesson.cpu_inputs(m, k, n)
            ref = lesson.dot(a, b)
            for t in (8, 16):
                self.assertEqual(lesson.blocked(a, b, t), ref)
                self.assertEqual(lesson.blocked(a, b, t, True) == ref, k % t == 0)

    def test_precision(self):
        for case, exact, rounded in (("corner",2706,2704), ("tail",251142,250880)):
            self.assertEqual(lesson.corner_reference(case, False)[-1][-1], exact)
            self.assertEqual(lesson.corner_reference(case, True)[-1][-1], rounded)

    def test_guards(self):
        with patch.object(lesson, "live") as live, contextlib.redirect_stderr(io.StringIO()):
            for args in ("--live", "--backend direct", "--live --case corner --expect H200",
                         "--liv --expect A100 --backend direct --case 128",
                         "--live --expect A100 --backend xyz --case 128"):
                with self.assertRaises(SystemExit):
                    lesson.main(args.split())
            live.assert_not_called()
            lesson.main("--live --expect H200 --backend triton-bf16 --case 192".split())
            live.assert_called_once_with("triton-bf16","192","H200")

    def test_cuda_dispatch_arguments(self):
        cuda = Mock()
        cuda.current_stream.return_value.cuda_stream = 2**36
        a, b, c = Mock(), Mock(), Mock()
        a.shape, b.shape = (17, 19), (19, 33)
        for i, matrix in enumerate((a,b,c)):
            matrix.data_ptr.return_value = 2**36 + i + 1
        with patch.object(lesson.shutil, "which", return_value="nvcc"), \
             patch.object(lesson.subprocess, "run") as build, patch.object(lesson.ct, "CDLL") as lib:
            for arch, tag in (((8,0),"-arch=sm_80"), ((9,0),"-arch=sm_90")):
                cuda.get_device_capability.return_value = arch
                run = lesson.cuda_launcher(SimpleNamespace(cuda=cuda), a, b, c, True, ".")
                self.assertIn(tag,build.call_args.args[0])
                call = lib.return_value.launch_projection
                call.return_value = 0
                run()
                call.assert_called_with(1,2**36+1,2**36+2,2**36+3,17,19,33,2**36)
                call.return_value = 1
                with self.assertRaises(RuntimeError):
                    run()

    def test_triton_source_syntax(self):
        f = Path(lesson.__file__).with_name("projection_triton.py")
        compile(f.read_text(), str(f), "exec")


if __name__ == "__main__":
    unittest.main()
