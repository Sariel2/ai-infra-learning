import csv
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
import compare as c


class ReplayTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "学习地图的脚本对照需要Node.js")
    def test_map_matches_csv_at_every_threshold(self):
        page = Path(__file__).resolve().parents[2] / "学习地图.html"
        html = page.read_text(encoding="utf-8")
        js = html[html.index("function delays("):html.index("function refreshLab(")]
        js += """
        const results = [];
        for (let n=150; n<=850; n+=25)
          for (let g=0; g<4; g++) results.push(stats(g,n));
        console.log(JSON.stringify(results));
        """
        output = subprocess.check_output(["node", "-"], text=True, input=js, timeout=10)
        cases = c.load(c.DEFAULT)
        expected = []
        for target in range(150, 851, 25):
            for key in c.CASES:
                ok, failed, p95, _, passed, _ = c.summary(cases[key], target)
                expected.append([passed, ok - passed, failed, p95])
        self.assertEqual(json.loads(output), expected)

    def test_same_as_generator(self):
        with c.DEFAULT.open(encoding="utf-8", newline="") as f:
            self.assertEqual(list(csv.reader(f)), [c.COLUMNS] + [list(map(str,r)) for r in c.generate()])

    def test_baseline_and_variant(self):
        cases = c.load(c.DEFAULT)
        self.assertEqual([c.summary(cases[k]) for k in c.CASES], [
            (98,2,800,500,60,3), (98,2,800,500,60,3),
            (100,0,550,250,90,4.5), (100,0,425,250,100,5)])
        self.assertEqual([c.summary(cases[k],400)[4] for k in c.CASES], [40,40,80,90])
        self.assertEqual(c.summary([cases["A"][4]])[2], None)

    def test_incomplete_duplicate_corrupt_and_mismatched_data(self):
        data = c.DEFAULT.read_text(encoding="utf-8").splitlines()
        for broken in (data[:-1], data + [data[1]],
                       [row.replace("B,r000,0,64", "B,r000,0,65") for row in data],
                       [row.replace("30,30,130,180","30,30,130,80") for row in data]):
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "data.csv"
                path.write_text("\n".join(broken),encoding="utf-8")
                with self.assertRaises(ValueError):
                    c.load(path)


if __name__ == "__main__":
    unittest.main()
