"""独立验证网页的推导式与Python逐条排队推演一致。"""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arrival_lab


@unittest.skipUnless(shutil.which("node"), "本地没有Node，跳过网页脚本校验")
class PageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[2] / "推理瓶颈实验.html"
        page = path.read_text(encoding="utf-8")
        script = page.split("<script>")[1].split("</script>")[0]
        mock = """
        const nodes = {};
        const item=()=>({items:[],append(b){this.items.push(b)},setAttribute(n,v){this[n]=v}});
        const document={getElementById(id){return nodes[id]??=item()},createElement:item};
        document.getElementById("interval").value=25;
        """
        check = """
        const shots=[];
        const shot=()=>shots.push([el("selected").textContent,el("summary").innerHTML,el("bars").innerHTML]);
        shot();buttons[0].onclick();shot();el("quiet").onclick();shot();
        el("reset").onclick();el("local").checked=true;el("local").onchange();shot();
        el("reset").onclick();el("comm").checked=true;el("comm").onchange();shot();el("reset").onclick();shot();
        const sets=[];
        for(let interval=10;interval<=200;interval++) for(const a of [1,2]) for(const b of [1,2])
          for(const spec of base){
            const r=model(spec,interval,a,b);
            sets.push([interval,a,b,r.tp,r.p95,r.passed,r.rows.map(x=>[x.wait,x.first,x.total])]);
          }
        console.log(JSON.stringify([shots,sets]));
        """
        result = subprocess.run(["node"], input=mock + script + check, capture_output=True,
                                check=True, text=True, timeout=12)
        cls.shots, cls.sets = json.loads(result.stdout)

    def test_controls(self):
        busy, first, quiet, local, comm, reset = self.shots
        self.assertEqual(busy, reset)
        for shot, val in ((busy, 857), (quiet, 32), (local, 82), (comm, 202)):
            self.assertIn(f"{val} ms", shot[1])
        self.assertIn("第1条",first[0])
        self.assertIn("第16条",busy[0])
        self.assertNotIn("超时限",first[2])
        self.assertEqual(2,busy[2].count("超时限"))

    def test_all_intervals(self):
        self.assertEqual(len(self.sets), 191*2*2*3)
        for gap, a, b, tp, p95, passed, data in self.sets:
            rows = arrival_lab.simulate(tp, gap, a, b)
            stats = arrival_lab.summarize(rows)
            self.assertEqual((p95,passed),(stats["first_p95_ms"],stats["timing_pass"]))
            self.assertEqual(data,[[r["queue_ms"],r["first_ms"],r["total_ms"]] for r in rows])


if __name__ == "__main__":
    unittest.main()
