"""在本机比对离线交互页与K13～K17的四个实验，不加载训练框架。"""
from dataclasses import replace
from html.parser import HTMLParser
from pathlib import Path
import itertools
import json
import shutil
import subprocess
import sys
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PAGE = (ROOT / "训练与调度实验.html").read_text(encoding="utf-8")
sys.path.insert(0, str(HERE))
import cluster_lab
import dist_train
import finetune
import rdma_lab


class PageInfo(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []
        self.links = []
        self.feed(PAGE)
        self.close()

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if 'id' in values:
            self.ids.append(values['id'])
        for attr in ("src", "href"):
            if attr in values:
                self.links.append(values[attr])


class OfflineTests(unittest.TestCase):
    def test_local_links(self):
        info = PageInfo()
        self.assertEqual(len(info.ids), len(set(info.ids)))
        for link in info.links:
            if link.startswith("#"):
                self.assertIn(link[1:], info.ids)
            else:
                self.assertTrue((ROOT / link).resolve().is_relative_to(ROOT))
                self.assertTrue((ROOT / link).is_file(), link)
        self.assertIn("connect-src 'none'", PAGE)
        self.assertIn("合成数据", PAGE)


@unittest.skipUnless(shutil.which("node"), "需要已有Node解释器")
class InteractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        js = PAGE.split("<script>")[1].split("</script>")[0]
        mock = """
        const elements={};
        function makeNode(){
            return {
                children:[], style:{},
                append(...args){this.children.push(...args);for(const e of args)if(e.id)elements[e.id]=e},
                setAttribute(k,v){this[k]=v},
                replaceChildren(){this.children.length=0}
            };
        }
        for(const key of KEYS)elements[key]=makeNode();
        const document={createElement:makeNode,getElementById(id){
           if(!elements[id])throw Error(id);
           return elements[id];
        }};
        """.replace("KEYS", json.dumps(PageInfo().ids))
        check = """
        const snapshot=()=>({
          title:el("decision").textContent,
          info:el("scenario").textContent,
          a:el("aWhy").textContent,
          h:el("hWhy").textContent,
          math:el("math").textContent,
          num:el("turnVal").textContent,
          picks:el("samplemap").children.filter(c=>c.className==="first").map(c=>+c.textContent),
          cards:el("hCards").children.map(c=>c.className),
          wait:el("tradeoff").textContent
        });
        const initial=snapshot(),presets=[],special=[];
        for(let i=0;i<5;i++){el("s"+i).onclick();presets.push(snapshot());}
        el("c8").onclick();el("task").value="tune";el("task").onchange();
        el("turn").value="4";el("turn").oninput();special.push(snapshot());
        el("hReady").value="12";el("hReady").oninput();special.push(snapshot());
        el("fast").onclick();special.push(snapshot());
        el("tail").value="8";el("tail").oninput();special.push(snapshot());
        el("reset").onclick();special.push(snapshot());
        const placements=[],batches=[],timings=[];
        for(const mask of [0,1,2,3,4,5,6,7])
          for(const model of ["a100","h200","any"])
            for(const count of sizes)
              for(const quota of [3,4,8]){
                const st=allocation(count,model,quota,!!(mask&1),!!(mask&2),!!(mask&4));
                placements.push([mask,model,count,quota,st]);
              }
        for(const size of sizes)for(const task of ["train","tune"])
           batches.push([size,task,partition(size,task)]);
        for(let h=12;h<=48;h++)for(let t=1;t<=24;t++)timings.push([h,t,trainingStep(h,t)]);
        console.log(JSON.stringify({initial,presets,special,placements,batches,timings}));
        """
        result = subprocess.run(["node"], input=mock + js + check, capture_output=True,
                                text=True, timeout=10)
        if result.returncode:
            raise RuntimeError(result.stderr)
        cls.data = json.loads(result.stdout)

    def test_controls(self):
        initial = self.data['initial']
        quota, waiting, released, tolerated, fit = self.data["presets"]
        self.assertEqual(waiting, initial)
        self.assertIn("配额还差1张", quota["title"])
        self.assertIn("缺1张卡", waiting["h"])
        self.assertEqual(released["h"], "缺2核CPU · 未容忍污点")
        self.assertEqual(tolerated["h"], "缺2核CPU")
        self.assertIn("H机可容纳", fit["title"])
        self.assertEqual(fit["cards"], ["gpu held"]*4 + ["gpu fit"]*4)
        eight, faster_h, shorter, tie, reset = self.data["special"]
        self.assertIn("8 × 2 × 4 = 64", eight["math"])
        self.assertEqual(eight["picks"], [48, 49])
        self.assertEqual(eight["num"], "4 / 4")
        self.assertEqual(faster_h["wait"], initial["wait"])
        self.assertIn("快2毫秒", shorter["wait"])
        self.assertIn("持平", tie["wait"])
        self.assertEqual(reset, initial)

    def test_all_placements(self):
        rows = self.data["placements"]
        self.assertEqual(len(rows), 8 * 3 * 4 * 3)
        for mask, model, count, quota, state in rows:
            a, h = cluster_lab.snapshot(bool(mask & 1))
            h = replace(h,cpu=8 if mask & 4 else 6)
            expected = cluster_lab.decide([a,h],count,model,8,["lab"] if mask & 2 else [],quota)
            self.assertEqual(state["admitted"], "admission" not in expected)
            self.assertEqual(state["feasible"],[k for k,v in expected.items() if not v])
            for node, reference in zip(state["nodes"],(a,h)):
                self.assertEqual(node["available"],len(reference.free))
                self.assertEqual(node["reasons"],expected.get(reference.name, []))

    def test_training_sample_ids(self):
        self.assertEqual(len(self.data["batches"]), 8)
        for size, task, batch in self.data["batches"]:
            micro = batch["micro"]
            self.assertEqual(batch["steps"], dist_train.accumulation(size, micro))
            rows = batch["rows"]
            ids = [i for step in rows for rank in step for i in rank]
            self.assertEqual(sorted(ids), list(range(64)))
            if task == "train":
                self.assertEqual(micro, 4)
                self.assertEqual([list(itertools.chain.from_iterable(group)) for group in zip(*rows)],
                                 dist_train.partitions(size))
            else:
                self.assertEqual(micro, finetune.MICRO)
                for rank in range(size):
                    self.assertEqual([step[rank] for step in rows],finetune.microbatches(size,rank))

    def test_sync_timeline(self):
        self.assertEqual(len(self.data["timings"]), 37 * 24)
        for h, tail, row in self.data["timings"]:
            expected = rdma_lab.training_step(40, h, tail)
            self.assertEqual((row["a"],row["h"],row["total"]),
                             (expected["a_wait"],expected["h_wait"],expected["step_ms"]))
            self.assertEqual(row["delta"],expected["step_ms"]-48)
            self.assertAlmostEqual(row["cardSeconds"],expected["step_ms"]*16/1000)


if __name__ == "__main__":
    unittest.main()
