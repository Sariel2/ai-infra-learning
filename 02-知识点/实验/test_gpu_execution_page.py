"""用Node离线执行GPU执行实验的原始脚本，与课程的三个Python练习交叉核对。"""
from html.parser import HTMLParser
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import unittest
from xml.etree import ElementTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import memory_path
import sm_lab
import tensor_math


PAGE = Path(__file__).resolve().parents[2] / "GPU执行实验.html"
# 课程给定的每卡稠密BF16峰值（TFLOPS）和十进制带宽（GB/s）。
SPECS = [(312, 2039), (312, 1935), (1979 / 2, 4800), (1671 / 2, 4800)]


class Controls(HTMLParser):
    """只读实际存在的节点、滑块取值和选项，避免模拟出页面没有的控件。"""
    def __init__(self, html):
        super().__init__()
        self.nodes = {}
        self.select = None
        self.feed(html)
        self.close()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            key = attrs["id"]
            if key in self.nodes:
                raise ValueError(f"重复ID {key}")
            self.nodes[key] = dict(attrs, checked="checked" in attrs, hidden="hidden" in attrs)
        if tag == "select":
            self.select = self.nodes[attrs["id"]]
            self.select["values"] = []
        if tag == "option":
            self.select["values"].append(attrs["value"])
            if "value" not in self.select or "selected" in attrs:
                self.select["value"] = attrs["value"]


# 脚本只访问文档节点，无浏览器、网络、CUDA或第三方模块。
DOM = """
function item(attrs={}){
  return {...attrs,items:[],append(b){this.items.push(b)},setAttribute(k,v){this[k]=v}};
}
const document={getElementById(id){return nodes[id]},createElement(){return item()}};
for (const k of Object.keys(nodes)) nodes[k]=item(nodes[k]);
"""
CHECKS = r"""
const marked=nodes=>nodes.map(b=>b["aria-pressed"]==="true");
const buttons=(prefix,n)=>Array.from({length:n},(_,i)=>E(prefix+i));
function slide(k,v){E(k).value=String(v);E(k).oninput()}
function change(k,v){E(k).value=String(v);E(k).onchange()}
const tabs=[0,1,2,0].map(i=>{
  E("p"+i).onclick();
  return [buttons("s",3).map(s=>!s.hidden),marked(buttons("p",3))];
});
const corners=[E("cell").textContent];
for(const k of ["zero","corner"]){E(k).onclick();corners.push(E("cell").textContent)}
const cells=[];
for(let r=0;r<5;r++){
  slide("row",r);
  for(let c=0;c<35;c++){
    slide("col",c);
    const grid=Array.from(E("outGrid").innerHTML.matchAll(/<i class="([^"]*)"/g),m=>m[1]);
    const lanes=Array.from(E("lanes").innerHTML.matchAll(/<span class="([^"]*)"/g),m=>m[1]);
    cells.push({r,c,t:tile(r,c),grid,lanes,bf:E("bf").textContent,cell:E("cell").textContent});
  }
}
E("p1").onclick();
const access=buttons("m",6).map((button,i)=>{
  button.onclick();
  const addresses=[];
  for(let l=0;l<32;l++){slide("lane",l);addresses.push(E("address").textContent)}
  return {d:mem(i),pressed:marked(buttons("m",6)),counts:E("counts").textContent,addresses};
});
E("p2").onclick();
const presets=E("presets").items;
function roof(){
 return {m:val("rows"),a:val("aa"),h:val("hh"),rep:E("extra").checked?2:1,
   label:E("num").textContent, size:E("size").textContent, intensity:E("intensity").textContent,
   cards:[E("ac").innerHTML,E("hc").innerHTML], svg:E("chart").innerHTML, pressed:marked(presets)};
}
const initial=roof();
const clicks=presets.map(b=>{b.onclick();return roof()});
slide("rows",191);
const manual=roof();
E("extra").checked=true;E("extra").onchange();
const twice=roof();
change("aa",1);const pcie=roof();
change("hh",3);const nvl=roof();
E("base").onclick();const reset=roof();
const values=[];
for(let i=0;i<4;i++)for(const rep of [1,2])for(let m=1;m<=512;m++)
  values.push([i,rep,m,bound(m,rep,i)]);
console.log(JSON.stringify({tabs,corners,cells,access,initial,clicks,manual,twice,pcie,nvl,reset,values}));
"""


@unittest.skipUnless(shutil.which("node"), "本机没有Node，跳过网页脚本校验")
class ExecutionPageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        html = PAGE.read_text(encoding="utf-8")
        cls.nodes = Controls(html).nodes
        script = html.split("<script>", 1)[1].split("</script>", 1)[0]
        source = "const nodes=" + json.dumps(cls.nodes) + ";\n" + DOM + script + CHECKS
        run = subprocess.run(["node", "-"], input=source, capture_output=True,
                             text=True, timeout=12)
        if run.returncode:
            raise RuntimeError(run.stderr)
        cls.data = json.loads(run.stdout)

    def test_tabs_sliders_and_default_values(self):
        for i, (shown, pressed) in zip((0, 1, 2, 0), self.data["tabs"]):
            self.assertEqual(shown, [j == i for j in range(3)])
            self.assertEqual(pressed, shown)
        for key, lo, hi in (("row", 0, 4), ("col", 0, 34), ("lane", 0, 31), ("rows", 1, 512)):
            self.assertEqual((int(self.nodes[key]["min"]), int(self.nodes[key]["max"])), (lo, hi))
        self.assertEqual(self.nodes["aa"]["values"], ["0", "1"])
        self.assertEqual(self.nodes["hh"]["values"], ["2", "3"])
        self.assertEqual(self.data["corners"], ["C[4,34] ＝ 2706", "C[0,0] ＝ 30", "C[4,34] ＝ 2706"])

    def test_all_175_cells_warps_and_bf16(self):
        writers, _ = sm_lab.matrix(16, 4)
        mma = {pos: lane for lane in range(32) for pos in tensor_math.output_positions(lane)}
        cells = self.data["cells"]
        self.assertCountEqual([(s["r"], s["c"]) for s in cells], list(writers))
        for s in cells:
            r, c, t = s["r"], s["c"], s["t"]
            with self.subTest(row=r, col=c):
                owner, = writers[r, c]
                self.assertEqual(tuple(t[k] for k in ("bx", "by", "x", "y", "w", "lane")), owner)
                self.assertEqual(t["mma"], mma[r, c % 8])
                score = sum(sm_lab.products(r, c))
                self.assertEqual(t["sum"], score)
                self.assertEqual(t["rounded"], tensor_math.bf16(score))
                self.assertIn(f"C[{r},{c}] ＝ {score}", s["cell"])
                self.assertIn(f"{t['rounded']}。", s["bf"])
                expected = [False] * 32
                for (who,) in writers.values():
                    if (who.bx, who.by, who.warp) == (owner.bx, owner.by, owner.warp):
                        expected[who.lane] = True
                self.assertEqual(t["active"], expected)
                self.assertEqual(s["lanes"], ["hit" if j == owner.lane else "yes" if ok else ""
                                               for j, ok in enumerate(expected)])
                self.assertEqual(len(s["grid"]), 175)
                self.assertEqual([i for i, v in enumerate(s["grid"]) if v == "hit"], [35*r+c])
                self.assertEqual([i for i, v in enumerate(s["grid"]) if v in ("on", "hit")],
                                 [35*y+x for (y, x), (w,) in writers.items()
                                  if (w.bx, w.by) == (owner.bx, owner.by)])

    def test_six_memory_modes_and_all_lane_addresses(self):
        for mode, s in enumerate(self.data["access"]):
            with self.subTest(mode=mode):
                self.assertEqual(s["pressed"], [i == mode for i in range(6)])
                indices = [j * (1, 1, 4096, 32, 33, 0)[mode] + int(mode == 1) for j in range(32)]
                self.assertEqual(s["d"]["indices"], indices)
                if mode < 3:
                    count = memory_path.global_read(indices).sectors
                    self.assertEqual(s["counts"], f"{count}个扇区 · {32*count}字节")
                else:
                    count, loads = memory_path.shared_read(indices)
                    self.assertEqual(s["d"]["loads"], loads)
                    self.assertIn(f"{count}个bank · 最多{loads}个不同字", s["counts"])
                self.assertEqual(s["d"]["count"], count)
                for lane, word in enumerate(indices):
                    group = word * 4 // 32 if mode < 3 else word % 32
                    self.assertEqual(s["d"]["groups"][lane], group)
                    self.assertEqual(list(map(int, re.findall(r"\d+", s["addresses"][lane]))),
                                     [lane, word, 0, word * 4, group])

    def test_roofline_all_board_sizes_and_weight_reads(self):
        self.assertEqual(len(self.data["values"]), 4*2*512)
        for board, repeat, m, v in self.data["values"]:
            with self.subTest(board=board, repeat=repeat, rows=m):
                peak, gbps = SPECS[board]
                f, size = tensor_math.work(m)
                size += (repeat-1) * 32 * 2**20
                compute_us = f / (peak * 1e12) * 1e6
                read_us = size / (gbps * 1e9) * 1e6
                self.assertEqual((v["f"], v["d"]), (f, size))
                self.assertAlmostEqual(v["i"], f / size)
                self.assertAlmostEqual(v["ridge"], peak * 1000 / gbps)
                self.assertAlmostEqual(v["math"], compute_us)
                self.assertAlmostEqual(v["load"], read_us)
                self.assertAlmostEqual(v["cap"], f / max(read_us, compute_us) / 1e6)
                self.assertEqual(v["side"], "访存" if read_us > compute_us else "计算")

    def test_roofline_buttons_reset_and_plot(self):
        d = self.data
        self.assertEqual(d["initial"], d["reset"])
        self.assertEqual([s["m"] for s in d["clicks"]], [1, 128, 192, 256, 512])
        for name, expected in (("initial", (192, 0, 2, 1)), ("manual", (191, 0, 2, 1)),
                               ("twice", (191, 0, 2, 2)), ("pcie", (191, 1, 2, 2)),
                               ("nvl", (191, 1, 3, 2))):
            self.assertEqual(tuple(d[name][k] for k in ("m", "a", "h", "rep")), expected)
        for s in d["clicks"] + [d[k] for k in ("manual", "twice", "pcie", "nvl", "reset")]:
            m = s["m"]
            self.assertEqual(s["label"], f"{m} 行")
            self.assertEqual(s["pressed"], [n == m for n in (1,128,192,256,512)])
            f, size = tensor_math.work(m)
            size += (s["rep"]-1) * 32 * 2**20
            self.assertAlmostEqual(float(s["intensity"].split()[0]), f / size, delta=.00501)
            self.assertIn(f"权重读{32*s['rep']}MiB", s["size"])
            plot = ElementTree.fromstring("<svg>" + s["svg"] + "</svg>")
            self.assertEqual(len(plot.findall("polyline")), 2)
            self.assertEqual(len(plot.findall("circle")), 2)
            for board, text, point in zip((s["a"], s["h"]), s["cards"], plot.findall("circle")):
                p, bw = SPECS[board]
                values = re.findall(r"([\d.]+) μs", text)
                self.assertEqual(len(values), 3)
                read, calc = size / bw / 1000, f / p / 1e6
                for actual, want in zip(values, (max(read,calc), read, calc)):
                    self.assertAlmostEqual(float(actual), want, delta=.00501)
                self.assertIn("访存项" if read > calc else "计算项", text)
                self.assertAlmostEqual(float(point.get("cx")), 50+438*(math.log2(f/size)+2)/12)
                cap = f / max(read, calc) / 1e6
                self.assertAlmostEqual(float(point.get("cy")), 232-215*(math.log2(cap)+1)/12)


if __name__ == "__main__":
    unittest.main()
