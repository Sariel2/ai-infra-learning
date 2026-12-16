"""Offline checks for K15/K16. Uses no kubeconfig, network or drivers."""
import itertools
from pathlib import Path
from dataclasses import replace
import unittest
import cluster_lab as lab

class ClusterLab(unittest.TestCase):
    def test_hold_not_activity(self):
        a,h = lab.snapshot()
        self.assertEqual((len(a.quiet)+len(h.quiet), a.free,h.free), (7,[4,5,6],[5,6,7]))
        self.assertEqual(replace(a,blocked=frozenset([3,7])).free, a.free)
        self.assertEqual(replace(a,quiet=frozenset()).free,a.free)

    def test_placements(self):
        before = lab.snapshot()
        after = lab.snapshot(True)
        self.assertEqual(lab.decide(before,4,"h200",8),{"A":["model","gpu"],"H":["gpu","cpu","taint"]})
        self.assertEqual(lab.decide(after,4,"h200",8,quota=3),{"admission":["quota"]})
        self.assertEqual(lab.decide(after,4,"h200",8,quota=4)["H"],["cpu","taint"])
        self.assertEqual(lab.decide(after,4,"h200",8,["lab"],4)["H"],["cpu"])
        self.assertEqual(lab.decide([replace(after[1],cpu=8)],4,"h200",8,["lab"],4)["H"],[])

    def test_limits(self):
        for returned,count,cpu,allowed,quota in itertools.product([False,True],range(1,10),[6,7],[False,True],[3,4,8]):
            result=lab.decide(lab.snapshot(returned),count,"h200",cpu,["lab"] if allowed else [],quota)
            self.assertEqual(result.get("H")==[],count<=min(3+int(returned),quota) and cpu<=6 and allowed)

    def test_bad_inputs(self):
        for n in [0,-1,1.5]:
            with self.assertRaises(ValueError):
                lab.decide([],n)
        with self.assertRaises(ValueError):
            replace(lab.snapshot()[0],held=frozenset({8}))
        for ready in [[],[-1]]:
            with self.assertRaises(ValueError):
                lab.delays(ready,1)

    def test_wait(self):
        for lag,tail,total,t0,t7 in [(70,20,180,80,20),(10,20,120,20,20),(70,10,170,70,10)]:
            self.assertEqual(lab.delays([100]*7+[90+lag],tail),(total,[t0]*7+[t7]))

    def test_manifest_matches_lesson(self):
        root=Path(__file__).resolve().parents[2]/"03-经典框架与实战"
        template=(root/"实验/four-gpu-job.yaml").read_text()
        self.assertIn("```yaml\n"+template+"```",(root/"排查一个四卡作业.md").read_text())
        try:
            import yaml
        except ImportError:
            self.skipTest("optional PyYAML")
        spec=yaml.safe_load(template)["spec"]
        self.assertIs(spec["suspend"],True)
        pod=spec["template"]["spec"]
        self.assertEqual(pod["nodeSelector"]["lab.example/gpu-family"],"h200")
        self.assertFalse(pod["automountServiceAccountToken"])
        ctr=pod["containers"][0]
        self.assertTrue(ctr["image"].startswith("registry.invalid/"))
        self.assertEqual(ctr["resources"]["requests"]["cpu"],"8")
        for field in ("requests","limits"):
            self.assertEqual(ctr["resources"][field]["nvidia.com/gpu"],4)
        compile(ctr["args"][0],"example-probe","exec")
