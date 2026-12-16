"""合成案例，不读取本机GPU、凭据或集群配置。"""
import unittest
from dataclasses import replace

from cluster_walk import BASE, CASES, Node, walk
from first_step import identity, check_rows


class ClusterLabTests(unittest.TestCase):
    def test_expected_stops(self):
        groups = {
            "complete": ("ok", "swap"),
            "gang": ("busy", "unhealthy", "label", "cpu"),
            "queue": ("queue",),
            "quota": ("quota",),
            "unit": ("mig",),
            "numa": ("numa",),
            "discovery": ("dns",),
            "identity": ("duplicate",),
            "members": ("missing",),
            "collective": ("collective",),
        }
        self.assertEqual(set(CASES), {name for names in groups.values() for name in names})
        for stop, names in groups.items():
            for name in names:
                with self.subTest(name=name):
                    result = walk(CASES[name])
                    self.assertEqual(result.stop, stop)
                    self.assertEqual(len(result.records), 16 if stop == "complete" else 0)

    def test_idle_and_unavailable_are_distinct(self):
        busy = CASES["busy"].nodes[1]
        degraded = CASES["unhealthy"].nodes[1]
        self.assertEqual(busy.free, degraded.free)
        self.assertEqual((busy.healthy, busy.claimed), (8, 1))
        self.assertEqual((degraded.healthy, degraded.claimed), (7, 0))
        self.assertFalse(any("已经绑定" in t for t in walk(CASES["busy"]).lines))
        self.assertTrue(any("已经绑定" in t for t in walk(CASES["numa"]).lines))

    def test_single_domain_with_room(self):
        nodes = tuple(replace(n, numa=(8, 0)) for n in BASE.nodes)
        # 只检查本课设定的GPU提示。其他资源在此例中假定可以对齐。
        self.assertEqual(walk(replace(BASE, nodes=nodes, single_numa=True)).stop, "complete")

    def test_thresholds(self):
        for memory, cpu, expect in [(96, 16, "complete"), (95, 16, "gang"), (96, 15, "gang")]:
            with self.subTest(memory=memory, cpu=cpu):
                nodes = (Node("A", memory=memory, cpu=cpu), Node("H"))
                self.assertEqual(walk(replace(BASE, nodes=nodes)).stop, expect)
        self.assertEqual(walk(replace(BASE, quota=15)).stop, "quota")

    def test_mapping_is_not_a_hardware_id(self):
        for case, machine in [("ok", "H"), ("swap", "A")]:
            outcome = walk(CASES[case])
            self.assertIn(f"全局12号在{machine}，本地4号。", outcome.lines)
            self.assertEqual(outcome.records[12], (12, 8.5, 1.915))

    def test_ranks_are_global_and_local(self):
        valid = dict(WORLD_SIZE="16", LOCAL_WORLD_SIZE="8", LOCAL_RANK="4",
                     VC_TASK_INDEX="1", RANK="12")
        self.assertEqual(identity(valid), (12, 4))
        for key, changed in (("RANK", "4"), ("VC_TASK_INDEX", "0"),
                             ("WORLD_SIZE", "8"), ("LOCAL_RANK", "8"),
                             ("LOCAL_WORLD_SIZE", "4")):
            with self.assertRaises(ValueError):
                identity({**valid, key: changed})

    def test_missing_duplicate_or_bad_update(self):
        rows = [(i, 8.5, 1.915) for i in range(16)]
        check_rows(rows[::-1])
        for end in [[], [rows[0]], [(15, 136, 1.915)], [(15, 8.5, 2)],
                    [(15, float("nan"), 1.915)]]:
            with self.assertRaises(ValueError):
                check_rows(rows[:-1] + end)

    def test_invalid_snapshot(self):
        with self.assertRaises(ValueError):
            Node("A", healthy=56)
        with self.assertRaises(ValueError):
            Node("H", healthy=7, claimed=8)
        with self.assertRaises(ValueError):
            walk(replace(BASE, nodes=(Node("H"), Node("H"))))


if __name__ == "__main__":
    unittest.main()
