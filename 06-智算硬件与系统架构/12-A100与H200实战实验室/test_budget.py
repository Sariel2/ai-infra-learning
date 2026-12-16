"""The hardware lab uses no third-party packages."""
import unittest
from budget import GB, GIB, MIB, estimate


class BudgetTests(unittest.TestCase):
    def test_memory_units_and_topology(self):
        rows = [estimate(n, 70*1024) for n in (1,2,4,8)]
        self.assertEqual([x.weight for x in rows],[n*GB for n in (96,52,30,19)])
        self.assertEqual([x.kv for x in rows],[n*GIB for n in (16,8,4,2)])
        self.assertEqual([x.replicas for x in rows],[8,4,2,1])
        self.assertEqual([x.margin >= 0 for x in rows],[False,True,True,True])
        self.assertEqual(estimate(2,71680,devices=4).replicas,2)

    def test_three_budgets(self):
        for budget,first in [(34,8),(70,2),(120,1)]:
            fits = [tp for tp in (1,2,4,8) if estimate(tp,budget*1024).margin >= 0]
            self.assertEqual(min(fits),first)

    def test_precision_and_copy(self):
        g=estimate(8,34816)
        self.assertEqual(g.capacity,34816*MIB)
        self.assertEqual(estimate(8,34816,kv_layout="copy").kv,16*GIB)
        self.assertLess(estimate(8,34816,kv_layout="copy").margin,0)
        self.assertEqual(estimate(4,34816,replicated_gb=0).weight,24*GB)
        self.assertEqual(estimate(1,1,1,1).kv,131072)
        self.assertEqual(estimate(2,1,tokens=16384).kv,16*GIB)

    def test_edge_of_fit(self):
        n=estimate(2,1).need
        minimum=(n+MIB-1)//MIB
        self.assertTrue(estimate(2,minimum-1).margin < 0 <= estimate(2,minimum).margin)

    def test_invalid(self):
        for opts in (dict(requests=0),dict(tokens=-1),dict(replicated_gb=97),
                     dict(replicated_gb=-1),dict(devices=3),dict(kv_layout="maybe")):
            with self.assertRaises(ValueError):
                estimate(2,1,**opts)
        for n,b in [(0,1),(3,1),(1,-1),(4,0)]:
            with self.assertRaises(ValueError):
                estimate(n,b)


if __name__ == "__main__":
    unittest.main()
