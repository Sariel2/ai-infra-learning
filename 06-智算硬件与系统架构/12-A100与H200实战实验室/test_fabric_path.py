import math
import unittest

from fabric_path import MIB, SIZE, bound, host_traffic, path_limits, pcie_gbs, staged_ms


class TransferTest(unittest.TestCase):
    def test_duplex_is_not_a_one_way_rate(self):
        self.assertAlmostEqual(pcie_gbs(4, 16), 4096/130)
        self.assertEqual(pcie_gbs(4, 16), pcie_gbs(5, 8))
        self.assertAlmostEqual(bound(path_limits()), 2.68435456)
        self.assertAlmostEqual(bound(path_limits(lanes=8)), 4.25984)
        self.assertAlmostEqual(bound(path_limits(port_gbps=400)), 2.12992)

    def test_sharing(self):
        self.assertEqual(bound(path_limits(8)), bound(path_limits(1)))
        self.assertAlmostEqual(bound(path_limits(2,shared_gbps=400)), 2.68435456)
        self.assertAlmostEqual(bound(path_limits(8,shared_gbps=400)), 10.73741824)
        self.assertAlmostEqual(bound(path_limits(8,shared_gbps=200)), 21.47483648)

    def test_host_buffers(self):
        for a,b in ((False,False), (True,False), (False,True), (True,True)):
            self.assertEqual(host_traffic(a,b)//MIB, 128*(int(a)+int(b)))

    def test_partial_overlap(self):
        for n in (1,2,4,8,16):
            for speeds in ((24,25,24), (32,20,24), (15,25,28), (25,25,25)):
                times = [SIZE / n / (speed*1e6) for speed in speeds]
                self.assertAlmostEqual(staged_ms(n,*speeds), sum(times)+(n-1)*max(times))
        self.assertAlmostEqual(staged_ms(16), 3.138737493333333, places=6)

    def test_invalid_inputs(self):
        for n in (-1, 0, 9, True, 2.5):
            with self.assertRaises(ValueError):
                path_limits(n)
        for n in (0, 3, 4097, False):
            with self.assertRaises(ValueError):
                staged_ms(n)
        for speed in [0, -1, math.inf, math.nan]:
            with self.assertRaises(ValueError):
                path_limits(shared_gbps=speed)
            with self.assertRaises(ValueError):
                staged_ms(1, network=speed)
        for gen,width in ((6,16),(4,3),(4,0)):
            with self.assertRaises(ValueError):
                pcie_gbs(gen,width)


if __name__ == "__main__":
    unittest.main()
