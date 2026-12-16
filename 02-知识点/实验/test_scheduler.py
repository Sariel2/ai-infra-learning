import unittest
from scheduler import Request, run, sample

class TestScheduler(unittest.TestCase):
    def test_cases(self):
        for size,blocks,expected in [(4,4,[(2,4),(2,3),(4,4)]),
                                     (2,4,[(3,5),(4,5),(7,7)]),
                                     (4,2,[(2,4),(5,6),(6,6)])]:
            jobs=sample()
            events=run(jobs, budget=size,capacity=blocks)
            self.assertEqual([(j.first,j.end) for j in jobs],expected)
            for _,actions,peak in events:
                self.assertLessEqual(peak,blocks)
                self.assertLessEqual(sum(int(s[3:]) for s in actions if '缺块' not in s),size)
            for j in jobs:
                self.assertEqual(j.cached,j.prompt+j.output-1)
    def test_reservation(self):
        with self.assertRaises(ValueError):
            run(sample(),capacity=1)
        with self.assertRaises(RuntimeError):
            run([Request('A',4,2,1), Request('B',4,2,1)], budget=8,capacity=2)
    def test_delayed(self):
        self.assertEqual(len(run([Request('Z',1,1,3)])),3)

if __name__=="__main__":
    unittest.main()
