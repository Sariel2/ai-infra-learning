from itertools import product
from random import Random
from unittest import TestCase

from mini_decoder import forward
from tiny_engine import Engine, demo, pair


class EngineTests(TestCase):
    def test_two_policies(self):
        for policy, work, finish in [("yield", [49, 1, 1], [3, 2]),
                                     ("preempt", [49, 1, 18], [2, 3])]:
            rows = demo(policy)
            self.assertEqual([r["work"] for r in rows], work)
            self.assertEqual([next(r["turn"] for r in rows if r["requests"][n]["done"])
                              for n in "AB"], finish)
            self.assertEqual(rows[0]["requests"]["B"]["outputs"], [2])
            self.assertEqual(rows[-1]["requests"]["B"]["outputs"], [2, 2])
            for a, capacity, expected in [(31, 4, [48, 2]), (32, 5, [49, 2])]:
                self.assertEqual([r["work"] for r in demo(policy, a, capacity)], expected)

    def test_evict_and_rebuild(self):
        engine = pair("preempt")
        first, second, third = engine.rounds()
        b = second["requests"]["B"]
        self.assertEqual((b["outputs"], b["cached"], b["blocks"]), ([2], 0, []))
        self.assertEqual(first["requests"]["B"]["blocks"], [2, 3])
        self.assertEqual(second["requests"]["A"]["blocks"], [0, 1, 2])
        self.assertEqual(third["requests"]["B"]["blocks"], [0, 1])
        self.assertEqual(third["replay"], 17)
        self.assertEqual(engine.pool.free_count, 4)

    def check_scores(self, job):
        known = list(job.prompt)
        self.assertEqual(len(job.outputs), len(job.scores))
        for out, score in zip(job.outputs, job.scores):
            full = forward(known)[-1]
            self.assertEqual(score, full)
            self.assertEqual(out, max(range(4), key=full.__getitem__))
            known.append(out)

    def test_partial_replay(self):
        e = Engine("preempt",capacity=3,block_size=4,budget=3)
        e.submit("A",[0],5)
        e.submit("B",[1,2,3,0]*2,2)
        rows = list(e.rounds())
        self.assertEqual([r["replay"] for r in rows], [0,0,0,0,0,3,3,2])
        self.assertEqual([len(r["requests"]["B"]["outputs"]) for r in rows],
                         [0,0,0,1,1,1,1,2])
        for job in e.jobs.values():
            self.check_scores(job)

    def test_late_arrival_cancel(self):
        e = Engine(block_size=2,capacity=4,budget=3)
        a = e.submit("A",[0,1,2],3)
        e.tick()
        b = e.submit("B",[1,2,3],2)
        e.tick()
        self.assertTrue(e.cancel("A"))
        self.assertFalse(e.cancel("A"))
        self.assertEqual((len(a.cache),a.outputs), (0,[2,2]))
        self.assertEqual(e.tick()["requests"]["A"]["action"], "cancelled")
        list(e.rounds())
        self.check_scores(b)
        self.assertEqual(e.pool.free_count,4)
        self.assertFalse(e.cancel("B"))
        with self.assertRaises(StopIteration):
            e.tick()

    def test_both_stalled(self):
        for policy in ("yield","preempt"):
            e = Engine(policy, capacity=2, block_size=4, budget=8)
            for name in "AB":
                e.submit(name, [0]*4)
            e.tick()
            if policy == "yield":
                with self.assertRaisesRegex(RuntimeError,"无进展"):
                    e.tick()
                e.cancel("B")
            list(e.rounds())
            self.assertEqual(e.pool.free_count,2)

    def test_boundary(self):
        e = Engine(capacity=1, block_size=3)
        for prompt,limit in [([],1), ([4],1), ([-1],1), ([True],1), ([0],0), ([0,0],3)]:
            with self.assertRaises(ValueError):
                e.submit("A",prompt,limit)
        e.submit("A",[0,1,2],1)
        with self.assertRaises(ValueError):
            e.submit("A",[1])
        self.assertTrue(e.tick()["requests"]["A"]["done"])
        self.assertEqual(e.pool.free_count,1)

    def test_mixed_lengths(self):
        rng = Random(7)
        for size, pages, budget in product((1,2,4), (2,3,4), (1,3,8)):
            e = Engine("preempt", capacity=pages, block_size=size, budget=budget)
            target = 0
            for n in "ABCD":
                length = rng.randint(1, size*pages)
                limit = rng.randint(1, size*pages-length+1)
                e.submit(n,[rng.randrange(4) for _ in range(length)],limit)
                target += length + limit - 1
            net = 0
            for r in e.rounds():
                self.assertLessEqual(e.turn, 4*target)
                self.assertTrue(0 < r["work"] <= budget)
                blocks = [b for item in r["requests"].values() for b in item["blocks"]]
                self.assertEqual(len(set(blocks)), len(blocks))
                net += r["work"] - r["replay"]
            self.assertEqual(net, target)
            self.assertEqual(e.pool.free_count,pages)
            for j in e.jobs.values():
                self.assertEqual(len(j.outputs), j.limit)
                self.check_scores(j)
