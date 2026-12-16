from unittest import TestCase
from engine_stream import run, publish
from tiny_engine import Engine


class LiveStreamTests(TestCase):
    def test_timing_for_each_output(self):
        for fault in ("none", "cancel", "cut"):
            _, streams, _ = run(fault=fault, trace_times=True)
            for result in streams.values():
                self.assertEqual(len(result["trace_ms"]), len(result["tokens"]))
                for chosen, flushed, read in result["trace_ms"]:
                    self.assertLessEqual(chosen, min(flushed, read))
                for column in zip(*result["trace_ms"]):
                    self.assertEqual(sorted(column), list(column))

    def test_two_connections(self):
        for policy, turns, work in [("yield", [[1,3],[1,2]], [49,1,1]),
                                    ("preempt", [[1,2],[1,3]], [49,1,18])]:
            trace, received, free = run(policy)
            self.assertEqual([r["work"] for r in trace], work)
            self.assertEqual(free,4)
            for name, expected in zip("AB", turns):
                stream = received[name]
                self.assertEqual(stream["turns"], expected)
                self.assertEqual(stream["http"], 200)
                self.assertTrue(stream["done"])
                self.assertEqual(stream["tokens"], [2,2])
                self.assertEqual(stream["finish"], "limit")
                self.assertIsNotNone(stream["first_ms"])
                self.assertEqual(len(stream["gap_ms"]),1)

    def test_cancel_is_not_cut(self):
        for fault, tokens, finish, seen, work in [("cancel",[2],"cancelled",True,[49,1]),
                                                ("cut",[2,2],"limit",False,[49,1,18])]:
            trace, received, free = run("preempt", fault)
            self.assertEqual([r["work"] for r in trace], work)
            self.assertEqual(free,4)
            b = received["B"]
            self.assertEqual((b["tokens"],b["finish"],b["done"]), (tokens,finish,seen))
            self.assertEqual(received["A"]["tokens"], [2,2])
            self.assertTrue(received["A"]["done"])

    def test_no_duplicate_during_partial_replay(self):
        e = Engine("preempt", capacity=3,block_size=4,budget=3)
        e.submit("A",[0],5)
        e.submit("B",[1,2,3,0]*2,2)
        out = {"A":[], "B":[]}
        publish(e, lambda n,x:out[n].append(x), "none")
        self.assertEqual(out["B"], [dict(id="B",seq=1,token=2,turn=4),
                                   dict(id="B",seq=2,token=2,turn=8),
                                   dict(id="B",finish="limit"), "[DONE]", None])
