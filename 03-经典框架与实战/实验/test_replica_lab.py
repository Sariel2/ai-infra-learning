import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
import replica_lab as lab


class ReplayTests(TestCase):
    def test_interactive_replay_matches_source(self):
        here = Path(__file__).resolve().parent
        page = (here.parents[1] / "双副本排障.html").read_text()
        marker = '<script id="data" type="application/json">'
        self.assertEqual(page.count(marker), 1)
        plotted = json.loads(page.split(marker, 1)[1].split("</script>", 1)[0])
        keys = ("phase", "index", "replica", "scheduled_ms", "lag_ms",
                "http", "status", "finish", "first_ms", "total_ms")
        rows = map(json.loads, (here / "双副本样本.jsonl").read_text().splitlines())
        self.assertEqual(plotted, [{key: row[key] for key in keys} for row in rows])
        self.assertEqual([(r["phase"], r["index"]) for r in plotted
                          if r["status"] == "missing_done"],
                         [("incident", i) for i in (9, 19, 29)])

    def test_checked_in_sample(self):
        lines = Path(__file__).with_name("双副本样本.jsonl").read_text().splitlines()
        self.assertEqual(len(lines), 90)
        for phase, ok, good, p95 in [("baseline", 30, 30, 20.647),
                                    ("incident", 27, 15, 170.607),
                                    ("recovery", 30, 30, 20.107)]:
            group = [r for r in map(json.loads, lines) if r["phase"] == phase]
            self.assertEqual([r["scheduled_ms"] for r in group], list(range(0,1200,40)))
            self.assertTrue(all(0 <= r["lag_ms"] < 40 for r in group))
            result = lab.report(group, 120)
            self.assertEqual((result["sent"], result["http200"], result["ok"],
                              result["on_time"], result["p95_ms"]), (30,30,ok,good,p95))
            self.assertEqual(lab.report(group, 200)["on_time"], ok)

    def test_bad_end_never_qualifies(self):
        r = dict(http=200, first_ms=20, lag_ms=0, status="missing_done")
        self.assertIsNone(lab.report([r], 500)["p95_ms"])
        self.assertEqual(lab.report([r], 500)["on_time"], 0)
        self.assertEqual(lab.report([dict(r, status="ok")], 20)["on_time"], 1)

    def test_synthetic_stream(self):
        with lab.replica() as a, lab.replica(True) as b:
            rows = lab.play([a,b], 10, 20, "incident")
        self.assertEqual([r["replica"] for r in rows], list("AB"*5))
        self.assertTrue(all(r["http"] == 200 and r["finish"] == "stop" for r in rows))
        self.assertEqual([r["replica"] for r in rows if r["status"] == "missing_done"], ["B"])
        self.assertEqual(lab.report(rows, 120)["ok"], 9)
        self.assertTrue(all("response_id" not in r for r in rows))

    def test_bad_ports_never_send(self):
        import contextlib, io
        for ports in (["70000"],["1","1"],["10","20","30"]):
            with patch.object(lab.client, "request") as send, patch("sys.argv", ["prog","--ports"]+ports):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    lab.main()
                send.assert_not_called()
