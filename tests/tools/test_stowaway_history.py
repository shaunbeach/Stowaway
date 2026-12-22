"""The Stowaway app's view of the records: pages of requests, and one in full."""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import stowaway_history as history

NOW = 1_797_800_000_000


def request(number, **fields):
    record = {"record": "request", "request_id": "req-%03d" % number, "run_id": "run-a", "ts_ms": NOW + number,
              "model_id": "qwen4", "status": "completed", "finish_reason": "stop", "prompt_tokens": 1000,
              "cached_tokens": 900, "completion_tokens": 100, "decode_tok_s": 20.0, "ttft_ms": 500,
              "experts": {"exact_hit_rate": 0.9}, "stages_ms": {"head": 1.5},
              "layers": {"exact_hits": [50, 40], "misses": [1, 3]}}
    record.update(fields)
    return record


class HistoryTests(unittest.TestCase):
    def setUp(self):
        place = tempfile.TemporaryDirectory()
        self.addCleanup(place.cleanup)
        self.folder = place.name

    def write(self, *requests):
        run = {"record": "run", "run_id": "run-a", "ts_ms": NOW, "model_id": "qwen4", "hotrod_budget": 0.04}
        with open(os.path.join(self.folder, "server.jsonl"), "w") as handle:
            handle.writelines(json.dumps(record) + "\n" for record in (run,) + requests)

    def ask(self, *arguments, status=0):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(history.main(["--dir", self.folder] + list(arguments)), status, out.getvalue())
        return json.loads(out.getvalue())

    def test_pages_follow_on_without_gap_or_repeat(self):
        # Five of them at one time: the id decides their order.
        self.write(*[request(n, ts_ms=NOW + max(n, 5) + 0.25) for n in range(12)])
        seen, before = [], []
        for _ in range(5):
            page = self.ask("requests", "--limit", "3", *before)
            self.assertEqual(page["total"], 12)
            seen += [row["request_id"] for row in page["requests"]]
            if page["next"] is None:
                break
            before = ["--before=" + page["next"]]
        self.assertEqual(seen, ["req-%03d" % n for n in reversed(range(12))])

    def test_filters(self):
        self.write(request(1), request(2, model_id="gemma"), request(3, status="cancelled", finish_reason=None))
        self.assertEqual([r["request_id"] for r in self.ask("requests", "--model", "qwen4")["requests"]],
                         ["req-003", "req-001"])
        page = self.ask("requests", "--status", "cancelled")
        self.assertEqual((page["total"], [r["status"] for r in page["requests"]]), (1, ["cancelled"]))
        # The choice of models does not shrink with the filter.
        self.assertEqual(page["models"], [{"model_id": "qwen4", "requests": 2}, {"model_id": "gemma", "requests": 1}])

    def test_one_request_in_full(self):
        self.write(*[request(n, decode_tok_s=10.0 + n) for n in range(12)],
                   request(50, prompt_tokens=90_000), request(60, decode_tok_s=9.0))
        one = self.ask("request", "--id", "req-060")
        self.assertEqual((one["request"]["stages_ms"], one["run"]["hotrod_budget"]), ({"head": 1.5}, 0.04))
        self.assertEqual([(row["layer"], row["misses"]) for row in one["layers"]], [(0, 1), (1, 3)])
        # Of the twelve before it, not the one with the far longer prompt.
        self.assertEqual(one["usual"], {"decode_tok_s": 15.5, "ttft_ms": 500, "replies": 12})
        self.assertIsNone(self.ask("request", "--id", "req-003")["usual"])

    def write_two_setups(self):
        """Budget 0.04 by default, and a quicker one at 0.08, twelve replies each."""
        quick = [request(n, run_id="run-b", ts_ms=NOW + 3 * 86_400_000 + n, decode_tok_s=30.0 + n % 3)
                 for n in range(100, 112)]
        self.write(*[request(n, decode_tok_s=20.0 + n % 3) for n in range(12)], *quick,
                   request(200, run_id="run-b", ts_ms=NOW + 9 * 86_400_000))
        with open(os.path.join(self.folder, "server.jsonl"), "a") as handle:
            handle.write(json.dumps({"record": "run", "run_id": "run-b", "ts_ms": NOW, "model_id": "qwen4",
                                     "hotrod": True, "hotrod_budget": 0.08, "expert_slots": 88,
                                     "git_sha": "1a2b3c4d"}) + "\n")

    def test_setups_and_their_comparison(self):
        self.write_two_setups()
        found = self.ask("setups")["setups"]
        self.assertEqual([(s["id"], s["replies"]) for s in found], [
            ("set~qwen4~1~0.08~88", 13), ("set~qwen4~-~0.04~-", 12), ("build~qwen4~1a2b3c4d", 13)])
        pair = self.ask("compare", "--a=set~qwen4~-~0.04~-", "--b=set~qwen4~1~0.08~88")
        speed = pair["measures"][0]
        self.assertEqual((speed["name"], speed["a"], speed["b"], speed["clear"]), ("decode_tok_s", 21.0, 31.0, True))
        self.assertEqual((pair["a"]["replies"], pair["a"]["speeds"][2]), (12, 21.0))
        self.assertIn({"setting": "hotrod_budget", "A": "0.04", "B": "0.08"}, pair["settings"])
        # A build stands for its replies too, and equal sides differ in nothing.
        same = self.ask("compare", "--a=build~qwen4~1a2b3c4d", "--b=set~qwen4~1~0.08~88")
        self.assertEqual((same["settings"], [m["clear"] for m in same["measures"]].count(True)), ([], 0))
        empty = self.ask("compare", "--a=set~qwen4~-~0.04~-", "--b=set~qwen4~1~0.08~88", "--prompt=long")
        self.assertEqual((empty["a"]["replies"], empty["a"]["speeds"], empty["measures"]), (0, None, []))

    def test_an_unknown_setup_is_an_error_in_words(self):
        self.write_two_setups()
        for bad in ("qwen4", "set~qwen4~1", "set~qwen4~x~y~z", "other~qwen4~1~1~1"):
            self.assertIn("no setup", self.ask("compare", "--a=" + bad, "--b=" + bad, status=1)["error"])

    def test_trends_go_day_by_day(self):
        self.write_two_setups()
        found = self.ask("trends", "--model", "qwen4")
        # The single reply of the last day says too little to be a point.
        self.assertEqual([(day["replies"], day["decode_tok_s"], day["hotrod"]) for day in found["days"]],
                         [(12, 21.0, "0.04"), (12, 31.0, "0.08")])
        self.assertEqual(found["slower"], [])
        self.assertEqual(len(self.ask("trends", "--model", "qwen4", "--setup=set~qwen4~1~0.08~88")["days"]), 1)
        self.assertEqual(self.ask("trends", "--model", "qwen4", "--days", "2")["days"], [])
        self.assertEqual(self.ask("trends", "--model", "none")["days"], [])

    def test_trends_say_what_got_slower(self):
        day = 86_400_000
        self.write(*[request(n, ts_ms=NOW + n, decode_tok_s=20.0 + n % 3 / 10) for n in range(30)],
                   *[request(n, ts_ms=NOW + 10 * day + n, decode_tok_s=15.0 + n % 3 / 10) for n in range(100, 130)])
        [finding] = self.ask("trends", "--model", "qwen4")["slower"]
        self.assertEqual((finding["measure"], finding["before"], finding["after"]), ("decode_tok_s", 20.1, 15.1))

    def test_heat_is_of_the_seconds_it_ran(self):
        self.write(request(1, ts_ms=NOW + 60_000, total_ms=30_000), request(2, ts_ms=NOW + 900_000, total_ms=1_000))
        samples = [(20, 99.0), (29, 60.0), (45, 71.5), (62, 65.0), (70, 98.0)]
        with open(os.path.join(self.folder, "samples.jsonl"), "w") as handle:
            handle.writelines(json.dumps({"record": "sample", "ts_ms": NOW + second * 1000, "gpu_temp_c": degrees,
                                          "gpu_power_w": 8.0}) + "\n" for second, degrees in samples)
        self.assertEqual(self.ask("request", "--id", "req-001")["heat"],
                         {"cpu_temp_c": None, "gpu_temp_c": 71.5, "gpu_power_w": 8.0})
        self.assertIsNone(self.ask("request", "--id", "req-002")["heat"])

    def test_what_is_missing_is_said(self):
        self.assertIn("no telemetry records", self.ask("requests", status=1)["error"])
        self.write(request(1))
        self.assertIn("no request has the id", self.ask("request", "--id", "x' OR 1=1", status=1)["error"])


if __name__ == "__main__":
    unittest.main()
