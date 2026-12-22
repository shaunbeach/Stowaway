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
