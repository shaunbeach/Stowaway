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
DAY = 86_400_000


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

    def test_a_comparison_says_whether_the_days_were_the_same(self):
        self.write_two_setups()
        pair = ("compare", "--a=set~qwen4~-~0.04~-", "--b=set~qwen4~1~0.08~88")
        self.assertEqual(self.ask(*pair)["together"], {"days": 0, "a": 0, "b": 0})
        # Four more of the first setup, on the second one's day.
        with open(os.path.join(self.folder, "server.jsonl"), "a") as handle:
            handle.writelines(json.dumps(request(n, ts_ms=NOW + 3 * DAY + n)) + "\n" for n in range(300, 304))
        self.assertEqual(self.ask(*pair)["together"], {"days": 1, "a": 4 / 16, "b": 12 / 13})
        self.assertIsNone(self.ask(*pair, "--prompt=long")["together"])

    def test_requests_of_one_setup(self):
        self.write_two_setups()
        page = self.ask("requests", "--setup=set~qwen4~1~0.08~88", "--limit", "5")
        self.assertEqual((page["total"], page["requests"][0]["request_id"], len(page["requests"])), (13, "req-200", 5))
        rest = self.ask("requests", "--setup=set~qwen4~1~0.08~88", "--before=" + page["next"])
        self.assertEqual([r["request_id"] for r in rest["requests"]], ["req-%03d" % n for n in range(107, 99, -1)])
        self.assertIn("no setup", self.ask("requests", "--setup=x", status=1)["error"])

    def write_budgets(self, *requests):
        """Runs with HotRod off (run-off-N) and at 0.05 (run-hot-N)."""
        runs = [{"record": "run", "run_id": "run-%s-%d" % (name, n), "ts_ms": NOW, "model_id": "qwen4",
                 "hotrod": budget is not None, "hotrod_budget": budget, "expert_slots": 88}
                for name, budget in (("off", None), ("hot", 0.05)) for n in range(4)]
        self.write(*requests)
        with open(os.path.join(self.folder, "server.jsonl"), "a") as handle:
            handle.writelines(json.dumps(record) + "\n" for record in runs)

    def test_heat_is_not_credited_with_what_hotrod_does(self):
        # HotRod doubles the speed and mostly runs hot; heat itself takes a tenth.
        found, number = [], 0
        for name, level, speed, count in (("off", "nominal", 10.0, 90), ("off", "heavy", 9.0, 30),
                                          ("hot", "nominal", 20.0, 30), ("hot", "heavy", 18.0, 90)):
            for n in range(count):
                number += 1
                found.append(request(number, run_id="run-%s-%d" % (name, n % 4), decode_tok_s=speed,
                                     host={"thermal_start": level}))
        self.write_budgets(*found, request(900, run_id="run-off-0", host={"thermal_start": "moderate"}))
        heat = self.ask("explore", "--model", "qwen4")["heat"]
        # One reply on a warm Mac is no level.
        self.assertEqual([(one["level"], one["replies"], one["decode_tok_s"], one["off"]) for one in heat["levels"]],
                         [("nominal", 120, 10.0, 0.75), ("heavy", 120, 18.0, 0.25)])
        self.assertAlmostEqual(heat["together"]["change"], 0.8)
        self.assertAlmostEqual(heat["held"]["change"], -0.1)
        self.assertTrue(heat["held"]["low"] <= -0.1 + 1e-9 and heat["held"]["high"] >= -0.1 - 1e-9)
        self.assertEqual([(one["hotrod_budget"], one["levels"][1]["decode_tok_s"]) for one in heat["settings"]],
                         [(None, 9.0), (0.05, 18.0)])
        self.assertEqual(self.ask("explore", "--model", "qwen4")["heat"], heat)

    def test_a_setting_without_both_ends_is_left_out_of_the_held_difference(self):
        found = [request(n, run_id="run-off-%d" % (n % 4), decode_tok_s=10.0, host={"thermal_start": "nominal"})
                 for n in range(40)]
        found += [request(n, run_id="run-hot-%d" % (n % 4), decode_tok_s=20.0, host={"thermal_start": "heavy"})
                  for n in range(100, 140)]
        self.write_budgets(*found)
        heat = self.ask("explore", "--model", "qwen4")["heat"]
        self.assertAlmostEqual(heat["together"]["change"], 1.0)
        self.assertIsNone(heat["held"])
        self.assertIsNone(heat["settings"][0]["levels"][1]["decode_tok_s"])

    def test_a_setup_knows_whether_it_ran_beside_hotrod_off(self):
        self.write_budgets(
            *[request(n, run_id="run-off-0", decode_tok_s=7.0 + n % 3, experts={"standin_rate": 0.0}) for n in range(12)],
            *[request(n, run_id="run-hot-0", decode_tok_s=14.0, experts={"standin_rate": 0.15},
                      ts_ms=NOW + (n % 4 == 0) * 5 * DAY + n) for n in range(100, 112)])
        off, hot = self.ask("explore", "--model", "qwen4")["setups"]
        self.assertEqual((off["id"], off["decode_tok_s"], off["quarters"], off["beside_off"]),
                         ("set~qwen4~0~-~88", 8.0, [7.0, 9.0], 1))
        self.assertEqual((hot["hotrod_budget"], hot["standin_rate"], hot["beside_off"]), (0.05, 0.15, 0.75))
        # Its id asks for its requests.
        self.assertEqual(self.ask("requests", "--setup=" + hot["id"])["total"], 12)

    def test_waits_go_with_what_had_to_be_read(self):
        self.write(*[request(n, prompt_tokens=20_000, prefill_tokens=50, ttft_ms=1000 + n) for n in range(100)],
                   *[request(n, prompt_tokens=20_000, prefill_tokens=18_000, ttft_ms=300_000) for n in range(200, 205)],
                   request(300, prefill_tokens=50, ttft_ms=9, status="failed"))
        waits = self.ask("explore", "--model", "qwen4")["waits"]
        short, long = waits["read"]
        self.assertEqual((short["from"], short["to"], short["replies"], short["p50_ms"], short["p95_ms"], short["p99_ms"]),
                         (0, 64, 100, 1049.5, 1094, 1098))
        # Five replies have no slowest 5%.
        self.assertEqual((long["from"], long["to"], long["p50_ms"], long["p95_ms"], long["p99_ms"]),
                         (16384, None, 300_000, None, None))
        self.assertAlmostEqual(long["of_replies"], 5 / 105)
        self.assertAlmostEqual(long["of_waiting"], 1_500_000 / 1_604_950)
        self.assertEqual([(one["from"], one["replies"]) for one in waits["prompt"]], [(16384, 105)])

    def test_exploring_a_model_without_replies(self):
        self.write(request(1))
        self.assertEqual(self.ask("explore", "--model", "none"),
                         {"setups": [], "heat": {"levels": [], "settings": [], "together": None, "held": None},
                          "waits": {"prompt": [], "read": []},
                          "layout_fit": {"layouts": [], "days": [], "runs": [], "uniform_cv": None}})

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

    def test_analyst_filters_sorting_and_summary(self):
        runs = [
            {"record": "run", "run_id": "run-off", "server_id": "srv-1", "ts_ms": NOW, "model_id": "qwen4",
             "hotrod": False, "hotrod_budget": None, "git_sha": "aaaa1111", "slots_per_layer": [96, 96]},
            {"record": "run", "run_id": "run-02", "server_id": "srv-2", "ts_ms": NOW + 1000, "model_id": "qwen4",
             "hotrod": True, "hotrod_budget": 0.02, "git_sha": "bbbb2222", "slots_per_layer": [144, 112]},
        ]
        reqs = [
            request(1, run_id="run-off", ts_ms=NOW + 100, decode_tok_s=10.0, ttft_ms=800,
                    prompt_tokens=2000, completion_tokens=100, cache_tier="none", workspace="ws-a",
                    experts={"exact_hits": 80, "hotrod_standins": 0, "misses": 20,
                             "exact_hit_rate": 0.8, "standin_rate": 0.0, "miss_rate": 0.2},
                    ssd={"demand_read_bytes": 1_073_741_824, "prefetch_read_bytes": 0},
                    host={"thermal_worst": "nominal"}),
            request(2, run_id="run-02", ts_ms=NOW + 5000, decode_tok_s=20.0, ttft_ms=200,
                    prompt_tokens=4000, completion_tokens=300, cache_tier="ram", workspace="ws-b",
                    itl={"count": 5, "p50_ms": 40, "p95_ms": 60, "p99_ms": 70, "max_ms": 75,
                         "stalls": 0, "bucket_edges_ms": [20, 50], "bucket_counts": [1, 3, 1]},
                    experts={"exact_hits": 240, "hotrod_standins": 40, "misses": 20,
                             "exact_hit_rate": 0.8, "standin_rate": 0.1333, "miss_rate": 0.0667},
                    ssd={"demand_read_bytes": 536_870_912, "prefetch_read_bytes": 536_870_912},
                    host={"thermal_worst": "heavy"}),
            request(3, run_id="run-02", ts_ms=NOW + 9000, status="failed", error_code="oom_test",
                    decode_tok_s=None, ttft_ms=100, prompt_tokens=500, completion_tokens=0,
                    cache_tier="disk", workspace="ws-b",
                    ssd={"demand_read_bytes": 0, "prefetch_read_bytes": 0},
                    host={"thermal_worst": "moderate"}),
        ]
        with open(os.path.join(self.folder, "server.jsonl"), "w") as handle:
            handle.writelines(json.dumps(r) + "\n" for r in runs + reqs)

        # Summary spans the full filtered set even when limit=1.
        page = self.ask("requests", "--limit", "1")
        s = page["summary"]
        self.assertEqual((s["count"], s["completed"], s["prompt_tokens"], s["completion_tokens"]),
                         (3, 2, 6500, 400))
        self.assertAlmostEqual(s["exact_hit_rate"], 320 / 400)
        self.assertAlmostEqual(s["standin_rate"], 40 / 400)
        self.assertAlmostEqual(s["miss_rate"], 40 / 400)
        self.assertAlmostEqual(s["ssd_total_gb"], 2.0)
        self.assertEqual(s["decode_tok_s_p50"], 15.0)

        # Individual filters.
        self.assertEqual([r["request_id"] for r in self.ask("requests", "--hotrod_budget=off")["requests"]],
                         ["req-001"])
        self.assertEqual([r["request_id"] for r in self.ask("requests", "--hotrod_budget=0.02")["requests"]],
                         ["req-003", "req-002"])
        self.assertEqual([r["request_id"] for r in self.ask("requests", "--server_id=srv-1")["requests"]],
                         ["req-001"])
        self.assertEqual([r["request_id"] for r in self.ask("requests", "--run_id=run-02")["requests"]],
                         ["req-003", "req-002"])
        self.assertEqual([r["request_id"] for r in self.ask("requests", "--cache_tier=ram")["requests"]],
                         ["req-002"])
        self.assertEqual([r["request_id"] for r in self.ask("requests", "--git_sha=BBBB")["requests"]],
                         ["req-003", "req-002"])
        self.assertEqual([r["request_id"] for r in self.ask("requests", "--workspace=ws-a")["requests"]],
                         ["req-001"])
        self.assertEqual([r["request_id"] for r in self.ask("requests", "--q=OOM_TEST")["requests"]],
                         ["req-003"])
        self.assertEqual([r["request_id"] for r in self.ask("requests", "--from_ts", str(NOW + 2000),
                                                            "--to_ts", str(NOW + 6000))["requests"]],
                         ["req-002"])

        # Sorting + offset pagination (NULLs sort last).
        sorted_page = self.ask("requests", "--sort_by=decode_tok_s", "--sort_dir=asc", "--limit=2")
        self.assertEqual([r["request_id"] for r in sorted_page["requests"]], ["req-001", "req-002"])
        self.assertEqual(sorted_page["next"], "offset~2")
        rest = self.ask("requests", "--sort_by=decode_tok_s", "--sort_dir=asc", "--limit=2",
                        "--before=" + sorted_page["next"])
        self.assertEqual([r["request_id"] for r in rest["requests"]], ["req-003"])

        # Thermal sort order: heavy > moderate > nominal.
        thermal = self.ask("requests", "--sort_by=thermal_worst", "--sort_dir=desc")
        self.assertEqual([r["request_id"] for r in thermal["requests"]], ["req-002", "req-003", "req-001"])

        # Request detail decodes JSON histogram and slots_per_layer arrays.
        detail = self.ask("request", "--id", "req-002")
        self.assertEqual(detail["request"]["itl_bucket_edges_ms"], [20, 50])
        self.assertEqual(detail["request"]["itl_bucket_counts"], [1, 3, 1])
        self.assertEqual(detail["run"]["slots_per_layer"], [144, 112])

    def test_explore_layout_fit_classifies_tight_spare_and_stability(self):
        runs = [
            {"record": "run", "run_id": "run-sens", "ts_ms": NOW, "model_id": "qwen4",
             "slot_layout": "qwen4-sensitivity", "slots_per_layer": [128, 64, 96, 64],
             "hotrod": True, "hotrod_budget": 0.02, "ram_target_bytes": 12_133_282_611,
             "thinking": "on", "reasoning_effort": "high", "sequences": 1, "port": 8081,
             "flags": ["--ram-budget", "11.3G", "--prompt-cache-memory-mib", "0",
                       "--no-mmproj", "--reasoning-budget", "16384",
                       "--reasoning-budget-message", "<49 characters>", "--reasoning", "high"]},
            # Older run with no slot_layout name: inferred as uniform from slots_per_layer.
            {"record": "run", "run_id": "run-uni", "ts_ms": NOW - DAY, "model_id": "qwen4",
             "slots_per_layer": [88, 88, 88, 88]},
        ]
        # Layer 0 (128 slots, ent 6.0 => 64 eff => pressure 0.50, low demand) => spare
        # Layer 1 (64 slots, ent 6.5 => 90.5 eff => pressure 1.41, high demand) => tight
        # Layer 2 (96 slots, ent 6.4 => 84.4 eff => pressure 0.88, mid demand) => balanced
        # Layer 3 (64 slots, ent 6.0 => 64 eff => pressure 1.00, mid demand) => balanced
        sens_reqs = [
            request(n, run_id="run-sens", ts_ms=NOW + n * 100, prefill_tokens=100, completion_tokens=120,
                    layers={
                        "active_slots": [128, 64, 96, 64],
                        "exact_hits": [90, 50, 75, 70],
                        "hotrod_standins": [5, 10, 10, 10],
                        "misses": [5, 40, 15, 20],
                        "demand_read_bytes": [100, 600, 250, 250],
                        "usage_entropy_bits": [6.0 + n * 0.01, 6.5 + n * 0.01, 6.4, 6.0],
                        "churn": [0.5, 0.7, 0.6, 0.6],
                    })
            for n in range(6)
        ]
        # Uniform run with one heavily skewed layer (layer 0 takes 70% of demand bytes).
        uni_reqs = [
            request(100 + n, run_id="run-uni", ts_ms=NOW - DAY + n * 100, prefill_tokens=100, completion_tokens=120,
                    layers={
                        "active_slots": [88, 88, 88, 88],
                        "exact_hits": [40, 85, 85, 85],
                        "hotrod_standins": [10, 5, 5, 5],
                        "misses": [50, 10, 10, 10],
                        "demand_read_bytes": [700, 100, 100, 100],
                        "usage_entropy_bits": [6.8, 5.5, 5.5, 5.5],
                        "churn": [0.8, 0.5, 0.5, 0.5],
                    })
            for n in range(6)
        ]
        with open(os.path.join(self.folder, "server.jsonl"), "w") as handle:
            handle.writelines(json.dumps(r) + "\n" for r in runs + sens_reqs + uni_reqs)

        fit = self.ask("explore", "--model", "qwen4")["layout_fit"]
        self.assertEqual([item["layout"] for item in fit["layouts"]], ["qwen4-sensitivity", "uniform"])
        sens = fit["layouts"][0]["decode"]
        uni = fit["layouts"][1]["decode"]
        self.assertIsNotNone(sens)
        self.assertEqual((sens["replies"], sens["runs"], sens["num_layers"]), (6, 1, 4))
        self.assertGreater(sens["stability_r"], 0.95)
        self.assertLess(sens["demand_cv"], uni["demand_cv"])
        self.assertEqual([row["status"] for row in sens["layers"]], ["spare", "tight", "balanced", "balanced"])
        self.assertEqual(len(fit["days"]), 2)
        self.assertEqual(len(fit["runs"]), 2)
        self.assertEqual(fit["uniform_cv"]["decode"], uni["demand_cv"])

        # Narrowing to one day or one run via layout_fit keeps the day/run list
        # and model-wide uniform baseline, and works even on a single reply.
        first_day = fit["days"][0]["day"]
        by_day = self.ask("layout_fit", "--model", "qwen4", "--day", first_day)
        self.assertEqual([item["layout"] for item in by_day["layouts"]], ["qwen4-sensitivity"])
        self.assertEqual(len(by_day["days"]), 2)
        self.assertEqual(by_day["uniform_cv"]["decode"], uni["demand_cv"])

        by_run = self.ask("layout_fit", "--model", "qwen4", "--run_id", "run-uni")
        self.assertEqual([item["layout"] for item in by_run["layouts"]], ["uniform"])
        self.assertEqual(by_run["layouts"][0]["decode"]["replies"], 6)
        sens_run = next(r for r in by_run["runs"] if r["run_id"] == "run-sens")
        self.assertEqual(sens_run["launch"]["ram_gb"], 11.3)
        self.assertEqual(sens_run["launch"]["prompt_cache_ram_mib"], 0)
        self.assertEqual(sens_run["launch"]["reasoning_budget"], 16384)
        self.assertIsNone(sens_run["launch"]["reasoning_budget_message"])
        self.assertTrue(sens_run["launch"]["no_mmproj"])
        self.assertEqual(sens_run["launch"]["thinking"], "high")
        self.assertEqual(sens_run["launch"]["port"], 8081)

    def test_run_replay_returns_chronological_frames_and_layers(self):
        run = {
            "record": "run", "run_id": "run-replay", "ts_ms": NOW, "model_id": "qwen4",
            "slot_layout": "qwen4-sensitivity", "base_expert_slots": 96,
            "slots_per_layer": [144, 64], "hotrod": True, "hotrod_budget": 0.02,
            "ram_target_bytes": 12_025_908_428,
            "flags": ["--ram-budget", "11.2G", "--prompt-cache-memory-mib", "0"],
        }
        reqs = [
            # Write out-of-order to verify run_replay sorts chronologically (ASC).
            request(2, run_id="run-replay", ts_ms=NOW + 2000, completion_tokens=90,
                    decode_tok_s=14.2, experts={"demand_read_bytes": 500_000_000},
                    memory={"footprint_bytes": 10_800_000_000, "kv_bytes": 512_000_000},
                    layers={
                        "active_slots": [144, 64],
                        "exact_hits": [70, 50],
                        "hotrod_standins": [10, 15],
                        "misses": [20, 35],
                        "demand_read_bytes": [150_000_000, 350_000_000],
                        "usage_entropy_bits": [6.1, 6.7],
                    }),
            request(1, run_id="run-replay", ts_ms=NOW + 1000, completion_tokens=60,
                    decode_tok_s=19.8, experts={"demand_read_bytes": 120_000_000},
                    memory={"footprint_bytes": 9_400_000_000, "kv_bytes": 128_000_000},
                    layers={
                        "active_slots": [144, 64],
                        "exact_hits": [92, 84],
                        "hotrod_standins": [0, 0],
                        "misses": [8, 16],
                        "demand_read_bytes": [40_000_000, 80_000_000],
                        "usage_entropy_bits": [5.5, 5.9],
                    }),
        ]
        with open(os.path.join(self.folder, "server.jsonl"), "w") as handle:
            handle.writelines(json.dumps(r) + "\n" for r in [run] + reqs)

        replay = self.ask("run_replay", "--run_id", "run-replay", "--limit", "10")
        self.assertEqual(replay["run"]["run_id"], "run-replay")
        self.assertEqual(replay["run"]["slot_layout"], "qwen4-sensitivity")
        self.assertEqual(replay["run"]["slots_per_layer"], [144, 64])
        self.assertEqual(replay["run"]["hotrod_budget"], 0.02)
        self.assertEqual([f["request_id"] for f in replay["frames"]], ["req-001", "req-002"])
        self.assertEqual(replay["frames"][0]["layers"][0]["hits"], 92)
        self.assertEqual(replay["frames"][1]["layers"][1]["standins"], 15)
        self.assertEqual(replay["frames"][1]["layers"][1]["misses"], 35)
        self.assertLess(replay["frames"][0]["kv_bytes"], replay["frames"][1]["kv_bytes"])

        # Unknown run fails cleanly with status 1 and an error payload.
        missing = self.ask("run_replay", "--run_id", "no-such-run", status=1)
        self.assertIn("no-such-run", missing["error"])


if __name__ == "__main__":
    unittest.main()
