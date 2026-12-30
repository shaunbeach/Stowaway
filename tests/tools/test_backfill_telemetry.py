"""The backfill: old log lines and monitor CSVs into telemetry records."""

import contextlib
import csv
import io
import json
import os
import sys
import tempfile
import time
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import backfill_telemetry as backfill

START = ("=== 2026-12-08T14:36:17.867Z env TINYTITAN_ELASTIC_SLOTS=1 stowaway --ram 11.2 "
         "--hotrod-budget 0.05 --reasoning-budget-message Okay, stop thinking now. --no-mmproj "
         "--client server --model qwen4 --thinking high --concurrency 1 --port 8081")
FULL = ("[2026-12-08T14:40:00Z] request chatcmpl-full completed in 21.760s prompt=58347 cached=58138 "
        "completion=125 finish=tool_calls queue=0.00s ttft=6.92s prefill=209@33.4tok/s "
        "decode=125@8.42tok/s cache=live experts=95.5%(exact 84.0%) ssd=100MiB")
PLAIN = "[2026-12-08T14:41:00Z] request chatcmpl-plain completed in 11.909s prompt=964 cached=0 completion=85 finish=stop"
DAMAGED = "Stowaway prompt_cache hit tie" + FULL.replace("chatcmpl-full", "chatcmpl-damaged")
FAILED = ("[2026-12-08T14:42:00Z] request chatcmpl-failed failed phase=generating status=500 "
          "error=structured_output_failure kind=decoder_finish text=the secret words")

REQUEST_COLUMNS = ("finished_at port model status result prompt_tokens cached_tokens completion_tokens "
                   "reasoning_tokens prefill_tok_s decode_tok_s ttft_s total_s expert_hit_rate ssd_read_gib "
                   "cache_tier server_memory_gib detail id").split()
SAMPLE_COLUMNS = ("time port model running queued live_tok_s footprint_gib target_gib weights_gib "
                  "expert_cache_gib kv_gib prompt_cache_gib vision_gib other_gib mac_used_gib "
                  "mac_available_gib swap_used_gib pressure").split()
TEMP_COLUMNS = "time cpu_temp_c gpu_temp_c thermal_pressure cpu_power_w gpu_power_w".split()


class BackfillTests(unittest.TestCase):
    def setUp(self):
        self.place = tempfile.TemporaryDirectory()
        self.addCleanup(self.place.cleanup)
        # Monitor times are local ones: fixed here to a zone that is not UTC.
        before = os.environ.get("TZ")
        os.environ["TZ"] = "America/New_York"
        time.tzset()

        def restore():
            os.environ.pop("TZ") if before is None else os.environ.update(TZ=before)
            time.tzset()
        self.addCleanup(restore)
        self.out = self.path("out")
        self.session = self.path("monitor", "2026-12-08_093000")
        os.makedirs(self.session)

    def path(self, *parts):
        return os.path.join(self.place.name, *parts)

    def log(self, *lines):
        with open(self.path("server.log"), "w") as handle:
            handle.write("\n".join(lines) + "\n")

    def csv(self, name, columns, *rows):
        with open(os.path.join(self.session, name + ".csv"), "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(columns)
            for row in rows:
                writer.writerow([row.get(column, "") for column in columns] if isinstance(row, dict) else row)

    def run_it(self, **options):
        counts = backfill.backfill(self.path("server.log"), self.path("monitor"), self.out, **options)
        records = {"run": [], "request": [], "sample": []}
        if not options.get("dry_run"):
            with open(os.path.join(self.out, "backfill.jsonl")) as handle:
                for line in handle:
                    record = json.loads(line)
                    records[record["record"]].append(record)
        return counts, records

    def test_a_log_line_becomes_a_request_of_its_run(self):
        self.log(START, "Stowaway ram target=11.20G cache=6.46G slots=88 resident_floor=3.99G",
                 "Stowaway 1.0 (TinyTitan 5.10) ready at http://127.0.0.1:8081 models=1 initial=qwen4 engine=gpu context=262144",
                 FULL, PLAIN)
        counts, records = self.run_it()
        (run,), (full, plain) = records["run"], records["request"]
        self.assertEqual((run["model_id"], run["expert_slots"], run["tempo"], run["tempo_budget"]),
                         ("qwen4", 88, True, 0.05))
        self.assertEqual((run["app_version"], run["max_context"]), ("1.0", 262144))
        self.assertNotIn("upstream_base", run)
        self.assertEqual(run["env"], {"TINYTITAN_ELASTIC_SLOTS": "1"})
        self.assertTrue(run["elastic_slots"])
        self.assertEqual((run["thinking"], run["reasoning_effort"], run["port"]), ("on", "high", 8081))
        self.assertIsNone(run["git_sha"])
        self.assertEqual(full["run_id"], run["run_id"])
        self.assertTrue(full["backfilled"] and run["backfilled"])
        self.assertEqual((full["total_ms"], full["ttft_ms"], full["prefill_tokens"]), (21760.0, 6920.0, 209))
        self.assertEqual(full["ts_ms"], 1796740800000)
        self.assertEqual(full["started_ts_ms"], full["ts_ms"] - 21760)
        self.assertEqual(full["experts"], {"exact_hit_rate": 0.84, "standin_rate": 0.115, "miss_rate": 0.045})
        self.assertEqual(full["ssd"]["demand_read_bytes"], 100 << 20)
        # What an old line does not say is null, not zero.
        for name in ("ttft_ms", "decode_tok_s", "experts", "ssd", "itl", "layers", "cache_tier"):
            self.assertIsNone(plain[name], name)
        self.assertEqual(plain["completion_tokens"], 85)

    def test_damaged_lines_are_skipped_and_listed(self):
        self.log(START, FULL, DAMAGED, FULL.replace("chatcmpl-full", "chatcmpl-cut")[:-40] + "Stowaway", FULL)
        counts, records = self.run_it()
        self.assertEqual([r["request_id"] for r in records["request"]], ["chatcmpl-full"])
        self.assertEqual((counts["skipped: completed"], counts["skipped: duplicate"]), (2, 1))
        with open(os.path.join(self.out, "backfill-skipped.log")) as handle:
            lines = handle.read().splitlines()
        self.assertEqual([line.split("\t")[1:] for line in lines],
                         [["completed", "chatcmpl-damaged"], ["completed", "chatcmpl-cut"],
                          ["duplicate", "chatcmpl-full"]])
        self.assertIn("server.log:3", lines[0])

    def test_nothing_anyone_wrote_gets_in(self):
        self.log(START, FAILED)
        _, records = self.run_it()
        (failed,) = records["request"]
        self.assertEqual((failed["status"], failed["error_code"], failed["http_status"], failed["error_phase"]),
                         ("failed", "structured_output_failure", 500, "generating"))
        with open(os.path.join(self.out, "backfill.jsonl")) as handle:
            text = handle.read()
        for words in ("secret", "stop thinking"):
            self.assertNotIn(words, text)
        self.assertIn("<24 characters>", text)

    def test_another_model_or_slot_count_is_another_run(self):
        loaded = "[2026-12-08T14:4%d:30Z] model loaded %s on the gpu prompt_cache=multi-prefix reasoning=on"
        self.log(START, "Stowaway ram target=11.20G cache=6G slots=88 x", loaded % (0, "qwen4"),
                 FULL, "=== 2026-12-08T14:40:30.000Z llama-server -m /x/helper.gguf --port 8080",
                 PLAIN, "Stowaway ram target=11.20G cache=6G slots=64 x", loaded % (3, "gemma"),
                 PLAIN.replace("plain", "later").replace("14:41", "14:44"))
        _, records = self.run_it()
        runs = {run["run_id"]: (run["model_id"], run["expert_slots"]) for run in records["run"]}
        # The helper that shares the log ends nothing.
        self.assertEqual([runs[r["run_id"]] for r in records["request"]],
                         [("qwen4", 88), ("qwen4", 88), ("gemma", 64)])

    def test_the_monitor_adds_what_the_log_lacks(self):
        self.log(START, "Stowaway ram target=11.20G cache=6.46G slots=88 x", FULL)
        common = {"port": 8081, "model": "qwen4", "status": "completed", "result": "stop",
                  "prompt_tokens": 100, "cache_tier": "ssd", "total_s": "10.00", "expert_hit_rate": "0.9000"}
        self.csv("requests", REQUEST_COLUMNS,
                 dict(common, id="chatcmpl-full", finished_at="2026-12-08 09:40:00", reasoning_tokens=7,
                      server_memory_gib="10.50"),
                 dict(common, id="chatcmpl-seen", finished_at="2026-12-08 09:41:00"),
                 dict(common, id="chatcmpl-seen", finished_at="2026-12-08 09:41:00"),
                 dict(common, id="chatcmpl-stop", finished_at="2026-12-08 09:42:00", status="cancelled",
                      result="cancelled", detail="generating", total_s=""),
                 ["too", "short"])
        self.csv("samples", SAMPLE_COLUMNS,
                 {"time": "2026-12-08 09:40:55", "port": 8081, "model": "qwen4", "running": 1, "queued": 0,
                  "footprint_gib": "10.50", "swap_used_gib": "0.50", "pressure": "warning"},
                 {"time": "2026-12-08 09:41:00", "port": 8081, "model": "by-hand", "running": 0, "queued": 0})
        self.csv("temps", TEMP_COLUMNS,
                 *[{"time": "2026-12-08 09:40:%02d" % s, "thermal_pressure": level, "gpu_power_w": "9.5"}
                   for s, level in ((45, "nominal"), (50, "nominal"), (55, "heavy"))],
                 {"time": "2026-12-08 09:41:00", "thermal_pressure": "moderate"})
        # Not opened: it can hold text a model wrote.
        with open(os.path.join(self.session, "events.log"), "w") as handle:
            handle.write("the secret words\n")
        counts, records = self.run_it()
        full, seen, stopped = records["request"]
        self.assertEqual((full["source"], full["reasoning_tokens"]), ("server-log", 7))
        self.assertEqual(full["memory"], {"footprint_bytes": round(10.5 * (1 << 30))})
        self.assertEqual((seen["source"], seen["run_id"]), ("monitor-csv", records["run"][0]["run_id"]))
        self.assertEqual(seen["cache_tier"], "disk")
        # The monitor counted stand-ins as hits, so only the misses are known.
        self.assertEqual(seen["experts"], {"exact_hit_rate": None, "standin_rate": None, "miss_rate": 0.1})
        self.assertEqual((stopped["status"], stopped["error_phase"], stopped["total_ms"]),
                         ("cancelled", "generating", None))
        self.assertEqual((counts["requests in log and monitor"], counts["requests only in the monitor"],
                          counts["monitor request rows seen before"], counts["skipped: csv-row"]), (1, 2, 1, 1))
        # Two readings without a server, then the two samples.
        self.assertEqual([(s["port"], s["thermal_level"], s["gpu_power_w"]) for s in records["sample"]],
                         [(None, "nominal", 9.5), (None, "nominal", 9.5), (8081, None, 9.5), (8081, None, None)])
        # A server no log knows is not given the run of another.
        self.assertIsNone(records["sample"][3]["run_id"])
        self.assertEqual(records["sample"][2]["swap_used_bytes"], 1 << 29)

    def test_a_request_gets_the_worst_level_only_if_all_of_it_was_watched(self):
        def sample(second, level):
            return {"ts_ms": second * 1000, "thermal_level": level}
        def request(start, end):
            return {"started_ts_ms": start * 1000, "ts_ms": end * 1000, "host": None}
        requests = {"watched": request(6, 14), "gap": request(6, 48), "after": request(50, 90)}
        covered = backfill.add_thermal(requests, [sample(5, "nominal"), sample(10, "heavy"),
                                                  sample(15, "moderate"), sample(50, "nominal")])
        self.assertEqual(covered, 1)
        self.assertEqual(requests["watched"]["host"], {"thermal_start": "nominal", "thermal_worst": "heavy"})
        self.assertIsNone(requests["gap"]["host"])

    def test_running_it_again_changes_nothing(self):
        self.log(START, FULL, PLAIN)
        first, _ = self.run_it()
        with open(os.path.join(self.out, "backfill.jsonl"), "rb") as handle:
            before = handle.read()
        second, _ = self.run_it()
        with open(os.path.join(self.out, "backfill.jsonl"), "rb") as handle:
            self.assertEqual(handle.read(), before)
        self.assertEqual(first, second)
        self.assertEqual(sorted(os.listdir(self.out)), ["backfill-skipped.log", "backfill.jsonl"])

    def test_a_request_the_server_recorded_is_left_to_it(self):
        self.log(START, FULL, PLAIN)
        os.makedirs(self.out)
        native = os.path.join(self.out, "server.jsonl")
        with open(native, "w") as handle:
            handle.write('{"record":"request","request_id":"chatcmpl-full"}\n')
        counts, records = self.run_it()
        self.assertEqual([r["request_id"] for r in records["request"]], ["chatcmpl-plain"])
        self.assertEqual(counts["requests a server recorded itself, left out"], 1)

    def test_a_dry_run_writes_nothing(self):
        self.log(START, FULL)
        counts, _ = self.run_it(dry_run=True)
        self.assertEqual(counts["written: request"], 1)
        self.assertFalse(os.path.exists(self.out))


    def test_new_stowaway_banner_and_tempo_flags_parse(self):
        new_start = ("=== 2026-12-30T14:36:17.867Z env STOWAWAY_ELASTIC_SLOTS=1 stowaway --ram 11.2 "
                     "--tempo-budget 0.02 --no-mmproj --client server --model qwen4 --thinking high --port 8081")
        self.log(new_start,
                 "Stowaway ram target=11.20G cache=6.46G slots=96 resident_floor=3.99G",
                 "Stowaway 1.0 ready at http://127.0.0.1:8081 models=1 initial=qwen4 engine=gpu context=262144",
                 FULL)
        _, records = self.run_it()
        (run,) = records["run"]
        self.assertEqual((run["app_version"], run["model_id"], run["expert_slots"], run["max_context"],
                          run["tempo"], run["tempo_budget"], run["elastic_slots"]),
                         ("1.0", "qwen4", 96, 262144, True, 0.02, True))
        self.assertEqual(run["env"], {"STOWAWAY_ELASTIC_SLOTS": "1"})
        self.assertNotIn("upstream_base", run)

    def test_nothing_to_read_is_an_error_that_writes_nothing(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()) as said:
            backfill.main(["--out", self.out])
        self.assertIn("--log", said.getvalue())
        self.assertFalse(os.path.exists(self.out))


if __name__ == "__main__":
    unittest.main()
