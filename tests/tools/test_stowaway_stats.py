"""stowaway-stats: loading records, staying read-only and staying short."""

import contextlib
import io
import json
import os
import re
import sqlite3
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import stowaway_stats as stats

DAY = 86_400_000
NOW = 1_797_800_000_000


def run(run_id, **fields):
    record = {"record": "run", "schema_version": 1, "run_id": run_id, "ts_ms": NOW, "source": "server",
              "backfilled": False, "model_id": "qwen4", "git_sha": "ab12" + "0" * 36,
              "tempo": True, "tempo_budget": 0.04, "expert_slots": 96, "env": {"STOWAWAY_X": "1"},
              "flags": ["--tempo"]}
    record.update(fields)
    return record


def request(number, run_id="run-a", **fields):
    record = {"record": "request", "schema_version": 1, "request_id": "req-%d" % number, "run_id": run_id,
              "ts_ms": NOW + number, "source": "server", "backfilled": False, "model_id": "qwen4",
              "status": "completed", "finish_reason": "stop", "prompt_tokens": 1000, "cached_tokens": 0,
              "prefill_tokens": 1000, "completion_tokens": 100, "decode_tok_s": 20.0,
              "prefill_tok_s": 200.0, "ttft_ms": 5000.0, "total_ms": 10000.0,
              "itl": {"p50_ms": 50, "p95_ms": 80, "p99_ms": 90, "max_ms": 600, "stalls": 1},
              "experts": {"exact_hits": 90, "tempo_standins": 6, "misses": 4, "exact_hit_rate": 0.9,
                          "standin_rate": 0.06, "miss_rate": 0.04},
              "ssd": {"demand_read_bytes": 4000, "prefetch_read_bytes": 1000},
              "layers": {"exact_hits": [50, 40], "misses": [1, 3], "churn": [0.5, None]},
              "host": {"thermal_worst": "nominal", "low_power_mode": False}}
    record.update(fields)
    return record


class StatsTests(unittest.TestCase):
    def setUp(self):
        self.place = tempfile.TemporaryDirectory()
        self.addCleanup(self.place.cleanup)
        self.folder = self.place.name

    def write(self, name, records, mode="w"):
        with open(os.path.join(self.folder, name), mode) as handle:
            handle.writelines(json.dumps(record) + "\n" for record in records)

    def call(self, *arguments):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = stats.main(["--dir", self.folder] + list(arguments))
        return status, out.getvalue(), err.getvalue()

    def rows(self, sql, *arguments):
        status, out, err = self.call("sql", sql, "--json", *arguments)
        self.assertEqual(status, 0, out + err)
        return json.loads(out)["rows"]

    # Loading

    def test_records_become_columns_and_layers_rows(self):
        self.write("server.jsonl", [run("run-a"), request(1)])
        self.assertEqual(self.rows("SELECT itl_p95_ms, standin_rate, demand_read_bytes, thermal_worst, "
                                   "low_power_mode, tempo_budget FROM requests JOIN runs USING(run_id)"),
                         [{"itl_p95_ms": 80, "standin_rate": 0.06, "demand_read_bytes": 4000,
                           "thermal_worst": "nominal", "low_power_mode": 0, "tempo_budget": 0.04}])
        self.assertEqual(self.rows("SELECT layer, exact_hits, misses, churn, active_slots FROM layers"),
                         [{"layer": 0, "exact_hits": 50, "misses": 1, "churn": 0.5, "active_slots": None},
                          {"layer": 1, "exact_hits": 40, "misses": 3, "churn": None, "active_slots": None}])

    def test_only_what_is_new_is_added(self):
        count = "SELECT (SELECT count(*) FROM requests) AS q, (SELECT count(*) FROM runs) AS r"
        self.write("server.jsonl", [run("run-a"), request(1)])
        self.assertEqual(self.rows(count), [{"q": 1, "r": 1}])
        self.write("server.jsonl", [request(2)], "a")
        self.assertEqual(self.rows(count), [{"q": 2, "r": 1}])
        # Full: renamed, and a new file that starts with the run again.
        os.rename(os.path.join(self.folder, "server.jsonl"),
                  os.path.join(self.folder, "server-20261221T000000Z.jsonl"))
        self.write("server.jsonl", [run("run-a"), request(3)])
        self.assertEqual(self.rows(count), [{"q": 3, "r": 1}])
        # The oldest file is deleted, and its rows with it.
        os.unlink(os.path.join(self.folder, "server-20261221T000000Z.jsonl"))
        self.assertEqual(self.rows(count), [{"q": 1, "r": 1}])

    def test_a_replaced_backfill_is_read_again(self):
        self.write("backfill.jsonl", [run("run-a"), request(1), request(2)])
        self.assertEqual(len(self.rows("SELECT * FROM requests")), 2)
        self.write("new", [run("run-a"), request(7, backfilled=True)])
        os.replace(os.path.join(self.folder, "new"), os.path.join(self.folder, "backfill.jsonl"))
        self.assertEqual(self.rows("SELECT request_id, backfilled FROM requests"),
                         [{"request_id": "req-7", "backfilled": 1}])

    def test_half_a_line_waits_and_a_broken_one_is_passed_over(self):
        self.write("server.jsonl", [run("run-a")])
        path = os.path.join(self.folder, "server.jsonl")
        whole = json.dumps(request(1))
        with open(path, "a") as handle:
            handle.write('{"record":"requ\n[1]\n' + whole[:40])
        self.assertEqual(self.rows("SELECT * FROM requests"), [])
        with open(path, "a") as handle:
            handle.write(whole[40:] + "\n")
        self.assertEqual(len(self.rows("SELECT * FROM requests")), 1)

    def test_no_damaged_line_costs_a_good_one(self):
        good = json.dumps(request(2)).encode()
        damaged = [
            b'{"record":"request","request_id":"req-9","mod',                       # cut off
            good[:200] + good,                                                      # two writers at once
            b"\x00" * 64, b"\xff\xfe not text \x80", b"", b"null", b"17", b'"text"', b"{}",
            b"[" * 200_000,                                                         # nested too deeply
            b'{"record":["request"]}', b'{"record":"other","run_id":"x"}',
        ]
        # A record by its shape, with values no server writes: kept, and harmless.
        odd = [request(5, prompt_tokens=10 ** 30, decode_tok_s="fast", ts_ms="late", model_id="\ud800",
                       itl=[1], experts="none", host=None, layers={"misses": [10 ** 30, {"a": 1}], "churn": 3}),
               run(None, flags=7, env=None, ts_ms=10 ** 40)]
        with open(os.path.join(self.folder, "server.jsonl"), "wb") as handle:
            handle.write(b"\n".join([json.dumps(run("run-a")).encode(), json.dumps(request(1)).encode()]
                                    + damaged + [json.dumps(record).encode() for record in odd]
                                    + [good]) + b"\n" + good[:50])
        self.assertEqual([row["request_id"] for row in self.rows("SELECT request_id FROM requests ORDER BY 1")],
                         ["req-1", "req-2", "req-5"])
        self.assertEqual(self.rows("SELECT prompt_tokens, itl_p95_ms FROM requests WHERE request_id = 'req-5'"),
                         [{"prompt_tokens": None, "itl_p95_ms": None}])
        self.assertTrue(stats.TEXTS <= set(stats.RUNS) | set(stats.REQUESTS) | set(stats.SAMPLES))
        for arguments in (("recent",), ("regressions",), ("tempo-summary",), ("compare", "run-a", "run-a"),
                          ("sql", "SELECT * FROM requests"), ("sql", "SELECT * FROM layers"),
                          ("sql", "SELECT * FROM runs")):
            for form in ((), ("--json",)):
                status, out, err = self.call(*arguments, *form)
                self.assertEqual((status, err), (0, ""), arguments)
                self.assertTrue(out, arguments)

    def test_a_damaged_or_older_cache_is_built_again(self):
        self.write("server.jsonl", [run("run-a"), request(1)])
        cache = os.path.join(self.folder, stats.CACHE)
        with open(cache, "w") as handle:
            handle.write("no database " * 50)
        self.assertEqual(len(self.rows("SELECT * FROM requests")), 1)
        os.unlink(cache)
        with contextlib.closing(sqlite3.connect(cache)) as connection:
            connection.execute("CREATE TABLE runs (old)")
            connection.execute("PRAGMA user_version = 9999")
        self.assertEqual(len(self.rows("SELECT * FROM requests")), 1)
        self.assertEqual(os.stat(cache).st_mode & 0o777, 0o600)

    def test_a_folder_that_cannot_be_written_still_answers(self):
        self.write("server.jsonl", [run("run-a"), request(1)])
        os.chmod(self.folder, 0o500)
        self.addCleanup(os.chmod, self.folder, 0o700)
        self.assertEqual(len(self.rows("SELECT * FROM requests")), 1)

    # Raw queries

    def test_queries_only_read(self):
        self.write("server.jsonl", [run("run-a"), request(1)])
        elsewhere = os.path.join(self.folder, "stolen.db")
        for sql in ("DELETE FROM requests", "DELETE FROM requests_read", "DROP VIEW runs",
                    "UPDATE runs_read SET model_id = 'x'", "ATTACH '%s' AS other" % elsewhere,
                    "PRAGMA query_only = OFF", "SELECT * FROM pragma_table_list",
                    "ATTACH 'file:%s?mode=rwc' AS other" % elsewhere, "BEGIN IMMEDIATE",
                    "WITH x AS (SELECT 1) INSERT INTO runs_read (run_id) SELECT 1", "SELECT load_extension('x')",
                    "VACUUM INTO '%s'" % elsewhere,
                    "SELECT 1; DELETE FROM requests_read", "CREATE TABLE t (a)", "SELECT nonsense FROM runs", ""):
            status, out, err = self.call("sql", sql)
            self.assertEqual((status, out), (1, ""), sql)
            self.assertTrue(err.startswith("error: ") and err.count("\n") == 1, err)
        self.assertFalse(os.path.exists(elsewhere))
        self.assertEqual(len(self.rows("SELECT * FROM requests")), 1)

    def test_the_database_itself_is_opened_for_reading_only(self):
        """Without the authorizer and query_only, SQLite still refuses to write."""
        self.folder = os.path.join(self.folder, "a folder?mode=rwc#100%")
        os.mkdir(self.folder)
        self.write("server.jsonl", [run("run-a"), request(1)])
        records = os.path.join(self.folder, "server.jsonl")
        with open(records, "rb") as handle:
            before = handle.read()
        with contextlib.closing(stats.open_database(self.folder)) as connection:
            with self.assertRaises(sqlite3.DatabaseError):
                connection.execute("ATTACH ':memory:' AS other")
            with self.assertRaises(sqlite3.DatabaseError):
                connection.execute("PRAGMA query_only")
            connection.set_authorizer(lambda *_: sqlite3.SQLITE_OK)
            self.assertEqual(connection.execute("PRAGMA query_only").fetchone(), (1,))
            connection.execute("PRAGMA query_only = OFF")
            for sql in ("DELETE FROM requests_read", "CREATE TABLE t (a)", "DROP VIEW runs"):
                with self.assertRaisesRegex(sqlite3.OperationalError, "readonly"):
                    connection.execute(sql)
        self.assertEqual(sorted(os.listdir(self.folder)), [stats.CACHE, "server.jsonl"])
        with open(records, "rb") as handle:
            self.assertEqual(handle.read(), before)

    def test_fifty_rows_unless_asked(self):
        self.write("server.jsonl", [run("run-a")] + [request(n) for n in range(80)])
        _, out, _ = self.call("sql", "SELECT request_id FROM requests")
        self.assertEqual(out.count("| req-"), 50)
        self.assertIn("there are more rows", out)
        _, out, _ = self.call("sql", "SELECT request_id FROM requests", "--limit", "80")
        self.assertEqual(out.count("| req-"), 80)
        self.assertNotIn("more rows", out)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            stats.main(["sql", "SELECT 1", "--limit", "100000"])

    def test_an_answer_never_fills_a_context(self):
        self.write("server.jsonl", [run("run-a", model_id="m" * 5000)] + [request(n) for n in range(900)])
        for arguments in (("SELECT * FROM requests", "--limit", "900"),
                          ("SELECT * FROM requests", "--limit", "900", "--json"),
                          ("SELECT model_id FROM runs",)):
            _, out, _ = self.call("sql", *arguments)
            self.assertLess(len(out), stats.MOST_CHARACTERS * 1.5)
        self.assertIn("…", out)

    def test_an_endless_query_is_stopped(self):
        self.write("server.jsonl", [run("run-a")])
        before, stats.QUERY_SECONDS = stats.QUERY_SECONDS, 0.2
        self.addCleanup(setattr, stats, "QUERY_SECONDS", before)
        status, _, err = self.call("sql", "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n) "
                                          "SELECT sum(i) FROM n")
        self.assertEqual(status, 1)
        self.assertIn("narrow the query", err)

    def test_percentiles(self):
        self.write("server.jsonl", [run("run-a")] + [request(n, decode_tok_s=float(n)) for n in range(1, 101)])
        self.assertEqual(self.rows("SELECT median(decode_tok_s) AS a, p95(decode_tok_s) AS b, "
                                   "p99(decode_tok_s) AS c, median(churn) AS d FROM requests"),
                         [{"a": 50.5, "b": 95, "c": 99, "d": None}])

    # The questions

    def test_schema_is_short_and_true(self):
        text = stats.SCHEMA
        self.assertLess(len(text.splitlines()), 50)
        examples = re.findall(r"^\d\. (.*?)(?=^\d\. |\Z)", text, re.M | re.S)
        self.assertEqual(len(examples), 5)
        self.write("server.jsonl", [run("run-a"), request(1)])
        for sql in examples:
            self.assertTrue(self.rows(sql), sql)
        # Every column it names is there.
        connection = stats.open_database(self.folder)
        self.addCleanup(connection.close)
        body = text.split("\nruns ", 1)[1].split("\nbackfilled=1", 1)[0]
        body = re.sub(r"\([^)]*\)", " ", body)
        columns = {name for view in ("runs", "requests", "layers", "samples") for name in
                   [c[0] for c in connection.execute("SELECT * FROM " + view).description]}
        named = set(re.findall(r"\b[a-z]+[0-9]*(?:_[a-z0-9]+)+\b", body))
        self.assertGreater(len(named), 50)
        self.assertEqual(named - columns, set())

    def test_recent_shows_the_newest_first(self):
        self.write("server.jsonl", [run("run-a"), request(1), request(2, status="cancelled", finish_reason=None),
                                    request(3, model_id="gemma")])
        _, out, _ = self.call("recent", "--json", "--limit", "2")
        self.assertEqual([row["result"] for row in json.loads(out)["rows"]], ["stop", "cancelled"])
        _, out, _ = self.call("--json", "recent", "--model", "gem")
        self.assertEqual([row["model"] for row in json.loads(out)["rows"]], ["gemma"])

    def test_compare_names_what_differs(self):
        self.write("server.jsonl", [run("run-a"), run("run-b", git_sha="cd34" + "0" * 36, tempo_budget=0.02)]
                   + [request(n) for n in range(30)]
                   + [request(100 + n, "run-b", decode_tok_s=15.0) for n in range(30)])
        for names in (("run-a", "run-b"), ("ab12", "cd34")):
            _, out, _ = self.call("compare", *names, "--json")
            result = json.loads(out)
            self.assertEqual({row["setting"] for row in result["settings that differ"]},
                             {"git_sha", "tempo_budget"})
            speed = next(row for row in result["requests"] if row["median of"] == "decode_tok_s")
            self.assertEqual((speed["A"], speed["B"], speed["change"]), (20.0, 15.0, "-25.0%"))
        status, _, err = self.call("compare", "run-a", "nothing%")
        self.assertEqual(status, 1)
        self.assertIn("no run, commit or model matches", err)

    def test_regressions_need_like_requests_and_a_real_difference(self):
        def day(age, first, speed, **fields):
            return [request(first + n, ts_ms=NOW - age * DAY + n, decode_tok_s=speed + n % 3 * 0.1, **fields)
                    for n in range(30)]
        self.write("server.jsonl", [run("run-a")] + day(20, 0, 20.0) + day(1, 100, 16.0)
                   # Longer prompts are slower, and are not held against it.
                   + day(20, 200, 12.0, prompt_tokens=20000) + day(1, 300, 12.0, prompt_tokens=20000))
        _, out, _ = self.call("regressions", "--json")
        rows = json.loads(out)["rows"]
        self.assertEqual([(row["measure"], row["prompt"], row["change"]) for row in rows],
                         [("decode_tok_s", "<8k", "-19.9%")])

    def test_tempo_summary_groups_by_budget(self):
        self.write("server.jsonl", [run("run-a"), run("run-b", tempo=False, tempo_budget=None)]
                   + [request(n) for n in range(6)]
                   + [request(50 + n, "run-b", decode_tok_s=9.0) for n in range(6)])
        _, out, _ = self.call("tempo-summary", "--json")
        self.assertEqual([(row["tempo"], row["tok_s"], row["read_bytes_per_token"])
                          for row in json.loads(out)["rows"]], [("off", 9.0, 50.0), (0.04, 20.0, 50.0)])

    def test_v4_ingests_new_run_and_request_fields(self):
        self.assertEqual(stats.CACHE_VERSION, 4)
        self.write("server.jsonl", [
            run("run-v3", server_id="srv-1", server_started_ts_ms=NOW - 5000,
                slots_per_layer=[144, 112], slot_layout="qwen4-sensitivity",
                base_expert_slots=96, tempo_min_rank=1, tempo_knapsack=True,
                tempo_regret_promote=True, tempo_ghost_lfu=True,
                tempo_prefill_seed=True, tempo_prefetch_gate_threshold=0.15,
                tempo_byte_scale=True),
            request(1, run_id="run-v3", started_ts_ms=NOW - 100, workspace="proj-a", client="codex",
                    prepare_ms=1.2, cache_lookup_ms=2.3, first_content_ms=5100.0,
                    itl={"count": 99, "p50_ms": 50, "p95_ms": 80, "p99_ms": 90, "max_ms": 600,
                         "stalls": 1, "bucket_edges_ms": [5, 10], "bucket_counts": [1, 2, 3]},
                    ssd={"demand_read_bytes": 4000, "prefetch_read_bytes": 1000, "load_exposed_ms": 42.5}),
        ])
        run_row = self.rows("SELECT server_id, server_started_ts_ms, slots_per_layer, slot_layout, "
                            "base_expert_slots, tempo_min_rank, tempo_knapsack, tempo_regret_promote, "
                            "tempo_ghost_lfu, tempo_prefill_seed, tempo_prefetch_gate_threshold, "
                            "tempo_byte_scale FROM runs")[0]
        self.assertEqual(run_row["server_id"], "srv-1")
        self.assertEqual(run_row["slot_layout"], "qwen4-sensitivity")
        self.assertEqual(run_row["base_expert_slots"], 96)
        self.assertEqual(json.loads(run_row["slots_per_layer"]), [144, 112])
        self.assertEqual(run_row["tempo_min_rank"], 1)
        self.assertEqual(run_row["tempo_knapsack"], 1)
        self.assertEqual(run_row["tempo_prefetch_gate_threshold"], 0.15)

        req_row = self.rows("SELECT started_ts_ms, workspace, client, prepare_ms, cache_lookup_ms, "
                            "first_content_ms, itl_count, itl_bucket_edges_ms, itl_bucket_counts, "
                            "load_exposed_ms FROM requests")[0]
        self.assertEqual(req_row["workspace"], "proj-a")
        self.assertEqual(req_row["client"], "codex")
        self.assertEqual(req_row["prepare_ms"], 1.2)
        self.assertEqual(req_row["cache_lookup_ms"], 2.3)
        self.assertEqual(req_row["first_content_ms"], 5100.0)
        self.assertEqual(req_row["itl_count"], 99)
        self.assertEqual(json.loads(req_row["itl_bucket_edges_ms"]), [5, 10])
        self.assertEqual(json.loads(req_row["itl_bucket_counts"]), [1, 2, 3])
        self.assertEqual(req_row["load_exposed_ms"], 42.5)

    def test_v4_dual_key_reads_legacy_hotrod_and_new_tempo_records(self):
        """Historical pre-rename JSONL (hotrod_*) and new JSONL (tempo_*) both ingest cleanly."""
        legacy_run_on = {
            "record": "run", "run_id": "run-legacy-on", "ts_ms": NOW - 3000,
            "model_id": "qwen4_4-Bit", "expert_slots": 96,
            "hotrod": True, "hotrod_budget": 0.02, "hotrod_min_rank": 1,
            "hotrod_knapsack": True, "hotrod_regret_promote": True,
            "hotrod_ghost_lfu": True, "hotrod_prefill_seed": True,
            "hotrod_prefetch_gate_threshold": 0.15, "hotrod_byte_scale": True,
        }
        legacy_run_off = {
            "record": "run", "run_id": "run-legacy-off", "ts_ms": NOW - 2500,
            "model_id": "qwen4_4-Bit", "expert_slots": 96,
            "hotrod": False, "hotrod_budget": None, "hotrod_knapsack": False,
        }
        legacy_req = {
            "record": "request", "request_id": "req-legacy", "run_id": "run-legacy-on",
            "ts_ms": NOW - 2000, "model_id": "qwen4_4-Bit", "status": "completed",
            "completion_tokens": 64, "decode_tok_s": 16.5,
            "experts": {"exact_hits": 80, "hotrod_standins": 15, "misses": 5,
                        "exact_hit_rate": 0.8, "standin_rate": 0.15, "miss_rate": 0.05},
            "layers": {"exact_hits": [40, 40], "hotrod_standins": [10, 5], "misses": [2, 3]},
        }
        legacy_req_zero = {
            "record": "request", "request_id": "req-legacy-zero", "run_id": "run-legacy-off",
            "ts_ms": NOW - 1500, "model_id": "qwen4_4-Bit", "status": "completed",
            "completion_tokens": 64, "decode_tok_s": 7.5,
            "experts": {"exact_hits": 90, "hotrod_standins": 0, "misses": 10,
                        "exact_hit_rate": 0.9, "standin_rate": 0.0, "miss_rate": 0.1},
            "layers": {"exact_hits": [45, 45], "hotrod_standins": [0, 0], "misses": [5, 5]},
        }
        new_run = run("run-new", ts_ms=NOW - 1000, tempo=True, tempo_budget=0.03, tempo_min_rank=2,
                      tempo_knapsack=True, tempo_byte_scale=False)
        new_req = request(99, run_id="run-new", ts_ms=NOW - 500,
                          layers={"exact_hits": [50, 40], "tempo_standins": [2, 4], "misses": [1, 3]})
        self.write("legacy.jsonl", [legacy_run_on, legacy_run_off, legacy_req, legacy_req_zero])
        self.write("server.jsonl", [new_run, new_req])
        legacy_path = os.path.join(self.folder, "legacy.jsonl")
        with open(legacy_path, "rb") as handle:
            legacy_before = handle.read()

        runs = {r["run_id"]: r for r in self.rows(
            "SELECT run_id, tempo, tempo_budget, tempo_min_rank, tempo_knapsack, "
            "tempo_regret_promote, tempo_ghost_lfu, tempo_prefill_seed, "
            "tempo_prefetch_gate_threshold, tempo_byte_scale FROM runs")}
        self.assertEqual((runs["run-legacy-on"]["tempo"], runs["run-legacy-on"]["tempo_budget"],
                          runs["run-legacy-on"]["tempo_min_rank"], runs["run-legacy-on"]["tempo_knapsack"],
                          runs["run-legacy-on"]["tempo_prefetch_gate_threshold"],
                          runs["run-legacy-on"]["tempo_byte_scale"]),
                         (1, 0.02, 1, 1, 0.15, 1))
        # Falsy legacy values must not be dropped as NULL.
        self.assertEqual((runs["run-legacy-off"]["tempo"], runs["run-legacy-off"]["tempo_budget"],
                          runs["run-legacy-off"]["tempo_knapsack"]),
                         (0, None, 0))
        self.assertEqual((runs["run-new"]["tempo"], runs["run-new"]["tempo_budget"],
                          runs["run-new"]["tempo_min_rank"], runs["run-new"]["tempo_byte_scale"]),
                         (1, 0.03, 2, 0))

        reqs = {r["request_id"]: r for r in self.rows("SELECT request_id, tempo_standins FROM requests")}
        self.assertEqual(reqs["req-legacy"]["tempo_standins"], 15)
        self.assertEqual(reqs["req-legacy-zero"]["tempo_standins"], 0)
        self.assertEqual(reqs["req-99"]["tempo_standins"], 6)

        layers = {(r["request_id"], r["layer"]): r["tempo_standins"]
                  for r in self.rows("SELECT request_id, layer, tempo_standins FROM layers")}
        self.assertEqual((layers[("req-legacy", 0)], layers[("req-legacy", 1)]), (10, 5))
        self.assertEqual((layers[("req-legacy-zero", 0)], layers[("req-legacy-zero", 1)]), (0, 0))
        self.assertEqual((layers[("req-99", 0)], layers[("req-99", 1)]), (2, 4))
        # Historical JSONL file is never mutated.
        with open(legacy_path, "rb") as handle:
            self.assertEqual(handle.read(), legacy_before)

    def test_views_deduplicate_requests_layers_and_samples(self):
        sample = {"record": "sample", "ts_ms": NOW + 5000, "port": 8081, "run_id": "run-a", "gpu_temp_c": 70.0}
        self.write("server.jsonl", [run("run-a"), request(1), sample])
        self.write("backfill.jsonl", [run("run-a"), request(1), sample])
        self.assertEqual(len(self.rows("SELECT * FROM runs")), 1)
        self.assertEqual(len(self.rows("SELECT * FROM requests")), 1)
        self.assertEqual(len(self.rows("SELECT * FROM layers")), 2)
        self.assertEqual(len(self.rows("SELECT * FROM samples")), 1)

    def test_busy_cache_uses_disk_instead_of_memory_fallback(self):
        self.write("server.jsonl", [run("run-a"), request(1)])
        # Build the cache first.
        self.assertEqual(len(self.rows("SELECT * FROM requests")), 1)
        cache = os.path.join(self.folder, stats.CACHE)
        locker = sqlite3.connect(cache, isolation_level=None)
        self.addCleanup(locker.close)
        locker.execute("BEGIN EXCLUSIVE")
        try:
            self.assertEqual(stats.update_cache(cache, self.folder, retries=1, base_delay=0.01), "busy-existing")
        finally:
            locker.execute("ROLLBACK")
        # Non-writable path where sqlite3.connect fails must not raise UnboundLocalError.
        self.assertEqual(stats.update_cache(os.path.join(self.folder, "missing", "x.db"), self.folder, retries=1),
                         "unwritable")

    def test_no_records_is_said_plainly(self):
        status, out, err = self.call("recent")
        self.assertEqual((status, out), (1, ""))
        self.assertIn("no telemetry records in", err)
        self.assertEqual(os.listdir(self.folder), [])


if __name__ == "__main__":
    unittest.main()
