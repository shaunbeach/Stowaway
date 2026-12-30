#!/usr/bin/env python3
"""stowaway-stats: read-only questions about Stowaway's telemetry records.

    stowaway-stats schema             tables, columns, units, example queries
    stowaway-stats recent             the last requests
    stowaway-stats compare A B        two runs, commits or models side by side
    stowaway-stats regressions        what got slower lately
    stowaway-stats tempo-summary      speed and stand-ins at each Tempo budget
    stowaway-stats sql "SELECT ..."   any read-only query, 50 rows by default

Made to be called by a local model: short Markdown tables, `--json` for data,
and never more output than a small context can take. It reads the JSON lines in
~/.stowaway/telemetry (docs/reference/telemetry-records.md) into a SQLite file
beside them, adding only what is new, and changes no record.
"""

import argparse
import contextlib
import datetime
import glob
import json
import math
import os
import sqlite3
import sys
import time
import urllib.parse

DEFAULT_DIR = "~/.stowaway/telemetry"
CACHE = ".stats.sqlite"
CACHE_VERSION = 4            # raise it when a table below changes
DEFAULT_LIMIT = 50
MOST_ROWS = 1000
CELL_WIDTH = 120
MOST_CHARACTERS = 16_000     # of one answer, about 5,000 tokens
QUERY_SECONDS = 20
# A shorter reply says little about speed.
MIN_REPLY_TOKENS = 32

# column: where it is in the record ("a.b" is inside an object); None fills it here.
RUNS = {
    "run_id": "run_id", "server_id": "server_id", "server_started_ts_ms": "server_started_ts_ms",
    "ts_ms": "ts_ms", "time": None, "source": "source",
    "backfilled": "backfilled", "model_id": "model_id", "quant": "quant",
    "manifest_sha256": "manifest_sha256", "app_version": "app_version", "git_sha": "git_sha",
    "git_dirty": "git_dirty", "built_ts_ms": "built_ts_ms", "build_uuid": "build_uuid",
    "expert_slots": "expert_slots", "base_expert_slots": "base_expert_slots",
    "slot_layout": "slot_layout", "slots_per_layer": "slots_per_layer",
    "tempo": ("tempo", "hotrod"),
    "tempo_budget": ("tempo_budget", "hotrod_budget"),
    "tempo_min_rank": ("tempo_min_rank", "hotrod_min_rank"),
    "tempo_knapsack": ("tempo_knapsack", "hotrod_knapsack"),
    "tempo_regret_promote": ("tempo_regret_promote", "hotrod_regret_promote"),
    "tempo_ghost_lfu": ("tempo_ghost_lfu", "hotrod_ghost_lfu"),
    "tempo_prefill_seed": ("tempo_prefill_seed", "hotrod_prefill_seed"),
    "tempo_prefetch_gate_threshold": ("tempo_prefetch_gate_threshold", "hotrod_prefetch_gate_threshold"),
    "tempo_byte_scale": ("tempo_byte_scale", "hotrod_byte_scale"),
    "elastic_slots": "elastic_slots", "ram_target_bytes": "ram_target_bytes",
    "max_context": "max_context", "kv_bits": "kv_bits", "thinking": "thinking",
    "reasoning_effort": "reasoning_effort", "prompt_cache_mode": "prompt_cache_mode",
    "sequences": "sequences", "port": "port", "macos_version": "macos_version",
    "hardware_model": "hardware_model", "chip": "chip", "ram_bytes": "ram_bytes",
    "wired_limit_bytes": "wired_limit_bytes", "flags": "flags", "env": "env",
}
REQUESTS = {
    "request_id": "request_id", "run_id": "run_id", "ts_ms": "ts_ms",
    "started_ts_ms": "started_ts_ms", "time": None,
    "source": "source", "backfilled": "backfilled", "model_id": "model_id", "endpoint": "endpoint",
    "workspace": "workspace", "client": "client",
    "status": "status", "finish_reason": "finish_reason", "error_code": "error_code",
    "error_phase": "error_phase", "http_status": "http_status", "streaming": "streaming",
    "shared_engine": "shared_engine", "prompt_tokens": "prompt_tokens",
    "cached_tokens": "cached_tokens", "prefill_tokens": "prefill_tokens",
    "completion_tokens": "completion_tokens", "reasoning_tokens": "reasoning_tokens",
    "tool_calls": "tool_calls", "cache_tier": "cache_tier", "queue_ms": "queue_ms",
    "load_ms": "load_ms", "prepare_ms": "prepare_ms", "cache_lookup_ms": "cache_lookup_ms",
    "vision_ms": "vision_ms", "prefill_ms": "prefill_ms",
    "ttft_ms": "ttft_ms", "first_content_ms": "first_content_ms",
    "decode_ms": "decode_ms", "total_ms": "total_ms",
    "prefill_tok_s": "prefill_tok_s", "decode_tok_s": "decode_tok_s",
    "itl_count": "itl.count", "itl_p50_ms": "itl.p50_ms", "itl_p95_ms": "itl.p95_ms",
    "itl_p99_ms": "itl.p99_ms", "itl_max_ms": "itl.max_ms", "itl_stalls": "itl.stalls",
    "itl_bucket_edges_ms": "itl.bucket_edges_ms", "itl_bucket_counts": "itl.bucket_counts",
    "exact_hits": "experts.exact_hits",
    "tempo_standins": ("experts.tempo_standins", "experts.hotrod_standins"),
    "misses": "experts.misses", "exact_hit_rate": "experts.exact_hit_rate",
    "standin_rate": "experts.standin_rate", "miss_rate": "experts.miss_rate",
    "decode_lookups": "experts.decode_lookups", "evictions": "experts.evictions",
    "reloads": "experts.reloads", "prefetch_issued": "experts.prefetch_issued",
    "prefetch_used": "experts.prefetch_used",
    "usage_entropy_bits": "experts.usage_entropy_bits", "churn": "experts.churn",
    "demand_read_bytes": "ssd.demand_read_bytes", "prefetch_read_bytes": "ssd.prefetch_read_bytes",
    "load_p50_ms": "ssd.load_p50_ms", "load_p95_ms": "ssd.load_p95_ms",
    "load_p99_ms": "ssd.load_p99_ms", "load_exposed_ms": "ssd.load_exposed_ms",
    "stages_ms": "stages_ms",
    "footprint_bytes": "memory.footprint_bytes", "kv_bytes": "memory.kv_bytes",
    "expert_cache_bytes": "memory.expert_cache_bytes", "swap_used_bytes": "memory.swap_used_bytes",
    "pressure": "memory.pressure", "thermal_start": "host.thermal_start",
    "thermal_worst": "host.thermal_worst", "power_source": "host.power_source_end",
    "low_power_mode": "host.low_power_mode",
}
LAYERS = ("exact_hits", "tempo_standins", "misses", "demand_read_bytes", "prefetch_read_bytes",
          "active_slots", "distinct_experts", "usage_entropy_bits", "churn")
LAYER_FALLBACKS = {"tempo_standins": "hotrod_standins"}
SAMPLES = {name: name for name in (
    "run_id", "ts_ms", "source", "backfilled", "port", "model_id", "running", "queued",
    "live_tok_s", "footprint_bytes", "target_bytes", "weights_bytes", "expert_cache_bytes",
    "kv_bytes", "prompt_cache_bytes", "vision_bytes", "other_bytes", "mac_used_bytes",
    "mac_available_bytes", "swap_used_bytes", "pressure", "pressure_percent", "cpu_temp_c",
    "gpu_temp_c", "cpu_power_w", "gpu_power_w", "thermal_level")}
SAMPLES["time"] = None

SCHEMA = """\
Stowaway telemetry, SQLite. Sizes are BYTES, times MILLISECONDS, rates 0..1.
`time` is local text 'YYYY-MM-DD HH:MM:SS'. NULL means it was not measured.
Functions added: median(x), p95(x), p99(x). No prompt or reply text is stored.

runs      one per server start and loaded model
  run_id server_id time model_id quant manifest_sha256 git_sha git_dirty(1=edited) app_version
  expert_slots base_expert_slots slot_layout slots_per_layer(JSON) elastic_slots ram_target_bytes
  tempo(0/1) tempo_budget tempo_min_rank tempo_knapsack tempo_regret_promote tempo_ghost_lfu
  tempo_prefill_seed tempo_prefetch_gate_threshold tempo_byte_scale
  max_context kv_bits thinking reasoning_effort macos_version chip port flags(JSON) env(JSON)
requests  one per request; join runs USING(run_id)
  request_id run_id time started_ts_ms model_id workspace client status finish_reason error_code
  prompt_tokens cached_tokens prefill_tokens(actually read) completion_tokens reasoning_tokens
  queue_ms load_ms prepare_ms cache_lookup_ms prefill_ms ttft_ms first_content_ms decode_ms total_ms
  prefill_tok_s decode_tok_s itl_count itl_p50_ms itl_p95_ms itl_p99_ms itl_max_ms itl_stalls
  exact_hit_rate standin_rate miss_rate exact_hits tempo_standins misses evictions reloads
  prefetch_issued prefetch_used usage_entropy_bits churn demand_read_bytes prefetch_read_bytes
  load_p50_ms load_p95_ms load_p99_ms load_exposed_ms footprint_bytes kv_bytes swap_used_bytes
  pressure thermal_start thermal_worst power_source low_power_mode
layers    one per request and layer: request_id layer exact_hits tempo_standins misses
  demand_read_bytes prefetch_read_bytes active_slots distinct_experts usage_entropy_bits churn
samples   every 5 s from the app or the monitor: run_id time model_id running live_tok_s footprint_bytes
  swap_used_bytes pressure cpu_temp_c gpu_temp_c cpu_power_w gpu_power_w thermal_level

backfilled=1: rebuilt from old logs, so many columns are NULL.
Speed: use status='completed' AND completion_tokens >= 32, and compare like prompt sizes.

1. SELECT date(time) AS day, count(*) AS n, round(median(decode_tok_s),1) AS tok_s
   FROM requests WHERE completion_tokens >= 32 GROUP BY day ORDER BY day DESC
2. SELECT model_id, tempo_budget, count(*) AS n, round(median(decode_tok_s),1) AS tok_s
   FROM requests JOIN runs USING(run_id, model_id) GROUP BY 1, 2 ORDER BY n DESC
3. SELECT time, ttft_ms, prefill_tokens, cached_tokens FROM requests ORDER BY ttft_ms DESC
4. SELECT layer, sum(misses) AS misses, sum(demand_read_bytes)/1048576 AS mib FROM layers
   GROUP BY layer ORDER BY misses DESC
5. SELECT thermal_worst, count(*) AS n, round(median(decode_tok_s),1) AS tok_s FROM requests
   WHERE model_id LIKE 'qwen4%' GROUP BY thermal_worst"""


# The columns that hold text; in any other, text is damage and reads as NULL.
TEXTS = {
    "run_id", "server_id", "request_id", "time", "source", "model_id", "quant", "manifest_sha256",
    "app_version", "git_sha", "build_uuid", "slot_layout", "slots_per_layer", "thinking",
    "reasoning_effort", "prompt_cache_mode", "macos_version", "hardware_model", "chip", "flags",
    "env", "endpoint", "workspace", "client", "status", "finish_reason", "error_code",
    "error_phase", "cache_tier", "itl_bucket_edges_ms", "itl_bucket_counts", "stages_ms",
    "pressure", "thermal_start", "thermal_worst", "thermal_level", "power_source",
}


class StatsError(Exception):
    """Something the caller can put right; printed as one line."""


# --------------------------------------------------------------------------
# Records into SQLite
# --------------------------------------------------------------------------

class Percentile:
    """A SQLite aggregate: the nearest-rank percentile, ignoring NULL."""

    share = 0.5

    def __init__(self):
        self.values = []

    def step(self, value):
        if isinstance(value, (int, float)):
            self.values.append(value)

    def finalize(self):
        return percentile(self.values, self.share)


class P95(Percentile):
    share = 0.95


class P99(Percentile):
    share = 0.99


def percentile(values, share):
    if not values:
        return None
    values = sorted(values)
    if share == 0.5:
        middle = len(values) // 2
        return values[middle] if len(values) % 2 else (values[middle - 1] + values[middle]) / 2
    return values[max(1, math.ceil(share * len(values))) - 1]


def add_functions(connection):
    for name, aggregate in (("median", Percentile), ("p95", P95), ("p99", P99)):
        connection.create_aggregate(name, 1, aggregate)


def create_tables(connection):
    def table(name, columns):
        connection.execute("CREATE TABLE %s (file INTEGER, %s)" % (name, ", ".join(columns)))
        connection.execute("CREATE INDEX %s_file ON %s (file)" % (name, name))

    connection.execute("CREATE TABLE files (id INTEGER PRIMARY KEY, name TEXT, inode INTEGER, read INTEGER)")
    # The same run is in every file with one of its requests, and two servers
    # may have written one file's lines twice: the views show each once.
    table("runs_read", RUNS)
    table("requests_read", REQUESTS)
    table("layers_read", ("request_id", "layer") + LAYERS)
    table("samples_read", SAMPLES)
    connection.execute("CREATE INDEX runs_id ON runs_read (run_id)")
    connection.execute("CREATE INDEX requests_id ON requests_read (request_id)")
    connection.execute("CREATE INDEX layers_id ON layers_read (request_id, layer)")
    connection.execute("CREATE INDEX samples_time ON samples_read (ts_ms, port)")
    connection.execute("CREATE VIEW runs AS SELECT %s FROM runs_read WHERE run_id IS NULL OR rowid IN "
                       "(SELECT min(rowid) FROM runs_read WHERE run_id IS NOT NULL GROUP BY run_id)"
                       % ", ".join(RUNS))
    connection.execute("CREATE VIEW requests AS SELECT %s FROM requests_read WHERE request_id IS NULL OR rowid IN "
                       "(SELECT min(rowid) FROM requests_read WHERE request_id IS NOT NULL GROUP BY request_id)"
                       % ", ".join(REQUESTS))
    connection.execute("CREATE VIEW layers AS SELECT request_id, layer, %s FROM layers_read "
                       "WHERE request_id IS NULL OR rowid IN "
                       "(SELECT min(rowid) FROM layers_read WHERE request_id IS NOT NULL GROUP BY request_id, layer)"
                       % ", ".join(LAYERS))
    connection.execute("CREATE VIEW samples AS SELECT %s FROM samples_read WHERE rowid IN "
                       "(SELECT min(rowid) FROM samples_read GROUP BY ts_ms, port)" % ", ".join(SAMPLES))
    connection.execute("PRAGMA user_version = %d" % CACHE_VERSION)


def field(record, path):
    paths = path if isinstance(path, tuple) else (path,)
    for candidate in paths:
        value = record
        for part in candidate.split("."):
            value = value.get(part) if isinstance(value, dict) else None
        if value is not None:
            return cell(value)
    return None


def cell(value):
    """`value` as SQLite can hold it, so one damaged line costs no other."""
    if isinstance(value, (dict, list)):
        return json.dumps(value, separators=(",", ":"), sort_keys=True)
    if isinstance(value, int) and not -2 ** 63 <= value < 2 ** 63:
        return None
    if isinstance(value, str) and not value.isascii():
        return value.encode("utf-8", "replace").decode("utf-8")    # half a surrogate pair
    return value


def number(value):
    """The answers count with every column that is not text."""
    return value if isinstance(value, (int, float)) else None


def local_time(ts_ms):
    try:
        return datetime.datetime.fromtimestamp(ts_ms / 1000).strftime("%Y-%m-%d %H:%M:%S")
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def row_of(record, columns, file):
    return [file] + [local_time(record.get("ts_ms")) if path is None
                     else field(record, path) if name in TEXTS else number(field(record, path))
                     for name, path in columns.items()]


def layer_rows(record, file):
    layers = record.get("layers")
    if not isinstance(layers, dict):
        return
    columns = []
    for name in LAYERS:
        values = layers.get(name)
        if not isinstance(values, list) and name in LAYER_FALLBACKS:
            values = layers.get(LAYER_FALLBACKS[name])
        columns.append(values if isinstance(values, list) else [])
    for index in range(max(map(len, columns))):
        yield [file, record.get("request_id"), index] + [
            number(cell(values[index])) if index < len(values) else None for values in columns]


def load_file(connection, file, path, start):
    """Adds the whole lines of `path` from byte `start`; returns where they end."""
    rows = {"runs_read": [], "requests_read": [], "layers_read": [], "samples_read": []}

    def store():
        for table, waiting in rows.items():
            if waiting:
                marks = ",".join("?" * len(waiting[0]))
                connection.executemany("INSERT INTO %s VALUES (%s)" % (table, marks), waiting)
                waiting.clear()

    with open(path, "rb") as handle:
        handle.seek(start)
        for count, line in enumerate(handle, 1):
            if not line.endswith(b"\n"):
                break    # still being written; read next time
            start += len(line)
            try:
                record = json.loads(line)
                kind = record.get("record")
            except (ValueError, AttributeError, RecursionError):
                continue    # half a line of a server that was killed, or no record at all
            if kind == "run":
                rows["runs_read"].append(row_of(record, RUNS, file))
            elif kind == "request":
                rows["requests_read"].append(row_of(record, REQUESTS, file))
                rows["layers_read"].extend(layer_rows(record, file))
            elif kind == "sample":
                rows["samples_read"].append(row_of(record, SAMPLES, file))
            if count % 5000 == 0:
                store()
    store()
    return start


def refresh(connection, folder):
    """Makes the tables hold what the folder's files hold now."""
    if connection.execute("PRAGMA user_version").fetchone()[0] == 0:
        create_tables(connection)
    known = {inode: (file, name, read) for file, name, inode, read
             in connection.execute("SELECT id, name, inode, read FROM files")}
    present = {}
    for path in sorted(glob.glob(os.path.join(folder, "*.jsonl"))):
        try:
            status = os.stat(path)
        except FileNotFoundError:
            continue    # rotated away between the listing and now
        present[status.st_ino] = (path, status.st_size)
    for inode, (file, _, read) in known.items():
        # Gone, or replaced by something shorter: its rows go too.
        if inode not in present or present[inode][1] < read:
            for table in ("runs_read", "requests_read", "layers_read", "samples_read"):
                connection.execute("DELETE FROM %s WHERE file = ?" % table, (file,))
            connection.execute("DELETE FROM files WHERE id = ?", (file,))
    for inode, (path, size) in present.items():
        row = connection.execute("SELECT id, read FROM files WHERE inode = ?", (inode,)).fetchone()
        file, read = row or (connection.execute(
            "INSERT INTO files (name, inode, read) VALUES (?, ?, 0)",
            (os.path.basename(path), inode)).lastrowid, 0)
        if size > read:
            read = load_file(connection, file, path, read)
        connection.execute("UPDATE files SET read = ?, name = ? WHERE id = ?",
                           (read, os.path.basename(path), file))


def cached_version(path):
    try:
        with open(path, "rb") as handle:
            return int.from_bytes(handle.read(64)[60:64], "big")
    except OSError:
        return None


def open_database(folder):
    """The records as a read-only database. Kept in the folder; built in memory
    only where the folder cannot be written, never on a transient lock.

    The connection that adds new records is closed before a query is run. The
    query gets one of its own that SQLite itself opened for reading only."""
    if not glob.glob(os.path.join(folder, "*.jsonl")):
        raise StatsError("no telemetry records in %s; a Stowaway server writes them unless "
                         "it runs with --telemetry-records off" % folder)
    path = os.path.join(folder, CACHE)
    state = update_cache(path, folder)
    if state in ("ok", "busy-existing"):
        connection = sqlite3.connect("file:%s?mode=ro" % urllib.parse.quote(os.path.abspath(path)),
                                     uri=True, timeout=30, isolation_level=None)
    elif state == "busy":
        raise StatsError("telemetry cache is busy; retry in a moment")
    else:
        connection = sqlite3.connect(":memory:", isolation_level=None)
        refresh(connection, folder)
    add_functions(connection)
    connection.execute("PRAGMA query_only = ON")
    connection.set_authorizer(only_reading)
    return connection


def update_cache(path, folder, retries=5, base_delay=0.05):
    """Refreshes the SQLite cache at `path`.

    Returns:
      - "ok": cache updated on disk
      - "busy-existing": writer lock busy, but a valid current-version cache exists on disk
      - "busy": writer lock busy and no valid cache exists yet
      - "unwritable": folder/file cannot be written (caller may use :memory:)
    """
    rebuilt = False
    for attempt in range(retries):
        try:
            if cached_version(path) not in (None, 0, CACHE_VERSION):
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(path)
            os.close(os.open(path, os.O_CREAT | os.O_RDWR, 0o600))
        except OSError:
            return "unwritable"
        connection = None
        try:
            connection = sqlite3.connect(path, timeout=2, isolation_level=None)
            connection.execute("PRAGMA busy_timeout = 2000")
            # Only a copy of the records: a lost one is built again.
            connection.execute("PRAGMA synchronous = OFF")
            connection.execute("BEGIN IMMEDIATE")
            refresh(connection, folder)
            connection.execute("COMMIT")
            return "ok"
        except sqlite3.DatabaseError as error:
            message = str(error).lower()
            if "locked" in message or "busy" in message:
                if attempt + 1 < retries:
                    time.sleep(base_delay * (2 ** attempt))
                    continue
                return "busy-existing" if cached_version(path) == CACHE_VERSION else "busy"
            if ("not a database" in message or "malformed" in message) and not rebuilt:
                rebuilt = True
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(path)
                continue
            return "unwritable"
        except OSError:
            return "unwritable"
        finally:
            if connection is not None:
                connection.close()
    return "busy-existing" if cached_version(path) == CACHE_VERSION else "busy"


def only_reading(action, first, second, database, trigger):
    allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
               getattr(sqlite3, "SQLITE_RECURSIVE", 33)}
    if action == sqlite3.SQLITE_FUNCTION and second == "load_extension":
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY


def query(connection, sql, parameters=(), limit=None):
    """Rows as dicts, and whether there were more than `limit`."""
    started = time.monotonic()
    connection.set_progress_handler(lambda: time.monotonic() - started > QUERY_SECONDS, 100_000)
    try:
        cursor = connection.execute(sql, parameters)
        if cursor.description is None:
            raise StatsError("nothing to show: only SELECT queries are answered")
        names = [column[0] for column in cursor.description]
        found = cursor.fetchall() if limit is None else cursor.fetchmany(limit + 1)
    except sqlite3.Error as error:
        reason = str(error)
        if "interrupted" in reason:
            reason = "stopped after %d s; narrow the query" % QUERY_SECONDS
        elif any(word in reason for word in ("not authorized", "readonly", "prohibited", "cannot modify")):
            reason = "read-only: only SELECT queries are answered"
        raise StatsError("%s (columns: stowaway-stats schema)" % reason)
    except sqlite3.Warning as error:    # two statements, before Python 3.12
        raise StatsError(str(error))
    finally:
        connection.set_progress_handler(None, 0)
    more = limit is not None and len(found) > limit
    # Two columns of one name would overwrite each other.
    unique = [name if names.index(name) == i else "%s_%d" % (name, i + 1) for i, name in enumerate(names)]
    return [dict(zip(unique, row)) for row in (found[:limit] if more else found)], more


# --------------------------------------------------------------------------
# Answers
# --------------------------------------------------------------------------

def shown(value):
    if value is None:
        return "-"
    if isinstance(value, float):
        text = "%.4g" % value if abs(value) < 1000 else "%.0f" % value
        return text
    text = " ".join(str(value).split()).replace("|", "\\|")
    return text if len(text) <= CELL_WIDTH else text[:CELL_WIDTH - 1] + "…"


def markdown(rows):
    if not rows:
        return "(no rows)"
    names = list(rows[0])
    lines = ["| " + " | ".join(names) + " |", "|" + "---|" * len(names)]
    lines += ["| " + " | ".join(shown(row.get(name)) for name in names) + " |" for row in rows]
    return "\n".join(lines)


def answer(sections, as_json, notes=()):
    """Prints titled tables and notes, cut to what a small context can take."""
    size, sections, notes = 0, [(title, list(rows)) for title, rows in sections], list(notes)
    for index, (title, rows) in enumerate(sections):
        for position, row in enumerate(rows):
            size += (len(json.dumps(row, default=str)) if as_json
                     else sum(len(shown(value)) + 3 for value in row.values()))
            if size > MOST_CHARACTERS:
                notes.append("cut after %d rows to keep this short: select fewer columns or rows" % position)
                sections[index] = (title, rows[:position])
                del sections[index + 1:]
                break
        if size > MOST_CHARACTERS:
            break
    if as_json:
        if len(sections) == 1:
            result = {"rows": sections[0][1]}
        else:
            result = {title: rows for title, rows in sections}
        if notes:
            result["notes"] = notes
        print(json.dumps(result, separators=(",", ":"), ensure_ascii=False, default=str))
        return
    parts = []
    for title, rows in sections:
        parts.append(("**%s**\n\n" % title if title and len(sections) > 1 else "") + markdown(rows))
    parts += ["Note: " + note for note in notes]
    print("\n\n".join(parts))


SPEED = "status = 'completed' AND completion_tokens >= %d" % MIN_REPLY_TOKENS


def recent(connection, options):
    where, parameters = "1", []
    if options.model:
        where, parameters = "model_id LIKE ?", ["%" + options.model + "%"]
    rows, _ = query(connection, """
        SELECT time, substr(run_id, 1, 8) AS run, model_id AS model,
               CASE status WHEN 'completed' THEN finish_reason ELSE status END AS result,
               prompt_tokens AS prompt, cached_tokens AS cached, completion_tokens AS out,
               round(ttft_ms) AS ttft_ms, round(total_ms) AS total_ms,
               round(decode_tok_s, 1) AS tok_s, round(itl_p95_ms) AS itl_p95_ms, itl_stalls AS stalls,
               exact_hit_rate AS exact, standin_rate AS standin, miss_rate AS miss,
               thermal_worst AS thermal
        FROM requests WHERE %s ORDER BY ts_ms DESC LIMIT ?""" % where, parameters + [options.limit])
    answer([("recent", rows)], options.json)


METRICS = (
    # name, better when, SQL value
    ("decode_tok_s", "higher", "decode_tok_s"), ("prefill_tok_s", "higher", "prefill_tok_s"),
    ("ttft_ms", "lower", "ttft_ms"), ("itl_p50_ms", "lower", "itl_p50_ms"),
    ("itl_p95_ms", "lower", "itl_p95_ms"), ("itl_max_ms", "lower", "itl_max_ms"),
    ("exact_hit_rate", "higher", "exact_hit_rate"), ("standin_rate", "", "standin_rate"),
    ("miss_rate", "lower", "miss_rate"),
    ("read_bytes_per_token", "lower",
     "(demand_read_bytes + ifnull(prefetch_read_bytes, 0)) * 1.0 / completion_tokens"),
    ("load_p95_ms", "lower", "load_p95_ms"), ("churn", "", "churn"),
    ("usage_entropy_bits", "", "usage_entropy_bits"), ("footprint_bytes", "lower", "footprint_bytes"),
    ("prompt_tokens", "", "prompt_tokens"), ("completion_tokens", "", "completion_tokens"),
)
SETTINGS = ("model_id", "quant", "manifest_sha256", "git_sha", "git_dirty", "build_uuid",
            "expert_slots", "tempo", "tempo_budget", "elastic_slots", "ram_target_bytes",
            "max_context", "kv_bits", "thinking", "reasoning_effort", "prompt_cache_mode",
            "sequences", "macos_version", "env")


def runs_named(connection, name):
    """The runs a run id, commit or model name stands for."""
    pattern = name.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    for column, like in (("run_id", pattern + "%"), ("git_sha", pattern + "%"), ("model_id", "%" + pattern + "%")):
        if column != "model_id" and len(name) < 4:
            continue
        rows, _ = query(connection, "SELECT * FROM runs WHERE %s LIKE ? ESCAPE '\\'" % column, [like])
        if rows:
            return rows
    raise StatsError("no run, commit or model matches '%s'; see: stowaway-stats sql \"SELECT run_id, "
                     "time, git_sha, model_id FROM runs ORDER BY ts_ms DESC\"" % name)


def differing(left, right):
    rows = []
    for name in SETTINGS:
        a, b = (sorted({shown(run[name]) for run in runs}) for runs in (left, right))
        if a != b:
            rows.append({"setting": name, "A": shown(", ".join(a)), "B": shown(", ".join(b))})
    return rows


def change(before, after):
    if not isinstance(before, (int, float)) or not isinstance(after, (int, float)) or not before:
        return None
    return "%+.1f%%" % (100 * (after - before) / abs(before))


def compare(connection, options):
    sides = [runs_named(connection, name) for name in (options.a, options.b)]
    values = []
    for runs in sides:
        marks = ",".join("?" * len(runs))
        rows, _ = query(connection, "SELECT %s FROM requests WHERE %s AND run_id IN (%s)" % (
            ", ".join("%s AS %s" % (sql, name) for name, _, sql in METRICS), SPEED, marks),
            [run["run_id"] for run in runs])
        values.append(rows)
    table = [{"median of": "replies", "A": len(values[0]), "B": len(values[1]), "change": None, "better": ""}]
    medians = {}
    for name, better, _ in METRICS:
        a, b = (percentile([row[name] for row in rows if row[name] is not None], 0.5) for rows in values)
        medians[name] = (a, b)
        if a is not None or b is not None:
            table.append({"median of": name, "A": a, "B": b, "change": change(a, b), "better": better})
    notes = ["only completed replies of at least %d tokens" % MIN_REPLY_TOKENS]
    if min(map(len, values)) < 20:
        notes.append("fewer than 20 replies on one side: a difference may be chance")
    a, b = medians["prompt_tokens"]
    if a and b and max(a, b) > 1.25 * min(a, b):
        notes.append("the prompts differ in size, which alone changes speed")
    answer([("settings that differ", differing(*sides)), ("requests", table)], options.json, notes)


CONTEXT = "CASE WHEN prompt_tokens < 8192 THEN '<8k' WHEN prompt_tokens < 32768 THEN '8-32k' ELSE '>32k' END"


def spread(values):
    """The standard error of the median, from the median deviation."""
    middle = percentile(values, 0.5)
    return 1.2533 * 1.4826 * percentile([abs(value - middle) for value in values], 0.5) / math.sqrt(len(values))


def clearly_apart(a, b):
    """Whether two medians differ by more than twice what chance makes them."""
    return abs(percentile(a, 0.5) - percentile(b, 0.5)) > 2 * math.hypot(spread(a), spread(b))


def find_regressions(connection, days, threshold, min_requests, model=None):
    """The newest days against the 30 before, for each model at like settings
    and prompt sizes. Listed when worse by the threshold and clearly so. The
    worst first, how many comparisons there were, and where "lately" begins."""
    where, parameters = "1", []
    if model:
        where, parameters = "q.model_id = ?", [model]
    newest = query(connection, "SELECT max(ts_ms) AS ts FROM requests q WHERE " + where, parameters)[0][0]["ts"]
    if newest is None:
        raise StatsError("no requests recorded yet")
    split = newest - days * 86_400_000
    measured = ("decode_tok_s", "prefill_tok_s", "itl_p95_ms", "miss_rate")
    rows, _ = query(connection, """
        SELECT q.model_id AS model, r.tempo_budget AS tempo, r.expert_slots AS slots, %s AS context,
               q.ts_ms >= ? AS late, q.decode_tok_s,
               CASE WHEN q.prefill_tokens >= 512 THEN q.prefill_tok_s END AS prefill_tok_s,
               q.itl_p95_ms, q.miss_rate
        FROM requests q LEFT JOIN runs r USING(run_id) WHERE q.%s AND q.ts_ms >= ? AND %s"""
                    % (CONTEXT, SPEED, where), [split, split - 30 * 86_400_000] + parameters)
    groups = {}
    for row in rows:
        key = (row["model"], row["tempo"], row["slots"], row["context"])
        for name in measured:
            if row[name] is not None:
                groups.setdefault((key, name), ([], []))[row["late"]].append(row[name])
    found, tested = [], 0
    for (key, name), (before, after) in groups.items():
        if min(len(before), len(after)) < min_requests:
            continue
        tested += 1
        a, b = percentile(before, 0.5), percentile(after, 0.5)
        worse = (a - b if name.endswith("tok_s") else b - a)
        if a and worse / a * 100 >= threshold and clearly_apart(before, after):
            found.append((worse / a, {
                "model": key[0], "tempo": key[1], "slots": key[2], "prompt": key[3], "measure": name,
                "before": round(a, 4), "after": round(b, 4), "change": change(a, b),
                "n_before": len(before), "n_after": len(after)}))
    found.sort(key=lambda item: -item[0])
    return [row for _, row in found], tested, split


def regressions(connection, options):
    found, tested, split = find_regressions(connection, options.days, options.threshold, options.min_requests)
    notes = ["since %s against the 30 days before; %d comparisons had %d replies on both sides"
             % (local_time(split)[:10], tested, options.min_requests)]
    if not found:
        notes.append("nothing got worse by %g%% or more" % options.threshold if tested
                     else "too few like requests to compare: try --days 14 or --min-requests 10")
    answer([("regressions", found[:options.limit])], options.json, notes)


def tempo_summary(connection, options):
    where, parameters = SPEED, []
    if options.model:
        where, parameters = SPEED + " AND q.model_id LIKE ?", ["%" + options.model + "%"]
    rows, _ = query(connection, """
        SELECT q.model_id AS model,
               CASE WHEN r.tempo_budget IS NOT NULL THEN r.tempo_budget
                    WHEN r.tempo = 0 THEN 'off' WHEN r.tempo = 1 THEN 'default' ELSE '?' END AS tempo,
               r.expert_slots AS slots, count(*) AS replies, round(median(q.decode_tok_s), 2) AS tok_s,
               round(median(q.itl_p95_ms)) AS itl_p95_ms, round(median(q.exact_hit_rate), 4) AS exact,
               round(median(q.standin_rate), 4) AS standin, round(median(q.miss_rate), 4) AS miss,
               round(median((q.demand_read_bytes + ifnull(q.prefetch_read_bytes, 0)) * 1.0
                     / q.completion_tokens)) AS read_bytes_per_token,
               round(median(q.prompt_tokens)) AS prompt_tokens
        FROM requests q JOIN runs r USING(run_id)
        WHERE q.%s AND q.decode_tok_s IS NOT NULL
        GROUP BY 1, 2, 3 HAVING count(*) >= 5 ORDER BY 1, 3, r.tempo_budget IS NOT NULL, r.tempo_budget
        LIMIT ?""" % where, parameters + [options.limit])
    answer([("tempo", rows)], options.json, [
        "medians; exact + standin + miss = 1. Tempo answers a lookup with a similar expert in RAM, "
        "so more stand-ins mean more speed and output further from the full model's"])


def run_sql(connection, options):
    rows, more = query(connection, options.query, limit=options.limit)
    notes = ["there are more rows; this shows %d (--limit, at most %d)" % (options.limit, MOST_ROWS)] if more else []
    answer([("", rows)], options.json, notes)


def rows_limit(text):
    value = int(text)
    if not 1 <= value <= MOST_ROWS:
        raise argparse.ArgumentTypeError("must be 1 to %d" % MOST_ROWS)
    return value


def parse(argv):
    # Before or after the command: a model writes either.
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="JSON, not Markdown")
    shared.add_argument("--dir", default=argparse.SUPPRESS, help="the records folder (default %s)" % DEFAULT_DIR)
    parser = argparse.ArgumentParser(
        prog="stowaway-stats", parents=[shared], formatter_class=argparse.RawDescriptionHelpFormatter,
        description=__doc__.split("\n\nMade")[0])
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")

    def command(name, action, text, limit=None, model=False):
        added = commands.add_parser(name, parents=[shared], help=text, description=text)
        added.set_defaults(action=action)
        if limit:
            added.add_argument("--limit", type=rows_limit, default=limit, help="rows (default %(default)s)")
        if model:
            added.add_argument("--model", help="only models whose id contains this")
        return added

    command("schema", None, "tables, columns, units and example queries")
    command("recent", recent, "the last requests, newest first", limit=10, model=True)
    pair = command("compare", compare, "two runs, commits or models side by side")
    pair.add_argument("a", metavar="A", help="a run id, commit or model id, or its start")
    pair.add_argument("b", metavar="B")
    late = command("regressions", regressions, "what got slower lately, at like settings", limit=20)
    late.add_argument("--days", type=float, default=7, help="how much counts as lately (default %(default)s)")
    late.add_argument("--threshold", type=float, default=10, help="percent worse (default %(default)s)")
    late.add_argument("--min-requests", type=int, default=20, help="on both sides (default %(default)s)")
    command("tempo-summary", tempo_summary, "speed, stand-ins and reads at each Tempo budget", limit=30, model=True)
    raw = command("sql", run_sql, "a read-only SQLite query", limit=DEFAULT_LIMIT)
    raw.add_argument("query")
    options = parser.parse_args(argv)
    options.json = getattr(options, "json", False)
    place = getattr(options, "dir", None) or os.environ.get("STOWAWAY_TELEMETRY_RECORDS")
    options.dir = os.path.expanduser(place if place and place not in ("off", "0") else DEFAULT_DIR)
    return options


def main(argv=None):
    options = parse(argv)
    if options.command == "schema":
        print(json.dumps({"schema": SCHEMA}) if options.json else SCHEMA)
        return 0
    try:
        with contextlib.closing(open_database(options.dir)) as connection:
            options.action(connection, options)
    except StatsError as error:
        print(json.dumps({"error": str(error)}) if options.json else "error: %s" % error,
              file=sys.stdout if options.json else sys.stderr)
        return 1
    except BrokenPipeError:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    return 0


if __name__ == "__main__":
    sys.exit(main())
