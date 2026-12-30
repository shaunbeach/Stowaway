#!/usr/bin/env python3
"""Turns old server logs and Stowaway Monitor CSVs into telemetry records.

    tools/backfill_telemetry.py --log <server log> --dry-run    # only count
    tools/backfill_telemetry.py --log <server log> --monitor <its logs folder>

It writes ~/.stowaway/telemetry/backfill.jsonl. Either source may be left out.

Servers before telemetry records left a text log, kept by whatever started them,
and, while Stowaway Monitor ran, CSV files. This
reads both, joins them by request id and writes `run`, `request` and `sample`
records in the format of docs/reference/telemetry-records.md, each with
`"backfilled": true` and null for whatever was never written down.

Running it again gives the same file: ids are derived from the log, the file is
replaced as a whole, and requests a newer server recorded itself are left out.
Lines cut into by another writer are skipped, and listed by line number in
backfill-skipped.log. No text a model wrote is read into a record: a log line
gives only numbers, names from a fixed set and the server's own settings, and
the monitor's events.log is not opened.
"""

import argparse
import bisect
import collections
import csv
import glob
import json
import os
import re
import sys
import tempfile
import uuid
from datetime import datetime, timedelta, timezone

SCHEMA_VERSION = 1
MIB = 1 << 20
GIB = 1 << 30
DEFAULT_OUT = "~/.stowaway/telemetry"
# Ids are made from this and the log's own text, so they never change.
NAMESPACE = uuid.UUID("6f0c8f0e-52b4-4d6c-9d0c-0a4f6a5f2b11")
# A server may sit idle without logging; past this, a sample is not given its run.
RUN_REACH_MS = 30 * 60 * 1000
FINISH_REASONS = {"stop", "length", "tool_calls", "content_filter", "stop_sequence"}
# The log and the monitor each had their own words for two of them.
CACHE_TIERS = {"live": "live", "ram": "ram", "disk": "disk", "ssd": "disk", "none": "none", "miss": "none"}

STAMP = r"\[(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ)\] "
HEADER = re.compile(r"^=== (\d{4}-\d\d-\d\dT[\d:.]+Z) (.+)$")
COMPLETED = re.compile(
    "^" + STAMP + r"request ([A-Za-z0-9_-]+) completed in ([\d.]+)s prompt=(\d+) cached=(\d+) "
    r"completion=(\d+) finish=([a-z_]+)"
    r"(?: queue=([\d.]+)s(?: ttft=([\d.]+)s)?(?: load=([\d.]+)s)?"
    r"(?: prefill=(\d+)@([\d.]+)tok/s decode=(\d+)@([\d.]+)tok/s cache=([a-z]+)"
    r"(?: experts=([\d.]+)%(?:\(exact ([\d.]+)%\))?)?(?: ssd=(\d+)MiB)?)?)?$")
FAILED = re.compile(
    "^" + STAMP + r"request ([A-Za-z0-9_-]+) failed phase=([a-z_]+) status=(\d+) error=(.*)$")
LOADED = re.compile("^" + STAMP + r"model loaded (\S+) on the (gpu|cpu)\b")
RAM_TARGET = re.compile(r"^(?:Stowaway|TinyTitan) ram target=([\d.]+)G .*\bslots=(\d+)")
READY = re.compile(r"^Stowaway (\S+) (?:\(TinyTitan \S+\) )?ready at http://127\.0\.0\.1:(\d+) "
                   r"models=\d+ initial=(\S+) engine=\S+ context=(\d+)")
ANY_STAMP = re.compile(r"\[(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ)\]")
REQUEST_ID = re.compile(r"request ([A-Za-z0-9_-]{8,80}) (?:completed in|failed phase=)")

RUN_FIELDS = (
    "app_version", "git_sha", "git_dirty", "built_ts_ms", "build_uuid", "flags",
    "env", "macos_version", "macos_build", "hardware_model", "chip", "ram_bytes",
    "wired_limit_bytes", "model_id", "model_family", "architecture", "manifest_sha256",
    "source_snapshot_hash", "quant", "expert_formats", "num_layers", "num_experts",
    "active_experts", "layer_types", "expert_slots", "slots_per_layer", "elastic_slots", "tempo",
    "tempo_budget", "tempo_min_rank", "ram_target_bytes", "max_context", "kv_bits",
    "prompt_cache_mode", "thinking", "reasoning_effort", "sequences", "port", "server_id",
    "server_started_ts_ms",
)
REQUEST_FIELDS = (
    "started_ts_ms", "endpoint", "model_id", "streaming", "shared_engine", "status",
    "finish_reason", "error_phase", "http_status", "error_code", "prompt_tokens", "cached_tokens",
    "prefill_tokens", "completion_tokens", "reasoning_tokens", "tool_calls", "cache_tier",
    "queue_ms", "load_ms", "prepare_ms", "cache_lookup_ms", "vision_ms", "prefill_ms", "ttft_ms",
    "first_content_ms", "decode_ms", "total_ms", "prefill_tok_s", "decode_tok_s", "draft_tokens",
    "draft_accepted_tokens", "itl", "experts", "ssd", "stages_ms", "layers", "memory", "host",
)
# The monitor writes the same ones (its recorder.py).
SAMPLE_FIELDS = (
    "port", "model_id", "running", "queued", "live_tok_s", "footprint_bytes", "target_bytes",
    "weights_bytes", "expert_cache_bytes", "kv_bytes", "prompt_cache_bytes", "vision_bytes",
    "other_bytes", "mac_used_bytes", "mac_available_bytes", "swap_used_bytes", "pressure",
    "pressure_percent", "cpu_temp_c", "gpu_temp_c", "cpu_power_w", "gpu_power_w", "thermal_level",
)


def utc_ms(text):
    """A log time, always UTC, with or without fractions of a second."""
    text = text.rstrip("Z")
    form = "%Y-%m-%dT%H:%M:%S.%f" if "." in text else "%Y-%m-%dT%H:%M:%S"
    parsed = datetime.strptime(text, form).replace(tzinfo=timezone.utc)
    return round(parsed.timestamp() * 1000)


def local_ms(text):
    """A monitor time, which is the Mac's local one."""
    return round(datetime.strptime(text, "%Y-%m-%d %H:%M:%S").timestamp() * 1000)


def new_record(kind, source, ts_ms, run_id, fields):
    record = {"record": kind, "schema_version": SCHEMA_VERSION, "source": source,
              "backfilled": True, "ts_ms": ts_ms, "run_id": run_id}
    record.update(dict.fromkeys(fields))
    return record


def number(text):
    """A CSV cell as a number; None for an empty or damaged one."""
    try:
        return float(text) if text not in (None, "") else None
    except ValueError:
        return None


def whole(text):
    value = number(text)
    return None if value is None else round(value)


def scaled(text, factor):
    value = number(text)
    return None if value is None else round(value * factor)


def milliseconds(seconds):
    return None if seconds is None else round(float(seconds) * 1000, 3)


# --------------------------------------------------------------------------
# The server log
# --------------------------------------------------------------------------

def parse_command(command):
    """Settings from a start command as Arc logs it: `[env NAME=value ...]
    stowaway[-dev] --flag value ...`, unquoted. None for another program."""
    words = command.split()
    env = {}
    if words and words[0] == "env":
        words = words[1:]
        while words and re.match(r"^[A-Z][A-Z0-9_]*=", words[0]):
            name, value = words.pop(0).split("=", 1)
            if name.startswith(("STOWAWAY_", "TINYTITAN_")):
                env[name] = value
    if not words or not re.search(r"(?:^|/)(?:stowaway|StowawayServer|TinyTitanServer)[\w-]*$", words[0], re.I):
        return None
    flags, values, position = [], {}, 1
    while position < len(words):
        word = words[position]
        position += 1
        parts = []
        # The log has no quotes, so a value of several words runs to the next flag.
        while position < len(words) and not words[position].startswith("--"):
            parts.append(words[position])
            position += 1
        value = " ".join(parts)
        if word == "--reasoning-budget-message":
            value = "<%d characters>" % len(value)   # wording for the model, not a setting
        flags.append(word)
        if parts:
            flags.append(value.replace(os.path.expanduser("~"), "~"))
        values[word] = value
    return {"program": os.path.basename(words[0]), "flags": flags, "values": values, "env": env}


class Run:
    """One start of the server with one model and slot count."""

    def __init__(self, header_ms, header, command, port):
        self.header_ms, self.header, self.command, self.port = header_ms, header, command, port
        self.model = command["values"].get("--model")
        self.slots = self.context = self.version = self.ram = None
        self.last_ms = header_ms
        self.first_ms = header_ms
        self.requests = 0
        # Seen in its requests: True with stand-ins, False with none.
        self.stand_ins = None

    def loaded(self, ts_ms, model):
        """The run after `model` was loaded: this one if it has served nothing
        with another, else a new one of the same server."""
        if self.model == model or self.requests == 0:
            self.model = model
            return self
        after = Run(self.header_ms, self.header, self.command, self.port)
        after.context, after.version = self.context, self.version
        after.model, after.first_ms, after.last_ms = model, ts_ms, ts_ms
        return after

    @property
    def id(self):
        return str(uuid.uuid5(NAMESPACE, "%s|%s|%s" % (self.header, self.model, self.slots)))

    def record(self):
        values = self.command["values"]
        budget = number(values.get("--tempo-budget") if "--tempo-budget" in values else values.get("--hotrod-budget"))
        # Without a flag the default decided, which differed by model and
        # version; the requests then show whether it was on.
        tempo = (budget > 0 if budget is not None
                 else True if ("--tempo" in values or "--hotrod" in values) else self.stand_ins)
        record = new_record("run", "server-log", self.first_ms, self.id, RUN_FIELDS)
        thinking = values.get("--thinking")
        record.update(
            app_version=self.version, flags=self.command["flags"],
            env=self.command["env"], model_id=self.model, expert_slots=self.slots,
            tempo=tempo, tempo_budget=budget if budget else None,
            ram_target_bytes=self.ram, max_context=self.context, port=self.port,
            server_id=str(uuid.uuid5(NAMESPACE, self.header)), server_started_ts_ms=self.header_ms,
            thinking=thinking and ("off" if thinking == "off" else "on"),
            reasoning_effort=thinking if thinking not in (None, "on", "off") else None,
            sequences=whole(values.get("--concurrency")),
            elastic_slots=(self.command["env"].get("STOWAWAY_ELASTIC_SLOTS") == "1"
                           or self.command["env"].get("TINYTITAN_ELASTIC_SLOTS") == "1"))
        return record


def completed_record(match, run, exact_known):
    (stamp, request_id, total, prompt, cached, completion, finish, queue, ttft, load, prefill,
     prefill_rate, decode, decode_rate, cache, hit, exact, ssd) = match.groups()
    ts_ms = utc_ms(stamp)
    total_ms = milliseconds(total)
    record = new_record("request", "server-log", ts_ms, run and run.id, REQUEST_FIELDS)
    record.update(
        request_id=request_id, started_ts_ms=round(ts_ms - total_ms), status="completed",
        endpoint="/v1/chat/completions" if request_id.startswith("chatcmpl-") else None,
        http_status=200, finish_reason=finish, model_id=run and run.model,
        prompt_tokens=int(prompt), cached_tokens=int(cached), completion_tokens=int(completion),
        total_ms=total_ms, queue_ms=milliseconds(queue), ttft_ms=milliseconds(ttft),
        load_ms=milliseconds(load), cache_tier=CACHE_TIERS.get(cache))
    if prefill is not None:
        for name, count, rate in (("prefill", prefill, prefill_rate), ("decode", decode, decode_rate)):
            count, rate = int(count), float(rate)
            record[name + "_tok_s"] = rate or None
            # Not logged; it is what the rate was worked out from.
            record[name + "_ms"] = round(count / rate * 1000, 1) if rate else None
        record["prefill_tokens"] = int(prefill)
    if hit is not None:
        # The exact share was printed only when there were stand-ins, and not
        # at all by the first versions.
        share = float(exact) if exact else float(hit) if exact_known else None
        record["experts"] = expert_rates(float(hit) / 100, share and share / 100)
        if run and share is not None:
            run.stand_ins = bool(run.stand_ins or exact)
    if ssd is not None:
        # The old figure left out what prefill staging and prefetching read.
        record["ssd"] = {"demand_read_bytes": int(ssd) * MIB, "prefetch_read_bytes": None}
    return record


def expert_rates(hit, exact):
    """`hit` counted Tempo's stand-ins as hits."""
    return {"exact_hit_rate": exact if exact is None else round(exact, 4),
            "standin_rate": None if exact is None else round(hit - exact, 4),
            "miss_rate": round(1 - hit, 4)}


def failed_record(match, run):
    stamp, request_id, phase, status, error = match.groups()
    record = new_record("request", "server-log", utc_ms(stamp), run and run.id, REQUEST_FIELDS)
    # The rest of the line may quote the request; a code cannot.
    code = re.match(r"^([a-z][a-z_]{2,60})(?: |$)", error)
    record.update(
        request_id=request_id, status="failed", error_phase=phase, http_status=int(status),
        endpoint="/v1/chat/completions" if request_id.startswith("chatcmpl-") else None,
        error_code=code and code.group(1), model_id=run and run.model)
    return record


def read_log(path, skipped):
    """The log's runs, and its request records by id."""
    runs, requests, run, exact_known = [], {}, None, False
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.rstrip("\n")
            header = HEADER.match(line)
            if header:
                command = parse_command(header.group(2))
                # Another program shares the log; Stowaway's server goes on.
                if command:
                    run = Run(utc_ms(header.group(1)), line, command,
                              whole(command["values"].get("--port")))
                    runs.append(run)
                continue
            if run:
                ram, ready, loaded = RAM_TARGET.match(line), READY.match(line), LOADED.match(line)
                if ram:
                    run.ram = round(float(ram.group(1)) * GIB)
                    if run.slots != int(ram.group(2)) and run.requests:
                        # Loaded again with another slot count: another run.
                        run = run.loaded(run.last_ms, None)
                        run.model, run.ram = runs[-1].model, runs[-1].ram
                        runs.append(run)
                    run.slots = int(ram.group(2))
                elif ready:
                    run.version = ready.group(1)
                    run.port, run.context = int(ready.group(2)), int(ready.group(4))
                    if not run.requests:
                        run.model = ready.group(3)
                elif loaded:
                    after = run.loaded(utc_ms(loaded.group(1)), loaded.group(2))
                    if after is not run:
                        # The slots of this load were printed just before it.
                        after.slots, after.ram = run.slots, run.ram
                        runs.append(after)
                        run = after
                stamp = ANY_STAMP.match(line)
                if stamp:
                    run.last_ms = max(run.last_ms, utc_ms(stamp.group(1)))
            if " completed in " not in line and " failed phase=" not in line:
                continue
            completed, failed = COMPLETED.match(line), FAILED.match(line)
            seen = REQUEST_ID.search(line)
            if completed and completed.group(7) in FINISH_REASONS:
                exact_known = exact_known or completed.group(17) is not None
                record = completed_record(completed, run, exact_known)
            elif failed:
                record = failed_record(failed, run)
            elif seen:
                skipped.append((path, line_number, "completed" if " completed in " in line else "failed",
                                seen.group(1)))
                continue
            else:
                continue    # another program's line
            if record["request_id"] in requests:
                skipped.append((path, line_number, "duplicate", record["request_id"]))
                continue
            requests[record["request_id"]] = record
            if run:
                run.requests += 1
    return runs, requests


class RunFinder:
    """The run a server on a port was in at a time, or None when the log does
    not say. A server started by hand is in no log, so a run is only given to
    readings of its own model, and not long after its last log line."""

    def __init__(self, runs):
        self.ports = collections.defaultdict(list)
        for run in sorted(runs, key=lambda run: run.first_ms):
            self.ports[run.port].append(run)
        self.starts = {port: [run.first_ms for run in runs] for port, runs in self.ports.items()}

    def find(self, port, ts_ms, model):
        index = bisect.bisect_right(self.starts.get(port, []), ts_ms) - 1
        if index < 0:
            return None
        run = self.ports[port][index]
        return run if run.model == model and ts_ms <= run.last_ms + RUN_REACH_MS else None


# --------------------------------------------------------------------------
# The monitor's CSVs
# --------------------------------------------------------------------------

def read_csv(path, skipped):
    """Rows as dicts. A row shorter or longer than its header is damaged."""
    try:
        handle = open(path, newline="", encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return
    with handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        for row in reader:
            if len(row) != len(header):
                skipped.append((path, reader.line_num, "csv-row", ""))
                continue
            yield reader.line_num, dict(zip(header, row))


def monitor_request(row, run):
    """A request only the monitor saw, or whose log line was damaged."""
    ts_ms, total_ms = local_ms(row["finished_at"]), milliseconds(number(row["total_s"]))
    status = row["status"]
    record = new_record("request", "monitor-csv", ts_ms, run and run.id, REQUEST_FIELDS)
    result = re.match(r"^FAILED (\d{3})$", row["result"])
    detail = row["detail"] if re.match(r"^[a-z_]{1,60}$", row["detail"]) else None
    record.update(
        request_id=row["id"], model_id=row["model"], status=status,
        started_ts_ms=None if total_ms is None else round(ts_ms - total_ms),
        endpoint="/v1/chat/completions" if row["id"].startswith("chatcmpl-") else None,
        finish_reason=row["result"] if status == "completed" and row["result"] in FINISH_REASONS else None,
        http_status=200 if status == "completed" else int(result.group(1)) if result else None,
        error_code=detail if status == "failed" else None,
        error_phase=detail if status == "cancelled" else None,
        prompt_tokens=whole(row["prompt_tokens"]), cached_tokens=whole(row["cached_tokens"]),
        completion_tokens=whole(row["completion_tokens"]),
        prefill_tok_s=number(row["prefill_tok_s"]) or None,
        decode_tok_s=number(row["decode_tok_s"]) or None, total_ms=total_ms,
        ttft_ms=milliseconds(number(row["ttft_s"])),
        cache_tier=CACHE_TIERS.get(row["cache_tier"]))
    hit = number(row["expert_hit_rate"])
    if hit is not None:
        record["experts"] = expert_rates(hit, None)
    if number(row["ssd_read_gib"]) is not None:
        record["ssd"] = {"demand_read_bytes": scaled(row["ssd_read_gib"], GIB), "prefetch_read_bytes": None}
    return record


def sample_record(row, run):
    record = new_record("sample", "monitor-csv", local_ms(row["time"]), run and run.id, SAMPLE_FIELDS)
    record.update(
        port=whole(row["port"]), model_id=row["model"] or None, running=whole(row["running"]),
        queued=whole(row["queued"]), live_tok_s=number(row["live_tok_s"]),
        pressure=row["pressure"] or None, pressure_percent=number(row.get("pressure_pct")),
        cpu_temp_c=number(row.get("cpu_temp_c")), gpu_temp_c=number(row.get("gpu_temp_c")),
        thermal_level=row.get("thermal_pressure") or None)
    for column in ("footprint", "target", "weights", "expert_cache", "kv", "prompt_cache", "vision",
                   "other", "mac_used", "mac_available", "swap_used"):
        record[column + "_bytes"] = scaled(row[column + "_gib"], GIB)
    return record


def host_sample(row):
    """A temperature reading while no server was up."""
    record = new_record("sample", "monitor-csv", local_ms(row["time"]), None, SAMPLE_FIELDS)
    record.update(cpu_temp_c=number(row["cpu_temp_c"]), gpu_temp_c=number(row["gpu_temp_c"]),
                  cpu_power_w=number(row["cpu_power_w"]), gpu_power_w=number(row["gpu_power_w"]),
                  thermal_level=row["thermal_pressure"] or None)
    return record


def read_monitor(folder, finder, requests, skipped, counts):
    """The samples of every session; adds to `requests` what only the monitor
    knew: whole requests, and the reasoning tokens and memory of others."""
    samples = []
    for session in sorted(glob.glob(os.path.join(folder, "*", ""))):
        for line, row in read_csv(session + "requests.csv", skipped):
            counts["monitor request rows"] += 1
            if not row["id"] or row["id"] in counts.seen:
                counts["monitor request rows seen before"] += 1
                continue
            counts.seen.add(row["id"])
            record = requests.get(row["id"])
            if record is None:
                run = finder.find(whole(row["port"]), local_ms(row["finished_at"]), row["model"])
                record = requests[row["id"]] = monitor_request(row, run)
                counts["requests only in the monitor"] += 1
            else:
                counts["requests in log and monitor"] += 1
                record["model_id"] = record["model_id"] or row["model"]
            record["reasoning_tokens"] = whole(row["reasoning_tokens"])
            if number(row["server_memory_gib"]) is not None:
                record["memory"] = {"footprint_bytes": scaled(row["server_memory_gib"], GIB)}
        temperatures = {}
        for line, row in read_csv(session + "temps.csv", skipped):
            counts["monitor temperature rows"] += 1
            temperatures[row["time"]] = row
        used = set()
        for line, row in read_csv(session + "samples.csv", skipped):
            counts["monitor sample rows"] += 1
            run = finder.find(whole(row["port"]), local_ms(row["time"]), row["model"])
            record = sample_record(row, run)
            reading = temperatures.get(row["time"])
            if reading:
                used.add(row["time"])
                record["cpu_power_w"] = number(reading["cpu_power_w"])
                record["gpu_power_w"] = number(reading["gpu_power_w"])
            samples.append(record)
        alone = [row for time, row in temperatures.items() if time not in used]
        counts["temperature rows without a server"] += len(alone)
        samples.extend(host_sample(row) for row in alone)
    samples.sort(key=lambda record: (record["ts_ms"], record["port"] or 0))
    return samples


LEVELS = ("nominal", "moderate", "heavy", "trapping", "sleeping")


def add_thermal(requests, samples):
    """The thermal levels seen during each request. A request with a hole in
    its readings gets none, rather than one that may have missed the worst."""
    readings = [(s["ts_ms"], LEVELS.index(s["thermal_level"])) for s in samples
                if s["thermal_level"] in LEVELS]
    times = [ts for ts, _ in readings]
    covered = 0
    for record in requests.values():
        start, end = record["started_ts_ms"], record["ts_ms"]
        if start is None:
            continue
        first = bisect.bisect_right(times, start) - 1
        last = bisect.bisect_left(times, end)
        if first < 0 or last >= len(times):
            continue
        window = readings[first:last + 1]
        if any(b[0] - a[0] > 15_000 for a, b in zip(window, window[1:])):
            continue
        record["host"] = {"thermal_start": LEVELS[window[0][1]],
                          "thermal_worst": LEVELS[max(level for _, level in window)]}
        covered += 1
    return covered


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------

def native_request_ids(folder):
    """Requests a server recorded itself, which know more than its log."""
    ids = set()
    for path in glob.glob(os.path.join(folder, "server*.jsonl")):
        with open(path, encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if '"record":"request"' in line:
                    try:
                        ids.add(json.loads(line).get("request_id"))
                    except ValueError:
                        pass
    return ids


def replace_file(path, lines):
    """Writes a private file in one step, so a reader never sees half of it."""
    descriptor, temporary = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".backfill-")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.writelines(lines)
        os.replace(temporary, path)
    except BaseException:
        os.unlink(temporary)
        raise


class Counts(collections.Counter):
    def __init__(self):
        super().__init__()
        self.seen = set()


def backfill(log, monitor, out, dry_run=False):
    skipped, counts = [], Counts()
    runs, requests = read_log(log, skipped) if log else ([], {})
    counts["requests in the log"] = len(requests)
    samples = read_monitor(monitor, RunFinder(runs), requests, skipped, counts) if monitor else []
    counts["requests with thermal readings"] = add_thermal(requests, samples)
    known = native_request_ids(out)
    counts["requests a server recorded itself, left out"] = sum(id in known for id in requests)
    kept = sorted((r for id, r in requests.items() if id not in known),
                  key=lambda record: (record["ts_ms"], record["request_id"]))
    used = {record["run_id"] for record in kept} | {record["run_id"] for record in samples}
    run_records = {run.id: run.record() for run in runs if run.id in used}
    written = sorted(run_records.values(), key=lambda record: (record["ts_ms"], record["run_id"]))
    for kind, records in (("run", written), ("request", kept), ("sample", samples)):
        counts["written: " + kind] = len(records)
    counts["written: request without a run"] = sum(r["run_id"] is None for r in kept)
    counts["written: sample without a run"] = sum(r["run_id"] is None for r in samples)
    for _, _, reason, _ in skipped:
        counts["skipped: " + reason] += 1
    if not dry_run:
        os.makedirs(out, mode=0o700, exist_ok=True)
        replace_file(os.path.join(out, "backfill.jsonl"),
                     (json.dumps(record, separators=(",", ":"), sort_keys=True) + "\n"
                      for record in written + kept + samples))
        # Named .log: the readers take every .jsonl in the folder.
        replace_file(os.path.join(out, "backfill-skipped.log"),
                     ("%s:%d\t%s\t%s\n" % entry for entry in skipped))
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--log", help="a server log")
    parser.add_argument("--monitor", help="the monitor's logs folder")
    parser.add_argument("--out", default=DEFAULT_OUT, help="the records folder (default %(default)s)")
    parser.add_argument("--dry-run", action="store_true", help="count, and write nothing")
    options = parser.parse_args(argv)
    if not (options.log or options.monitor):
        parser.error("name a server log (--log), the monitor's logs folder (--monitor), or both")
    log, monitor, out = (p and os.path.expanduser(p) for p in (options.log, options.monitor, options.out))
    for path in (log, monitor):
        if path and not os.path.exists(path):
            print("not found, going on without it: " + path, file=sys.stderr)
    counts = backfill(log if log and os.path.exists(log) else None,
                      monitor if monitor and os.path.isdir(monitor) else None, out, options.dry_run)
    for name, count in counts.items():
        print("%8d  %s" % (count, name))
    print("dry run: nothing written" if options.dry_run
          else "wrote %s and backfill-skipped.log" % os.path.join(out, "backfill.jsonl"))


if __name__ == "__main__":
    main()
