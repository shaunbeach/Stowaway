#!/usr/bin/env python3
"""The recorded requests, as JSON for the Stowaway app's pages.

    stowaway_history.py requests [--limit N] [--model ID] [--status S] [--setup ID] [--before CURSOR]
    stowaway_history.py request --id REQUEST_ID
    stowaway_history.py setups
    stowaway_history.py trends --model ID [--setup ID] [--prompt SIZE] [--days N]
    stowaway_history.py compare --a SETUP --b SETUP [--prompt SIZE]
    stowaway_history.py explore --model ID [--prompt SIZE]

A setup is a model with its HotRod budget and expert slots, or with the commit
Stowaway was built from: the things a speed depends on.

Prints one JSON object. It reads through stowaway_stats.py, so on the same
read-only database; that program's own output is cut to suit a small context,
which a page has no need of. `ui/src/history.ts` describes the answers.
"""

import argparse
import contextlib
import json
import math
import os
import random
import sys

import stowaway_stats as stats

MOST_ROWS = 500
STATUSES = ("completed", "cancelled", "failed")
CACHE_TIERS = ("live", "ram", "disk", "none")
LISTED = (
    "q.request_id", "q.run_id", "q.ts_ms", "q.started_ts_ms", "q.model_id",
    "q.status", "q.finish_reason", "q.error_code", "q.backfilled",
    "q.prompt_tokens", "q.cached_tokens", "q.completion_tokens",
    "q.ttft_ms", "q.total_ms", "q.decode_tok_s", "q.exact_hit_rate",
    "q.standin_rate", "q.miss_rate", "q.demand_read_bytes", "q.prefetch_read_bytes",
    "q.cache_tier", "q.workspace", "q.client", "q.thermal_worst",
    "r.server_id", "r.hotrod", "r.hotrod_budget", "r.git_sha",
)
SORT_COLUMNS = {
    "ts_ms": "q.ts_ms",
    "decode_tok_s": "q.decode_tok_s",
    "ttft_ms": "q.ttft_ms",
    "prompt_tokens": "q.prompt_tokens",
    "standin_rate": "q.standin_rate",
    "ssd_read_bytes": "(ifnull(q.demand_read_bytes, 0) + ifnull(q.prefetch_read_bytes, 0))",
    "thermal_worst": ("CASE q.thermal_worst WHEN 'nominal' THEN 1 WHEN 'moderate' THEN 2 "
                      "WHEN 'heavy' THEN 3 WHEN 'trapping' THEN 4 WHEN 'sleeping' THEN 5 ELSE 0 END"),
}
SORT_DIRS = ("desc", "asc")
GIB = 1_073_741_824
# How many like replies the usual speed is taken from, and the fewest that make one.
USUAL_FROM, USUAL_LEAST = 200, 10
# Samples come every five seconds: this far off one still tells of a short request.
SAMPLE_MS = 2500
# Fewer replies than this say nothing about a setup or a day.
SETUP_LEAST, DAY_LEAST = 10, 3
PROMPTS = {"short": "q.prompt_tokens < 8192", "medium": "q.prompt_tokens >= 8192 AND q.prompt_tokens < 32768",
           "long": "q.prompt_tokens >= 32768"}
DAY_MS = 86_400_000
# macOS's thermal pressure, coolest first, and the fewest replies that show a level's speed.
HEAT, HEAT_LEAST = ("nominal", "moderate", "heavy", "trapping", "sleeping"), 30
# Redrawing whole runs this often shows how far chance alone moves a difference.
REDRAWS = 400
# Where the groups of "how long until the first token" end, in tokens; the last has no end.
PROMPT_ENDS = (8192, 16384, 32768, 65536, None)
READ_ENDS = (64, 256, 1024, 4096, 16384, None)
# Of fewer replies the slowest 5% or 1% is one of them, or none.
P95_LEAST, P99_LEAST = 20, 100
# A read of a few tokens says little about how fast a prompt is read.
READING = "CASE WHEN q.prefill_tokens >= 512 THEN q.prefill_tok_s END"


def rows(connection, sql, parameters=()):
    return stats.query(connection, sql, parameters)[0]


def cursor(text):
    """Pagination cursor: either `offset~N` (custom sorts) or `ts_ms~request_id`."""
    head, _, rest = text.partition("~")
    if head == "offset":
        value = int(rest)
        if value < 0:
            raise ValueError("negative offset")
        return ("offset", value)
    return ("keyset", float(head), rest)


def escape_like(text):
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def filter_where(options):
    where, parameters = ["q.ts_ms IS NOT NULL"], []
    if options.model:
        where.append("q.model_id = ?")
        parameters.append(options.model)
    if options.status:
        where.append("q.status = ?")
        parameters.append(options.status)
    if options.setup:
        condition, values = setup_where(options.setup)
        where, parameters = where + [condition], parameters + values
    if options.from_ts is not None:
        where.append("q.ts_ms >= ?")
        parameters.append(options.from_ts)
    if options.to_ts is not None:
        where.append("q.ts_ms <= ?")
        parameters.append(options.to_ts)
    if options.run_id:
        where.append("q.run_id = ?")
        parameters.append(options.run_id)
    if options.server_id:
        where.append("r.server_id = ?")
        parameters.append(options.server_id)
    if options.hotrod_budget is not None:
        raw = options.hotrod_budget.strip().lower()
        if raw == "off":
            where.append("r.hotrod = 0")
        elif raw == "unbounded":
            where.append("r.hotrod = 1 AND r.hotrod_budget IS NULL")
        else:
            try:
                budget = float(raw)
            except ValueError:
                raise stats.StatsError("invalid hotrod_budget: %s" % options.hotrod_budget)
            where.append("r.hotrod_budget = ?")
            parameters.append(budget)
    if options.cache_tier:
        where.append("q.cache_tier = ?")
        parameters.append(options.cache_tier)
    if options.git_sha:
        where.append("lower(r.git_sha) LIKE ? ESCAPE '\\'")
        parameters.append(escape_like(options.git_sha.strip().lower()) + "%")
    if options.workspace:
        where.append("q.workspace = ?")
        parameters.append(options.workspace)
    if options.q:
        needle = "%" + escape_like(options.q.strip().lower()) + "%"
        where.append(
            "(lower(ifnull(q.request_id, '')) LIKE ? ESCAPE '\\' "
            "OR lower(ifnull(q.run_id, '')) LIKE ? ESCAPE '\\' "
            "OR lower(ifnull(r.git_sha, '')) LIKE ? ESCAPE '\\' "
            "OR lower(ifnull(q.error_code, '')) LIKE ? ESCAPE '\\')"
        )
        parameters += [needle, needle, needle, needle]
    return where, parameters


def filtered_summary(connection, source, where_sql, parameters):
    row = rows(connection, """
        SELECT count(*) AS count,
               sum(CASE WHEN q.status = 'completed' THEN 1 ELSE 0 END) AS completed,
               ifnull(sum(q.prompt_tokens), 0) AS prompt_tokens,
               ifnull(sum(q.completion_tokens), 0) AS completion_tokens,
               median(CASE WHEN q.status = 'completed' THEN q.decode_tok_s END) AS decode_tok_s_p50,
               p95(CASE WHEN q.status = 'completed' THEN q.decode_tok_s END) AS decode_tok_s_p95,
               median(q.ttft_ms) AS ttft_ms_p50,
               p95(q.ttft_ms) AS ttft_ms_p95,
               sum(q.exact_hits) AS exact_hits,
               sum(q.hotrod_standins) AS hotrod_standins,
               sum(q.misses) AS misses,
               avg(q.exact_hit_rate) AS avg_exact_hit_rate,
               avg(q.standin_rate) AS avg_standin_rate,
               avg(q.miss_rate) AS avg_miss_rate,
               ifnull(sum(q.demand_read_bytes), 0) AS ssd_demand_bytes,
               ifnull(sum(q.prefetch_read_bytes), 0) AS ssd_prefetch_bytes
        %s %s""" % (source, where_sql), parameters)[0]
    exact = row["exact_hits"] or 0
    standins = row["hotrod_standins"] or 0
    misses = row["misses"] or 0
    total_lookups = exact + standins + misses
    if total_lookups > 0:
        exact_rate = exact / total_lookups
        standin_rate = standins / total_lookups
        miss_rate = misses / total_lookups
    else:
        exact_rate = row["avg_exact_hit_rate"]
        standin_rate = row["avg_standin_rate"]
        miss_rate = row["avg_miss_rate"]
    demand = row["ssd_demand_bytes"] or 0
    prefetch = row["ssd_prefetch_bytes"] or 0
    return {
        "count": row["count"],
        "completed": row["completed"] or 0,
        "prompt_tokens": row["prompt_tokens"],
        "completion_tokens": row["completion_tokens"],
        "decode_tok_s_p50": row["decode_tok_s_p50"],
        "decode_tok_s_p95": row["decode_tok_s_p95"],
        "ttft_ms_p50": row["ttft_ms_p50"],
        "ttft_ms_p95": row["ttft_ms_p95"],
        "exact_hit_rate": exact_rate,
        "standin_rate": standin_rate,
        "miss_rate": miss_rate,
        "ssd_demand_bytes": demand,
        "ssd_prefetch_bytes": prefetch,
        "ssd_total_gb": (demand + prefetch) / GIB,
    }


def request_facets(connection):
    return {
        "runs": rows(connection, """
            SELECT r.run_id, r.server_id, r.model_id, r.hotrod, r.hotrod_budget, r.git_sha,
                   min(q.ts_ms) AS first_ms, max(q.ts_ms) AS last_ms, count(*) AS requests
            FROM requests q LEFT JOIN runs r USING(run_id)
            WHERE q.run_id IS NOT NULL
            GROUP BY r.run_id ORDER BY last_ms DESC LIMIT 50"""),
        "hotrod_budgets": rows(connection, """
            SELECT CASE WHEN r.hotrod = 0 THEN 'off'
                        WHEN r.hotrod_budget IS NULL AND r.hotrod = 1 THEN 'unbounded'
                        ELSE printf('%g', r.hotrod_budget) END AS budget,
                   count(*) AS requests
            FROM requests q LEFT JOIN runs r USING(run_id)
            WHERE r.hotrod IS NOT NULL OR r.hotrod_budget IS NOT NULL
            GROUP BY 1 ORDER BY requests DESC"""),
        "cache_tiers": [row["cache_tier"] for row in rows(connection, """
            SELECT DISTINCT cache_tier FROM requests WHERE cache_tier IS NOT NULL ORDER BY 1""")],
        "workspaces": [row["workspace"] for row in rows(connection, """
            SELECT DISTINCT workspace FROM requests WHERE workspace IS NOT NULL ORDER BY 1""")],
    }


def requests(connection, options):
    where, parameters = filter_where(options)
    source = "FROM requests q LEFT JOIN runs r USING(run_id) WHERE "
    where_sql = " AND ".join(where)
    summary = filtered_summary(connection, source, where_sql, parameters)
    total = summary["count"]

    sort_by = options.sort_by or "ts_ms"
    sort_dir = (options.sort_dir or "desc").lower()
    sort_expr = SORT_COLUMNS[sort_by]
    direction = "ASC" if sort_dir == "asc" else "DESC"
    default_order = sort_by == "ts_ms" and sort_dir == "desc"

    page_where = list(where)
    page_params = list(parameters)
    offset = 0
    if options.before:
        if options.before[0] == "offset":
            offset = options.before[1]
        elif default_order:
            _, ts, name = options.before
            page_where.append("(q.ts_ms < ? OR (q.ts_ms = ? AND q.request_id < ?))")
            page_params += [ts, ts, name]

    if default_order:
        order_sql = "ORDER BY q.ts_ms DESC, q.request_id DESC"
        limit_sql = "LIMIT ?"
        query_params = page_params + [options.limit + 1]
    else:
        order_sql = ("ORDER BY CASE WHEN %s IS NULL THEN 1 ELSE 0 END ASC, "
                     "%s %s, q.ts_ms DESC, q.request_id DESC") % (sort_expr, sort_expr, direction)
        limit_sql = "LIMIT ? OFFSET ?"
        query_params = page_params + [options.limit + 1, offset]

    found = rows(connection, "SELECT %s %s %s %s %s"
                 % (", ".join(LISTED), source, " AND ".join(page_where), order_sql, limit_sql),
                 query_params)
    shown = found[:options.limit]
    has_more = len(found) > options.limit
    if not has_more or not shown:
        next_cursor = None
    elif default_order:
        last = shown[-1]
        next_cursor = "%r~%s" % (last["ts_ms"], last["request_id"])
    else:
        next_cursor = "offset~%d" % (offset + len(shown))
    return {
        "requests": shown, "total": total, "summary": summary,
        "next": next_cursor,
        "models": rows(connection, "SELECT model_id, count(*) AS requests FROM requests "
                                   "WHERE model_id IS NOT NULL GROUP BY model_id ORDER BY max(ts_ms) DESC"),
        "facets": request_facets(connection),
    }


def parse_json_field(row, key):
    value = row.get(key)
    if isinstance(value, str):
        try:
            row[key] = json.loads(value)
        except ValueError:
            row[key] = None


def request(connection, options):
    found = rows(connection, "SELECT * FROM requests WHERE request_id = ? LIMIT 1", [options.id])
    if not found:
        raise stats.StatsError("no request has the id %s" % options.id)
    one = found[0]
    for key in ("stages_ms", "itl_bucket_edges_ms", "itl_bucket_counts"):
        parse_json_field(one, key)
    run = rows(connection, "SELECT * FROM runs WHERE run_id = ? LIMIT 1", [one["run_id"]])
    run_row = run[0] if run else None
    if run_row:
        parse_json_field(run_row, "slots_per_layer")
    layers = rows(connection, "SELECT * FROM layers WHERE request_id = ? ORDER BY layer", [options.id])
    return {"request": one, "run": run_row, "layers": layers, "heat": heat(connection, one),
            "usual": usual(connection, one, run_row or {})}


def heat(connection, one):
    """The hottest the chip was while the request ran, and its mean power, from
    the samples of those seconds; None without any."""
    if one["ts_ms"] is None or one["total_ms"] is None:
        return None
    found = rows(connection, """
        SELECT max(cpu_temp_c) AS cpu_temp_c, max(gpu_temp_c) AS gpu_temp_c, avg(gpu_power_w) AS gpu_power_w
        FROM samples WHERE ts_ms BETWEEN ? AND ?""",
                 [one["ts_ms"] - one["total_ms"] - SAMPLE_MS, one["ts_ms"] + SAMPLE_MS])[0]
    return None if found["cpu_temp_c"] is None and found["gpu_temp_c"] is None else found


def usual(connection, one, run):
    """The middle speed of the replies before this one that were like it: the
    same model and HotRod budget, and a prompt of about the size."""
    if one["ts_ms"] is None or one["prompt_tokens"] is None:
        return None
    like = rows(connection, """
        SELECT median(decode_tok_s) AS decode_tok_s, median(ttft_ms) AS ttft_ms, count(*) AS replies FROM (
            SELECT q.decode_tok_s, q.ttft_ms FROM requests q LEFT JOIN runs r USING(run_id)
            WHERE q.%s AND q.model_id = ? AND q.ts_ms < ? AND r.hotrod_budget IS ?
              AND q.prompt_tokens BETWEEN ? AND ? ORDER BY q.ts_ms DESC LIMIT %d)""" % (stats.SPEED, USUAL_FROM),
                [one["model_id"], one["ts_ms"], run.get("hotrod_budget"),
                 one["prompt_tokens"] * 0.5, one["prompt_tokens"] * 2 + 500])[0]
    return like if like["replies"] >= USUAL_LEAST else None


def setup_id(kind, model, *parts):
    return "~".join([kind, model] + ["-" if part is None else "%s" % part for part in parts])


def setup_where(text):
    """The SQL condition a setup's id stands for, and its values."""
    kind, _, rest = text.partition("~")
    columns = {"set": ("hotrod", "hotrod_budget", "expert_slots"), "build": ("git_sha",)}.get(kind)
    parts = rest.rsplit("~", len(columns)) if columns else []
    if not columns or len(parts) != len(columns) + 1:
        raise stats.StatsError("no setup has the id %s" % text)
    where, parameters = ["q.model_id = ?"], [parts[0]]
    for column, part in zip(columns, parts[1:]):
        where.append("r.%s IS ?" % column)
        try:
            parameters.append(None if part == "-" else part if column == "git_sha" else float(part))
        except ValueError:
            raise stats.StatsError("no setup has the id %s" % text)
    return " AND ".join(where), parameters


REPLIES = "FROM requests q LEFT JOIN runs r USING(run_id) WHERE q.%s AND q.decode_tok_s IS NOT NULL" % stats.SPEED


def setups(connection, options):
    found = []
    for kind, columns in (("set", "r.hotrod, r.hotrod_budget, r.expert_slots"), ("build", "r.git_sha")):
        known = "" if kind == "set" else "AND r.git_sha IS NOT NULL"
        for row in rows(connection, """
                SELECT q.model_id, %s, count(*) AS replies, median(q.decode_tok_s) AS decode_tok_s,
                       min(q.ts_ms) AS first_ms, max(q.ts_ms) AS last_ms
                %s %s AND q.model_id IS NOT NULL GROUP BY q.model_id, %s
                HAVING count(*) >= %d ORDER BY last_ms DESC""" % (columns, REPLIES, known, columns, SETUP_LEAST)):
            parts = [row["git_sha"]] if kind == "build" else [
                row["hotrod"], row["hotrod_budget"], row["expert_slots"]]
            found.append(dict(row, kind=kind, id=setup_id(kind, row["model_id"], *parts)))
    return {"setups": found}


def trends(connection, options):
    where, parameters = ["q.model_id = ?"], [options.model]
    if options.setup:
        condition, values = setup_where(options.setup)
        where, parameters = where + [condition], parameters + values
    if options.prompt:
        where.append(PROMPTS[options.prompt])
    chosen = "%s AND %s" % (REPLIES, " AND ".join(where))
    newest = rows(connection, "SELECT max(q.ts_ms) AS ts " + chosen, parameters)[0]["ts"]
    since = newest - options.days * DAY_MS if newest is not None and options.days else 0
    days = rows(connection, """
        SELECT date(q.time) AS day, min(q.ts_ms) AS ts_ms, count(*) AS replies,
               median(q.decode_tok_s) AS decode_tok_s,
               median(%s) AS prefill_tok_s,
               median(q.ttft_ms) AS ttft_ms, median(q.prompt_tokens) AS prompt_tokens,
               avg(q.exact_hit_rate) AS exact_hit_rate, avg(q.standin_rate) AS standin_rate,
               avg(q.miss_rate) AS miss_rate, sum(q.completion_tokens) AS completion_tokens,
               group_concat(DISTINCT ifnull(r.hotrod_budget, CASE r.hotrod WHEN 0 THEN 'off' END)) AS hotrod
        %s AND q.ts_ms >= ? GROUP BY date(q.time) HAVING count(*) >= %d ORDER BY day"""
                % (READING, chosen, DAY_LEAST), parameters + [since])
    # Only of the days shown, whatever the model did in between.
    heat = {row["day"]: row["gpu_temp_c"] for row in rows(connection, """
        SELECT date(time) AS day, max(gpu_temp_c) AS gpu_temp_c FROM samples
        WHERE ts_ms >= ? AND running > 0 AND model_id = ? GROUP BY 1""", [since, options.model])}
    for day in days:
        day["gpu_temp_c"] = heat.get(day["day"])
    slower, compared, split = [], 0, None
    if newest is not None:
        slower, compared, split = stats.find_regressions(connection, 7, 10, 20, options.model)
    return {"days": days, "slower": slower, "compared": compared, "lately_ms": split}


def compare(connection, options):
    sides, settings = [], []
    for text in (options.a, options.b):
        condition, parameters = setup_where(text)
        condition = " AND ".join([condition] + ([PROMPTS[options.prompt]] if options.prompt else []))
        sides.append(rows(connection, "SELECT %s, q.ts_ms, date(q.time) AS day %s AND %s" % (
            ", ".join("%s AS %s" % (READING if name == "prefill_tok_s" else sql, name)
                      for name, _, sql in stats.METRICS), REPLIES, condition), parameters))
        settings.append(rows(connection, "SELECT * FROM runs WHERE run_id IN (SELECT q.run_id %s AND %s)"
                             % (REPLIES, condition), parameters))
    measures = []
    for name, better, _ in stats.METRICS:
        a, b = ([row[name] for row in side if row[name] is not None] for side in sides)
        if a or b:
            measures.append({
                "name": name, "better": better, "a": stats.percentile(a, 0.5), "b": stats.percentile(b, 0.5),
                # None: too few to tell a difference from chance.
                "clear": stats.clearly_apart(a, b) if min(len(a), len(b)) >= SETUP_LEAST else None})
    return {
        "a": side_facts(sides[0]), "b": side_facts(sides[1]), "measures": measures,
        "together": together(*([row["day"] for row in side] for side in sides)),
        "settings": stats.differing(*settings) if all(settings) else []}


def side_facts(side):
    """How many replies, when, and how their speeds spread: the 10th, 25th,
    50th, 75th and 90th of a hundred."""
    speeds = [row["decode_tok_s"] for row in side]
    times = [row["ts_ms"] for row in side if row["ts_ms"] is not None]
    return {"replies": len(side), "first_ms": min(times, default=None), "last_ms": max(times, default=None),
            "speeds": [stats.percentile(speeds, share) for share in (0.1, 0.25, 0.5, 0.75, 0.9)] if speeds else None}


def together(a, b):
    """On how many days both sides ran, and the share of each side's replies
    from those days. What changed from day to day, Stowaway itself among it,
    counts against a side that ran on other days. None where a side is empty."""
    both = set(a) & set(b)
    return {"days": len(both), "a": sum(day in both for day in a) / len(a),
            "b": sum(day in both for day in b) / len(b)} if a and b else None


def explore(connection, options):
    where, parameters = "q.model_id = ?", [options.model]
    if options.prompt:
        where += " AND " + PROMPTS[options.prompt]
    replies = rows(connection, """
        SELECT q.run_id, q.decode_tok_s, q.standin_rate, q.thermal_start AS level, date(q.time) AS day,
               (q.demand_read_bytes + ifnull(q.prefetch_read_bytes, 0)) * 1.0 / q.completion_tokens
                   AS read_bytes_per_token,
               r.hotrod, r.hotrod_budget, r.expert_slots
        %s AND %s""" % (REPLIES, where), parameters)
    waited = rows(connection, """
        SELECT q.ttft_ms, q.prompt_tokens, q.prefill_tokens FROM requests q
        WHERE q.status = 'completed' AND q.ttft_ms IS NOT NULL AND q.prompt_tokens IS NOT NULL
          AND q.prefill_tokens IS NOT NULL AND %s""" % where, parameters)
    return {"setups": tradeoff(options.model, replies), "heat": by_heat(replies),
            "waits": {"prompt": waits(waited, "prompt_tokens", PROMPT_ENDS),
                      "read": waits(waited, "prefill_tokens", READ_ENDS)}}


def grouped(found, *names):
    groups = {}
    for row in found:
        groups.setdefault(tuple(row[name] for name in names), []).append(row)
    return groups


def middle(found, name):
    return stats.percentile([row[name] for row in found if row[name] is not None], 0.5)


def tradeoff(model, replies):
    """What each setup's middle reply gains in speed, and gives up in stand-ins."""
    off_days = {row["day"] for row in replies if row["hotrod"] == 0}
    found = []
    for (hotrod, budget, slots), mine in grouped(replies, "hotrod", "hotrod_budget", "expert_slots").items():
        if len(mine) < SETUP_LEAST:
            continue
        speeds = [row["decode_tok_s"] for row in mine]
        found.append({
            "id": setup_id("set", model, hotrod, budget, slots), "model_id": model, "hotrod": hotrod,
            "hotrod_budget": budget, "expert_slots": slots, "replies": len(mine),
            "decode_tok_s": stats.percentile(speeds, 0.5),
            "quarters": [stats.percentile(speeds, 0.25), stats.percentile(speeds, 0.75)],
            "standin_rate": middle(mine, "standin_rate"),
            "read_bytes_per_token": middle(mine, "read_bytes_per_token"),
            # The share of its replies from days HotRod off ran too; None without any such day to go by.
            "beside_off": sum(row["day"] in off_days for row in mine) / len(mine) if off_days else None})
    return sorted(found, key=lambda one: (one["hotrod"] != 0, one["hotrod_budget"] or 0, one["expert_slots"] or 0))


def by_heat(replies):
    """Writing speed by how hot the Mac was when the reply began: of all replies
    together, and of each HotRod setting alone. A Mac runs hotter with HotRod,
    so together they show HotRod's speed as if it were the heat's."""
    known = [row for row in replies if row["level"] in HEAT]
    levels = [level for level in HEAT if sum(row["level"] == level for row in known) >= HEAT_LEAST]

    def speeds(found):
        mine = {level: [row["decode_tok_s"] for row in found if row["level"] == level] for level in levels}
        return [{"level": level, "replies": len(of), "decode_tok_s":
                 stats.percentile(of, 0.5) if len(of) >= HEAT_LEAST else None} for level, of in mine.items()]

    settings = sorted(grouped(known, "hotrod", "hotrod_budget").items(),
                      key=lambda one: (one[0][0] != 0, one[0][1] or 0))
    return {
        "levels": [dict(one, off=sum(row["hotrod"] == 0 for row in known if row["level"] == one["level"])
                        / one["replies"]) for one in speeds(known)],
        "settings": [{"hotrod": hotrod, "hotrod_budget": budget, "levels": speeds(mine)}
                     for (hotrod, budget), mine in settings],
        "together": difference(known, levels, ()),
        "held": difference(known, levels, ("hotrod", "hotrod_budget"))}


def difference(replies, levels, held):
    """How much faster the middle reply is at the hottest level than at the
    coolest, between replies alike in what is `held`, as a share; and the range
    19 of 20 redraws fall in. Whole runs are redrawn: replies of one run are
    alike, so each says less than a reply of its own would."""
    if len(levels) < 2:
        return None
    ends = levels[0], levels[-1]
    cells = {}
    for row in replies:
        if row["level"] in ends:
            alike = tuple(row[name] for name in held)
            cells.setdefault(alike, ({}, {}))[ends.index(row["level"])].setdefault(
                row["run_id"], []).append(row["decode_tok_s"])
    cells = [pair for pair in cells.values() if min(sum(map(len, end.values())) for end in pair) >= HEAT_LEAST]
    if not cells:
        return None

    def change(drawn):
        total = weights = 0
        for pair in cells:
            cool, hot = ([speed for run in drawn for speed in end.get(run, ())] for end in pair)
            if cool and hot:
                weight = len(cool) * len(hot) / (len(cool) + len(hot))
                total += weight * math.log(stats.percentile(hot, 0.5) / stats.percentile(cool, 0.5))
                weights += weight
        return math.exp(total / weights) - 1 if weights else None

    runs = sorted({run for pair in cells for end in pair for run in end}, key=str)
    # The same records give the same answer.
    draw = random.Random(0)
    drawn = sorted(one for one in (change(draw.choices(runs, k=len(runs))) for _ in range(REDRAWS)) if one is not None)
    return {"change": change(runs), "low": stats.percentile(drawn, 0.025), "high": stats.percentile(drawn, 0.975),
            "replies": sum(len(speeds) for pair in cells for end in pair for speeds in end.values())}


def waits(replies, name, ends):
    """The wait for the first token, in groups by a number of tokens."""
    waited = sum(row["ttft_ms"] for row in replies)
    found, start = [], 0
    for end in ends:
        mine = [row["ttft_ms"] for row in replies if row[name] >= start and (end is None or row[name] < end)]
        if mine:
            found.append({
                "from": start, "to": end, "replies": len(mine), "p50_ms": stats.percentile(mine, 0.5),
                "p95_ms": stats.percentile(mine, 0.95) if len(mine) >= P95_LEAST else None,
                "p99_ms": stats.percentile(mine, 0.99) if len(mine) >= P99_LEAST else None,
                "of_replies": len(mine) / len(replies), "of_waiting": sum(mine) / waited if waited else 0})
        start = end
    return found


def limit(text):
    value = int(text)
    if not 1 <= value <= MOST_ROWS:
        raise argparse.ArgumentTypeError("from 1 to %d" % MOST_ROWS)
    return value


def parse(argv):
    parser = argparse.ArgumentParser(prog="stowaway_history.py", description=__doc__.split("\n\n")[0])
    parser.add_argument("--dir", help="the records folder (default %s)" % stats.DEFAULT_DIR)
    commands = parser.add_subparsers(dest="command", required=True)
    several = commands.add_parser("requests")
    several.add_argument("--limit", type=limit, default=100)
    several.add_argument("--model")
    several.add_argument("--status", choices=STATUSES)
    several.add_argument("--setup")
    several.add_argument("--before", type=cursor, help="the `next` of the page before")
    several.add_argument("--from_ts", type=float)
    several.add_argument("--to_ts", type=float)
    several.add_argument("--run_id")
    several.add_argument("--server_id")
    several.add_argument("--hotrod_budget")
    several.add_argument("--cache_tier", choices=CACHE_TIERS)
    several.add_argument("--git_sha")
    several.add_argument("--workspace")
    several.add_argument("--q")
    several.add_argument("--sort_by", choices=tuple(SORT_COLUMNS), default="ts_ms")
    several.add_argument("--sort_dir", choices=SORT_DIRS, default="desc")
    several.set_defaults(action=requests)
    single = commands.add_parser("request")
    single.add_argument("--id", required=True)
    single.set_defaults(action=request)
    commands.add_parser("setups").set_defaults(action=setups)
    over_time = commands.add_parser("trends")
    over_time.add_argument("--model", required=True)
    over_time.add_argument("--setup")
    over_time.add_argument("--days", type=int, default=0, help="how far back from the newest reply (default all)")
    over_time.set_defaults(action=trends)
    pair = commands.add_parser("compare")
    pair.add_argument("--a", required=True, help="a setup's id")
    pair.add_argument("--b", required=True)
    pair.set_defaults(action=compare)
    open_ended = commands.add_parser("explore")
    open_ended.add_argument("--model", required=True)
    open_ended.set_defaults(action=explore)
    for command in (over_time, pair, open_ended):
        command.add_argument("--prompt", choices=PROMPTS)
    options = parser.parse_args(argv)
    place = options.dir or os.environ.get("TINYTITAN_TELEMETRY_RECORDS")
    options.dir = os.path.expanduser(place if place and place not in ("off", "0") else stats.DEFAULT_DIR)
    return options


def main(argv=None):
    options = parse(argv)
    try:
        with contextlib.closing(stats.open_database(options.dir)) as connection:
            answer, status = options.action(connection, options), 0
    except stats.StatsError as error:
        answer, status = {"error": str(error)}, 1
    print(json.dumps(answer, separators=(",", ":")))
    return status


if __name__ == "__main__":
    sys.exit(main())
