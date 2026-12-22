#!/usr/bin/env python3
"""The recorded requests, as JSON for the Stowaway app's Requests page.

    stowaway_history.py requests [--limit N] [--model ID] [--status S] [--before CURSOR]
    stowaway_history.py request --id REQUEST_ID

Prints one JSON object. It reads through stowaway_stats.py, so on the same
read-only database; that program's own output is cut to suit a small context,
which a page has no need of. `ui/src/history.ts` describes the answers.
"""

import argparse
import contextlib
import json
import os
import sys

import stowaway_stats as stats

MOST_ROWS = 500
STATUSES = ("completed", "cancelled", "failed")
LISTED = ("request_id", "ts_ms", "model_id", "status", "finish_reason", "backfilled", "prompt_tokens",
          "cached_tokens", "completion_tokens", "ttft_ms", "total_ms", "decode_tok_s", "exact_hit_rate",
          "standin_rate", "miss_rate", "thermal_worst")
# How many like replies the usual speed is taken from, and the fewest that make one.
USUAL_FROM, USUAL_LEAST = 200, 10
# Samples come every five seconds: this far off one still tells of a short request.
SAMPLE_MS = 2500


def rows(connection, sql, parameters=()):
    return stats.query(connection, sql, parameters)[0]


def cursor(text):
    """The last row a page has: its time and id. Times can be shared."""
    time, _, name = text.partition("~")
    return float(time), name


def requests(connection, options):
    where, parameters = ["ts_ms IS NOT NULL"], []
    if options.model:
        where.append("model_id = ?")
        parameters.append(options.model)
    if options.status:
        where.append("status = ?")
        parameters.append(options.status)
    total = rows(connection, "SELECT count(*) AS n FROM requests WHERE " + " AND ".join(where), parameters)[0]["n"]
    if options.before:
        time, name = options.before
        where.append("(ts_ms < ? OR (ts_ms = ? AND request_id < ?))")
        parameters += [time, time, name]
    found = rows(connection, "SELECT %s FROM requests WHERE %s ORDER BY ts_ms DESC, request_id DESC LIMIT ?"
                 % (", ".join(LISTED), " AND ".join(where)), parameters + [options.limit + 1])
    shown = found[:options.limit]
    last = shown[-1] if len(found) > options.limit else None
    return {
        "requests": shown, "total": total,
        "next": last and "%r~%s" % (last["ts_ms"], last["request_id"]),
        "models": rows(connection, "SELECT model_id, count(*) AS requests FROM requests "
                                   "WHERE model_id IS NOT NULL GROUP BY model_id ORDER BY max(ts_ms) DESC"),
    }


def request(connection, options):
    found = rows(connection, "SELECT * FROM requests WHERE request_id = ? LIMIT 1", [options.id])
    if not found:
        raise stats.StatsError("no request has the id %s" % options.id)
    one = found[0]
    one["stages_ms"] = json.loads(one["stages_ms"]) if one["stages_ms"] else None
    run = rows(connection, "SELECT * FROM runs WHERE run_id = ? LIMIT 1", [one["run_id"]])
    layers = rows(connection, "SELECT * FROM layers WHERE request_id = ? ORDER BY layer", [options.id])
    return {"request": one, "run": run[0] if run else None, "layers": layers, "heat": heat(connection, one),
            "usual": usual(connection, one, run[0] if run else {})}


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
    several.add_argument("--before", type=cursor, help="the `next` of the page before")
    several.set_defaults(action=requests)
    single = commands.add_parser("request")
    single.add_argument("--id", required=True)
    single.set_defaults(action=request)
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
