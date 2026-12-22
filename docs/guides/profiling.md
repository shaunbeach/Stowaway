# Profiling a model, and asking it why

Stowaway records every run and request on your Mac: settings, timings and counters,
never a prompt or a reply. There is nothing to switch on. Use the model as you
normally would, then look at what it did.

| To | Use |
| --- | --- |
| Watch it now, or look back at one reply | [the app](app.md): `stowaway-app` |
| Ask a question about many replies | `stowaway-stats` |
| Have the model look for its own bottleneck | `stowaway-stats`, called by the model |

## The commands

`tools/install_optimized.sh` writes `stowaway-stats` to `~/.local/bin`.
`python3 tools/stowaway_stats.py` is the same program.

```bash
stowaway-stats recent                      # the last 10 requests
stowaway-stats recent --model qwen4 --limit 20
stowaway-stats regressions                 # what got slower in the last week
stowaway-stats regressions --days 3 --min-requests 10
stowaway-stats hotrod-summary              # speed and stand-ins at each HotRod budget
stowaway-stats compare 1a2b3c4 5d6e7f8     # two commits, runs or models
stowaway-stats schema                      # tables, columns, units, example queries
stowaway-stats sql "SELECT ..."            # any read-only SQLite query
```

| Command | Options | What it does |
| --- | --- | --- |
| `recent` | `--limit` (10), `--model` | newest first |
| `compare A B` | | medians of both sides, and the settings that differ. A side is a commit, a run id or a model id, or how one starts |
| `regressions` | `--days` (7), `--threshold` (10), `--min-requests` (20), `--limit` (20) | the newest days against the 30 before. Only like is compared with like: the same model, HotRod budget, slots and prompt size. Listed when worse by the threshold in percent, and by more than chance explains |
| `hotrod-summary` | `--limit` (30), `--model` | medians for each model, budget and slot count with five replies or more |
| `schema` | | every table and column, with its unit |
| `sql QUERY` | `--limit` (50, at most 1,000) | one `SELECT`. `median(x)`, `p95(x)` and `p99(x)` are added |

Every command takes `--json` and `--dir <folder>`. The folder is otherwise
`TINYTITAN_TELEMETRY_RECORDS`, or `~/.tinytitan/telemetry`.

It is safe to hand to a model. The database is opened for reading only and nothing
but `SELECT` is let through, a query is stopped after 20 seconds, and an answer ends
at about 5,000 tokens. The records themselves are never changed: they are copied into
a small SQLite file beside them, `.stats.sqlite`, which can be deleted at any time.
Where that file cannot be written, as in a client's sandbox, it is built in memory.

## Asking the model

The model needs a client that can run a command. Any will do; the launcher can start
one against the server:

```bash
stowaway --client claude --mode full
```

`--mode full` matters: `fast` takes the client's tools away. Then ask, for example:

> Run `stowaway-stats schema`, then use `stowaway-stats` to find what limited the
> speed of my last 20 replies: SSD misses, prompt re-reading, heat, or memory
> pressure. Quote the figures you used, and suggest one setting to try.

> Compare my replies with HotRod on and off using `stowaway-stats hotrod-summary`.
> What do I gain, and what do I give up?

> Which three layers miss the expert cache most? Use the `layers` table.

The figures are measured. The diagnosis is the model's opinion of them, and a small
model can misread a table: ask for the numbers, and check one with the commands
above. Looking also uses the model, so the questions themselves become the newest
requests in the records.

## What to look for

| Seen | Usually means | Try |
| --- | --- | --- |
| high `miss_rate`, many `demand_read_bytes` | experts are read from the SSD while writing | a larger [`--ram`](memory-targets.md), or [`--hotrod`](hotrod.md) |
| long `ttft_ms`, `prefill_tokens` near `prompt_tokens` | the conversation was read again instead of resumed | keep the thinking level the same through a conversation; look for a client that edits earlier messages |
| `load_ms` in the first request after a pause | the idle model had been unloaded | `--idle 0` keeps it loaded, or a longer `--idle` |
| `queue_ms` | another request was running | one client at a time |
| `thermal_worst` is `moderate` or `heavy` | the Mac slowed itself down | a pause, or better cooling; do not compare with cool runs |
| `pressure` is `warning` or `critical`, `swap_used_bytes` grows | too little memory for everything open | a smaller `--ram`, or fewer other programs |
| `reasoning_tokens` near `completion_tokens` | most of the wait was thinking | `--thinking off`, or a [thinking budget](reasoning-budget.md) |

Queries that answer some of these:

```bash
# Does a cache miss cost speed here? Replies by how often they missed.
stowaway-stats sql "SELECT round(miss_rate, 2) AS miss, count(*) AS n,
  round(median(decode_tok_s), 1) AS tok_s FROM requests
  WHERE status = 'completed' AND completion_tokens >= 32 GROUP BY 1 ORDER BY 1"

# The longest waits: was the prompt read again?
stowaway-stats sql "SELECT time, ttft_ms, prompt_tokens, cached_tokens, prefill_tokens
  FROM requests ORDER BY ttft_ms DESC" --limit 10

# Heat
stowaway-stats sql "SELECT thermal_worst, count(*) AS n, round(median(decode_tok_s), 1) AS tok_s
  FROM requests WHERE completion_tokens >= 32 GROUP BY 1"

# The layers that miss most
stowaway-stats sql "SELECT layer, sum(misses) AS misses, sum(demand_read_bytes) / 1048576 AS mib
  FROM layers GROUP BY layer ORDER BY misses DESC" --limit 10
```

## Reading the figures fairly

- Compare like with like. Prompt length alone changes both speeds.
- Leave out short replies: speed over fewer than 32 tokens says little. `compare`,
  `regressions` and `hotrod-summary` do so by themselves.
- `NULL` means it was not measured, never zero.
- This is daily use, not an experiment. To prove that a change is faster, run both
  versions in turn with cool-downs: see [Measuring](../../AGENTS.md#measuring).

What each column means is in [telemetry-records](../reference/telemetry-records.md).
