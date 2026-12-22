# Telemetry records

The server keeps a record of each run and each request, so that a question such as
"did that commit make replies slower?" can be answered later. They are JSON lines
in `~/.tinytitan/telemetry`, readable by the owner only. **No record holds prompt or
reply text**: they carry sizes, times, counts, settings and names from fixed sets.
Nothing is sent anywhere.

```bash
stowaway-stats schema                      # tables, columns, units, example queries
stowaway-stats recent                      # the last requests
stowaway-stats compare 1a2b3c4 5d6e7f8     # two commits, runs or models
stowaway-stats regressions                 # what got slower in the last week
stowaway-stats hotrod-summary              # speed and stand-ins at each budget
stowaway-stats sql "SELECT ..."            # read-only, 50 rows unless --limit says more
```

SQLite opens the database for queries read-only (`mode=ro`, with `query_only` on),
and only `SELECT` is let through: no `ATTACH`, `PRAGMA` or write. A damaged line in
a record file is passed over and costs no other line.

`tools/install_optimized.sh` writes that command; `tools/stowaway_stats.py` is the
same program. It is made for a local model to call: short Markdown tables, `--json`
for data, an answer never longer than about 5,000 tokens, and no way to change a
record.

## Turning it off, moving it, capping it

| Flag | Environment | Meaning |
| --- | --- | --- |
| `--telemetry-records off` | `TINYTITAN_TELEMETRY_RECORDS=off` | write none |
| `--telemetry-records <dir>` | `TINYTITAN_TELEMETRY_RECORDS=<dir>` | write them there; `stowaway-stats` reads the variable too |
| `--telemetry-records-mib <MiB>` | | the cap, 256 by default |

A flag beats the variable. `server.jsonl` is renamed to `server-<time>.jsonl` at a
quarter of the cap or 32 MiB, whichever is less, and the oldest are deleted to stay
under the cap. Several servers can write to one folder. A write that fails is
reported once in the server's log and does not disturb the reply.

## The format

One JSON object a line, with `record`, `schema_version` (1), `source`, `backfilled`,
`ts_ms` and `run_id`. **Sizes are bytes, times milliseconds, rates 0 to 1, and `null`
means "not measured"**, never zero. A field that is missing means the same as `null`.

| `record` | Written by | One for |
| --- | --- | --- |
| `run` | the server | each server start with a loaded model; repeated in every file that has one of its requests |
| `request` | the server | each generation, finished, failed or cancelled |
| `sample` | [the app](../guides/app.md) (or Stowaway Monitor), `samples.jsonl` | each server every 5 s while the app is open |

`run_id` joins them. Unloading an idle model and loading it again with the same
settings goes on with the run. `/metrics` has the current one as `server.run_id`.

### `run`

| Field | Meaning |
| --- | --- |
| `git_sha`, `git_dirty` | the commit it was built from, and whether the sources or the package manifest had been edited. Null in a build without git |
| `built_ts_ms`, `build_uuid` | when it was linked, and the linker's id: two builds of one commit differ in it |
| `manifest_sha256` | SHA-256 of the model's `manifest.json`, as in the model history |
| `quant`, `expert_formats` | how the routed experts are stored: summed up, and per layer |
| `flags`, `env` | the server's flags and `TINYTITAN_*` settings. The home folder is written `~`, wording such as `--reasoning-budget-message` as its length, and anything named like a secret as `<hidden>` |
| `expert_slots`, `slots_per_layer`, `hotrod_budget`, `ram_target_bytes`, `max_context`, `kv_bits` | what the load came to, after every default |
| `macos_version`, `macos_build`, `hardware_model`, `chip`, `ram_bytes` | the Mac |

### `request`

| Field | Meaning |
| --- | --- |
| `status` | `completed`, `failed` or `cancelled`; then `finish_reason`, or `error_phase`, `error_code` and `http_status`. An error's message is left out, since it can quote the request |
| `prompt_tokens`, `cached_tokens`, `prefill_tokens` | all of the prompt, what a cached state covered, and what was read |
| `queue_ms` … `total_ms` | as in [`timings`](server-api.md#timings-and-metrics); `ttft_ms` runs from arrival |
| `itl` | gaps between tokens: exact percentiles, `max_ms`, `stalls` (500 ms or more) and a histogram with fixed edges, which can be added up over requests |
| `experts` | `exact_hits`, `hotrod_standins` and `misses` add up to all lookups, reading the prompt included; the three rates are their shares. `decode_lookups` counts those of writing alone. `reloads` are experts read again after an eviction. `prefetch_used` of `prefetch_issued` were wanted |
| `experts.usage_entropy_bits` | how widely the router spread its choices while writing, the mean over layers: 0 when one expert is always chosen, 8 when 256 are chosen equally |
| `experts.churn` | the share of a token's experts that the token before did not use |
| `ssd` | `demand_read_bytes` (a step was waiting: misses and prefill staging) apart from `prefetch_read_bytes` (read ahead). Reading a long prompt, staging also fetches experts no step then uses, so the bytes can be more than the misses account for. The `load_` figures are of cache misses only; the percentiles are upper bounds within a factor of two. `load_exposed_ms`, the load time nothing else hid, needs `TINYTITAN_RUNNER_STATS=1` |
| `stages_ms` | where the engine's time went. The stages overlap: do not add them up |
| `layers` | the same counts for each layer, as arrays |
| `memory`, `host` | the process and the Mac at the end; time at each thermal pressure level, power source, Low Power Mode |
| `shared_engine` | another request ran at the same time (`--concurrency` above 1), so the engine's counts hold parts of both |

### `sample`

| Field | Meaning |
| --- | --- |
| `port`, `model_id`, `running`, `queued`, `live_tok_s` | the server, and what it was doing |
| `footprint_bytes`, `target_bytes`, then `weights_bytes` … `other_bytes` | the process, its `--ram` target, and what the memory is for |
| `mac_used_bytes`, `mac_available_bytes`, `swap_used_bytes`, `pressure`, `pressure_percent` | all programs together |
| `cpu_temp_c`, `gpu_temp_c`, `cpu_power_w`, `gpu_power_w` | from `macmon`; missing without it |
| `thermal_level` | macOS's thermal pressure: `nominal`, `moderate`, `heavy`, `trapping` or `sleeping` |

`samples.jsonl` is renamed at 32 MiB, and the oldest are deleted to stay under
256 MiB. Only one program writes it at a time.

## What the figures leave out

The entropy and churn are the router's own choice, before HotRod replaces any of it.
They are null with `--concurrency` above 1. A request turned away before it reached a
model has nulls for everything measured. A body that is no valid request and a
successful [compaction](server-api.md#compaction-post-v1responsescompact) are not
recorded.

Which expert each token chose in each layer is far more data, and is only written
when asked for: `TINYTITAN_ROUTE_TRACE=<file>`.

## Old logs

`tools/backfill_telemetry.py` turns a server log and Stowaway Monitor's CSV files
from before these records into `backfill.jsonl`, marked `"backfilled": true`. It can
be run again at any time and gives the same file. What to know about those rows:

- The commit, the manifest and anything per layer were never logged, and are null.
- `hotrod` is null where neither a flag nor a request's stand-ins showed it.
- `demand_read_bytes` leaves out prefill staging, which the old figure did not count.
- `decode_ms` and `prefill_ms` are worked out from the logged count and rate.
- Lines another writer cut into are skipped and listed in `backfill-skipped.log`.
