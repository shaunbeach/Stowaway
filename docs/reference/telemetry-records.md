# Telemetry records

The server keeps a record of each run and each request, so that a question such as
"did that commit make replies slower?" can be answered later. They are JSON lines
in `~/.tinytitan/telemetry`, readable by the owner only. **No record holds prompt or
reply text**: they carry sizes, times, counts, settings and names from fixed sets.
Nothing is sent anywhere.

`stowaway-stats` answers questions about them ([profiling](../guides/profiling.md)), and
[the app](../guides/app.md) shows them.
[How the telemetry fits together](telemetry-pipeline.md) has the whole picture.

## The files

| File in `~/.tinytitan/telemetry` | Holds | Written by |
| --- | --- | --- |
| `server.jsonl`, `server-<time>.jsonl` | `run` and `request` | every server |
| `samples.jsonl`, `samples-<time>.jsonl` | `sample` | the app, or [Stowaway Monitor](#old-logs) |
| `backfill.jsonl` | all three, from [old logs](#old-logs) | `tools/backfill_telemetry.py` |
| `.stats.sqlite` | a copy of the above for queries, rebuilt when missing | `stowaway-stats` and the app |

`server.jsonl` is renamed at a quarter of the cap or 32 MiB, whichever is less, and the
oldest are deleted to stay under the cap. Several servers can write to one folder. A
write that fails is reported once in the server's log and does not disturb the reply.
`samples.jsonl` is renamed at 32 MiB and kept under 256 MiB; only one program writes it
at a time.

## Turning it off, moving it, capping it

| Setting | Meaning |
| --- | --- |
| `TINYTITAN_TELEMETRY_RECORDS=off` | write none |
| `TINYTITAN_TELEMETRY_RECORDS=<folder>` | keep them there. The server, the app and `stowaway-stats` all read it |

```bash
TINYTITAN_TELEMETRY_RECORDS=off stowaway
```

`TinyTitanServer` also has these as flags, which beat the variable. The `stowaway`
launcher does not take them:

| Flag | Meaning |
| --- | --- |
| `--telemetry-records <folder\|off>` | the same as the variable |
| `--telemetry-records-mib <MiB>` | the cap for the server's files, 8 to 65536, 256 by default |

The app's samples have their own switch: **Stowaway > Record Memory and Temperature**.

## The format

One JSON object a line. **Sizes are bytes, times milliseconds, rates 0 to 1, and `null`
means "not measured"**, never zero. A field that is missing means the same as `null`.

| In every record | Meaning |
| --- | --- |
| `record` | `run`, `request` or `sample` |
| `schema_version` | 1 |
| `source` | `server`, `app`, `monitor` or `monitor-csv` |
| `backfilled` | true if rebuilt from an old log |
| `ts_ms` | when it was written, in milliseconds since 1970 |
| `run_id` | joins the three. `/metrics` has the current one as `server.run_id` |

A shortened example of each:

```json
{"record":"run","run_id":"6f…","model_id":"qwen4-35b-a3b-ud-q4_k_m_4-Bit","git_sha":"1a2b3c4d…","hotrod":true,"hotrod_budget":0.04,"expert_slots":88,"ram_target_bytes":12025908428}
{"record":"request","run_id":"6f…","request_id":"chatcmpl-…","status":"completed","prompt_tokens":9000,"cached_tokens":8000,"completion_tokens":400,"ttft_ms":5200,"decode_tok_s":14.5,"experts":{"exact_hit_rate":0.81,"standin_rate":0.14,"miss_rate":0.05}}
{"record":"sample","run_id":"6f…","port":8081,"running":1,"live_tok_s":14.4,"footprint_bytes":11500000000,"gpu_temp_c":88.1,"thermal_level":"nominal"}
```

### `run`

One for each server start with a loaded model, repeated in every file that has one of
its requests. Unloading an idle model and loading it again with the same settings goes
on with the run.

| Field | Meaning |
| --- | --- |
| `git_sha`, `git_dirty` | the commit it was built from, and whether the sources or the package manifest had been edited. Null in a build without git |
| `app_version`, `upstream_base` | Stowaway's version, and the TinyTitan release it is from |
| `built_ts_ms`, `build_uuid` | when it was linked, and the linker's id: two builds of one commit differ in it |
| `server_id`, `server_started_ts_ms`, `port` | the server process |
| `flags`, `env` | the server's flags and `TINYTITAN_*` settings. The home folder is written `~`, wording such as `--reasoning-budget-message` as its length, and anything named like a secret as `<hidden>` |
| `model_id`, `model_family`, `architecture` | the model |
| `manifest_sha256`, `source_snapshot_hash` | SHA-256 of its `manifest.json`, as in the model history, and what it was converted from |
| `quant`, `expert_formats` | how the routed experts are stored: summed up, and per layer |
| `num_layers`, `layer_types`, `num_experts`, `active_experts` | its shape |
| `expert_slots`, `base_expert_slots`, `slot_layout`, `slots_per_layer`, `elastic_slots` | the expert cache: the most slots any layer has, the uniform base before layout redistribution, the active layout (`uniform`, `early-heavy`, `qwen4-sensitivity`, `inkling2-sensitivity`, `custom`), each layer's count, and whether they shrink as the conversation grows |
| `hotrod`, `hotrod_budget`, `hotrod_min_rank` | [HotRod](../guides/hotrod.md); budget and min rank are null when it is off |
| `hotrod_knapsack`, `hotrod_regret_promote`, `hotrod_ghost_lfu`, `hotrod_prefill_seed`, `hotrod_prefetch_gate_threshold`, `hotrod_byte_scale` | active HotRod and expert-cache overhaul levers |
| `ram_target_bytes`, `max_context`, `kv_bits`, `prompt_cache_mode`, `sequences` | what the load came to, after every default. `sequences` is how many requests can run at once |
| `thinking`, `reasoning_effort` | the server's default; a request can ask for another |
| `macos_version`, `macos_build`, `hardware_model`, `chip`, `ram_bytes`, `wired_limit_bytes` | the Mac |

### `request`

One for each generation, finished, failed or cancelled.

| Field | Meaning |
| --- | --- |
| `request_id`, `endpoint`, `model_id`, `streaming`, `started_ts_ms` | the request. The id is the one in the response |
| `workspace`, `client` | `X-TinyTitan-Workspace` header and sanitized client tag (`X-TinyTitan-Client` or `User-Agent` product name), when sent |
| `status` | `completed`, `failed` or `cancelled` |
| `finish_reason`, `error_phase`, `error_code`, `http_status` | how it ended. An error's message is left out, since it can quote the request |
| `prompt_tokens`, `cached_tokens`, `prefill_tokens` | all of the prompt, what a cached state covered, and what was read |
| `completion_tokens`, `reasoning_tokens`, `tool_calls` | what was written |
| `cache_tier` | where the cached state came from: `live`, `ram`, `disk` or `none` |
| `queue_ms`, `load_ms`, `prepare_ms`, `cache_lookup_ms`, `vision_ms`, `prefill_ms`, `decode_ms`, `total_ms` | as in [`timings`](server-api.md#timings-and-metrics) |
| `ttft_ms`, `first_content_ms` | from arrival to the first token, and to the first one after any thinking |
| `prefill_tok_s`, `decode_tok_s` | reading and writing speed |
| `draft_tokens`, `draft_accepted_tokens` | speculative drafts, when a draft model ran |
| `itl` | the gaps between tokens; see below |
| `experts`, `ssd`, `layers` | the expert cache and the SSD; see below |
| `stages_ms` | where the engine's time went. The stages overlap: do not add them up |
| `memory` | the process and swap at the end: `footprint_bytes`, `kv_bytes`, `expert_cache_bytes`, `swap_used_bytes`, `pressure` |
| `host` | `thermal_start`, `thermal_worst`, `thermal_ms` (time at each level), `power_source_start`, `power_source_end` (`ac` or `battery`), `low_power_mode` |
| `shared_engine` | another request ran at the same time (`--concurrency` above 1), so the engine's counts hold parts of both |

`itl` has `count`, `p50_ms`, `p95_ms`, `p99_ms`, `max_ms`, `stalls` (gaps of
`stall_threshold_ms`, 500, or more), and a histogram: `bucket_counts` with the fixed
`bucket_edges_ms`, which can be added up over requests.

`experts`:

| Field | Meaning |
| --- | --- |
| `exact_hits`, `hotrod_standins`, `misses` | they add up to all lookups, reading the prompt included |
| `exact_hit_rate`, `standin_rate`, `miss_rate` | their shares |
| `decode_lookups` | the lookups of writing alone |
| `evictions`, `reloads` | experts pushed out, and those read again after it |
| `prefetch_issued`, `prefetch_used` | experts read ahead, and how many of them were wanted |
| `usage_entropy_bits` | how widely the router spread its choices while writing, the mean over layers: 0 when one expert is always chosen, 8 when 256 are chosen equally |
| `churn` | the share of a token's experts that the token before did not use |

`ssd`:

| Field | Meaning |
| --- | --- |
| `demand_read_bytes` | a step was waiting for these: misses and prefill staging. Reading a long prompt, staging also fetches experts no step then uses, so the bytes can be more than the misses account for |
| `prefetch_read_bytes` | read ahead |
| `load_batches`, `load_total_ms`, `load_p50_ms`, `load_p95_ms`, `load_p99_ms` | cache misses only. The percentiles are upper bounds within a factor of two |
| `load_exposed_ms` | the load time nothing else hid. Needs `TINYTITAN_RUNNER_STATS=1` |

`layers` has arrays with a value for each layer: `exact_hits`, `hotrod_standins`,
`misses`, `demand_read_bytes`, `prefetch_read_bytes`, `active_slots`,
`distinct_experts`, `usage_entropy_bits` and `churn`.

### `sample`

One for each server every five seconds, while [the app](../guides/app.md) is open.

| Field | Meaning |
| --- | --- |
| `port`, `model_id`, `running`, `queued`, `live_tok_s` | the server, and what it was doing |
| `footprint_bytes`, `target_bytes` | the process, and its `--ram` target |
| `weights_bytes`, `expert_cache_bytes`, `kv_bytes`, `prompt_cache_bytes`, `vision_bytes`, `other_bytes` | what that memory is for |
| `mac_used_bytes`, `mac_available_bytes`, `swap_used_bytes` | all programs together |
| `pressure`, `pressure_percent` | `normal`, `warning` or `critical`; and 0 to 100 |
| `cpu_temp_c`, `gpu_temp_c`, `cpu_power_w`, `gpu_power_w` | from `macmon`; missing without it |
| `thermal_level` | macOS's thermal pressure: `nominal`, `moderate`, `heavy`, `trapping` or `sleeping` |

## What the figures leave out

The entropy and churn are the router's own choice, before HotRod replaces any of it.
They are null with `--concurrency` above 1. A request turned away before it reached a
model has nulls for everything measured. A body that is no valid request and a
successful [compaction](server-api.md#compaction-post-v1responsescompact) are not
recorded.

Which expert each token chose in each layer is far more data, and is only written
when asked for: `TINYTITAN_ROUTE_TRACE=<file>`.

## Old logs

`tools/backfill_telemetry.py` turns a server log, the CSV files of Stowaway Monitor, or both into
`backfill.jsonl`, marked `"backfilled": true`. It can be run again at any time and gives
the same file.

**Stowaway Monitor** was a separate program that recorded the server's memory and the
Mac's temperature before `Stowaway.app` did. It is not part of this repository and nothing here
needs it; without its files, leave `--monitor` out.

```bash
tools/backfill_telemetry.py --log <server log> --dry-run      # only count
tools/backfill_telemetry.py --log <server log> --monitor <its logs folder>
```

What to know about those rows:

- The commit, the manifest and anything per layer were never logged, and are null.
- `hotrod` is null where neither a flag nor a request's stand-ins showed it.
- `demand_read_bytes` leaves out prefill staging, which the old figure did not count.
- `decode_ms` and `prefill_ms` are worked out from the logged count and rate.
- Lines another writer cut into are skipped and listed in `backfill-skipped.log`.
