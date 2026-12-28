# Reading Stowaway statistics

Stowaway records timing, cache, SSD, routing, and hardware counters for every
server run and request. This guide explains where those records live, what every
statistic in **Stowaway.app** and `stowaway-stats` means in plain English, and
how the numbers interact so you can diagnose slowdowns and check whether your
slot layout and HotRod settings fit your work.

For using the app window itself, see [The Stowaway app](app.md). For running
SQL queries or asking a model to inspect its own logs, see
[Profiling](profiling.md). For the raw JSON schema, see
[Telemetry records](../reference/telemetry-records.md).

## Where the data lives

All records are stored locally in `~/.tinytitan/telemetry`, readable only by
your user account. **No prompt text and no reply text are ever recorded**—only
sizes, durations, counts, settings, and names from fixed sets. Nothing leaves
your Mac.

| File in `~/.tinytitan/telemetry` | What it holds | Written by |
| --- | --- | --- |
| `server.jsonl`, `server-<time>.jsonl` | `run` and `request` records | every server |
| `samples.jsonl`, `samples-<time>.jsonl` | `sample` records (every 5 s while the app is open) | Stowaway.app (or Stowaway Monitor from old logs) |
| `backfill.jsonl` | older logs imported with `tools/backfill_telemetry.py` | backfill script |
| `.stats.sqlite` | query cache built from the `.jsonl` files above | `stowaway-stats` and the app |

Key rules about these files:

- **`.stats.sqlite` is a rebuildable cache.** It only speeds up queries. You
  can delete it at any time and the next query rebuilds it from the `.jsonl`
  files. In a read-only sandbox where it cannot be written, `stowaway-stats`
  builds it in memory instead.
- **Units and missing values:** sizes are **bytes**, times are **milliseconds**,
  rates are **0 to 1** (displayed as percentages in the app), and `null` / `–`
  means *not measured*, never zero.
- **Rotation and caps:** `server.jsonl` rotates at the lesser of 32 MiB or a
  quarter of the cap (default 256 MiB, adjustable with
  `--telemetry-records-mib`). `samples.jsonl` rotates at 32 MiB and is capped at
  256 MiB.
- **Turning it off or moving it:** set `TINYTITAN_TELEMETRY_RECORDS=off` or
  `TINYTITAN_TELEMETRY_RECORDS=<folder>`. The app's 5-second samples have their
  own toggle: **Stowaway > Record Memory and Temperature**.
- **Backfilled rows (`backfilled=1`):** records reconstructed from older server
  logs have no commit hash, no token-gap percentiles (`itl_*`), and no
  per-layer data.

## Core metrics dictionary

### Speed, latency, and engine stages

| Metric | Plain-English meaning | Formula / threshold / notes |
| --- | --- | --- |
| `decode_tok_s` | Writing speed while generating the reply. | Tokens written per second during decode. Trends, Compare, Explore, and `stowaway-stats` filter to `status = 'completed' AND completion_tokens >= 32` so short replies do not add noise. |
| `prefill_tok_s` | Reading speed while processing new prompt tokens. | Only included in Trends, Compare, and regressions when `prefill_tokens >= 512`, because very short reads mostly measure overhead. |
| `ttft_ms` | Time to first token: how long you waited from sending the request until the first token arrived (including thinking tokens). | Covers queue, load, prepare, cache lookup, vision, and prefill before decode starts. |
| `first_content_ms` | Wait until the first *answer* token after any thinking tokens. | Larger than `ttft_ms` when thinking is enabled. |
| `queue_ms`, `load_ms`, `prepare_ms`, `cache_lookup_ms`, `vision_ms`, `prefill_ms`, `decode_ms`, `total_ms` | Phase timings shown in **Requests → Where the time went**. | Wait for another request, idle model reload, prompt setup, prompt-cache lookup, image encoding, reading new prompt tokens, writing the reply, and end-to-end duration. |
| `itl_p50_ms`, `itl_p95_ms`, `itl_p99_ms`, `itl_max_ms` | Inter-token latency (ITL): gaps between consecutive tokens while writing. | `p50` is the usual gap (smoothness), `p95` is 1 in 20 slower, `p99` is 1 in 100 slower, and `max` is the single longest pause. |
| `itl_stalls` | Count of noticeable freezes during writing. | Gaps of `stall_threshold_ms` (**500 ms**) or longer. Shown in red in the Request Detail ITL histogram (`itl_bucket_edges_ms`, `itl_bucket_counts`). |
| `stages_ms` | Where the engine spent time inside the forward pass. | **Stages overlap—do not add them up.** Request Detail groups 15 inner keys (excluding the outer `layer_body` envelope) into 4 bars: **GPU compute** (`attention_encode`, `experts_encode`, `head`, `head_fused`, `embed`, `ngram_gather`), **Router & wait** (`router_wait`, `router_readback`, `cache_plan`), **SSD load** (`ssd_queue`, `ssd_load`), and **Sampling & other** (`step_setup`, `sampling`, `token_callback`, `loop_other`). |
| **Usual** speed comparison | How a single request compares with similar earlier ones. | Median `decode_tok_s` and `ttft_ms` of up to **200** earlier completed replies (`>= 32` tokens) from the same model and `hotrod_budget` with `prompt_tokens` between `0.5 ×` and `2 × + 500` tokens. Needs at least **10** matching replies; differences under **5%** display as *"About as fast as usual"*. |

### Expert cache and HotRod

| Metric | Plain-English meaning | Formula / threshold / notes |
| --- | --- | --- |
| `exact_hits` | Expert lookups served directly from RAM with the exact expert the router asked for. | Request-level count includes **both** prefill and decode lookups. |
| `hotrod_standins` | Lookups where a missing expert was replaced by a nearby resident expert ([HotRod](hotrod.md)). | Decode only (prompts are always read exactly). Higher means faster writing, slightly further from exact output. |
| `misses` | Lookups that had to wait for the expert to be read from the SSD. | Request-level count includes **both** prefill and decode lookups. |
| `exact_hit_rate`, `standin_rate`, `miss_rate` | Share of all expert lookups in each category. | `exact_hits + hotrod_standins + misses` = total lookups, so the three rates sum to **1.0**. |
| `decode_lookups` | Expert lookups during writing alone (excluding prompt reading). | Useful when checking how much of a request's work was decode. |
| `evictions`, `reloads` | Experts pushed out of RAM to make room, and experts read back from SSD after being evicted. | High `reloads` relative to `evictions` means the cache is thrashing—the active working set does not fit in the layer's slots. |
| `prefetch_issued`, `prefetch_used` | Experts read ahead speculatively, and how many of those were actually needed. | Low `prefetch_used / prefetch_issued` means wasted SSD bandwidth. |
| `demand_read_bytes` | Bytes a step had to wait for from the SSD (misses plus prefill staging). | On long prompts, prefill staging also fetches experts that no step later uses, so this can exceed what `misses` alone account for. |
| `prefetch_read_bytes` | Bytes read ahead speculatively from the SSD. | Divided by `completion_tokens` alongside `demand_read_bytes` in Explore/Compare as `read_bytes_per_token` (*SSD a token*). |
| `load_batches`, `load_total_ms`, `load_p50_ms`, `load_p95_ms`, `load_p99_ms` | Latency of SSD load batches for cache misses only. | Percentiles are upper bounds accurate within a factor of two. |
| `load_exposed_ms` | SSD load time that GPU work did not hide behind overlap. | Recorded only when the server runs with `TINYTITAN_RUNNER_STATS=1`. |
| `slot_layout` | Strategy used to distribute RAM expert slots across layers. | `uniform`, `early-heavy`, `qwen4-sensitivity`, `inkling2-sensitivity`, `custom` (`TINYTITAN_LAYER_SLOTS`), or a saved layout name from `~/.tinytitan/slot-layouts/<name>.json` loaded with `--slot-layout <name>` (created by `stowaway-layouts` / [slot_layout_tool.py](../../tools/slot_layout_tool.py)). Older records without `slot_layout` are inferred as `uniform`, `uneven`, or `unknown`. |
| `base_expert_slots`, `expert_slots`, `slots_per_layer` | How many expert slots layers get in RAM. | `base_expert_slots` is the uniform average before layout redistribution; `expert_slots` is the **maximum** slots any single layer has; `slots_per_layer` is the full array of per-layer counts. |
| `elastic_slots` | Whether expert slots shrink dynamically as KV cache grows with longer context. | When `1`, `active_slots` in `layers` can drop below `slots_per_layer[i]`. |
| HotRod levers (`runs` table) | Active HotRod and cache-management flags for a run. | `hotrod`, `hotrod_budget`, `hotrod_min_rank` (default 1), `hotrod_knapsack`, `hotrod_regret_promote`, `hotrod_ghost_lfu`, `hotrod_prefill_seed`, `hotrod_prefetch_gate_threshold`, `hotrod_byte_scale`. |

### Router behaviour

All routing metrics reflect the router's **true pre-substitution choice** during
writing, before HotRod replaces any missing expert. They are `null` when
`--concurrency` is above 1.

| Metric | Plain-English meaning | Formula / threshold / notes |
| --- | --- | --- |
| `distinct_experts` | How many unique experts a layer touched during the request. | Recorded per layer in `layers`. Useful as a raw ceiling, though it grows with reply length and counts one-off picks equally with heavily used experts. |
| `usage_entropy_bits` | How evenly the router spread its picks across experts while writing. | In bits: `0` means one expert was picked every time; `8` means 256 experts were picked equally often. The `requests` table stores the mean across layers; `layers` stores each layer's value. |
| **Effective experts** | How many experts a layer *effectively* needs in active rotation. | `2^mean(usage_entropy_bits)` across the included replies in a layer. Unlike `distinct_experts`, it discounts rare one-off picks and compares directly to a layer's slot count. |
| `churn` | How much the router's picks change from one token to the next. | Share of a token's chosen experts that the immediately previous token did **not** use (`0` = identical picks every token, `1` = completely new experts every token). |
| **Cross-job entropy SD** (`entropy_sd`) | How much a layer's routing spread shifts from reply to reply. | Sample standard deviation of a layer's `usage_entropy_bits` across replies (needs at least 2). Small SD means the layer behaves consistently across different tasks; large SD means its working-set size swings by topic. |

### Slot Layout Fit

Found in **Explore → "Does the slot layout fit the work?"**. This card checks
whether your model's per-layer RAM slot distribution matches where real jobs
actually spend their routing diversity and SSD reads.

#### Scope and controls

- **Minimum replies:** all-history views require at least **5** completed replies
  (`completion_tokens >= 32`) with per-layer records. Narrowing with the **Day**
  or **Run** picker drops the minimum to **1** reply so you can inspect a single
  session.
- **`Decode-focused` vs `All replies`:**
  - `Decode-focused` (default when available) keeps only replies with
    `prefill_tokens <= 256` and `completion_tokens >= 64`. This isolates steady
    writing so heavy prompt-reading misses do not drown out decode behaviour.
  - `All replies` includes every completed reply with `completion_tokens >= 32`.
- **Day and Run pickers:** narrow the chart and table to one calendar day or one
  server run (`run_id`). Even when narrowed, the **model-wide `uniform` baseline**
  (`uniform_cv`) stays available for comparison.
- **Layout toggle:** appears whenever history contains more than one
  `slot_layout` for the selected model.

#### Summary cards and table columns

| Metric | Plain-English meaning | Exact formula / threshold |
| --- | --- | --- |
| **Cross-job stability** (`stability_r`) | Do different replies agree on which layers have wide vs narrow routing? | Median Pearson `r` between each reply's per-layer entropy vector and the average entropy vector (needs **3+** replies with every layer present). **≥ 0.85**: *Very steady across jobs*; **0.70–0.84**: *Fairly steady across jobs*; **< 0.70**: *Varies by job*. |
| **10th-percentile reply `r`** (`stability_p10`) | Worst-typical outlier agreement across jobs. | 10th percentile of those per-reply Pearson correlations. A high `stability_r` with a low `p10` means most jobs share the same shape, with occasional unusual prompts. |
| **Cross-run `r`** (`run_stability_r`) | Does the layer routing shape hold across separate server runs? | Median pairwise Pearson `r` between the mean entropy vectors of server runs that each have **≥ 10** full-layer replies. Needs at least 2 qualifying runs. |
| **SSD spread (CV)** (`demand_cv`) | How unevenly SSD demand bytes are split across layers. | Coefficient of variation: `stdev(layer_demand_shares) / (1 / num_layers)`. **Lower is evener** (`0` = every layer reads the exact same bytes). Compared to the model's uniform baseline when available; the headline notes the % difference whenever `|change| >= 5%`. |
| **Top 5 share** (`top5_demand_share`) | Share of all SSD demand bytes consumed by the 5 busiest layers. | Sum of the 5 largest per-layer `demand_share` values. |
| **Fair share** (`1 / N`) | What each layer's SSD share would be if reads were perfectly equal. | `1 / num_layers` (shown on the `1.0× fair` dashed reference line). |
| **SSD share / `demand_ratio`** | A layer's fraction of total SSD demand bytes, and its multiple of fair share. | `demand_share = layer_demand_bytes / total_demand_bytes`; `demand_ratio = demand_share × num_layers`. `1.0×` = fair share. |
| **Working-set pressure** (`pressure`) | How tightly the layer's active routing fits inside its RAM slots. | `effective_experts / slots` (where `slots` is the layer's median `active_slots`). Above `1.0×` means the layer's effective working set exceeds its cache slots. |

#### Layer status thresholds and bar colors

| Status | Bar color | Exact rule | What it means |
| --- | --- | --- | --- |
| **Tight** | Red (`--critical`) | `demand_ratio >= 1.35` **and** `pressure >= 1.0` (or `pressure` is null) | The layer both overflows its slots and pulls well above its fair share of SSD reads. Strong candidate for extra slots. |
| **Spare** | Green (`--good`) | `pressure <= 0.78` **and** `demand_ratio <= 0.72` (or `demand_ratio` is null) | The layer comfortably fits its working set and reads well below its fair share. Strong candidate to donate slots to tight layers. |
| **Balanced** | Blue (`--one`) | Everything else | Either fits well enough or does not strongly dominate SSD traffic. |

### Explore, Compare, and Trends statistics

Across **Trends**, **Compare**, and **Explore**, speeds use **medians** of
completed replies with at least **32** completion tokens. A **day** needs at
least **3** replies, and a **setup** needs at least **10**. Prompt-size filters
group replies into **Under 8k** (`< 8192`), **8k to 32k** (`8192–32767`), and
**Over 32k** (`>= 32768`).

- **Explore → HotRod trade-off and Pareto frontier:** plots each setup's median
  `decode_tok_s` against its median `standin_rate` (hovering shows the middle
  half, 25th–75th percentile).
  - The **frontier line** connects setups that were run beside HotRod off and
    that no other setup beats with as few or fewer stand-ins.
  - **Filled vs hollow points (`beside_off`):** `beside_off` is the share of a
    setup's replies that came from calendar days on which HotRod off also ran.
    When `beside_off < 0.5`, the point is drawn **hollow**—Stowaway itself or
    the workload may have changed between those days, so do not rank hollow
    points against filled ones.
- **Explore → Heat (*"Does heat slow it down?"*):** plots median `decode_tok_s`
  by `thermal_start` (the Mac's heat level when the reply began). Each level
  needs **30** replies to appear.
  - **`All replies` vs `Hold HotRod constant`:** Macs run hotter when HotRod
    drives the GPU faster, so mixing HotRod on and off in `All replies` can
    make heat look *faster* than cool runs. **Hold HotRod constant** computes a
    weighted change within each `(hotrod, hotrod_budget)` setting separately so
    only like settings are compared.
  - **"Likely between" interval:** a 95% confidence range built from **400**
    bootstrap redraws of whole server runs (`low` = 2.5th percentile, `high` =
    97.5th percentile). Redrawing whole runs instead of individual replies
    avoids overstating certainty when replies within one run share the same
    conditions.
- **Explore → First-token waits (*"What makes the first token late?"*):**
  includes **every** completed reply, regardless of completion length.
  - **`By tokens to read`** buckets by `prefill_tokens` (`< 64`, `64–256`,
    `256–1k`, `1k–4k`, `4k–16k`, `> 16k`)—this shows what actually caused waiting.
  - **`By whole prompt`** buckets by `prompt_tokens` (`< 8k`, `8k–16k`,
    `16k–32k`, `32k–64k`, `> 64k`). A long prompt mostly served from cache is
    fast, so whole prompt length alone can be misleading.
  - In each bucket, `p50` is always shown, `p95` requires **≥ 20** replies, and
    `p99` requires **≥ 100**.
  - **Prompt cache tiers (`cache_tier`):** where the reused state came from:
    `live` (already active in GPU memory), `ram` (snapshot in RAM cache),
    `disk` (reloaded from `~/.tinytitan/prompt-cache`), or `none` (cold read).
- **Compare:** places two setups or builds side by side.
  - **"May be chance":** shown whenever the two medians differ by less than
    twice the combined standard error of the median:
    `|median(A) - median(B)| <= 2 × hypot(SE(A), SE(B))`, where
    `SE = 1.2533 × 1.4826 × MAD / sqrt(n)`. The app marks the verdict blank
    (`null`) when either side has fewer than **10** replies; the CLI
    `stowaway-stats compare` warns below **20**.
  - **Same-day warning:** appears when fewer than **50%** of either side's
    replies occurred on days the other side also ran (including 0 shared days).
  - **Prompt-size warning:** appears when the larger side's median prompt is
    more than **1.25×** the smaller side's median prompt.
- **Trends weekly regression check:** compares the newest **7 days** against the
  **30 days** before them, matching `(model_id, hotrod_budget, expert_slots,
  prompt bucket)` across `decode_tok_s`, `prefill_tok_s` (`prefill_tokens >= 512`),
  `itl_p95_ms`, and `miss_rate`. It flags a change when it is at least **10%**
  worse, has at least **20** replies on both sides, and passes the `> 2 × SE`
  test. (`stowaway-stats regressions` exposes these as `--days`, `--threshold`,
  and `--min-requests`.)

### Host and MacWatch metrics

Shown on the **Live** tab (and recorded every 5 s in `samples.jsonl` while the
app is open):

- **Process memory breakdown** (server footprint against `target_bytes` from
  `--ram` and `wired_limit_bytes` *Safe ceiling*):
  - `weights_bytes` (*Always loaded*): non-expert pinned weights and norms.
  - `expert_cache_bytes` (*Expert cache*): RAM slots holding routed experts.
  - `kv_bytes` (*Conversation*): KV cache for the active context.
  - `prompt_cache_bytes` (*Prompt cache*): in-RAM conversation snapshots.
  - `vision_bytes` + `other_bytes` (*Everything else*): vision encoder and
    scratch/runtime allocations.
- **Whole-Mac memory:** `mac_used_bytes`, `mac_available_bytes`,
  `swap_used_bytes` (plus change since the app opened or reset), and macOS
  `pressure` (`normal`, `warning`, `critical`) with `pressure_percent` (0–100).
- **Thermal level (`thermal_level` / `thermal_start` / `thermal_worst`):**
  macOS's own thermal pressure state (always available, no helper needed):

| Raw value | App label | Meaning |
| --- | --- | --- |
| `nominal` | Normal | Running at full speed |
| `moderate` | Warm | macOS may slow the chip a little |
| `heavy` | Hot | macOS is slowing the chip |
| `trapping` | Very hot | macOS is slowing the chip a lot |
| `sleeping` | Too hot | macOS is about to put the Mac to sleep |

- **Temperatures and power:** `cpu_temp_c`, `gpu_temp_c`, `cpu_power_w`, and
  `gpu_power_w`. These require [`macmon`](https://github.com/vladkens/macmon)
  (`brew install macmon`) and are omitted without it.

## How the statistics correlate and connect

The decode metrics form one causal chain. When a reply feels slow, follow it
left to right to find the actual bottleneck:

```mermaid
flowchart LR
  A["Router entropy & churn"] --> B["Effective working set (2^entropy)"]
  B --> C["Working-set pressure (eff. experts / slots)"]
  C --> D["Misses vs HotRod stand-ins"]
  D --> E["SSD demand bytes"]
  E --> F["decode_tok_s & ITL"]
```

1. **Router entropy and churn** describe the workload itself—how wide the
   model's expert choices are in each layer and how fast they rotate between
   tokens. Changing HotRod does *not* alter these because they are measured
   before substitution.
2. **Effective working set (`2^entropy`)** turns entropy into a headcount of
   experts the layer actively needs. High churn pushes this up even further for
   a fixed cache size because the same few slots must keep rotating.
3. **Working-set pressure (`effective_experts / slots`)** tells you whether the
   layer's RAM budget covers that working set. Under `1.0×` means most steady
   picks stay resident; above `1.0×` means regular misses are unavoidable.
4. **Misses vs HotRod stand-ins** reflect how the engine handles those cache
   overflows. With HotRod **off**, every overflow becomes a miss. With HotRod
   **on**, cheaper rank ≥ 1 overflows become stand-ins, keeping exact misses
   (and unavoidable SSD waits) lower.
5. **SSD demand bytes** measure the real I/O bill. Misses that trigger a batch
   read add to `demand_read_bytes` and show up in `ssd_load` / `load_exposed_ms`.
6. **`decode_tok_s` and ITL** are the outcome you feel. On an SSD-bound run,
   demand bytes dominate decode speed and push `itl_p95_ms` and `itl_stalls` up;
   once stand-ins or extra slots absorb the misses, GPU compute and thermal
   level take over as the ceiling.

### Common pitfalls when eyeballing raw numbers

- **Prefill mixes into live Layers and request-level hit rates.** During prompt
  reading, the router sweeps across far more experts than during decode. On the
  **Layers** tab and in request-level `exact_hit_rate` / `miss_rate`, prefill
  lookups are included—so a reply with a big uncached prompt looks like it had
  a terrible hit rate even if decode ran smoothly. Use **Decode-focused** in
  Slot Layout Fit or check `prefill_tokens` before blaming the cache.
- **A 64-slot layer having a lower hit rate than a 136-slot layer is expected.**
  Sensitivity layouts deliberately give more slots to wider or higher-impact
  layers and fewer to narrower ones. Compare layers by **SSD share
  (`demand_ratio`)** and **working-set pressure (`effective_experts / slots`)**
  in Slot Layout Fit—not raw hit rate or raw slot count.
- **Heat can look *faster* unless you hold HotRod constant.** Turning HotRod on
  keeps the GPU busy instead of stalling on the SSD, so it runs both faster
  *and* hotter. Always switch **Explore → Heat** to **Hold HotRod constant**
  before concluding whether throttling slowed replies.
- **Adding up `stages_ms` produces nonsense.** Stages overlap (for instance,
  `ssd_load` and GPU encoding or `layer_body` wrapping inner stages). Look at
  which stages are largest, or use `load_exposed_ms` when available, rather than
  summing them to match `decode_ms`.
- **`demand_read_bytes` can exceed what `misses` explain.** Prefill staging
  fetches experts speculatively during long prompt reads; unused staged experts
  still count in `demand_read_bytes`.
- **Long `prompt_tokens` does not always mean a slow first token.** Check
  `prefill_tokens` and `cache_tier`. A 60k prompt with 59k cached tokens reads
  far faster than a cold 4k prompt.
- **Daily-use telemetry is observational, not a benchmark.** Hollow points,
  same-day warnings, and prompt-size mismatches exist because real workloads
  drift over time. To prove a code or tuning change is faster, run an
  interleaved A/B with cool-downs as described in
  [Measuring](../../AGENTS.md#measuring).

### Quick diagnosis cheat sheet

| Symptom / pattern | Metrics to check | Likely conclusion & next step |
| --- | --- | --- |
| Slow writing, lots of pauses | High `miss_rate`, high `demand_read_bytes`, `itl_stalls > 0`, `ssd_load` dominates `stages_ms` | SSD-bound decode. Raise `--ram`, enable or raise `--hotrod`, or check Slot Layout Fit for starved layers. |
| A few layers stay red (**Tight**) while others stay green (**Spare**) | Slot Layout Fit (`Decode-focused`), high `stability_r` (≥ 0.85), high `demand_ratio` (≥ 1.35×) and `pressure` (≥ 1.0×) | Slot layout leaves easy headroom on the table; routing is steady across jobs, so shifting slots from spare to tight layers should even out SSD reads. |
| `stability_r` is low (< 0.70) and `entropy_sd` is high | Slot Layout Fit **Cross-job stability** and **Job SD** column | Different tasks stress different layers. Favor a more conservative layout (or `uniform`) rather than aggressively starving layers. |
| HotRod gives almost no speedup | High `standin_rate` with `decode_tok_s` close to HotRod off, low `miss_rate` | You were already GPU- or thermally-bound (or hits were already high). Lower the budget or turn HotRod off to keep exact output. |
| Long wait before the first token | High `ttft_ms` with `prefill_tokens ≈ prompt_tokens`, `cache_tier = none` | Prompt cache missed or was invalidated. Check if the client edited earlier turns or changed thinking settings. |
| Slow first token even with few tokens to read | High `load_ms` or `queue_ms` in Request Detail | Idle model reloaded (`--idle 0` keeps it loaded) or another request held the engine (`--concurrency`). |
| Sudden slowdown mid-session with low misses | `thermal_worst` = `heavy`/`trapping`, rising `gpu_temp_c`, Hold HotRod constant shows drop | Thermal throttling on the fanless Mac. Let it cool before comparing numbers. |
| Rising swap or warning/critical pressure | `swap_used_bytes` growing, `pressure` = `warning`/`critical`, `footprint_bytes` near `wired_limit_bytes` | Too little free RAM for the model and open apps. Lower `--ram` or close other programs. |
| High `evictions` and `reloads`, low `prefetch_used / prefetch_issued` | Request Detail **SSD and expert cache** | Working set exceeds cache slots and speculation is guessing poorly; more RAM slots or HotRod reduces thrashing. |
| Long total time with normal `decode_tok_s` | `reasoning_tokens` close to `completion_tokens`, high `first_content_ms` | Most of the time went into thinking. Lower `--reasoning-effort`, turn thinking off, or set a [reasoning budget](reasoning-budget.md). |
