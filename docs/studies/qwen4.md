# Qwen4 35B-A3B

How Qwen4 runs in Stowaway on a 16 GB M4 Air: the recommended setup, what it
measures, what made it faster, and what was tried and dropped. To install it, see
[Installing models](../guides/models.md#qwen4-35b-a3b).

Unless a line says otherwise, runs were interleaved with cool-downs of 75 to
120 s, two rounds, 8-bit K/V, prompt cache off, temperature 0 and 256 new tokens.
"Cold", "warm" and "code" are a 1.8k-token document read with a cold expert
cache, the same document again, and a short code prompt.

## Status and current setup

Qwen4 works with text, images, tool calls and HotRod. The recommended build is
Unsloth's UD-Q4_K_M, started with:

```bash
--ram 11.2 --prompt-cache-ram 0 --hotrod --no-mmproj
```

- **It plans 96 expert slots a layer** (11.02 GB), distributed across layers by
  the `qwen4-sensitivity` layout (same total memory as uniform 96, `-4.85 MB`,
  moving slots out of wider late layers into high-damage early/mid layers;
  `TINYTITAN_SLOT_LAYOUT=uniform` restores uniform slots). Until 2026-12-16 the
  same line planned 88 before the token-embedding table (515 MiB) moved to disk.
- **`--hotrod` defaults to budget `0.02`** (96 slots, `qwen4-sensitivity`,
  lowered from `0.03` on 2026-12-28 after the 2026-12-25 HotRod & cache
  overhaul tightened it from `0.05`). Leave HotRod off for exact, repeatable
  output.
- **`--ram 11.2` is above the launcher's 10 GB recommendation**, and the launcher
  says so.
- **With images** (no `--no-mmproj`), it plans 88 slots at `--ram 11.3`, and 80 at
  11.2.
- **For long chats**, `TINYTITAN_ELASTIC_SLOTS=1` keeps memory near the target
  ([below](#elastic-slots)); it falls back to uniform slots and is off by default.

[DFlash speculative decoding](qwen4-dflash.md) is a separate, experimental
option. [Looping the middle layers](qwen4-looping.md) gave no gain.

## Installing it

The GGUF comes in two files. The first holds the weights. The second holds the
n-gram embedding table (11.5 GB, IQ4_NL), which stays on disk. Naming the first
file is enough, and the installer finds the second. The install is 32.4 GiB (34.8 GB).

- **Experts** keep Unsloth's formats: IQ4_XS, Q4_K or Q5_K for gate and up, Q5_K or
  Q6_K for down. That is about 5.0 bits a weight.
- **Everything else** becomes 8-bit affine.
- **The tokenizer** comes from the original model's repository. Qwen4 keeps the
  Hugging Face files under `tokenizer-compat/`, and `add_model.sh` looks there.
- **Keep `qwen4-35b-a3b` at the front of the model ID.** The tuned settings are
  chosen by it. A build named `qwen4-35b-a3b-c1` matched no row and ran untuned.
- **A second install can share the n-gram table** through a file named
  `ngram_table.location`, if the table's SHA-256 is the same.

## Quality

Mean KL divergence (KLD) from Unsloth's Q8_0, scored with
`TinyTitanCLI --kld-base` over 4 x 4,096 tokens (8,188 positions) of each text.
Lower is better. HotRod's loss depends on the cache size, because a larger cache
leaves fewer missing experts to replace. So every row names its slots.

| HotRod budget | Slots | KLD, code | Same top token | KLD, WikiText | Same top token | Measured |
|---|---|---|---|---|---|---|
| off | any | **0.0069** | 98.4% | **0.0367** | 92.5% | 2026-12-05/06, 2026-12-21, 2026-12-25 |
| **0.02** (default with `--hotrod`; overhaul + `qwen4-sensitivity`) | 96 | **0.0102** | 98.2% | **0.0494** | 91.4% | 2026-12-25 |
| 0.03 (overhaul + `qwen4-sensitivity`) | 96 | 0.0109 | 98.1% | 0.0545 | 91.1% | 2026-12-25 |
| **0.04** (overhaul + `qwen4-sensitivity`) | 96 | **0.0122** | 98.0% | **0.0570** | 90.8% | 2026-12-25 |
| 0.02 (pre-overhaul, uniform) | 96 | 0.0108 | 98.2% | 0.0540 | 91.2% | 2026-12-25 |
| 0.03 (pre-overhaul, uniform) | 96 | 0.0117 | 98.0% | 0.0620 | 90.4% | 2026-12-25 |
| 0.04 (pre-overhaul, uniform) | 96 | 0.0129 | 97.8% | 0.0649 | 90.1% | 2026-12-25 |
| 0.01 | 80 | | | 0.0459 | 91.7% | 2026-12-05 |
| 0.02 | 80 | 0.0115 | 97.9% | 0.0581 | 91.2% | 2026-12-05/06 |
| 0.03 | 88 | 0.0122 | 97.8% | 0.0631 | 90.3% | 2026-12-13 |
| 0.04 (pre-overhaul) | 88 | 0.0133 | 97.9% | 0.0706 | 90.0% | 2026-12-13 |
| 0.05 (former default) | 88 | 0.0146 | 97.8% | 0.0754 | 90.3% | 2026-12-13 |
| 0.05 | 80 | 0.0143 | 97.8% | 0.0805 | 89.7% | 2026-12-05/06 |
| 0.05 | 72 | | | 0.0846 | 89.3% | 2026-12-05 |
| 0.05 | 64 | | | 0.0927 to 0.0938 | | 2026-12-04/05 |
| unbounded | 64 | | | 0.170 | 85.1% | 2026-12-04 |

### HotRod & cache overhaul Pareto curve (96 slots, 2026-12-25)

Measured interleaved (2 rounds, 75 s cool-downs, `--ram 11.2 --prompt-cache-ram 0
--no-mmproj --kv-bits 8`, 256 new tokens) across `cold` (1.8k doc), `warm` (same
doc), `code` (71 tok) and `code2` (second turn), plus paired 4 × 4,096-token KLD
against Unsloth's Q8_0 (`off` = 0.0367 WikiText / 0.0069 code):

| Arm (96-slot RAM budget) | Cold / warm / code / code2, tok/s | Demand read, MiB | Prefetch / tok | WikiText KLD (added vs off) | Code KLD (added vs off) |
|---|---|---:|---:|---|---|
| Pre-overhaul `0.04` (uniform) | 16.07 / 18.60 / 15.63 / 17.40 | 24,727 | 25.9 | 0.0649 (+0.0282) | 0.0129 (+0.0060) |
| Overhaul `0.04` + `qwen4-sensitivity` | 17.91 / 18.45 / 17.44 / 18.54 | 16,622 | 13.9 | 0.0570 (+0.0203, −28%) | 0.0122 (+0.0053, −12%) |
| Overhaul `0.03` + `qwen4-sensitivity` | 17.70 / 18.09 / 16.75 / 18.18 | 18,582 | 13.4 | 0.0545 (+0.0178, −37%) | 0.0109 (+0.0040, −34%) |
| **Overhaul `0.02` (shipped default)** | **17.21 / 17.80 / 16.07 / 17.64** | **22,452** | **14.0** | **0.0494 (+0.0127, −55%)** | **0.0102 (+0.0032, −46%)** |

Every point on the new `0.02 / 0.03 / 0.04` curve beats the old `0.04` baseline on
both KLD and cold/code decode speed. At the default `0.02` budget, added KLD drops by
**55% on WikiText** (`z = −10.8`) and **46% on code** (`z = −6.1`) while running
+7.1% faster cold and +2.9% faster on the first code turn with 46% fewer
speculative prefetches. The 2026-12-25 overhaul (originally shipped at `0.03`,
default lowered to `0.02` on 2026-12-28) combines six changes that all leave HotRod-off output
byte-identical: overlap-aware prefill seeding from staged experts, unpoisoned
rank-weighted Ghost-LFU with 256-step halving decay, decoupled direct prefetch with
post-commit launch and completed non-top-k exposure, a per-layer EMA prefetch
adoption gate plus layer-0 embed probe, regret anti-starvation with a two-regime
SSD marginal-time knapsack (rank 1 clamped to `1.0×` budget) and byte-stride
scaling, and the byte-budgeted `qwen4-sensitivity` slot layout.

- **Going from 88 to 96 slots left the loss on code unchanged** at budget 0.04
  before the overhaul. On WikiText it measured 5% lower.
- **Before the overhaul, each 0.01 step down from 0.05 lowered KLD by about 8%**
  (0.04 within 2–4% of 0.05's speed, 0.03 13% slower on code). After the
  2026-12-25 overhaul above, `0.03` is within 4.0% of `0.04` on short code
  (16.75 vs 17.44 tok/s) while cutting added KLD 37% on WikiText and 34% on code.
- **There is no best point.** Between off and 0.05 the code prompt gains about 2.5%
  speed for every 0.001 of KLD given up.
- **Large mistakes are rare.** At 6,065 of the code positions the Q8_0 is nearly
  certain (p >= 0.98). HotRod off never disagrees there. Budget 0.05 disagreed once
  a run.
- **The engine adds no measurable loss.** On the same UD-Q3_K_XL file llama.cpp
  scores 0.0554 and Stowaway 0.0553. [Parity](../contributing/parity.md#qwen4) has
  the comparison for UD-Q4_K_M.

The first figures, which the source code quotes, are from 2026-12-04, at 64 slots and
before the fix below: 0.040 with HotRod off, 0.097 at budget 0.05 and 0.170 unbounded. A
warm document ran at 14.9 tok/s at 0.05 and 15.2 unbounded.

### The indexer's rope

The sparse-attention indexer turned all 128 dimensions of its heads. The reference
implementations turn only the attention's 64. Fixing that on 2026-12-04 took
WikiText KLD from 0.0401 to 0.0367 with HotRod off. Output changes only when a
query sees more than 2,051 keys, so the golden `longdoc` file was captured again.
Qwen3.8-Flash-Next shares the code and was not tested.

### Prefill staging lifecycle across chunks

On 2026-12-27, multi-chunk prefills with a short final remainder chunk
(`0 < prefill_tokens % 4096 < 512` on Qwen4, or below `minimumChunkTokens(for:)`
on any routed-MoE family) trapped with `Index out of range` in
`PrefillExpertStager.views(for:layer:)`:

1. On the last routed layer of a staged chunk (`t >= minimumChunkTokens`),
   HotRod prefill cache seeding (`seedCacheAfterPrefillLayer`) called
   `PrefillExpertStager.completedPointers(forLayer:)`, which drained and
   cleared `operations` via `finishOutstandingReads()` while leaving `layer`
   and `staged` populated.
2. `runPrefillChunked` only released the stager after all chunks finished, so
   a subsequent short tail chunk (`t < minimumChunkTokens`) skipped
   `beginPrefillStaging` on every layer, matched `layer == self.layer` on the
   previous chunk's last routed layer, and indexed the empty `operations` array
   in `views(for:layer:)`. (The golden `longdoc` prompt did not reach this
   path because its second chunk is ~3,900 tokens, well above 512.)
3. Even with `TINYTITAN_PREFILL_SEED=0`, leaving `layer` and `staged` set
   across chunks caused a short tail chunk's last routed layer to bypass the
   expert cache and double-count misses.

The fix adds `PrefillExpertStager.finishLayer()` to clear `layer`, `staged`,
`operations` and `telemetry` after each routed layer finishes seeding (and when
`beginPrefillStaging` skips a short chunk) while keeping the Metal buffer pool
and cumulative counters intact, guards `operations` indexing in
`views(for:layer:)` after completed waits, and clears the active layer binding
if a read wait throws. Output is unchanged.

### Writing code

Six C and Python tasks with hidden tests, one answer each plus one fix turn, greedy,
thinking off (2026-12-06). Settings compared: Q4 with HotRod off, 0.02 and 0.05, and
Q3 at 0.02 and 0.05. **No setting stands apart:** 2-4 of 6 tasks solved, 71-79 of 88
tests passed. Most failures were the model's own and appeared in every setting. One
followed HotRod on Q4: all three Q4 HotRod runs wrote the same off-by-one in a ring
buffer. With one answer each, that is a hint and not a measurement.

## Speed

| Setup | Cold / warm / code, tok/s |
|---|---|
| **HotRod 0.02 (shipped default), 96 slots (`qwen4-sensitivity`)** (2026-12-25) | **17.21 / 17.80 / 16.07** |
| HotRod 0.03, 96 slots (`qwen4-sensitivity`) (2026-12-25) | 17.70 / 18.09 / 16.75 |
| HotRod 0.04, 96 slots (`qwen4-sensitivity`) (2026-12-25) | 17.91 / 18.45 / 17.44 |
| HotRod 0.04, 96 slots, pre-overhaul (2026-12-21) | 15.69 / 18.24 / 15.65 |
| HotRod off, 96 slots (2026-12-21) | 11.41 / 14.44 / 7.08 |
| HotRod 0.04, elastic slots, 88 slots (2026-12-15, 4 rounds) | 15.53 / 18.20 / 13.76 |
| HotRod off, 88 slots (2026-12-15) | 10.54 / 13.61 / 6.34 |

HotRod at the default `0.02` budget writes 2.3× as fast as exact mode from the code
prompt, 1.5× after a cold document and 1.23× after a warm one.

With 96 slots instead of 88, replies in the same chats went from 17.00 to 17.21
tok/s, with identical output (2026-12-16). After a 37,025-token prompt, replies run
at 16.71 / 16.66 tok/s (2026-12-16, HotRod 0.04, 88 slots).

**Reading prompts**, in seconds (2026-12-15, 88 slots, two rounds):

| New tokens | Time | Setup |
|---|---|---|
| 1,803 | 9.39 / 9.31 | HotRod off, warm experts |
| 3,185 | 14.63 / 14.60 | HotRod off, warm experts |
| 8,075 | 38.01 / 37.90 | HotRod off, warm experts |
| 37,631 | 199.4 / 200.3 | HotRod 0.04, first turn of a chat |
| 1,047 | 8.57 / 8.60 | HotRod 0.04, later turn of the same chat |
| 86 | 4.13 / 4.26 | HotRod 0.04, later turn of the same chat |

### What made it faster

Every item is on by default. With HotRod off, output is byte-identical with and
without each one. "ms" is GPU time a token unless it says otherwise.

| Change | Measured gain | Turn it off with |
|---|---|---|
| **Decode** | | |
| Coarse commits under HotRod (12-04) | budget 0.05: 13.50 / 14.83 / ~12.95 → 13.91 / 15.72 / 13.34 tok/s | `TINYTITAN_DECODE_STAGES=all` |
| Spinner for the router and head waits (12-04) | warm +2%, code +2% under HotRod | `TINYTITAN_DECODE_WAIT=block` |
| n-gram rows read during layer 0 (12-04) | wait 0.55 → 0.01 ms, wall +0.5% | `TINYTITAN_PLE_GATHER=inline` |
| Fused linear-attention input projection (12-04) | 9.1 → 8.35 ms | `TINYTITAN_GDN_AB_FUSED=0` |
| Fused 8-bit hyper-connection gates (12-04) | +0.3-1.3% | `TINYTITAN_HC_FUSED=0` |
| Row layouts for those gates (12-04) | reads -8%, attention write -23% | `TINYTITAN_HC_ROWS=0` |
| Paired 8-bit loads in the shared expert (12-04) | 2.35 → 2.02 ms | `TINYTITAN_INT8_PAIR_LOADS=0` |
| Key selection on the GPU (12-05) | +12% after a 9.2k-token prompt under HotRod | `TINYTITAN_QSA_GPU_SELECT=0` |
| Expert slots in one residency set (12-06) | budget 0.05, 80 slots: +3.8 / +2.6 / +2.0%. Off: about +1% | `TINYTITAN_RESIDENCY_SET=0` |
| Awake buffer behind each router wait (12-07) | code +13.4% (0.05, 80 slots, projector loaded), +7.4% (0.02, 88 slots) | `TINYTITAN_DECODE_AWAKE=0` |
| Expert weights unpacked four at a time (12-15) | 88 slots, 0.04: +2.9 / +7.3 / +5.8%. Off: +0.1 / +4.0 / +2.1% | none |
| Shared key and value loads past 2,048 tokens (12-16) | +1.5% at 4,100 tokens, +3.1% at 37,025 | `TINYTITAN_DECODE_SHARED_KV=0` |
| Embedding table on disk (12-16) | 88 → 96 slots, replies +1.2% | `TINYTITAN_EMBED_IN_RAM=1` |
| Prefill cache seeding, unpoisoned Ghost-LFU + 256-step decay, decoupled/gated prefetch & L0 probe (12-25) | 96 slots, 0.04: cold +11.8%, code +9.8%, demand −26%, prefetch −45%, added KLD −20% | `TINYTITAN_PREFILL_SEED=0`, `TINYTITAN_GHOST_LFU=0`, `TINYTITAN_LFU_DECAY=0`, `TINYTITAN_DECOUPLE_PREFETCH=0`, `TINYTITAN_PREFETCH_GATE=0`, `TINYTITAN_L0_PREFETCH=0` |
| Regret promotion, two-regime SSD knapsack, byte-stride scaling & `qwen4-sensitivity` slots (12-25) | 96 slots, 0.03 vs old 0.04: cold +10.1%, code +7.2%, demand −25%, added KLD −37% WikiText / −34% code | `TINYTITAN_REGRET_PROMOTE=0`, `TINYTITAN_HOTROD_KNAPSACK=0`, `TINYTITAN_HOTROD_BYTE_SCALE=0`, `TINYTITAN_SLOT_LAYOUT=uniform` |
| **Reading prompts** | | |
| Tiled 8-bit projections, batched BF16 ones (12-04) | 1,833 tokens: 24-25 → 13.1 s | none |
| Batched n-gram rows and projections, faster kernels (12-05) | cold 13.23 → 12.07 s, warm 10.55 → 9.22 s | `TINYTITAN_PLE_PREFILL_GATHER=per-token`, `TINYTITAN_BF16_PREFILL_ROWS=1` |
| Key selection on the GPU (12-07) | +22% at 34k tokens | `TINYTITAN_QSA_PREFILL_SELECT=cpu` |
| One key load for eight heads (12-15) | 8,075 tokens: 83.03 → 38.01 s; 37,631 tokens: 431.4 → 199.4 s | `TINYTITAN_QSA_SHARED_KV=0` |
| Early expert reads start at 512 new tokens, not 256 (12-16) | 323 tokens: 7.21 → 5.86 s; 474 tokens: 7.17 → 6.76 s | `TINYTITAN_PREFILL_STAGING_MIN=256` |

Under HotRod the text differs from run to run with or without these changes,
because which expert stands in depends on timing.

### Where a decode token waits

Each of the 40 layers makes a round trip to the CPU between its router and its
experts. On 2026-12-06 (80 slots, HotRod 0.05, warm document) the GPU sat idle there
for 9.8-10.1 ms a token. About two thirds of that is Metal's own latency:

- about 165 µs a layer from committing a buffer to its first kernel, of which 49 µs
  is the driver and 114 µs the wait before the GPU runs;
- 65-90 µs until the CPU sees that the router has finished.

The CPU's own work is ~44 µs a layer. The residency set and the awake buffer came
from this study. The residency set starts the routed buffers ~1.5 ms a token
sooner.

**The GPU's clock matters as much.** When nothing is queued while the CPU plans, the
GPU drops to a low performance state. A decode after a short prompt sat at a mean
state of P6 out of 15. After a long prompt it stayed near the top. The awake buffer
is a queued buffer that waits for the router and does no work, and it keeps the
clock up. In 17 minutes of back-to-back code requests it held 16.47 tok/s, against
16.09 without it, for 1.4% more energy a token and no thermal warning.

**Phase 2 single-CB atomic router + M4 GPU DVFS finding (2026-12-30).** Moving
`router -> tagged atomic publish -> sharedExpert -> encodeWaitForEvent -> routedMoE -> tail`
into a single `tailCB` driven by a dedicated `USER_INTERACTIVE` `pthread_create`
worker (`STOWAWAY_SINGLE_CB_MOE=1`, opt-out `0`; `sources/Stowaway/Runtime/Inference/SingleCBMoEController.swift`)
cut exact-decode `body_ms` by 5.8–10.8 ms/tok (+7.9% warm sustained 256 tok:
12.60 → 13.60 tok/s; +15.7% cold/mixed 128 tok: 12.06 → 13.95 tok/s, p95 ITL
155.6 → 91.8 ms; 2 interleaved rounds with 75 s cool-downs, 0 swap, bit-identical
to `STOWAWAY_SINGLE_CB_MOE=0`). `CausalProfiler` (`STOWAWAY_CAUSAL_PROFILE=1`)
measured 6.7 µs median router-to-signal latency and 91.2% pre-satisfied
`MTLSharedEvent` waits on cache-hit layers (97.2% under Tempo).

A key M4 Air hardware constraint surfaced during bring-up: **keeping `attnCB`'s
staged `rotate()` commits separate from `tailCB` is required to hold the M4 GPU
in its high DVFS clock state.** Collapsing `attnCB` into `tailCB` (suppressing
`rotate()`) dropped the GPU into a low-clock state — slowing unrelated kernels
across the board (`head_logits` 5.16 → 6.80 ms/tok, `sample` 0.138 → 0.340 ms/tok)
and regressing warm exact decode to 10.26 tok/s (matching `STOWAWAY_SINGLE_CB_MOE=0`
with `STOWAWAY_DECODE_STAGED_COMMITS=0`, which dropped from 12.21 to 8.69 tok/s
and raised `head_logits` to 6.98 ms/tok). Keeping `attnCB` staged while merging
only the router-through-routed `tailCB` restored full GPU clocks and captured the
single-CB win.

## Images

Qwen4 reads images through Unsloth's `mmproj-F16.gguf` (0.9 GB), linked under the
install's model ID ([Images](../guides/images.md)). The encoder has Qwen 3.6's
shape with Qwen4's own weights. On the text side, image rows replace the token
embedding, the n-gram table hashes the placeholder tokens, and the sparse-attention
indexer uses each row's (time, height, width) position.

- **Checked against llama.cpp** on the same GGUF and mmproj, greedy, with
  `--image-min-tokens 64`: the same prompt token counts (349 / 496 / 153) and the
  same facts on three images, in 10-17 s against 77-125 s.
- **Also correct** with ~3,000 tokens of text around the image, and on a follow-up
  turn that reuses the cached image.
- **Small images are scaled up to 1,024 tokens** by default, because the encoder
  misreads fine text below that.
- **Memory:** the projector takes 0.84 GB from the expert cache.

`--no-mmproj` serves the model text-only.

## Memory

`--ram` counts the resident weights, scratch, the K/V cache and the indexer's key
caches for 32,768 tokens, and the prompt cache's RAM tier
([Memory targets](../guides/memory-targets.md)).

**The indexer's key caches.** They used to take the full context on first use:
~84 MB a layer over ten layers, outside the plan. Since 2026-12-06 they grow with the
K/V cache and are planned. That freed 701 MiB at the peak and 779 MiB steady (80
slots).

**Long prompts.** On 2026-12-07 a 33,076-token prompt and a second turn of 62,556
tokens (`--ram 11.2`, 80 slots, projector loaded) went far over the 11,469 MiB
target. Three bugs were fixed: each turn's snapshot stayed in memory, the indexer's
scratch grew with the context, and buffers a chunk had replaced were held until the
reply ended.

| Build | Turn 1, peak | Turn 2 |
|---|---|---|
| before | 12,964 MiB | 15.0 GiB, swapping, stopped |
| after all three | 11,634 MiB | peak 11,971 MiB, finished |

**K/V past 32,768 tokens is outside the plan.** Qwen4 holds ~14 KB a token of K/V and
indexer keys at 8-bit, so a 122,880-token chat needs ~1.3 GB more. `--context` plans
for more and costs slots. With the text-only setup, when it still planned 88 slots,
`--context 65536` gave 80 and `--context 131072` gave 72. `--context` is also the
server's context limit.

**Prompt-cache snapshots.** Since 2026-12-14 a snapshot carries the indexer's keys and
the n-gram state, so a conversation resumes from the SSD after an idle unload. It
takes ~64 MB plus ~14 KB a token. It is written once the session has been quiet for
20 s, or when the model unloads. With DFlash on, a chat resumes only from live
memory.

### Elastic slots

`TINYTITAN_ELASTIC_SLOTS=1` keeps a long chat near the `--ram` target. When the K/V
grows past what was planned, the expert cache gives up the least useful slots, one in
every layer at a time (75 MiB). A new or shorter conversation brings them back. It
needs a `--ram` target, one sequence at a time and no MTP draft head. With HotRod
off, output does not change. Under HotRod, fewer slots mean more stand-ins.

The two-turn chat above, HotRod 0.05, 80 slots, sampled once a second (2026-12-07):

| | Turn 1: peak, samples over target | Turn 2: peak, samples over target | Slots at the end |
|---|---|---|---|
| off | 11,532 MiB, 3 of 383 | 12,226 MiB, 475 of 835 | 80 |
| on | 11,338 MiB, 0 of 428 | 11,698 MiB, 1 of 441 | 74 |

The two second turns differ in work: the "on" run reused the live conversation, and
the "off" run read all 62,556 tokens. At equal K/V sizes the "on" run was still
lower: 11,247-11,415 MiB against 11,759-11,906 MiB at 880 MiB of K/V. On short chats
no slot is given up, and the speed is the same.

**Pre-reserve retirement and active indexer buffer retirement (2026-12-28).** Slots
now retire *before* growing `reserve` or cold snapshot restore allocates larger
K/V or indexer buffers, `QSAIndexer` actively empties replaced/dropped buffers on
`retireQueue` (matching `KVCacheManager`), and `reset()` / `restoreInferenceState`
sync elastic slots and `kv_bytes` telemetry. Verified on a synthetic 133,369-token
prompt (`TINYTITAN_ELASTIC_SLOTS=1`, `--ram-budget 11.2G`, disk-only prompt cache,
`--kv-bits 8`, `--hotrod`, `--reasoning off`, crossing 128k into the 144k bucket;
base commit `16776fa2`):

| Phase | Slots | `kv_mib` | `expert_cache_mib` | Settled footprint | Peak footprint |
|---|---|---|---|---:|---:|
| Baseline (loaded) | 96 / 96 | 85 | 7,212.0 | 2,746.7 MiB | — |
| Prefill 0 → 133,369 tok (1,041.6 s) | 96 → 93 → 90 → 87 → 84 → 81 → 78 → 75 | 1,980 | 5,634.4 | 11,518.0 MiB | 13,243.4 MiB |
| Disk snapshot save (1,853.6 MiB) | 75 / 96 | 1,980 | 5,634.4 | — | 13,296.6 MiB |
| `reset()` (29-tok prompt) | 96 / 96 | 110 | 7,212.0 | 11,164.3 MiB | 11,268.1 MiB |
| Cold SSD restore (133,372 cached, 11.6 s) | 96 → 75 (pre-retired before restore) | 1,980 | 5,634.4 | 11,527.5 MiB | 14,677.4 MiB |
| Final `reset()` (27-tok prompt) | 96 / 96 | 110 | 7,212.0 | 11,161.2 MiB | 11,448.0 MiB |

Every 16k step retired cleanly by 3 slots (zero duplicate logs or busy retries),
and both resets restored all 96 slots and dropped `kv_mib` from 1,980 to 110.
System wired memory peaked at 13,435.8 MiB (13,412.6 MiB during prefill). Swap
(`vm.swapusage`) started at 1,781.6 MiB, peaked transiently at 3,616.8 MiB
(+1,835.2 MiB) while the 1,853.6 MiB SSD snapshot payload was read into memory
beside the live stores, and settled at 1,647.6 MiB (−133.9 MiB vs baseline) after
the final reset.

## 80-slot vision HotRod `0.02` baseline & decode admission bypass (2026-12-28)

### 80-slot vision (`mmproj-F16.gguf`) HotRod `0.02` baseline

Captured on the current overhaul + `qwen4-sensitivity` build (`--ram-budget 11.2G`,
`--prompt-cache-mode off`, `--kv-bits 8`, `mmproj-F16.gguf` loaded at `0.84G`,
`slots=80`, `estimate=10.68G`, HotRod `0.02`, `T=0`, 4 × 4,096-token KLD against
Unsloth `Q8_0` plus single-round server sanity check with 75 s cool-down):

| Setup | Slots | Cold / warm / code, tok/s | Exact hit % (ALL 768 tok) | Stand-ins / tok | WikiText KLD (top-1, PPL) | Code KLD (top-1, PPL) |
|---|---:|---|---:|---:|---|---|
| **Vision + HotRod `0.02`** (2026-12-28) | **80** | **16.01 / 16.70 / 14.70** | **87.25%** | **26.25** | **0.0539** (90.85%, 5.6639) | **0.0107** (98.29%, 1.2844) |
| Text-only HotRod `0.02` (2026-12-25) | 96 | 17.21 / 17.80 / 16.07 | — | — | 0.0494 (91.4%) | 0.0102 (98.2%) |
| Prior default HotRod `0.03` (2026-12-25) | 96 | 17.70 / 18.09 / 16.75 | — | — | 0.0545 (91.1%) | 0.0109 (98.1%) |

With the 0.84 GB vision projector loaded, 80-slot HotRod `0.02` stays ahead of the
prior 96-slot HotRod `0.03` default on both WikiText (`0.0539` vs `0.0545`) and code
(`0.0107` vs `0.0109`), and closely tracks 96-slot text-only `0.02` (`0.0494` /
`0.0102`).

### Decode admission bypass — negative result

**Verdict: Rejected / Not Merged.** Tested on unmerged branch `feat/admission-bypass`
(`7c6cf56e`).

- **Mechanism tested:** An Orochi-inspired, decode-only shared-scratch admission
  filter (`TINYTITAN_ADMISSION_BYPASS=off | lfu | 2hit`, default `off`) in
  `PreadExpertStreamer` that routes low-value SSD misses through a model-wide 8-slot
  `MTLBuffer` scratch ring (`17.6 MiB`) instead of evicting resident cache slots.
  The memory planner absorbed `17.6 MiB` without dropping a slot rung (`96` text-only,
  `80` with `mmproj-F16.gguf` at `--ram-budget 11.2G`), and `admissionScratchFallbacks`
  was `0` on every run.
- **Stage 1 — Exact-mode parity & telemetry (96 slots, HotRod off, `T=0`, 256 tok):**
  Byte-identical token output across `off`, `lfu`, and `2hit` on both `doc`
  (`1,833 → 256` tok) and `code` (`71 → 256` tok, immediately after `doc`), yet both
  admission modes reduced exact hit % and increased SSD reads:

| Mode | Prompt | tok/s | Exact hit % | SSD MiB read | Bypassed / Admitted (bypass %) | Fallbacks |
|---|---|---:|---:|---:|---|---:|
| `off` | `doc` / `code` | 12.89 / 9.55 | **91.69% / 87.54%** | **13,087 / 20,419** | 0 / 0 (0.0%) | 0 |
| `lfu` | `doc` / `code` | 12.91 / 9.28 | 91.35% / 86.65% | 13,612 (+525) / 21,826 (+1,407) | 2,628 / 2,317 (53.1%) · 6,816 / 2,431 (73.7%) | 0 |
| `2hit` | `doc` / `code` | 12.59 / 9.32 | 91.22% / 87.08% | 13,831 (+744) / 21,133 (+714) | 2,633 / 2,425 (52.1%) · 3,545 / 5,332 (39.9%) | 0 |

- **Stage 2 — 80-slot vision + HotRod `0.02` KLD (`4 × 4,096` tok, 8,188 positions vs
  `Q8_0`) and server telemetry (`cold` / `warm` / `code`, 768 total decode tok):**

| Mode | WikiText KLD (p99, top-1, PPL) | Code KLD (p99, top-1, PPL) | Cold / warm / code tok/s | Exact hit % (ALL) | Stand-ins/tok (ALL) | SSD MiB (ALL) | Bypass % |
|---|---|---|---|---:|---:|---:|---:|
| `off` | **0.0539** (0.5678, 90.85%, 5.6639) | 0.0107 (0.1872, **98.29%**, **1.2844**) | 16.01 / 16.70 / **14.70** | **87.25%** | **26.25** | **23,297** | 0.0% |
| `lfu` | 0.0552 (0.6023, 91.05%, **5.6398**; `z=+1.33`) | 0.0111 (0.1779, 98.18%, 1.2863; `z=+1.25`) | **16.05 / 16.97** / 14.21 | 87.01% | 26.63 | 23,905 (+608) | 49.8% |
| `2hit` | 0.0546 (**0.5498**, **91.07%**, 5.6530; `z=+0.64`) | **0.0105** (**0.1748**, 98.17%, 1.2863; `z=−0.62`) | 15.61 / 16.63 / 13.94 | 86.78% | 26.84 | 24,701 (+1,403) | 37.3% |

- **Key takeaways (do not re-test TinyLFU / 2-hit decode admission bypass):**
  1. **Lost even in exact mode (HotRod off):** Both `lfu` and `2hit` lowered exact
     hit % and added `+525` to `+1,407 MiB` of SSD reads because newly missed MoE
     experts exhibit short-term burst reuse over adjacent decode tokens; delaying
     admission forces extra SSD re-reads.
  2. **HotRod `0.02` already filters the tail:** Ranks 4–7 absorb ~94% of HotRod
     stand-ins (`151,048 / 161,011` on WikiText, `232,391 / 258,185` on code), so
     misses surviving HotRod to hit the SSD are mostly higher-rank or regret-promoted
     experts the decode stream needs again soon.
  3. **Stickiness vs. wash:** `lfu` only edged out `off` in zero-shift steady state
     (`warm` doc `91.14%` vs `91.04%` exact hit; WikiText Chunk 1 `0.0494` vs
     `0.0504`) and showed clear topic-shift / chunk-boundary stickiness—bouncing
     `60.5%–73.7%` of misses on `doc → code` and losing WikiText Chunks 2–4
     (`+0.0035`, `+0.0017`, `+0.0012`)—while `2hit` was a statistical wash on KLD
     (`|z| ≤ 0.64`) at the cost of `+1,403 MiB` extra SSD reads.

## Phase 4: 2-bit Lloyd-Max Tier-2 victim cache — iso-RAM negative result (2026-12-28)

**Verdict: Rejected / Not Merged (No-Go for iso-RAM 2-bit).** Tested on unmerged
branch `exp/phase4-lloyd-max-study` (`aed73fe7`).

- **Prototype & exact iso-RAM density:** On Tier-1 eviction (and prefill overflow
  seeding), experts were quantized on the fly to 4-level fixed Gaussian Lloyd-Max
  centroids (`±0.4528, ±1.5104`) with a closed-form least-squares FP16 per-group
  scale `α = <w, c[idx]> / <c[idx], c[idx]>` (`g32` = 10 B / 32 weights, `2.50 bpw`).
  On real Layers 0, 10, and 39 weights, closed-form `α` cut NMSE by `2.9%–3.8%`
  over RMS scaling (`0.1192 → 0.1147` on L10 gate, `0.1130 → 0.1098` on L39 down)
  at zero extra bytes, while 3-iteration empirical centroid refinement moved NMSE
  `< 0.05%` and min/max 4-level (2 FP16s) was `35%–75%` worse. Model-wide, Tier-2
  `g32` is `37.500 MiB/slot` vs `UD-Q4_K_M` Tier-1's `75.125 MiB/slot` (`5.008 bpw`
  avg) — a **`2.0033×`** density ratio, making every `1 T1 → 2 T2` split strictly
  iso-RAM (`−0.16%` conservative). Tier-2 hits executed via a zero-shader NEON C
  2-bit SwiGLU GEMV folded into the routed residual with zeroed GPU weights
  (verified `< 1e-4` against FP32 reference; zero NaNs).
- **Gate 1 — WikiText Chunk 1 sanity check (48-slot iso-RAM, HotRod `0.02`, 2,047
  positions):** `all` (unconditional Tier-2 on ranks 0–7) cut SSD misses `−17.3%`
  but blew up KLD by **`+0.0230`** (`z = +7.17`, top-1 `−2.54 pp`) and was dropped
  before Gate 2, leaving `tail` (Tier-2 only when HotRod `0.02` would otherwise
  substitute a stand-in):

| Arm (48-slot iso-RAM, `g32`) | Mean KLD ± SE | ΔKLD (`z`) | p99 | Top-1 % | Stand-ins (`/tok`) | SSD misses (`/tok`, Δ) |
|---|---:|---|---:|---:|---:|---:|
| `48 T1 + 0 T2` (`off`) | `0.05861 ± 0.00285` | base | 0.5256 | 90.08% | 51,680 (`25.25`) | 36,577 (`17.87`) |
| `32 T1 + 32 T2` (`tail`) | **`0.05362 ± 0.00283`** | `−0.00499` (`z=−2.54`) | **0.4821** | **90.18%** | **34,335** (`−33.6%`) | 63,132 (`30.84`, **`+72.6%`**) |
| `32 T1 + 32 T2` (`all`) | `0.08162 ± 0.00423` | **`+0.02300`** (`z=+7.17`) | 0.7923 | 87.54% | 39,990 (`−22.6%`) | **30,243** (`14.77`, `−17.3%`) |

- **Gate 2 — Full 4-chunk WikiText & Code KLD vs `Q8_0` (8,188 positions each,
  HotRod `0.02`, `g32`):** Across 80-slot vision (`~5.87 GiB`), 48-slot (`~3.52 GiB`),
  and 32-slot (`~2.35 GiB`) iso-RAM splits, `tail` consistently lowered KLD and cut
  stand-ins by `23%–50%`, while inflating SSD misses by **`+34.5%` to `+122.4%`**:

| Regime | Dataset | Arm | Mean KLD ± SE | Added KLD (`Δ%`) | p99 / Top-1 % | Stand-ins (`/tok`) | SSD misses (`/tok`, Δ) |
|---|---|---|---:|---|---|---:|---:|
| 80-slot | Wiki | `80+0` (`off`) | `0.05490 ± 0.00158` | `0.01818` | 0.5878 / 90.85% | 159,834 (`19.5`) | **47,349** (`5.8`) |
| 80-slot | Wiki | `64+32` (`tail`) | **`0.05092 ± 0.00145`** | `0.01420` (`−21.9%`, `z=−3.67`) | **0.5251** / **91.22%** | **113,395** (`13.9`, `−29%`) | 105,288 (`12.9`, **`+122.4%`**) |
| 80-slot | Code | `80+0` (`off`) | `0.01081 ± 0.00058` | `0.00388` | 0.1881 / 98.17% | 257,641 (`31.5`) | **49,634** (`6.1`) |
| 80-slot | Code | `64+32` (`tail`) | **`0.01011 ± 0.00053`** | `0.00319` (`−17.9%`, `z=−1.52`) | **0.1742** / **98.23%** | **198,449** (`24.2`, `−23%`) | 87,753 (`10.7`, **`+76.8%`**) |
| 48-slot | Wiki | `48+0` (`off`) | `0.06325 ± 0.00176` | `0.02653` | **0.6431** / **90.47%** | 245,655 (`30.0`) | **176,800** (`21.6`) |
| 48-slot | Wiki | `32+32` (`tail`) | **`0.05954 ± 0.00184`** | `0.02282` (`−14.0%`, `z=−2.32`) | 0.6608 / 90.38% | **156,304** (`19.1`, `−36%`) | 295,410 (`36.1`, **`+67.1%`**) |
| 48-slot | Code | `48+0` (`off`) | `0.01259 ± 0.00069` | `0.00567` | 0.2387 / 97.77% | 367,705 (`44.9`) | **166,222** (`20.3`) |
| 48-slot | Code | `32+32` (`tail`) | **`0.01157 ± 0.00072`** | `0.00465` (`−18.0%`, `z=−1.47`) | **0.2069** / **98.12%** | **235,095** (`28.7`, `−36%`) | 322,722 (`39.4`, **`+94.2%`**) |
| 32-slot | Wiki | `32+0` (`off`) | `0.06820 ± 0.00189` | `0.03148` | 0.7172 / 90.22% | 282,744 (`34.5`) | **296,429** (`36.2`) |
| 32-slot | Wiki | `24+16` (`tail`) | `0.06321 ± 0.00181` | `0.02649` (`−15.9%`, `z=−3.62`) | 0.7117 / **90.45%** | 211,544 (`25.8`, `−25%`) | 398,840 (`48.7`, **`+34.5%`**) |
| 32-slot | Wiki | `16+32` (`tail`) | **`0.05786 ± 0.00170`** | `0.02114` (`−32.8%`, `z=−7.33`) | **0.6384** / 90.24% | **153,595** (`18.8`, `−46%`) | 557,304 (`68.1`, **`+88.0%`**) |
| 32-slot | Code | `32+0` (`off`) | `0.01309 ± 0.00070` | `0.00617` | 0.2318 / 97.90% | 386,766 (`47.2`) | **323,602** (`39.5`) |
| 32-slot | Code | `24+16` (`tail`) | `0.01157 ± 0.00060` | `0.00465` (`−24.7%`, `z=−4.10`) | 0.2094 / 98.08% | 287,303 (`35.1`, `−26%`) | 469,768 (`57.4`, **`+45.2%`**) |
| 32-slot | Code | `16+32` (`tail`) | **`0.01076 ± 0.00055`** | `0.00383` (`−37.9%`, `z=−4.00`) | **0.1851** / **98.13%** | **193,558** (`23.6`, `−50%`) | 707,504 (`86.4`, **`+118.6%`**) |

- **Pure iso-SSD decomposition (`32+32 tail` vs `32+0 off`, `+1.2 GiB` extra RAM,
  identical SSD I/O):**

| Dataset | `32 T1 + 0 T2` (`off`) | `32 T1 + 32 T2` (`tail`) | Added KLD Δ (`z`) | Stand-ins Δ | SSD misses Δ |
|---|---:|---:|---|---:|---:|
| WikiText | `0.06820` (`296,429` SSD) | **`0.05954`** (`295,410` SSD) | **`−27.5%`** (`z=−5.34`) | **−44.7%** | −0.3% |
| Code | `0.01309` (`323,602` SSD) | **`0.01157`** (`322,722` SSD) | **`−24.7%`** (`z=−2.32`) | **−39.2%** | −0.3% |

- **Key takeaways (do not re-litigate iso-RAM 2-bit Tier-2):**
  1. **Tail compression works; primary ranks cannot use 2-bit:** At fixed Tier-1
     (iso-SSD `32+32` vs `32+0`), true 2-bit experts clearly beat HotRod stand-ins
     (`−27.5%` added WikiText KLD, `−24.7%` Code), but 2-bit (`~11.5%` weight NMSE)
     cannot serve primary ranks 0–3 (`all` blew up KLD by `+0.0230`).
  2. **Iso-RAM `tail` inflates SSD I/O (`+34.5%` to `+122.4%`):** Locking Tier-2 to
     `tail` prevents it from ever eliminating a primary SSD miss; shrinking Tier-1
     to fund it pushes more rank 0–3 misses to disk and triggers HotRod's sunk-cost
     rule (`m >= 1 → 0.5× budget`) on more layers (`+5` to `+7` extra expert
     reads/tok at 80 slots ≈ `10–14 ms/tok` on a 2.2 GB/s SSD—worse than keeping
     80 Tier-1 slots and lowering HotRod budget from `0.02 → 0.01`).
  3. **Extra RAM beats Tier-2 on SSD-bound hosts:** Even with `+1.2 GiB` above 32
     slots, spending it on `+16` Tier-1 slots (`48+0`) cuts SSD misses `~40%–49%`
     (`296k → 177k` WikiText, `324k → 166k` Code), beating 2-bit Tier-2 on decode
     speed whenever the host is SSD-bound.
  4. **When to revisit:** Only if funded from spare RAM on 32–64 GB+ hosts where
     Tier-1 has already hit diminishing returns, or with a higher-precision (~3-bit)
     tier able to absorb rank 2–3 misses and actually reduce SSD I/O.

## Audit sweep: Phases 1–4 (2027-01-01)

Commit `e0e5d298` (interleaved 2-round M4 Air A/B, 75 s cool-downs, 96 slots,
`STOWAWAY_PREFILL_ANE=off`, 0 swap growth):

- **Phase 2 memory lifecycle (shipped):** Finer `allowedExpertCacheSlots` rungs
  (and removing slot count from `runtimeProfileHash`), streaming 1–4 MiB
  `F_NOCACHE` snapshot save/restore with running SHA-256, synchronous per-layer
  KV + QSA resize purge (peak spike reduced from all layers to 1 layer), and
  opt-in `STOWAWAY_PREFILL_HEAP_ALIAS=1` (bit-identical `MTLHeap` aliasing for
  disjoint prefill scratch buffers, default `0`).
- **Phase 3 bit-identical speedups promoted to default `1`:** Both passed
  16/16 byte-identical golden checks (`qwen4-4`, `gemma4-4`, `ornith-4`,
  `inkling-nvfp4`):
  - `STOWAWAY_PREFILL_SMALL_ROW_MOE=1` (1–8 row small-row MoE GEMV + dual-half
    phase-1 loader + `out_d` TG union): cut `prefill_routed_tile` GPU time by
    **23.0%** (`1,509 → 1,161 ms` on 286-token turns; cold wall time stayed
    SSD-bound at `7.53 → 7.50 s`, lowering GPU heat/energy).
  - `STOWAWAY_PLE_LRU=1` (16 MiB decoded-row FP16 LRU cache + early
    `beginPLEGather` before `embedCB`): lifted decode **+2.0%** (`13.39 → 13.65
    tok/s` on 32-token greedy turns; `gap sample->embed` `13.1 → ≤10.6 ms`).
- **Phase 3.1 `STOWAWAY_PREFILL_DEMAND_PREFETCH=1` (kept default `0`):**
  Byte-identical across 16/16 goldens, but regressed cold 286-token prefill
  (`7.50 → 7.77 s`, +270 ms) because queuing all 20 batches upfront into
  `PrefillExpertStager` with 0 resident tiles added head-of-line SSD contention
  and 6.5 GB of cache-seeding `memcpy`. Deferred until refined with a warm-turn
  resident gate and bounded lookahead.
- **Phase 4.1 Tempo Phase 3B selective exact rollback (`--tempo-rollback`,
  default off):** Teacher-forced `kvdump`/`kvscore` (`ctx=1024`, `scored=128`,
  96 slots, budget `0.02`, `--tempo-rollback-p 0.65`) cut mean KLD by **30.9%**
  on code (`0.0343 → 0.0237`, max `0.371 → 0.274`, `57/127` rollbacks) and
  **33.3%** on prose (`0.0144 → 0.0096`, `same top` `95.3% → 98.4%`, `38/127`
  rollbacks). However, `p=0.65` rolled back 52–59% of tokens on raw 96-token
  generation (`17.43 → 10.91 tok/s`, slower than exact due to 30-layer GDN
  checkpoint + replay); use tighter thresholds (`p=0.35–0.45` or
  `STOWAWAY_TEMPO_ROLLBACK_MIN_REGRET`).

## Tried and dropped

The `archive/` tags named here were not published.

| What | Result | Why |
|---|---|---|
| **Other builds** | | |
| UD-Q3_K_XL, 96 slots | HotRod off: KLD 0.0553 WikiText, 0.0108 code. At 0.05: 0.0798 and 0.0160 | at 0.05 it is 11-14% faster on code than Q4 at 80 slots with the same WikiText KLD, but worse on code |
| UD-Q2_K_XL, 112 slots | 0.0973 WikiText with HotRod off | worse than Q4 at 0.05 and no faster than Q3 under HotRod |
| ISTA-DASLab's GSQ-RCO IQ3_S | not better | higher KLD than Q4 |
| NVIDIA's NVFP4 checkpoint (tag `archive/qwen4-nvfp4`) | speed +2 to +10%, KLD +19 to +54% against UD-Q4_K_M | the speed does not pay for the loss |
| A custom quant from the BF16 weights (tag `archive/qwen4-custom-quant`) | not better | no mix matched Unsloth's file |
| Hybrid: the GGUF's experts, calibrated 4-bit for the rest | 0.1051 WikiText with HotRod off; 0.1261 at 0.05 with 96 slots | worse at every budget for ~10% more warm speed |
| Calibrated 4-bit experts, 8-bit for the rest | 0.063 against the GGUF's 0.040, before the rope fix | the GGUF spends ~0.5 bits a weight more on experts |
| Q8_0 n-gram table (21.7 GB), 88 slots | at 0.04: 0.0136 code, 0.0687 WikiText, against 0.0133 and 0.0706 | no measurable change in KLD or speed |
| 6-bit instead of 8-bit resident weights, HotRod off | 0.0107 code (+54%), 0.0488 WikiText (+33%) | an estimated 10% speedup is not worth it |
| **HotRod** | | |
| A budget or slot count per layer (tag `archive/cortex-hotrod-layers`) | not better | missed its quality goal at today's speed before the cache/prefetch overhaul (byte-budgeted `qwen4-sensitivity` slots later won when paired with unpoisoned Ghost-LFU and regret-aware knapsack) |
| Quadratic routing-weight cost (`w_i^2` scaling) (12-25) | 96 slots, 0.04: 18.04 / 18.52 / 17.49 tok/s, KLD 0.0579 WikiText / 0.0123 code vs 0.0570 / 0.0122 linear | marginally faster, but regressed KLD on both datasets; removed |
| Bounded `4 * Δ(sigmoid + selection_bias)` cost on Inkling 2 Mini (`TINYTITAN_HOTROD_SIGMOID_BIAS=1`, off by default) (12-25) | Swift Inkling 2 Mini, 48 slots, budget 2.0: KLD 0.0155 vs 0.0143 baseline (+12% added KLD) | the bounded ≤4 ceiling let extra tail substitutions through under Inkling's raw-logit budget scale; kept off by default pending a dedicated Inkling pass |
| Dynamic shared-pool LFU across equal-size layer classes (12-25) | offline trace replay across 4 traces: lost to static sensitivity-aware slots | cross-layer competition evicted high-damage layer working sets |
| SVD low-rank residual sketch of all experts (12-25) | 98.2–99.6% L2 reconstruction error at rank 16–32 | SwiGLU expert matrices are nearly full-rank |
| Never replacing the top two picks; weighting a stand-in by its own score | 0.0135-0.0143 code at 0.05, against 0.0137 and 0.0140 for the normal rule | within run-to-run variation |
| Leaving a missing expert out | 0.0181 code at 0.05 | clearly worse than a stand-in |
| **Decode** | | |
| 2-bit Lloyd-Max Tier-2 victim cache (`TINYTITAN_TIER2_POLICY=tail\|all`, unmerged branch `exp/phase4-lloyd-max-study` @ `aed73fe7`) (12-28) | `all`: +0.0230 WikiText KLD (`z=+7.17`). Iso-RAM `tail` (80 / 48 / 32 slots): −14% to −38% added KLD, but +35% to +122% SSD misses | 2-bit cannot serve ranks 0–3, so `tail` cannot save SSD reads and shrinking Tier-1 explodes primary SSD misses ([above](#phase-4-2-bit-lloyd-max-tier-2-victim-cache--iso-ram-negative-result-2026-12-28)) |
| Shared-scratch decode admission bypass (`TINYTITAN_ADMISSION_BYPASS=lfu\|2hit`, unmerged branch `feat/admission-bypass` @ `7c6cf56e`) (12-28) | Exact mode: −0.34 to −0.89 pp hit %, +525 to +1,407 MiB SSD reads. 80-slot vision HR `0.02`: `lfu` KLD +7.8% WikiText / +10.0% code; `2hit` KLD wash (`\|z\| ≤ 0.64`), +1,403 MiB SSD reads | HotRod `0.02` already absorbs ~94% of rank 4–7 tail misses; surviving misses have short-term burst reuse, and `lfu` sticks on topic/chunk shifts ([above](#decode-admission-bypass--negative-result)) |
| Prompt-lookup drafts | not better | too little of a reply repeats earlier text |
| More slots in early layers (`TINYTITAN_SLOT_LAYOUT`) | hit rate 0.7280 against 0.7283 on code | no gain |
| Spinning without sleeping | warm 16.5 → 14.9 tok/s, code 15.0 → 12.0 | the GPU's own work gets slower |
| An awake buffer across the expert reads (tag `archive/awake-through-ssd`) | at 0.04: -1.3% on code, or -0.2% on a queue of its own | does not help decode |
| A GPU thread that spins through the CPU's work, as Splash does | nothing over the awake buffer | needs a private Metal feature |
| Committing the expert buffer early, behind a CPU signal | not built | Splash measured it: it starts 106-170 µs after the signal |
| Faster unpacking in the 8-bit kernels | 23.26 → 23.18 ms | they already run at 88-96 GB/s |
| Fixed-shape 8-bit kernels; 2 or 4 rows a group in the expert down kernel | no change; 7.63-8.50 ms against 5.90-6.18 | noise; slower |
| **Reading prompts** | | |
| Matrix-unit kernels for the gates (`TINYTITAN_PREFILL_GATES_MPP=1`, opt-in) | first token 0.6-2% sooner, KLD 0.0367 → 0.0375 | changes output for almost nothing |
| Less scratch memory in the expert kernel (tag `archive/qwen4-kernel-quickwins`) | 9,212 tokens: 47.18 → 46.58 s (-1.27%), same output | too small; not merged |
| **Memory** | | |
| Emptying a cache slot in place | `madvise` could lose live data; Metal's purgeable state freed nothing | each slot is its own mapping instead |

`tools/prepare_qwen4_calibrated.py` and `tools/merge_qwen4_snapshot.py` rebuild the
calibrated and hybrid builds.

## Open

- **A slow state.** On 2026-12-04/05 a few requests (4 of 36 on the newest build, 2 of
  36 on the older one) ran with GPU kernels and CPU encoding about twice as slow,
  start to finish. There was no swapping, and the cause was not found. Check for it
  before trusting a single run.
- **88 slots against 80 at HotRod 0.05** made the code prompt 5% slower in both rounds
  (2026-12-06). Not explained.
- **Short turns.** At 86-101 new tokens the GPU is busy for 1.8-2.0 of ~4.2 s. Expert
  reads are the likely rest, not measured.
- **Transient peaks during snapshot restore and long prefill.** Pre-reserve
  elastic slot retirement, active `QSAIndexer` buffer retirement
  (`retireQueue`), streaming 1–4 MiB `F_NOCACHE` snapshot save/restore, and
  synchronous per-layer KV + QSA resize purge are now all shipped (2027-01-01),
  alongside opt-in `STOWAWAY_PREFILL_HEAP_ALIAS=1` for chunked prefill scratch.
- **6-bit for some tensors only**, or rounded with an importance matrix, was not
  tried.

## Future R&D notes

Two larger follow-ups were scoped during the 2026-12-25 HotRod study and deferred:

- **`DFlash + Tempo 0.02` and selective exact replay (Phase 3B):** Standalone
  selective exact rollback shipped opt-in (`--tempo-rollback`, 2027-01-01; see
  [above](#audit-sweep-phases-14-2027-01-01)). Combining it with DFlash
  multi-token drafting (`STOWAWAY_DFLASH=1`) remains deferred.
- **Eviction-time 2-bit Tier-2 in-RAM victim cache (Phase 4):** instead of
  dropping evicted 5-bit experts back to SSD, quantize evicted victims in RAM
  with a fast ~2-bit Lloyd-Max / IQ2-class scheme (`0.94 MiB/expert` at `g32`,
  `2.00×` denser than Tier 1) so tail misses compute a low-precision copy of
  the *right* expert at RAM speed rather than substituting a *wrong* 5-bit
  expert. Evaluated 2026-12-28 ([above](#phase-4-2-bit-lloyd-max-tier-2-victim-cache--iso-ram-negative-result-2026-12-28)):
  **No-Go for iso-RAM 2-bit** (shrinking Tier-1 inflates primary SSD misses
  `+35%–122%`, while `all` blows up KLD `+0.0230`), but confirmed `−25%–28%`
  added KLD at fixed Tier-1 / iso-SSD — remaining viable only when funded from
  spare RAM on 32–64 GB+ hosts or paired with a ~3-bit tier.
