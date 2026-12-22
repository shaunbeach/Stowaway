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
--ram 11.2 --prompt-cache-ram 0 --hotrod-budget 0.04 --no-mmproj
```

- **It plans 96 expert slots a layer** (11.02 GB). Until 2026-12-16 the same line
  planned 88. The token-embedding table (515 MiB) has since moved out of memory,
  and a step reads only its token's row from disk.
- **`--ram 11.2` is above the launcher's 10 GB recommendation**, and the launcher
  says so.
- **With images** (no `--no-mmproj`), it plans 88 slots at `--ram 11.3`, and 80 at
  11.2.
- **For exact, repeatable output**, leave HotRod off. It is the most accurate mode
  and the slowest on code.
- **For long chats**, `TINYTITAN_ELASTIC_SLOTS=1` keeps memory near the target
  ([below](#elastic-slots)). It is off by default.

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
| off | any | **0.0069** | 98.4% | **0.0367** | 92.5% | 2026-12-05/06, again 2026-12-21 |
| 0.01 | 80 | | | 0.0459 | 91.7% | 2026-12-05 |
| 0.02 | 80 | 0.0115 | 97.9% | 0.0581 | 91.2% | 2026-12-05/06 |
| 0.03 | 88 | 0.0122 | 97.8% | 0.0631 | 90.3% | 2026-12-13 |
| **0.04** (current setup) | 96 | 0.0134 | 97.9% | 0.0670 | 90.2% | 2026-12-21 |
| 0.04 | 88 | 0.0133 | 97.9% | 0.0706 | 90.0% | 2026-12-13 |
| 0.05 (default with `--hotrod`) | 88 | 0.0146 | 97.8% | 0.0754 | 90.3% | 2026-12-13 |
| 0.05 | 80 | 0.0143 | 97.8% | 0.0805 | 89.7% | 2026-12-05/06 |
| 0.05 | 72 | | | 0.0846 | 89.3% | 2026-12-05 |
| 0.05 | 64 | | | 0.0927 to 0.0938 | | 2026-12-04/05 |
| unbounded | 64 | | | 0.170 | 85.1% | 2026-12-04 |

- **Going from 88 to 96 slots left the loss on code unchanged** at budget 0.04. On
  WikiText it measured 5% lower.
- **Each 0.01 step down from 0.05 lowers KLD by about 8%.** 0.04 is within 2-4% of
  0.05's speed. 0.03 is 13% slower on the code prompt.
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
| **HotRod 0.04, 96 slots, the current setup** (2026-12-21) | 15.69 / 18.24 / 15.65 |
| HotRod off, 96 slots (2026-12-21) | 11.41 / 14.44 / 7.08 |
| HotRod 0.04, elastic slots, 88 slots (2026-12-15, 4 rounds) | 15.53 / 18.20 / 13.76 |
| HotRod off, 88 slots (2026-12-15) | 10.54 / 13.61 / 6.34 |

HotRod 0.04 writes 2.2× as fast as exact mode from the code prompt, 1.4× after a cold
document and 1.3× after a warm one (2026-12-21, both modes in one session).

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
| A budget or slot count per layer (tag `archive/cortex-hotrod-layers`) | not better | missed its quality goal at today's speed |
| Never replacing the top two picks; weighting a stand-in by its own score | 0.0135-0.0143 code at 0.05, against 0.0137 and 0.0140 for the normal rule | within run-to-run variation |
| Leaving a missing expert out | 0.0181 code at 0.05 | clearly worse than a stand-in |
| **Decode** | | |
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
- **Elastic slots react late.** When the K/V grows, both stores exist for a moment,
  which caused the one sample over target. Freeing slots first is not built.
- **6-bit for some tensors only**, or rounded with an importance matrix, was not
  tried.
