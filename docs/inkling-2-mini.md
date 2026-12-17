# Inkling 2 Mini

Notes on [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
in Stowaway, as of 2026-11-23: what runs, how it was built, what it measures
on the 16 GB M4 Air, and what was tried and left out.

## Status

| Part | State |
|---|---|
| Text chat (prefill, decode, long context) | works |
| Chat template, thinking | works; levels minimal, low, medium, high, extra high render effort 0.1, 0.2, 0.7, 0.9, 0.99 (the template's own map), and plain "on" is its default, high (0.9). Inkling cannot turn thinking off: at effort 0 it still reasoned, and often wrote its whole answer as reasoning with empty content. So "off" (the CLI default, `--thinking off`, or a request that switches thinking off) loads minimal (0.1), which reasons briefly and then answers; the server logs `Stowaway reasoning off_unavailable used=minimal` at load. The template's `max` is 0.99 again, so it is not offered |
| Tool calls | template and reply parser wired in; not yet exercised in a live tool-calling session |
| HotRod (`--hotrod`) | works; budget picked per build (below) |
| Vision | supported, through the model's own mmproj (`clip.vision.projector_type = inkling2v`); see [Images](#images) |
| DSpark draft (`mtp.safetensors`) | **not used**; the converter drops it. See *Speculative decoding* |

Golden targets: `inkling-mixed` (the mixed build) and `inkling-4` (the
all-4-bit build). Both install as `inkling-2-mini_4Bit`, so check the one that
is installed.

## The model, briefly

24 physical layers: a prelude (0-5), a core (6-17) run three times per token
with per-pass low-rank controllers, and a coda (18-23): 48 layer visits and 48
KV caches. Residuals are block attention-residual mixes. Attention uses
factorized projections, short convolutions on K, V, the attention output and
the MLP, a relative-position bias, learned sinks, a sigmoid output gate, q/k L2
clips and log-length scaling on full-attention layers; sliding layers see 1,024
tokens. 128 experts per layer, top 8, sigmoid router with a selection bias and
route scale 8. Final logit softcap 30.

The vendor checkpoint stores experts as NVFP4 (layers 0-19) and MXFP8 (20-23),
the rest as BF16.

## Builds

The daily install is the **NVFP4 build**: layers 0-19's experts as the
checkpoint ships them (NVFP4: E2M1 codes, one E4M3 scale per 16 values, one
fp32 scale per matrix), layers 20-23 re-quantized to affine 4-bit, the
attention projections, embedding and head at affine 8-bit.

```bash
python3 tools/prepare_inkling2.py --bits 4 --dense-bits 8 --experts nvfp4 --output <snapshot>
TinyTitanRepack --input-snapshot <snapshot> --model-id inkling-2-mini --output <install>
```

`--experts nvfp4` keeps the vendor's bytes (gate and up rows de-interleaved;
one expert per layer is re-decoded and compared exactly before writing).
Without it every expert is re-quantized to affine groups of 64 at `--bits`,
which adds about 9% relative weight error. `--dense-bits` sets the attention
projections, embedding and head (16 keeps the projections in BF16). NVFP4
occupies the same expert slot as affine 4-bit (4.5 bits a weight), so the
expert cache, streaming and memory budget are unchanged; the NVFP4 kernels
(`moe_phase1_wide_gate_up_act_nvfp4`, `moe_phase2_down_reduce_nvfp4`, and the
prefill sgmm kernels under function constant 121) are faster than the affine
ones in a microbenchmark (0.348 against 0.419 ms a layer visit).

Quality is the mean KL divergence from an 8-bit build (the reference; it has
~0.5% weight error of its own, a floor under the NVFP4 numbers),
teacher-forced over 320 positions each of prose and code after 2.3k/3.5k-token
prompts, HotRod off:

| Build | Size | KL prose / code | Same top token |
|---|---|---|---|
| all 4-bit (affine) | 14 GB | 0.037 / 0.033 | |
| mixed (affine 4-bit experts, 8-bit rest) | 15 GB | 0.018 / 0.015 | 95.6 / 97.8% |
| **NVFP4** (vendor experts, 8-bit rest) | 15 GB | **0.005 / 0.009** | **98.4 / 98.4%** |

Builds kept on the external drive: the mixed and all-4-bit installs in
`tinytitan/backups`, the NVFP4 source install in `LLMs/inkling-2-mini_nvfp4-d8`.

## HotRod on Inkling

HotRod replaces an uncached expert with the best cached one when
`routing weight × logit gap ≤ budget`, never at rank 0, in decode only. With
`--hotrod` alone the budget follows the build: **2** on the NVFP4 build, 1 on
the mixed build, 0.25 on all-4-bit. `--hotrod-budget` overrides it.

Measured 2026-11-23 on the internal drive: KL from the 8-bit reference (prose /
code) and decode speed averaged over a code prompt and a 3.7k-token prompt,
two interleaved rounds:

| Budget | Mixed: speed, KL | **NVFP4: speed, KL** |
|---|---|---|
| 1 | 9.3 tok/s, 0.031 / 0.024 | 9.9 tok/s, 0.029 / 0.020 |
| **2** (NVFP4 default) | 10.7 tok/s, 0.046 / 0.030 | **11.0 tok/s, 0.039 / 0.028** |
| 3 | 11.2 tok/s, 0.063 / 0.044 | 11.5 tok/s, 0.049 / 0.036 |

With HotRod on, its substitutions dominate the drift, so NVFP4's lead is
smaller than with it off; NVFP4 is ahead on both axes at every budget. 320
positions and HotRod's run-to-run variation make about ±0.003 KL noise.

HotRod output is not reproducible run to run: a finished prefetch counts as
cached, so which expert stands in depends on I/O timing. Compare outputs with
HotRod off.

## Speed work

Measured on the internal drive with a 3,682-token prompt.

- **Prefill**: about 56 s at the start, 24-25 s now (tiled flash attention,
  batched controller and dynamic-tap kernels, MPP projections for the mixed
  widths).
- **Decode attention**: split-K across the context, 4.09 → 4.56 tok/s at 3.7k
  and 3.36 → 3.92 at 12k (all-4-bit, HotRod off).
- **The router wait** (`CompletionSpinner`): each of the 48 visits makes the
  CPU read the router before it can send the layer's experts, and Inkling has
  no shared expert to fill that gap. Waking on a GPU-signalled event instead
  of `waitUntilCompleted`: +10% (HotRod off) and +13% (HotRod on), output
  identical. `TINYTITAN_DECODE_WAIT=block` restores the old wait.

- **Staged commits**: each layer's attention side (~40 kernels) was encoded
  into one command buffer and committed at the end. Committing it at seven
  stage boundaries lets the GPU start while the rest is still being encoded;
  the same work then took ~55 instead of ~97 ms of GPU-busy time a token.
  +28% (code prompt) and +33% (3.7k) with HotRod, +8% without, output
  identical. `TINYTITAN_INKLING_STAGED_COMMITS=0` restores the single buffer.

- **Fused controllers** (upstream TinyTitan's `control_down` idea): each of
  the ~96 loop controllers a token went from five dispatches to two, written
  to be bit-identical. +8% with HotRod off; neutral with HotRod on, where GPU
  time is no longer the limit. `TINYTITAN_INKLING_FUSED_CONTROLLER=0`
  restores the five.

- **Shared K/V loads in decode attention** (2026-12-16, 8-bit K/V only, that is
  `TINYTITAN_INKLING_KV8=1`): each of the 24 query heads loaded and dequantized
  the keys and values of its KV head by itself; now the three heads that share
  a KV head share one load. Every fp32 partial is bit-identical, and so is the
  text (Swift Inkling, HotRod off, four prompts up to 22,746 tokens). Swift
  Inkling in the server, `--ram-budget 11G --hotrod-budget 1`, 256 tokens a
  reply, means of three interleaved rounds, off / on:

  | Prompt | Attention, GPU ms a token | Decode tok/s |
  |---|---|---|
  | 1,729 (cold cache) | 3.92 / 2.53 | 11.84 / 11.81 |
  | 4,297 | 4.61 / 2.89 | 13.15 / 13.39 (+1.9%) |
  | 18,371 | 10.37 / 5.88 | 12.48 / 13.16 (+5.4%) |

  A fourth round (the first run) is left out: another program was busy and
  stages this does not touch ran 10% slower in its "on" arm. With it, +1.5%
  and +3.5%. 16-bit K/V keeps the per-head kernel, which is as fast there.
  `TINYTITAN_INKLING_SHARED_KV=0` restores it for 8-bit too.

- **Prefill experts, 64 rows a tile** (2026-12-16): the batched expert kernels
  unpacked an expert's weights once for every 32 prompt rows, now once for
  every 64; a simdgroup whose rows lie past the end of an entry skips its
  products, and NVFP4 weights are unpacked four at a time. On real layer 5
  weights the kernel pair runs 1.12x (256 rows an expert) to 1.25x (a
  500-token turn) faster with every output bit equal. Swift Inkling in the
  server, same settings as above, means of three interleaved rounds, before /
  after:

  | Prompt | Experts, GPU s | Time to first token |
  |---|---|---|
  | 485 | 2.58 / 2.16 | 7.22 / 7.04 s (-2.5%) |
  | 1,729 | 7.34 / 6.36 | 19.43 / 18.51 s (-4.7%) |
  | 4,297 | 16.37 / 14.44 | 29.08 / 27.25 s (-6.3%) |
  | 8,478 | 31.40 / 27.55 | 55.46 / 51.69 s (-6.8%) |

  Every family with batched experts uses these kernels: Qwen4 UD-Q4_K_M took
  14.62 / 14.04 s at 3,187 tokens and 43.83 / 42.28 s at 8,521 (two rounds).
  The goldens of Qwen4, Inkling NVFP4, Ornith, Qwen 3.6 and Gemma 4 are
  identical.

Tried on 2026-12-16 and not kept:

- **Prefill experts on Apple's MPP `matmul2d`**: 1.08-1.13x the old kernel on
  a 4k chunk, no faster than the 64-row tiles above, and ~3% of the outputs
  differ.
- **The decode awake buffer in Inkling's loop** (Qwen4's gain of 7-13% on
  code): no gain at any of five prompt lengths, three rounds each (13.52 off,
  13.28 on at 4,297 tokens; 13.28 and 13.20 at 8,478).

Where a decode token goes now (mixed, HotRod 1, 3.7k), timed stage by stage
(`TINYTITAN_KERNEL_SPLIT=1 TINYTITAN_KERNEL_STATS=1`), GPU ms a token:

| Stage | ms |
|---|---|
| experts, gate/up (phase 1) + cached-hit pass | 17.2 |
| q / r / gate projections | 11.0 |
| experts, down + weighted sum (phase 2) | 6.7 |
| attention-side controllers, depth mix, norms | 4.8 |
| output projection | 4.0 |
| attention (split-K) | 3.8 |
| MLP-side convolution, depth mix, controllers | 3.4 |
| k / v projections | 3.0 |
| K/V convolutions and cache store | 2.2 |
| router and next-layer guess | 1.8 |

About 58 ms plus ~5 ms for the head, against ~105 ms a token of wall time;
the rest is SSD reads for missed experts and ~200 µs a visit of CPU planning
and command submission. The large weight readers already run at roughly
70-90 GB/s; the small-op stages (controllers, mixes, convolutions, router,
~12 ms) are where upstream TinyTitan's Inkling fusions apply. A buffer parked
on a CPU-signalled event starts no sooner than a fresh commit (185 vs 192 µs),
so removing the per-visit CPU step needs expert selection on the GPU.

## Memory

Measured 2026-11-28 on the M4 Air, NVFP4 install, `--ram-budget 7G --hotrod`,
a conversation grown to 5k, 10k, 18k and 34k tokens, the server's own
footprint figure after each reply (`GET /metrics`), two interleaved rounds.

- **Compact rings** (on by default, `TINYTITAN_COMPACT_RINGS=0` restores the
  old rings). The 40 sliding-window visits used to keep a ring of the 1,024-row
  window plus room for a 4,096-token prompt chunk each: 5,120 rows, ~800 MiB in
  all. They now keep the window plus 64 rows, and a chunk is read against one
  shared ring laid out as each ring used to be (its window copied in before,
  the new window copied back after), so the kernels see the same rows in the
  same places. Footprint 610-620 MiB lower at every length (8,910 -> 8,298 MiB
  at 5k, 10,398 -> 9,759 at 34k), prefill and decode unchanged (34k turn:
  167.9 vs 169.3 s prefill, 10.5 vs 10.7 tok/s), golden byte-identical.
  Snapshots hold the same rows as before, so saved prompt-cache entries stay
  valid.
- **8-bit K/V** (opt-in, `TINYTITAN_INKLING_KV8=1` with `--kv-bits 8`). The
  attention kernels read 16- or 8-bit rows (KVCacheManager's group-64 affine
  layout); the 16-bit path is unchanged. It halves the 8 full-attention
  visits' growth (32 -> ~17 KiB a token) and the rings, but it changes
  output. Teacher-forced against the 16-bit cache over the last 1,024
  positions of the docs corpus (`TinyTitanBench kvdump`/`kvscore`, noise floor
  exactly 0): mean KLD 0.044 ± 0.010 and 96.6% same top at 16k tokens, 0.029
  ± 0.005 and 97.2% at 32k -- most positions identical (median ~0), a few far
  apart (p99 0.56-0.75). That is about what HotRod at budget 2 costs, so it
  stays opt-in (decided 2026-11-28). Upstream's finer groups (32 values) did not help: 0.044 and
  0.036.

  Long contexts, 2026-11-30 (wikitext-2 prose, last 1,024 of the context
  scored, same tool): IQ3_S 0.0067 / 98.6% same top at 64k and 0.0153 /
  98.4% at 100k; NVFP4 0.0076 / 98.7% at 64k. The same NVFP4 scores 0.03-0.04
  on the docs corpus, so most of November's figure is the text, not the model.
  Speed at 80k tokens (server, NVFP4 `--hotrod-budget 1`, two rounds): decode
  7.72 vs 7.55 tok/s and prefill 85.6 vs 85.3 tok/s, 8-bit vs 16-bit -- no
  speed to gain. What it buys is memory: the server peaked at about 9.3 GB
  against 10 GB at 80k tokens under `--ram 10`.
- **K/V memory follows the context** (2026-11-30). Full-attention stores grow
  in 16k steps past 32k (doubling had an 80k-token run holding room for 131k)
  and shrink when a request starts far below them (a client compacting back
  to 14k), and a replaced store is emptied as soon as the GPU is done with it.
  Before that, under the server's prompt cache every replaced store stayed
  resident until the request ended: an 80k prompt held 3.3 GiB of them, which
  macOS compressed into swap. Each growth step still holds old and new stores
  for a second or two (about +2 GB at 64k -> 80k, 16-bit).

## Code tail, slots and the residency set (2026-12-06)

Measured on the internal drive with 8-bit K/V (`TINYTITAN_INKLING_KV8=1`),
the build from 5f137269's sources.

**Code tail.** KL divergence from llama.cpp's UD-Q4_K_XL (Unsloth,
sha256 e6427665..., the release's NVFP4 experts with Q8_0 elsewhere),
teacher-forced over the six C/Python tasks' reference solutions and hidden
tests cut to four 4,096-token chunks (8,188 positions scored; the reference
puts p >= 0.98 on its top token at 6,536 of them), `TinyTitanCLI --kld-base`
at the slots each setup runs:

| Setup | Slots | Mean KLD | p99 | p99.9 | Same top | Flips at ref p >= 0.98 |
|---|---|---|---|---|---|---|
| NVFP4, HotRod off | 64 | 0.0038 | 0.074 | 0.31 | 99.10% | 0 |
| NVFP4, HotRod 1 | 64 | 0.0093 | 0.175 | 0.55 | 98.38% | 0 |
| NVFP4, HotRod 1 | 72 | 0.0093 | 0.174 | 0.64 | 98.42% | 1 |
| IQ3_S, HotRod off | 112 | 0.0109 | 0.207 | 0.58 | 98.07% | 0 |

The one flip (72 slots: `rb_pop` for `rb_get`, reference p 0.998) is not in
the 64-slot run; HotRod's stand-ins depend on I/O timing, so one flip in two
runs is run-to-run variation, not a cost of more slots.

**Residency set** (`tools/speed-check.sh`, two interleaved rounds, 75 s
cool-downs, greedy, 256 tokens; decode tok/s for the cold document, the warm
document and the code prompt). NVFP4 HotRod 1 at 64 slots: on 11.05 / 13.31 /
11.00, off (`TINYTITAN_RESIDENCY_SET=0`) 10.78 / 13.09 / 10.61, the same hit
rates and peaks (9.2-9.7 GB). IQ3_S HotRod off at 112 slots: on 10.80 /
12.86 / 12.71, off 10.67 / 12.97 / 12.77, within the run-to-run spread, and
the output byte-identical in all four runs.

**72 slots.** The NVFP4 client setup (`--ram 11 --hotrod-budget 1`) plans 64
slots because the prompt cache's RAM tier takes 0.5 GB; with
`--prompt-cache-ram 0` the same `--ram 11` plans 72 (estimate 10.99 GB).
64 against 72 slots, HotRod 1: 10.87 / 13.12 / 10.47 against 11.11 / 13.55 /
10.93 tok/s (+2.2 / +3.3 / +4.3%), code hit rate 96.8 -> 97.5%, peak about
9.5 -> 10.4 GB, code KLD unchanged (above).

**Switching models.** One server (`--models-dir`, `--ram-budget 11.2G
--hotrod`, no prompt-cache RAM, no projector) alternating Qwen4 UD-Q4_K_M
(88 slots) and Inkling (80 slots), a short generation each: the slot buffers
take turns (6.86 GB for Qwen4, 8.46 GB for Inkling, `footprint`'s
MALLOC_LARGE) and never add up, and a switch takes 1-3 s. After a one-time
step on the first round trip (Qwen4 +210 MiB, Inkling +56 MiB) the steady
footprint stayed flat over four round trips: Qwen4 11,309-11,310 MiB on
visits 2-5, Inkling 10,837-10,865 MiB on visits 2-4.

## Tried and left out

**Shaving the CPU's part of each layer visit. Measured 2026-11-28, nothing
worth changing.** NVFP4, `--hotrod`, 48 slots, a 4.2k-token prompt, 256
tokens (~12 tok/s, 83 ms a token, ~59 ms of it GPU). Of the ~0.29 ms the GPU
idles between each router and its experts (12.7 ms a token), temporary
per-step timers put ~1.9 ms a token on the CPU (cache plan 0.56, `F_RDADVISE`
0.53, the HotRod rule 0.30, encoding ~0.4) and ~10 ms on the SSD: 8.5 ms of
synchronous reads for experts HotRod will not stand in for (rank 0), 1.5 ms
waiting on prefetches. The attention side's encoding (~210 us a visit) runs
while the GPU works through the stages already committed; the GPU waits on it
~0.45 ms a token. The read hints pay for themselves: with
`TINYTITAN_RDADVISE_POLICY=off` the SSD wait rose ~2 ms a token and decode
fell in both interleaved rounds (11.71 -> 11.47, 12.06 -> 11.65 tok/s). What
CPU is left (~1.3 ms) is below run-to-run noise (~3%). It also means expert
selection on the GPU would save only that CPU share unless it stands in for
the missing rank-0 experts too; the lever is fewer misses (more slots, better
prefetch) or more stand-ins (a quality cost).

**One command buffer per token (upstream TinyTitan's event routing,
`fd29609c`). Skipped 2026-11-28, measured, not built.** Upstream encodes a
whole decode token as one command buffer: at each router the GPU signals an
event and waits for the CPU's reply, so no buffer is committed per visit
(+9% on their M3: 8.3-8.6 -> 9.1-9.3 tok/s at 76 slots). Here, NVFP4 with
`--hotrod` and 48 slots (`--ram 7`), a 4.2k-token prompt, 256 tokens:
87.2 ms a token (11.5 tok/s), of which ~14 ms is the GPU idle at the 48
router-to-experts steps (0.30 ms each) and ~11 ms waiting on SSD reads for
missed experts. Event routing removes only the commit-to-start part of the
first, at most ~5 ms, and an earlier microbenchmark found a buffer parked on
a CPU-signalled event starting no sooner than a fresh commit (185 vs
192 us); the spin-wait and staged commits already took the share upstream
gained. It would also have meant reworking the shared MoE encode (Ornith and
Qwen use it) so expert slots are filled in after encoding. Expert selection
on the GPU, which could remove most of the ~14 ms, is left open.

**Speculative decoding (the bundled DSpark draft).** The 3-layer draft was
replayed in Python (vLLM's `vllm/models/inkling2/nvidia/dspark.py`) over
Inkling's own hidden states: it accepts 2.24 of 7 drafted tokens on code and
1.10 on prose (2.75 / 2.09 tokens per verify pass). Verifying 8 tokens touches
3.3x the experts of one. Stowaway's batched prefill path is far too slow as a
verifier (2/4/8 tokens: 624 / 1,013 / 1,425 ms against 140 ms for a decode
step), and a purpose-built multi-token decode path would gain 1.2-1.5x at best,
greedy only. Parked.

**Speculative decoding (incoai's DFlash2 drafter), 2026-12-14.** A
purpose-built multi-row verify pass was built (branch `inkling-dflash2`):
output byte-identical to decoding without it, 3.5 tokens per pass on code in
the offline replay, but 9.1 against 11.7 tok/s at HotRod 1, because each
checked row still runs decode's single-token expert kernels. Stopped; details
and the remaining lever in [inkling-dflash2.md](inkling-dflash2.md).

**Strata-HotRod's learned look-ahead and read-ahead policies** (interleaved
A/B, two rounds, mixed + HotRod 1):

| Idea | Result |
|---|---|
| online low-rank correction to the router's guess (offline replay) | under 1% more of the must-read experts guessed; the plain guess already covers 91% of misses in its top 8 |
| read only guesses a stand-in would not serve | 3-7% slower: the skipped reads were warming the cache for later passes and tokens |
| 2 or 3 reads per layer | 2-20% slower: reads queue and arrive late |
| reading two visits ahead | +5% on a short prompt, -2% at 3.7k |

The prefetch stays at one read, one visit ahead.

## Open

- Layers 20-23 at their native 8-bit (MXFP8): the install format has one
  expert slot size for every layer, and 8-bit experts need twice the slot.
  Per-layer slot sizes would unlock it (and a vendor-exact BF16 reference
  build, which needs the same).
- Upstream TinyTitan's remaining small-op fusions (depth mix with its norm,
  K/V finish, residual inside the post-convolution): ~1-2 ms of GPU a token
  each, which only shows with HotRod off. With HotRod on a ~108 ms token is
  ~62 ms GPU, ~25 ms waiting on SSD reads for missed experts and ~18 ms of
  per-layer CPU planning and encoding (164 µs of encoding a visit, one
  compute encoder per dispatch).
- `golden-baseline.sh --server inkling-mixed` reports a mismatch that is only
  presentation: the server returns the thinking as reasoning, the CLI prints it.
- HotRod reproducibility (stand-ins chosen only from the cache as it stood
  when the layer began).

## Short prompts

Reading a short prompt is mostly expert reads: at `--ram 8` (48 slots) 61-72%
of the time is SSD wait at ~2.1 GB/s, and 20-160 tokens need 1,000-2,050 expert
reads. Two changes (2026-11-24; output byte-identical, writing speed and
HotRod stand-ins unchanged):

- **Early reading starts at 768 tokens** instead of 256
  (`PrefillExpertStager.inklingMinimumChunkTokens`). Below that, half of what it
  read was never used. Wall seconds before / after at 48 slots: 276 tokens 9.2 /
  5.8, 398 9.0 / 6.1, 641 9.0 / 7.2. At 72 slots: 6.6 / 4.4, 6.4 / 4.7, 6.7 / 6.2.
- **A chunk keeps the experts it just used** (`beginChunkRetention`), since the
  core layers run three times. Below 768 tokens only; -0.3 to -0.6 s on 22-392
  tokens (4 runs each). Perfect foresight would save 0.5-0.75 s.
  `TINYTITAN_INKLING_CHUNK_RETENTION=0` turns it off.

What is left is mostly necessary reading. `--ram 10` (72 slots) reads a 22-156
token prompt 25-40% faster, except the first one after a start.

## Images

Put the mmproj (F16) at `~/.tinytitan/mmproj/inkling-2-mini.gguf`. Images work
in user messages and in tool results, in all three APIs, and in a continuation
of a cached conversation.

- **Encoder** (`InklingVision.swift`): 23-layer ViT, 20 px patches, class token,
  LayerScale, axial rotary over interleaved pairs (width first). Image rows
  replace token embeddings after `embed_norm` and are not normalized; positions
  are ordinary and attention stays causal. transformers, vLLM, omlx and
  llama.cpp agree on all of this.
- **Checked** 2026-11-24 with `tools/vision_reference.py --inkling`, a torch
  transcription of transformers' model: relative L2 0.003 to 0.007 against fp32,
  where torch bf16 is 0.04 to 0.09. The mmproj equals the vendor checkpoint to
  F16 rounding.
- **Size.** One token per 40x40 pixels, at most 1,296 tokens by default (exactly
  1920x1080; `--image-max-tokens` changes it). Larger images are scaled down,
  which the reference never does; smaller ones are never scaled up.
- **Cost** (M4 Air, `--hotrod --ram 8`): encoding 0.35 s for 653x417, 3.4 to
  4.5 s at the cap. Decode speed is unchanged (10 to 12 tok/s). Footprint
  grows by about 190 MB over the first 17 large images, then stays flat.
- **Known weakness.** Fine detail in a scaled-down Retina screenshot can be
  misread: one of two completed runs returned straight quotes as curly ones.
