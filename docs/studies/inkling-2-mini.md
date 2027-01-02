# Inkling 2 Mini

Notes on [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
in Stowaway: what runs, how to build it, and what it measures on a 16 GB M4 Air.
Measurements are from 2026-11-23 to 2026-12-26; each section gives its date.

## Status

| Part | State |
|---|---|
| Text chat (prefill, decode, long context) | works |
| Thinking | levels minimal, low, medium, high, extra high render effort 0.1, 0.2, 0.7, 0.9, 0.99. Plain "on" is high. Thinking cannot be turned off: at effort 0 the model still reasoned, and often left the answer empty. So "off" loads minimal, and the server logs `Stowaway reasoning off_unavailable used=minimal` |
| Tool calls | work in agent clients. A call whose body does not parse comes back as text |
| HotRod (`--hotrod`) | works; the default budget depends on the build ([below](#hotrod-on-inkling)) |
| Images | work, through the model's own mmproj ([below](#images)) |
| Swift Inkling | a fine-tune with the same architecture. It runs with the same settings |
| Speculative decoding | not used; two drafters were tried ([below](#tried-and-dropped)) |

The recommended build is **NVFP4**: about 14.8 tok/s with `--hotrod` at 48 slots
(default budget 1.0 under calibrated sigmoid-bias scoring), averaged across
1.8k-token document and short code prompts.

**Golden targets:** `inkling-nvfp4`, `inkling-mixed` and `inkling-4` (all-4-bit).
All three look for the folder `inkling-2-mini_4Bit`, so check the target that
matches the installed build. Swift Inkling has no golden target.

## The model

24 physical layers: a prelude (0-5), a core (6-17) run three times per token
with per-pass low-rank controllers, and a coda (18-23). That makes 48 layer visits
and 48 KV caches. Residuals are block attention-residual mixes. Attention uses
factorized projections, short convolutions on K, V, the attention output and
the MLP, a relative-position bias, learned sinks, a sigmoid output gate, q/k L2
clips and log-length scaling on full-attention layers. Sliding layers see 1,024
tokens. 128 experts per layer, top 8, sigmoid router with a selection bias and
route scale 8. Final logit softcap 30.

The vendor checkpoint stores experts as NVFP4 (layers 0-19) and MXFP8 (20-23),
the rest as BF16.

## Builds

The **NVFP4 build** keeps the experts of layers 0-19 as the checkpoint ships them
(E2M1 codes, one E4M3 scale per 16 values, one fp32 scale per matrix). Layers 20-23
are re-quantized to affine 4-bit. The attention projections, embedding and head
are affine 8-bit.

```bash
python3 tools/prepare_inkling2.py --bits 4 --dense-bits 8 --experts nvfp4 --output <snapshot>
~/.tinytitan/bin/TinyTitanRepack --input-snapshot <snapshot> --model-id inkling-2-mini --output <install>
```

Without `--experts nvfp4`, every expert is re-quantized to affine groups of 64 at
`--bits`, which adds about 9% relative weight error. `--dense-bits 16` keeps the
projections in BF16. NVFP4 uses the same expert slot as affine 4-bit (4.5 bits a
weight), so the expert cache and memory plan do not change. Its kernels are
faster in a microbenchmark (0.348 against 0.419 ms a layer visit). Inkling also
installs from a GGUF ([GGUF import](gguf-import.md)).

**Quality.** Mean KL divergence from an 8-bit build, which has ~0.5% weight error
of its own. Teacher-forced over 320 positions each of prose and code after
2.3k/3.5k-token prompts, HotRod off (2026-11-23):

| Build | Size | KL prose / code | Same top token |
|---|---|---|---|
| all 4-bit (affine) | 14 GB | 0.037 / 0.033 | |
| mixed (affine 4-bit experts, 8-bit rest) | 15 GB | 0.018 / 0.015 | 95.6 / 97.8% |
| **NVFP4** (vendor experts, 8-bit rest) | 15 GB | **0.005 / 0.009** | **98.4 / 98.4%** |

**Quality on code, at the slots each setup runs** (2026-12-06, 8-bit K/V). KL
divergence from llama.cpp's UD-Q4_K_XL (Unsloth, sha256 e6427665…, the release's
NVFP4 experts with Q8_0 elsewhere), over C and Python solutions and tests, 8,188
positions. At 6,536 of them the reference gives its top token p >= 0.98; a "flip"
is a different top token at one of those:

| Setup | Slots | Mean KLD | p99 | p99.9 | Same top | Flips |
|---|---|---|---|---|---|---|
| NVFP4, HotRod off | 64 | 0.0038 | 0.074 | 0.31 | 99.10% | 0 |
| NVFP4, HotRod 1 | 64 | 0.0093 | 0.175 | 0.55 | 98.38% | 0 |
| NVFP4, HotRod 1 | 72 | 0.0093 | 0.174 | 0.64 | 98.42% | 1 |
| IQ3_S, HotRod off | 112 | 0.0109 | 0.207 | 0.58 | 98.07% | 0 |

One flip in two HotRod runs is run-to-run variation, not a cost of more slots.

## HotRod on Inkling

HotRod replaces an uncached expert with the best resident stand-in in the same
layer when `routing weight × gap ≤ budget`, never at rank 0, in decode only
([HotRod](../guides/tempo.md)). Because Inkling's sigmoid router uses a large
learned `mlp.expert_bias` (spanning up to 0.85 in the 3× core and 0.98 in the
coda), Inkling ranks stand-in candidates and measures the gap using the
router's own key `4 × Δ(sigmoid(logit) + selection_bias)` (`TINYTITAN_HOTROD_SIGMOID_BIAS=off|rank|both` overrides it). With `--hotrod` alone the budget follows the
build: **1.0** on the NVFP4 and mixed builds, **0.25** on all-4-bit.
`--hotrod-budget` overrides it (e.g. `0.8` for tighter quality on agentic runs).

**2026-12-26 tuning pass on Swift Inkling 2 Mini NVFP4 (48 slots, internal SSD).**
Speed is the mean of two interleaved rounds (round 2 reversed, 75 s cool-downs,
256 tokens across cold/warm 1.8k document and two 69-token code prompts). KLD is
teacher-forced on `ref-code6-c4096.bin` (4,094 positions, 8-bit K/V, paired
against the pre-pass `423d5b29` baseline at uniform 48 slots and raw-logit
budget 2.0):

| Setup (48 slots) | Cold / warm / code / code2 (tok/s) | Mean tok/s | Mean KLD (`z` vs base) | Steady KLD (pos 64+) | p99 KLD | Same top | Added KLD vs off | Flips vs off |
|---|---|---|---|---|---|---|---|---|
| HotRod off (ref) | — | — | 0.00516 | 0.00501 | 0.1086 | 99.00% | 0 | 0 |
| Baseline (`423d5b29`, raw-logit 2.0, uniform) | 12.72 / 12.96 / 12.34 / 12.84 | 12.72 | 0.01343 | 0.01336 | 0.2744 | 98.46% | 0.00827 | 54 |
| Tuned stack + `rank` @ 2.0 | 15.64 / 15.88 / 15.22 / 16.04 | 15.70 (+2.98) | 0.01322 (−0.26) | 0.01307 | 0.2852 | 98.24% | 0.00806 (−2.5%) | 56 |
| **Tuned stack + `both` @ 1.0 (default)** | **14.85 / 15.16 / 14.03 / 15.32** | **14.84 (+2.12)** | **0.01160 (−2.96)** | **0.01136 (−3.28)** | **0.2289** | **98.58%** | **0.00644 (−22.1%)** | **53** |
| Tuned stack + `both` @ 0.8 | 14.39 / 14.65 / 14.14 / 14.93 | 14.53 (+1.81) | 0.01109 (−2.72) | 0.01054 (−3.57) | 0.2008 | 98.63% | 0.00593 (−28.2%) | 49 |

Earlier pre-overhaul raw-logit budget sweep (2026-11-23, internal drive; KL from
the 8-bit reference on 320 prose/code positions, averaged over a code prompt and
a 3.7k-token prompt, two interleaved rounds):

| Budget (raw logit) | Mixed: speed, KL | NVFP4: speed, KL |
|---|---|---|
| 1 | 9.3 tok/s, 0.031 / 0.024 | 9.9 tok/s, 0.029 / 0.020 |
| 2 (former NVFP4 default) | 10.7 tok/s, 0.046 / 0.030 | 11.0 tok/s, 0.039 / 0.028 |
| 3 | 11.2 tok/s, 0.063 / 0.044 | 11.5 tok/s, 0.049 / 0.036 |

320 positions and HotRod's run-to-run variation make about ±0.003 KL noise.
HotRod output is not reproducible: a finished prefetch counts as cached, so which
expert stands in depends on I/O timing. Compare outputs with HotRod off.

## Memory

**Expert slots** (NVFP4, 8-bit K/V, 2026-12-06). `--ram 11` plans 64 slots, because
the prompt cache's RAM tier takes 0.5 GB. With `--prompt-cache-ram 0` it plans 72
(estimate 10.99 GB). At HotRod 1, 72 slots against 64 write 2.2% faster after a
cold document, 3.3% after a warm one and 4.3% on code. The peak goes from about
9.5 to 10.4 GB. The code KLD does not change. [Memory targets](../guides/memory-targets.md)
has other `--ram` values.

**Compact rings** (on; `TINYTITAN_COMPACT_RINGS=0` turns them off). The 40
sliding-window visits keep a ring of the window plus 64 rows, instead of 5,120
rows. This saves 610-620 MiB at every conversation length from 5k to 34k tokens.
Speed is unchanged and the golden output is byte-identical (2026-11-28).

**K/V memory follows the context** (2026-11-30). Full-attention stores grow in 16k
steps past 32k. They shrink when a request starts far below them. Each growth step
holds the old and new stores for a second or two (about +2 GB at 64k -> 80k,
16-bit).

**8-bit K/V** (opt-in: `TINYTITAN_INKLING_KV8=1` with `--kv-bits 8`). It halves the
growth of the 8 full-attention visits (32 -> ~17 KiB a token) and the rings, but
it changes output:

| Text, context, build | KLD against 16-bit K/V | Same top |
|---|---|---|
| repository docs, 16k, NVFP4 | 0.044 ± 0.010 | 96.6% |
| repository docs, 32k, NVFP4 | 0.029 ± 0.005 | 97.2% |
| wikitext-2, 64k, NVFP4 | 0.0076 | 98.7% |
| wikitext-2, 64k, IQ3_S | 0.0067 | 98.6% |
| wikitext-2, 100k, IQ3_S | 0.0153 | 98.4% |

Each row scores the last 1,024 positions (2026-11-28 and 2026-11-30). At 80k tokens
it is no faster (decode 7.72 against 7.55 tok/s). What it buys is memory: the server
peaked at about 9.3 GB against 10 GB at 80k tokens under `--ram 10`.

**Asymmetric `K16/V8` K/V (`--kv-k-bits 16 --kv-v-bits 8`, 2027-01-01, commit
`e0e5d298`).** Inkling 2's keys are un-normed, so splitting `FC_INKLING_KV_BITS`
into separate K and V constants keeps keys in FP16 while quantizing values to
8-bit (`25.1 KB/tok` across the 8 full-attention visits vs `32.8 KB/tok` for
`K16/V16` = **−23.4% K/V RAM**, and only `+280 MiB` over `K8/V8` at 32k
context). Measured on `swift-inkling-2-mini_4Bit` (`kvdump` prose `ctx=2048`,
`scored=192`; speed on 1,686-token prompt, 64 tok, 2 interleaved rounds, 75 s
cool-downs, 0 swap):

| K/V pair | Mean KLD vs `K16/V16` | Max KLD | Same top | `inkling_attn_rel_decode` GPU | Decode tok/s |
|---|---:|---:|---:|---:|---:|
| `K16/V16` | 0 (ref) | 0 | 100% | 474.3 ms | 4.98 tok/s |
| **`K16/V8`** | **0.00954 (−18.1% vs `K8/V8`)** | **0.160 (−56.5%)** | **96.88%** | **361.8 ms (−23.7%)** | **5.14 tok/s (+3.1%)** |
| `K8/V8` (`STOWAWAY_INKLING_KV8=1`) | 0.01165 | 0.367 | 95.31% | — | — |

Honored directly by `KVCachePrecisionPair.effective` without needing
`STOWAWAY_INKLING_KV8=1`.

**Sensitivity-aware slot layout (`inkling2-sensitivity`, 2026-12-26).** Fitted on
unbiased HotRod-off traces (`I3` at 48 slots: prelude `[48,48,64,48,56,64]`,
3× core `[64,48,40,40,48,48,64,48,56,48,56,64]`, coda `[24,24,32,32,40,48]`, exact
same 1,152-slot / 5.17 GB budget; scales proportionally for bases ≥ 40). Shifting
slots out of low-miss coda layers into high-rank-0-miss prelude and core layers
cut cold demand reads 26.6% (4,367 → 3,207 MiB) and code reads 6.9% and lifted
decode +0.31 tok/s on its own (`TINYTITAN_SLOT_LAYOUT=uniform` disables it). The
per-layer EMA prefetch gate stays off by default for Inkling because its 3× core
relies on cache-warming prefetches (`TINYTITAN_PREFETCH_GATE=<threshold>` opts in).

**Residency set** (on; `TINYTITAN_RESIDENCY_SET=0` turns it off). At 64 slots and
HotRod 1, on against off: 11.05 against 10.78 tok/s after a cold document, 13.31
against 13.09 after a warm one, 11.00 against 10.61 on code (2026-12-06).

**Switching models.** One server that alternates Qwen4 (88 slots) and Inkling (80
slots) at `--ram-budget 11.2G` takes 1-3 s a switch. The two expert caches never
add up, and memory stayed flat over four round trips (2026-12-06).

## Speed

### What was made faster

Output is identical for every item unless noted. The 2026-11-23 figures use a
3,682-token prompt and the internal drive.

| Change | Gain | Turn it off with |
|---|---|---|
| Tiled flash attention, batched controllers and matrix-unit projections in prefill | about 56 s down to 24-25 s | |
| Split-K decode attention (all-4-bit, HotRod off) | 4.09 → 4.56 tok/s at 3.7k, 3.36 → 3.92 at 12k | |
| Waking on a GPU event for the router (`CompletionSpinner`) | +10% HotRod off, +13% on | `TINYTITAN_DECODE_WAIT=block` |
| Staged commits: each layer's attention side sent in stages | with HotRod +28% on code and +33% at 3.7k; +8% without | `TINYTITAN_INKLING_STAGED_COMMITS=0` |
| Fused controllers | +8% HotRod off, neutral on | `TINYTITAN_INKLING_FUSED_CONTROLLER=0` |
| Shared K/V loads in decode attention (2026-12-16, 8-bit K/V only) | table below | `TINYTITAN_INKLING_SHARED_KV=0` |
| Prefill experts in tiles of 64 rows (2026-12-16) | table below | |
| Shorter reads of short prompts (2026-11-24) | [below](#short-prompts) | `TINYTITAN_INKLING_CHUNK_RETENTION=0` (the second part) |
| GPU-side expert selection + zero-bubble fast-path (2026-12-26) | eliminates the 14.39 ms/tok router→MoE bubble (`+2.02 tok/s` alone on 48-slot HotRod; warm GPU occupancy 69.0% → 87.7%) | `TINYTITAN_INKLING_GPU_SELECT=0` |
| Single-encoder batched 3-role controllers + 3-way RMSNorm (2026-12-26) | `inkling_ctrl_attn` 6.97 → 2.14 ms/tok (−69.3%), `inkling_sconv_attn_res_ctrl_mlp` 4.12 → 1.83 ms/tok (−55.6%); `+0.67 tok/s` alone | `TINYTITAN_INKLING_CTRL_BATCH=0` |
| Sensitivity-aware `inkling2-sensitivity` (`I3`) slot layout (2026-12-26) | `+0.31 tok/s` alone, −26.6% cold demand reads at the same 48-slot RAM budget | `TINYTITAN_SLOT_LAYOUT=uniform` |

**Shared K/V loads.** Swift Inkling in the server, `--ram-budget 11G
--hotrod-budget 1`, 256 tokens a reply, means of three interleaved rounds, off / on:

| Prompt | Attention, GPU ms a token | Decode tok/s |
|---|---|---|
| 1,729 (cold cache) | 3.92 / 2.53 | 11.84 / 11.81 |
| 4,297 | 4.61 / 2.89 | 13.15 / 13.39 (+1.9%) |
| 18,371 | 10.37 / 5.88 | 12.48 / 13.16 (+5.4%) |

A fourth round is left out, because another program was busy. With it, the gains
are +1.5% and +3.5%.

**64-row expert tiles.** The same setup, before / after:

| Prompt | Experts, GPU s | Time to first token |
|---|---|---|
| 485 | 2.58 / 2.16 | 7.22 / 7.04 s (-2.5%) |
| 1,729 | 7.34 / 6.36 | 19.43 / 18.51 s (-4.7%) |
| 4,297 | 16.37 / 14.44 | 29.08 / 27.25 s (-6.3%) |
| 8,478 | 31.40 / 27.55 | 55.46 / 51.69 s (-6.8%) |

Every family with batched experts uses these kernels. Qwen4 UD-Q4_K_M took
14.62 / 14.04 s at 3,187 tokens and 43.83 / 42.28 s at 8,521 (two rounds).

### Short prompts

Reading a short prompt is mostly expert reads: at 48 slots 61-72% of the time is
SSD wait, and 20-160 tokens need 1,000-2,050 expert reads. Two changes of
2026-11-24 help:

- **Early reading starts at 768 tokens** instead of 256. Below that, half of what
  it read was never used. Seconds before / after at 48 slots: 276 tokens 9.2 / 5.8,
  398 9.0 / 6.1, 641 9.0 / 7.2. At 72 slots: 6.6 / 4.4, 6.4 / 4.7, 6.7 / 6.2.
- **A chunk keeps the experts it just used**, since the core layers run three times.
  Below 768 tokens only: -0.3 to -0.6 s on 22-392 tokens.

### Where a decode token goes

Mixed build, HotRod 1, 3.7k-token prompt, 2026-11-23, before the 2026-12-16 changes.
GPU ms a token, timed stage by stage (`TINYTITAN_KERNEL_SPLIT=1
TINYTITAN_KERNEL_STATS=1`):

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

That is about 58 ms, plus ~5 ms for the head, against ~105 ms a token of wall time.
The rest is SSD reads for missed experts and ~200 µs a visit of CPU planning and
command submission. The large weight readers already run at roughly 70-90 GB/s.

## Images

Put the mmproj (F16) at `~/.tinytitan/mmproj/inkling-2-mini.gguf`. Images work
in user messages and in tool results, in all three APIs, and in a continuation
of a cached conversation ([Images](../guides/images.md)).

- **Encoder** (`InklingVision.swift`): 23-layer ViT, 20 px patches, class token,
  LayerScale, axial rotary over interleaved pairs (width first). Image rows
  replace token embeddings after `embed_norm` and are not normalized. Positions
  are ordinary and attention stays causal. transformers, vLLM, omlx and
  llama.cpp agree on all of this.
- **Checked** 2026-11-24 with `tools/vision_reference.py --inkling`, a torch
  transcription of transformers' model: relative L2 0.003 to 0.007 against fp32,
  where torch bf16 is 0.04 to 0.09. The mmproj equals the vendor checkpoint to
  F16 rounding.
- **Size.** One token per 40x40 pixels, at most 1,296 tokens by default (exactly
  1920x1080; `--image-max-tokens` changes it). Larger images are scaled down,
  which the reference never does. Smaller ones are never scaled up.
- **Cost** (2026-11-24, HotRod on): encoding 0.35 s for 653x417, 3.4 to 4.5 s at
  the cap. Decode speed is unchanged (10 to 12 tok/s). Memory grows by about
  190 MB over the first 17 large images, then stays flat.
- **Known weakness.** Fine detail in a scaled-down Retina screenshot can be
  misread: one of two completed runs returned straight quotes as curly ones.

## Tried and dropped

| What | Result | Why |
|---|---|---|
| DFlash2 drafter (2026-12-14) | byte-identical, but 9.1 against 11.7 tok/s at HotRod 1 | each checked row still runs the single-token expert kernels ([study](inkling-dflash2.md)) |
| The bundled DSpark draft (`mtp.safetensors`) | accepts 2.24 of 7 drafts on code, 1.10 on prose, in an offline replay | checking 8 tokens touches 3.3x the experts of one; 1.2-1.5x at best, greedy only. The converter drops the file |
| Less CPU work per layer visit (2026-11-28) | nothing worth changing | about 1.3 ms of an 83 ms token could go, below run-to-run noise (~3%) |
| One command buffer per token, upstream TinyTitan's event routing (2026-11-28) | not built; at most ~5 ms of an 87.2 ms token | a buffer waiting on a CPU event starts no sooner than a new one (185 against 192 µs) |
| Prefill experts on Apple's MPP `matmul2d` (2026-12-16) | no faster than the 64-row tiles | ~3% of the outputs differ |
| Qwen4's decode awake buffer (2026-12-16) | no gain at any of five prompt lengths | |
| Online correction of the router's guess (Strata-HotRod) | under 1% more of the must-read experts guessed | the plain guess already covers 91% of misses in its top 8 |
| Reading only guesses a stand-in would not serve | 3-7% slower | the skipped reads were warming the cache |
| 2 or 3 reads per layer | 2-20% slower | reads queue and arrive late |
| Reading two visits ahead | +5% on a short prompt, -2% at 3.7k | |
| 8-bit K/V in groups of 32 values | 0.044 and 0.036 KLD, no better | |
| Coarser stage commits (`coarse`/`mid` or `TINYTITAN_INKLING_STAGED_COMMITS=0` with GPU select, 2026-12-26) | 15.81 vs 16.02 tok/s (and regressed without GPU select) | staged commits still keep the GPU fed ahead of misses |
| Folding `mlpCB`/`msgCB`/`preludeCB`/`passCB` into adjacent CBs (2026-12-26) | 12.64 vs 12.73 tok/s | neutral/slower on the serial queue |
| Fused INT8 Q+R+Gate and K+V GEMV (2026-12-26) | 12.54 vs 12.73 tok/s | one large dispatch lost overlap vs three smaller launches |
| EMA prefetch gate (per-layer or per-step) on Inkling (2026-12-26) | code `io_ms` 8.56 vs 7.08 ms with gate off | gating starved 3×-core cache warming |
| Slower core LFU decay (`d768/visit`) and 3-pass union prefill seeding (2026-12-26) | +5.2% and +2.0% offline misses on unbiased HotRod-off trace | faster `d256` decay adapts quicker to prompt→decode shift |
| `I2` balanced slot layout (2026-12-26) | 12.75 vs 13.04 tok/s (`I3`) | rank-0-weighted `I3` cut misses and stalls cleanly across all prompts |
| `L17→L6` prelude loop probe + `L0` embed probe (2026-12-26) | 12.78 vs 12.73 tok/s | within run-to-run noise |

The prefetch stays at one read, one visit ahead.

## Open

- Layers 20-23 at their native 8-bit (MXFP8). They need twice the expert slot.
- Upstream TinyTitan's remaining small-op fusions: ~1-2 ms of GPU a token each,
  which only shows with HotRod off.
- `golden-baseline.sh --server inkling-mixed` reports a mismatch that is only
  presentation: the server returns the thinking as reasoning, the CLI prints it.
- Reproducible HotRod output (stand-ins chosen only from the cache as it stood
  when the layer began).
