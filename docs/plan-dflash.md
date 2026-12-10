# Plan: DFlash2 speculative decoding for Qwen4 35B-A3B

**Status: proposed, 2026-12-10. Nothing is built.** Branch `dflash`, worktree
`~/Documents/Stowaway_dflash`. This is the plan for review; every number marked
*estimate* is arithmetic from measurements elsewhere, not a measurement of this
feature.

## Why try speculation again

The earlier verdicts (`docs/qwen38-speculation-and-compression-verdict.md`,
`docs/qwen38-mtp-and-overlap-verdict.md`, the comment above
`verifyGreedyPair` in `RealForwardRunner+MTP.swift`) closed MTP on Qwen3.8 on
the 24 GB M3: -32% to -47%. The causes were specific to that setup:

- 25% of expert lookups missed the cache, so the verify pass's larger expert
  union was paid in SSD reads;
- verification ran two rows through the 32-token prefill kernels (1.6-1.7x a
  decode token on the non-expert path) plus ~200 ms of host work a pass;
- the draft path ran only for pure greedy requests, which the server's default
  sampling never is.

Qwen4 under HotRod is a different regime (`docs/qwen4.md`, "Where the time
goes" and "Where the GPU waits"): 99% expert hits, about 40 of 57 ms a token
reading resident weights, about 10 ms a token of GPU idle in the router round
trips, and routed experts about 8 ms. Resident reads, router idle and the LM
head are paid once per target pass, not once per token, which is what
speculation amortizes.

DFlash2 is a better draft source here than Qwen4's own MTP layer:

| | DFlash2 | Qwen4 MTP layer |
|---|---|---|
| Size | 240 MB (Q4_K_M) / 431 MB (Q8_0) | 1.58-3.76 GB standalone; also built into every Unsloth quant |
| Drafting k tokens | one pass of a 5-layer dense model over the block | k sequential passes, each with 256-expert routing and a CPU round trip |
| LM head reads a pass | one, over 64K rows (warpgrid) or all 248K | k full-vocabulary reads, ~5.3 ms each here |
| Reported acceptance | 77% at k=5, greedy (warpgrid, DGX Spark) | 0.85 / 0.68 / 0.54 at k=3, greedy (Unsloth, B200) |

## The bar

- Greedy output with DFlash on is **byte-identical** to DFlash off (HotRod
  off), on the qwen4-4 golden and on multi-chunk prompts. Verification decides
  every token, so the drafter's own precision affects only acceptance.
- Sampled output is distribution-exact (the standard accept/resample rule), not
  byte-identical.
- A speedup is reported per AGENTS.md's protocol on the client entries
  (Vision, Coder, Chat, Precise). Gains are expected on the HotRod entries
  only; see Risks.
- Off by default until it wins; every part has a switch.

## The files

Downloaded 2026-12-10 to `~/Documents/GGUFs/qwen4-35b-a3b/dflash/` and noted
in the model history (not installed):

| File | Size | SHA-256 |
|---|---|---|
| `dflash-Qwen4-35B-A3B-Q8_0.gguf` | 431,124,544 | `641fb7844ce537112ac48b6a73d24dc5069eddb206e8a4f9e2fe21511640546c` |
| `dflash-Qwen4-35B-A3B-Q4_K_M.gguf` | 240,357,440 | `6105d5449d575c797247cd624b72fe8c36f5507d371285ce1036a902edb8b4ca` |
| `DFLASH_LICENSE`, `DFLASH_NOTICE` | | Apache-2.0 |

`DFLASH_NOTICE`: GGUF conversions of `RadixArk/Qwen4-35B-A3B-Dflash2`,
revision `162f0a55c9d0649a91eaf7d4514df15f6c5c95c8`, "converted to GGUF and
quantized; they were not otherwise modified". That is the drafter warpgrid
runs (`src/models/qwen4/metal/model.mm`, `draft_tokens`,
`commit_dspark_context`), which is the working reference for everything below.

## What the drafter is

### From the GGUF header

`general.architecture = dflash`, 395M parameters, 81 tensors. Metadata:

| Key | Value | Note |
|---|---|---|
| `block_count` | 5 | layers |
| `embedding_length` / `feed_forward_length` | 2048 / 6144 | dense SwiGLU MLP |
| `head_count` / `head_count_kv` / `key_length` | 16 / 2 / 128 | GQA 8 |
| `rope.freq_base` / `rope.dimension_count` | 1e7 / 128 | rope over all 128 dims; `dimension_sections = [64,0,0,0]`, text positions only |
| `block_size` | 8 | anchor + 7 draft positions |
| `conv_kernel_size` / `conv_group_size` | 2 / 16 | 128 groups of 16 channels |
| `selector_rank` / `selector_top_k` | 256 / 16 | candidate re-ranker |
| `target_layers` | `[20, 24, 28, 32, 36]` | which target hidden states feed it |
| `attention.sliding_window` | 2048 | context window over target features |
| `attention.causal` | True | **see open question 2** |
| `mask_token_id` | 248077 | fills the draft positions |
| `layer_norm_rms_epsilon` | 1e-6 | |

There is **no embedding and no LM head** in the file: the drafter uses the
target's. Tensors (GGUF lists dimensions fastest-first, so `[2048, 256]` is 256
rows of 2048):

| Tensor | Shape (rows x cols) | Role |
|---|---|---|
| `fc.weight` | 2048 x 10240 | projects the 5 concatenated taps |
| `enc.output_norm.weight` | 2048 | RMSNorm after `fc` (warpgrid: `hidden_norm`) |
| `output_norm.weight` | 2048 | final RMSNorm |
| `selector_hidden.weight` | 256 x 2048 | selector projection |
| `selector_predecessor.weight`, `selector_successor.weight` | 248320 x 256 each | selector codebooks (most of the file's size) |
| `blk.N.attn_norm`, `ffn_norm` | 2048 | pre-attention / pre-MLP RMSNorm |
| `blk.N.attn_conv_base`, `ffn_conv_base` | 2 convs x 2 taps x 2048, F32 | static conv kernel |
| `blk.N.attn_conv_proj`, `ffn_conv_proj` | 512 x 2048 | dynamic conv kernel (4 x 128 groups) |
| `blk.N.attn_q` / `attn_k` / `attn_v` / `attn_output` | 2048 / 256 / 256 x 2048, 2048 x 2048 | attention |
| `blk.N.attn_q_norm`, `attn_k_norm` | 128 | per-head norms |
| `blk.N.ffn_gate` / `ffn_up` / `ffn_down` | 6144 x 2048, 2048 x 6144 | MLP |

Q8_0 file: all matrices Q8_0, norms and conv bases F32. Q4_K_M file: Q4_K, with
Q6_K for some `attn_v` and `ffn_down`; the selector codebooks are Q4_K too.

### The forward pass (as warpgrid implements it)

**Context path**, for every target token at position `t` once the target has
committed it:

1. Taps: the target's attention-sublayer input at layers 20, 24, 28, 32 and 36,
   i.e. the hyper-connection read's output (`blockInput`) for those layers.
   Warpgrid copies `b_mixed` after `encode_hc_pre(lw.attn_hc)` at layer `l`
   when `l - 1` is in its list `{19, 23, 27, 31, 35}`, which is the GGUF's
   `[20, 24, 28, 32, 36]`.
2. `c = RMSNorm(fc(concat(taps)), enc.output_norm)`, one 2048-vector.
3. For each drafter layer: `K = rope(k_norm(attn_k(c)), t)`, `V = attn_v(c)`,
   written to that layer's ring at `t mod 2048`. The same `c` feeds every
   layer; context K/V get no other per-layer processing.

**Draft pass** at anchor position `p`, anchor token `a` (the last emitted
token, not yet in the context ring):

1. Block tokens `[a, M, M, …]` (M = mask token), positions `p … p+B-1`,
   embedded with the **target's** embedding into the residual `r`.
2. Per layer:
   - `x = RMSNorm(r, attn_norm)`; `dyn = attn_conv_proj(x)` (512 per token)
   - `xc = conv(x, base[0], dyn[0:256])`, a 2-tap conv along block positions:
     `out[t] = (base0[d] + dyn0[t,g]) * x[t] + (base1[d] + dyn1[t,g]) * x[t-1]`,
     `x[-1] = 0`, `g = d / 16`
   - `q, k, v` from `xc`; `q_norm`/`k_norm` per head; rope at `p+i`
   - attention: each block query attends to ring keys `[max(0, p+i+1-2048), p)`
     plus the block's own keys (warpgrid: **all** block positions; open
     question 2)
   - `o = attn_output(attn)`; `oc = conv(o, base[1], dyn[256:512])` (same `dyn`)
   - `r += oc`; `x = RMSNorm(r, ffn_norm)`
   - the same shape for the MLP: `dyn2 = ffn_conv_proj(x)`, conv, SwiGLU,
     `ffn_down`, second conv, `r += …`
3. Positions 1…B-1: `RMSNorm(r, output_norm)` → target LM head → top-16.
   Warpgrid uses a 64K-row head: target rows `0 … 65,279` plus the specials
   from 248,044 up.
4. Selector, on the CPU: `h = selector_hidden(x_i)` (256); for each of the 16
   candidates `c`, `score = logit(c) + Σ_r pred[prev][r] · h[r] · succ[c][r]`;
   the draft is the argmax, and becomes `prev` for the next position. The draft
   distribution is one-hot.

**Bytes a draft pass reads** (*estimate*): ~250 MB of drafter matrices at
8 bits, plus 134 MB for the 64K head rows (508 MB for the full head), plus a few
KB of selector rows. That's 0.4-0.75 GB, about 6-12 ms here. Context commits
are small (`fc` plus 10 projections per accepted token).

## Open questions, to settle before or during phase 1

1. **Tap convention.** Both sources agree on the layers. Confirm against
   RadixArk's modeling code that the tap is the hyper-connection read output
   (the attention input), not the layer's output streams averaged. Warpgrid
   keeps the averaged variant as `df2_tap_mode = 0` and defaults to the read
   output. A wrong tap shows only as low acceptance.
2. **Causal or bidirectional inside the block.** The GGUF says
   `attention.causal = True`; warpgrid's `dflash2_block_attn_kernel` lets every
   block position see every other. The conv is causal along the block either
   way. Read RadixArk's code; build both behind a switch; shadow-mode acceptance
   decides if the code is unclear.
3. **The 64K head** is warpgrid's shortcut, not the reference. Use the full
   head in the numpy reference and measure the acceptance cost of 64K.
4. **Selector inputs.** Warpgrid ignores its `DFlash2SelectParams`. Check
   whether the reference applies temperature or other settings to selection.
5. **Q8_0 or Q4_K_M.** Stowaway converts GGUF residents to 8-bit affine on
   import, so the Q4 file would not save memory without a 4-bit path. Start
   from Q8_0 (near-lossless requantization); compare Q4 acceptance later.
6. **Images.** The drafter ropes 1-D text positions. Qwen4 image prompts use
   interleaved mRoPE in the target. Disable DFlash for requests with images
   until checked.

## Where it plugs into Stowaway

| Concern | Today | Change |
|---|---|---|
| Import | `GGUFSnapshotConverter` dispatches by architecture; `GGUFQwen4ExpMap` skips the MTP block | New `GGUFDFlashMap` for `general.architecture = dflash`; drafter installed as its own model directory with `TinyTitanRepack --input-gguf` |
| Family and checks | `.qwen36MTP`, `.qwen38flashMTP` drafts; shape checks in `Model+Loading.swift` (`case .qwen36MTP`, ~line 463) | New family `.qwen4DFlash` with its own checks |
| Catalogue and session | `ModelCatalog.swift:242` marks drafts "served only beside its target"; `ModelSessionPlan` carries `mtpModelDirectory`, `mtpMemoryMiB` | Same for the DFlash drafter, generalized to "draft model" |
| Taps | Decode HC read: `RealForwardRunner+Residual.swift:100`; prefill `encodeReadRows`: `:287` | When the sublayer is attention and the layer is a tap, copy `blockInput` rows into a `[5, rows, 2048]` buffer |
| Drafter runtime | none | New `DFlashDrafter`: weights, 5 rings (5 x 2048 x 256 x 2 x 2 B = 10 MiB at fp16), context commit, draft pass. New `dflash.metal` (conv, block attention, ring store, tap concat, top-16) with a Swift wrapper; reuses the 8-bit GEMV/GEMM, RMSNorm, rope, SwiGLU and embedding kernels |
| Verify | `verifyGreedyPair` (`RealForwardRunner+MTP.swift:103`) runs exactly 2 rows; `executePrefillChunk` refuses `snapshotGDNAfterFirstToken` unless `tokens.count == 2` (`RealForwardRunner+Prefill.swift:331`) | `verifyGreedy(tokens:)` for N ≤ 5: a GDN snapshot after every row but the last, restore to any row |
| GDN state | one speculative copy (`GDNStateManager.encodeSpeculativeRestore`, line 269) | N-1 copies: 60 MiB each in fp32 across 30 layers. bf16 would halve that but break identity |
| Other carried state | `rewindPLE(acceptedRows:passRows:)` is general; `KVCacheManager.rewind(to:)` is general | Check the QSA indexer: a 4-token pooled block closed inside a partly rejected pass must be recomputed; the current comment relies on the replacing row, which holds for 2 rows |
| Expert plan | the pair schedule needs `slots >= 2 * topK` | Plan the union of N rows; need `slots >= N * topK` (40 at N=5; every entry has 80+) |
| Loop | `StreamingMTP` (`produce`, `advance`): greedy only (`config.isPureGreedy`, `RawCompletion.swift:91`) | A `StreamingDFlash` producer: draft k, verify k+1, accept prefix, rollback, commit context |
| Memory | elastic slots already off beside a draft | Count drafter weights, rings and GDN snapshots in the `--ram` plan |
| Timings | `GenerationTimings` has MTP drafted/accepted | Reuse; add per-position acceptance and the verify union |

Switches (proposed): `TINYTITAN_DFLASH=0|1`, `TINYTITAN_DFLASH_K` (draft
length, default 3), `TINYTITAN_DFLASH_SHADOW=1`, `TINYTITAN_DFLASH_HOT_VOCAB`,
`TINYTITAN_DFLASH_BLOCK_ATTN=bidirectional|causal`.

## Phases

Every phase that needs a model run waits until the machine is free; nothing
here runs beside a serving model. Each phase ends in a commit on `dflash`.

**0. Setup (done 2026-12-10).** Branch and worktree; files downloaded and
hashed; header read.

**1. Offline groundwork.** No Swift changes.
- Read RadixArk's modeling code for open questions 1, 2 and 4.
- `benchmark/dflash_reference.py`: a numpy drafter that reads the GGUF (Q8_0
  dequantizes simply) and takes taps from a `TINYTITAN_ACT_DUMP` run. This is
  the reference the Metal drafter is checked against.
- `benchmark/route_union.py`: from one `TINYTITAN_ROUTE_TRACE` run (document
  and code prompts), the distinct experts per layer for windows of 2-5 tokens,
  and how many are cached at 80, 88 and 96 slots. This prices verification.
- *Exit:* questions answered or switch-gated; reference drafts for one dumped
  prompt; the union table.

**2. Import and install.**
- `GGUFDFlashMap`, `.qwen4DFlash`, shape checks, receipt, catalogue entry.
- *Exit:* the drafter installs and verifies; unit tests for the map and checks
  (no model loaded, per the test rules); lint gates pass.

**3. Drafter on Metal, taps, shadow mode.**
- Tap capture in decode and prefill; context commit (prefill commits the
  last 2048 tokens); draft pass; selector.
- Shadow mode: the drafter proposes, the target decodes as today, and the
  server logs what verification would have accepted. Output is untouched.
- *Exit:* Metal drafts match the numpy reference on dumped taps (same top-1,
  logits within tolerance); per-position acceptance on cold and warm document
  and the code prompt, HotRod off and 0.05; the cost of shadow mode per token.
- **Go/no-go.** Put acceptance and the union table into the cost model below.
  Continue only if the projected gain on the Coder and Vision entries clears a
  threshold agreed with the maintainer (suggested +15%).

**4. Verification, simple path.** Widen the pair verify to N rows through the
existing prefill path; greedy accept; rollback.
- *Exit:* byte-identical greedy output with DFlash on and off (HotRod off) on
  the qwen4-4 golden, the 8k/12k-token prompts and a 20k+ multi-chunk prompt;
  speed measured. Expected flat or slower, as the M3 pair verify was.

**5. Verification, fast path.** Decode-style kernels for N ≤ 5 rows, each
reading weights once:
- the 8-bit resident GEMV (`dequant_int8_gemv_vec`), with fused HC gates;
- the GGUF expert kernels for every format the installs use (Q4_K, Q5_K, Q6_K
  and IQ4_XS for Q4; IQ3_S, IQ4_XS and Q4_K for Q3), with experts de-duplicated across
  rows (warpgrid's `qwen4_moe_nvfp4_gate_up_dedup_kernel` is the pattern);
- GDN: N sequential steps in one dispatch, writing the per-step snapshots;
- QSA/attention for N queries; the LM head over N rows;
- host: one command buffer chain and one cache plan a pass.

Each row must sum in the same order as the decode kernel, or identity is lost.
- *Exit:* identity as in phase 4; speed by the protocol against DFlash off.

**6. Sampling.** One-hot drafts make the rule simple. For each draft position,
build the target's filtered distribution exactly as the sampler would
(temperature, top-p, top-k, min-p, presence penalty updated over the tokens
accepted so far, reasoning budget). Accept with probability `p(draft)`;
otherwise sample from `p` with the draft removed and renormalized. After k
accepts, sample the bonus token from the last row.
- *Exit:* a unit test, over many seeds and synthetic logits, that emitted
  tokens follow the target sampler's distribution; HotRod-entry speed at the
  server's default sampling.

**7. Integration.** Memory planner; the drafter's rings stored in prompt-cache
snapshots (~10 MiB; without it a restored conversation drafts with no context
until it rebuilds 2048 tokens); images off; server timings; docs and README
section; goldens for every family unchanged with DFlash off.

## Cost model for the go/no-go

Per target pass, verifying N = k + 1 rows:

    t_pass ≈ t_draft + t_resident·f(N) + t_routed·U(N) + t_idle + t_host
    tokens per pass = 1 + Σ_{i=1..k} P(first i drafts accepted)

From `docs/qwen4.md` (Q4, 80 slots, HotRod 0.05, warm document): resident
~40 ms, routed ~8, idle ~10. `U(2) = 1.585` was measured on Qwen3.6 (same 256
experts, top-8); `U(3..5)` comes from phase 1, and `f(N)` from phase 5's
kernels (1.0 is the ideal; the prefill path measured 1.6-1.7).

*Estimate, for scale only:* k = 3, `f = 1.1`, `U = 2.5`, `t_draft = 8`, host
2 ms, and Unsloth's MTP acceptance profile (1 + 0.85 + 0.68 + 0.54 = 3.07):
`t_pass ≈ 8 + 44 + 20 + 10 + 2 = 84 ms` for 3.07 tokens, about 36 tok/s against
17.5 today, greedy, with every expert cached. Sampling lowers acceptance;
misses in the union raise `U`. Phase 3 and phase 1 replace each assumption with
a measurement.

## Measuring

AGENTS.md's protocol throughout: interleaved arms, 75 s cool-downs, two or
more rounds, `/bin/bash`, the commit and exact command. Quote drafted and
accepted counts per position, the verify union (distinct experts per layer),
expert hits and bytes read, `TINYTITAN_KERNEL_STATS=1` roles, and an output
hash per arm. Identity checks run with HotRod off: under HotRod the output
depends on timing by design.

## Risks

- **Precise (HotRod off) will likely lose.** The code prompt already misses
  22% of its experts; a union of 2.5x multiplies the SSD reads. Expect DFlash
  to be enabled per entry, on the HotRod ones.
- **Verify overhead.** The M3 pair verify spent ~200 ms a pass on host work.
  Phase 5's host item is as important as the kernels.
- **Identity.** New small-batch kernels must reproduce decode's sums exactly;
  otherwise this becomes a numerics change under AGENTS.md's rules.
- **Memory.** Drafter ~430 MB as 8-bit, GDN snapshots 180 MiB at k = 3, rings
  10 MiB: about 0.6 GB, roughly 8 of Coder's 88 slots, which lowers the
  single-token hit rate a little.
- **GPU clock state.** Fewer, longer passes change the GPU's idle pattern; the
  awake buffer (`TINYTITAN_DECODE_AWAKE`) may need re-measuring in the loop.
- **Reference gaps.** Open questions 1, 2 and 4 cost only acceptance if wrong,
  never output, but a wrong answer can make the feature look worse than it is.

## Size (*estimate*)

| Piece | Lines |
|---|---|
| Import, family, checks, catalogue | 500-600 Swift |
| Drafter kernels + wrappers | ~400 Metal + ~250 Swift |
| Drafter runtime, taps, context, selector | 500-550 Swift |
| N-row verify, rollback, loop, switches, planner | 750-1,150 Swift |
| Sampled verification | 150-250 Swift |
| Tests | 600-1,000 Swift |
| Reference and union scripts | ~300 Python |
| Fast verify (phase 5) | 1,000-2,000 Metal + 500-800 Swift |

Through phase 3 (the go/no-go) is about 1,700 lines plus tests.

## Not in scope

Batched multi-sequence drafting; the MTP layer path; DFlash with images; a
4-bit drafter path; other families (Qwen3.6, Ornith and Gemma 4 have no
DFlash drafter).
