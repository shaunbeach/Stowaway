# DFlash2 speculative decoding for Qwen4 35B-A3B

**Status (2026-12-26): built, experimental, off by default.** A small drafter
proposes up to 7 tokens, and one pass of Qwen4 checks them.
`TINYTITAN_DFLASH=1` turns it on. With HotRod off, the output is byte-identical
to decoding without it, both greedy and with a fixed seed. After the HotRod
overhaul and off-RAM embedding changes (commit `19d45581`), DFlash2 on a 16 GB
Mac at HotRod `0.02` nets only +3.7% to +5.6% on short warm code (−1.4% cold)
while costing 8 expert slots (96 → 88), +420 MB outside `--ram`, and +18% to
+46% more SSD reads; it also turns off under `--reasoning-budget` and slows
long-document summaries under HotRod. It remains most interesting on a larger
Mac (all experts resident / HotRod off) where the slot penalty and rejected-row
SSD reads disappear.

## Results

Qwen4 UD-Q4_K_M at temperature 0 with 88 expert slots, commit 5d89dda7. Runs
were interleaved with 75 s cool-downs. Decode time, round 1 / round 2:

| Prompt | HotRod | DFlash off | DFlash on | Change |
|---|---|---|---|---|
| code, 256 new tokens | off | 24.86 / 25.80 s | 20.64 / 20.24 s | +24%, same output |
| code, 256 | 0.05 | 15.34 / 15.20 s | 14.36 / 13.88 s | +8% |
| document of 9.2k tokens, 384 | off | 36.65 / 36.24 s | 36.51 / 36.70 s | -0.4%, same output |
| document of 9.2k tokens, 384 | 0.05 | 24.70 / 24.59 s | 25.59 / 28.40 s | -4% / -15% |

These figures replace two earlier ones, both from 2026-12-12:

- **Code at 1.36x with HotRod off** (19.67 / 19.63 s against 27.00 / 26.64 s).
  Most of the difference to +24% is a faster DFlash-off arm (25.3 against
  26.8 s). The rest is the warm-up steps the adaptive switch added.
- **The document at 8.6-9.3% slower with HotRod off**, and up to 21% slower at
  HotRod 0.05. That was before the adaptive switch, and for the HotRod figure
  before staged projections.

Under HotRod the output differs from run to run with or without DFlash, because
its stand-ins depend on timing.

### Retest after HotRod Phase 1+2 and off-RAM embedding (2026-12-26)

Re-measured on the M4 Air (16 GB, AC power, 2 interleaved rounds with 75 s
cool-downs, commit `19d45581`) with `TinyTitanServer` at the post-overhaul
agentic HotRod `0.02` setup (`--ram-budget 11.2G --prompt-cache-memory-mib 0
--kv-bits 8 --no-mmproj --hotrod --hotrod-budget 0.02 --reasoning off`,
`slot_layout=qwen4-sensitivity`, 256 new tokens on the code prompt: cold `T=0`
followed by two warm `T=0.6` requests):

| Request (256 new tok) | DFlash off (96 slots) | DFlash on (88 slots) | Speed Δ | SSD read (off → on) | `io_ms`/tok (off → on) | Exact hit% (off → on) |
|---|---:|---:|---:|---:|---:|---:|
| code cold, `T=0` | 16.53 tok/s (15.94 / 17.11) | 16.30 tok/s (16.39 / 16.21) | −1.4% | 10,961 → 12,884 MiB (+17.5%) | 5.50 → 7.75 ms | 86.3% → 77.5% |
| code warm 1, `T=0.6` | 17.92 tok/s (17.59 / 18.25) | 18.92 tok/s (19.02 / 18.83) | +5.6% | 4,760 → 6,967 MiB (+46.4%) | 3.08 → 5.46 ms | 91.2% → 80.9% |
| code warm 2, `T=0.6` | 17.53 tok/s (17.17 / 17.90) | 18.17 tok/s (20.09 / 16.25) | +3.7% | 5,308 → 6,682 MiB (+25.9%) | 3.91 → 5.11 ms | 90.8% → 84.2% |

Why the gain shrank under HotRod on 16 GB:

- **Faster baseline:** the HotRod Phase 1+2 overhaul (`qwen4-sensitivity` slots,
  prefill seeding, unpoisoned Ghost-LFU, knapsack/regret rules) already lifted
  plain decode at `0.02` to 17.5–17.9 tok/s warm, leaving far less stall time
  for DFlash to hide.
- **Off-RAM embedding slot tax:** enabling `TINYTITAN_DFLASH=1` disables
  `OffRAMEmbedding` (`sources/TinyTitan/Infrastructure/ModelIO/ResidentWeights.swift`)
  so the drafter can read Qwen4's 515 MiB embedding table in RAM. Under
  `--ram-budget 11.2G`, `resident_floor` rises from 3.48G to 3.99G, dropping
  the expert cache from **96 to 88 slots** (7.04G → 6.46G) — before counting
  the 420 MiB drafter itself, which sits outside `--ram`.
- **Rejected-row reads and adaptive fallback variance:** multi-row verify passes
  fetch expert misses for rejected draft rows too (+17.5% to +46.4% SSD bytes).
  When `DFlashAdaptiveSwitch` falls back on a noisy sampled turn (round 2 warm
  2 fell back to 171/255 plain steps, dropping to 16.25 tok/s), the run pays
  the 88-slot penalty without recouping it.
- **Larger-Mac outlook (32 GB+ RAM):** the 96 → 88 slot penalty and rejected-row
  SSD reads vanish when all experts fit in RAM (or with HotRod off, where
  verify-pass weight sharing already gave +24% bit-identically on code). Making
  it practical for daily server use on a larger Mac still requires lifting the
  `--reasoning-budget` guard in
  `sources/TinyTitan/Runtime/Generation/RawCompletion.swift`, counting the
  drafter in `--ram`, and (when paired with HotRod on partially resident models)
  snapshotting/rolling back `hotRodGhostRegret` and Ghost-LFU
  (`expertUseCount` / `decodeStepCount`) for rejected draft rows so
  low-acceptance verify passes do not over-decay regret and LFU counts.

**What decides it.** The pass wins when the tokens kept per row it runs exceed
what a row costs, counted in plain decode steps. On code a row cost 0.47-0.52
of a plain step with HotRod off and 0.43-0.64 at 0.05. On the document at 0.05
it cost 0.96-1.01, and each row kept only 0.86-0.95 tokens.

## Using it

Install the drafter beside the model, then start the server or CLI with
`TINYTITAN_DFLASH=1`:

```bash
~/.tinytitan/bin/TinyTitanRepack --input-gguf <dflash.gguf> --output <models folder>/qwen4-35b-a3b-dflash2
```

The Q8_0 GGUF makes a 420 MB install. It has its own manifest
(`DFlashManifestV1`), and the model list skips it as "a DFlash drafter, served
only beside its target".

| Switch | Default | Effect |
|---|---|---|
| `TINYTITAN_DFLASH` | off | `1` uses the drafter beside the model; a path names one |
| `TINYTITAN_DFLASH_KMAX` | 7 | most drafts in a block |
| `TINYTITAN_DFLASH_CUT` | 0.7 | ends a block at the first later draft whose confidence is below this |
| `TINYTITAN_DFLASH_CUT0` | 0.5 | below this, the first draft is dropped too and the step is a plain one |
| `TINYTITAN_DFLASH_ADAPTIVE` | on | `0` drafts at every step |
| `TINYTITAN_DFLASH_PASS` | on | `0` checks rows one at a time through the decode step |
| `TINYTITAN_DFLASH_PASS_GEMV` | on under HotRod, else off | staged projections for the linear-attention layers |
| `TINYTITAN_DFLASH_PASS_ROW_ROUTED` | on | `0` waits for all of a layer's reads before running its experts |
| `TINYTITAN_DFLASH_PASS_HEAD` | on | `0` runs the LM head row by row |
| `TINYTITAN_DFLASH_PASS_IOWAKE` | on | `0` drops the buffer that keeps the GPU awake during expert reads |

Diagnosis only:

- `TINYTITAN_DFLASH_SHADOW` and `TINYTITAN_DFLASH_SHADOW_LOG`: shadow mode
  ([Phase 3](#phase-3-the-metal-drafter-and-shadow-mode)).
- `TINYTITAN_DFLASH_PASS_TRACE=<pass>`: one pass's buffers.
- `TINYTITAN_DFLASH_GEMV_ROWS` (default 2): output rows a simdgroup computes in
  the drafter.
- `TINYTITAN_DFLASH_PROFILE=1`: used by `TinyTitanBench dflash-replay`.

**Not covered.** Drafting is off for structured output and under a reasoning
budget. The drafter's memory is not in the `--ram` plan. Its context is not
saved in prompt-cache snapshots. The drafter uses text positions only, and
requests with images have not been tested.

## What the drafter is

`RadixArk/Qwen4-35B-A3B-Dflash2`, revision
`162f0a55c9d0649a91eaf7d4514df15f6c5c95c8`, Apache-2.0, 395M parameters in 81
tensors. The GGUF conversions:

| File | Bytes | SHA-256 |
|---|---|---|
| `dflash-Qwen4-35B-A3B-Q8_0.gguf` (installed) | 431,124,544 | `641fb7844ce537112ac48b6a73d24dc5069eddb206e8a4f9e2fe21511640546c` |
| `dflash-Qwen4-35B-A3B-Q4_K_M.gguf` | 240,357,440 | `6105d5449d575c797247cd624b72fe8c36f5507d371285ce1036a902edb8b4ca` |

The header (`general.architecture = dflash`):

| Key | Value | Note |
|---|---|---|
| `block_count` | 5 | layers |
| `embedding_length` / `feed_forward_length` | 2048 / 6144 | dense SwiGLU |
| `head_count` / `head_count_kv` / `key_length` | 16 / 2 / 128 | |
| `rope.freq_base` / `rope.dimension_count` | 1e7 / 128 | NeoX pairs `i`, `i + 64` |
| `block_size` | 8 | anchor + 7 draft positions |
| `conv_kernel_size` / `conv_group_size` | 2 / 16 | 128 groups of 16 channels |
| `selector_rank` / `selector_top_k` | 256 / 16 | re-ranks the head's candidates |
| `target_layers` | `[20, 24, 28, 32, 36]` | the target layers it taps |
| `attention.sliding_window` / `attention.causal` | 2048 / True | |
| `mask_token_id` | 248077 | fills the draft positions |
| `layer_norm_rms_epsilon` | 1e-6 | |

The file has no embedding and no LM head: the drafter uses the target's. Tensors,
as rows x columns:

| Tensor | Shape | Role |
|---|---|---|
| `fc` | 2048 x 10240 | projects the 5 concatenated taps |
| `enc.output_norm`, `output_norm` | 2048 | RMSNorm after `fc`; final RMSNorm |
| `selector_hidden` | 256 x 2048 | selector projection |
| `selector_predecessor`, `selector_successor` | 248320 x 256 each | selector codebooks |
| `blk.N.attn_norm`, `ffn_norm` | 2048 | |
| `blk.N.attn_conv_base`, `ffn_conv_base` | 2 x 2 x 2048 | static conv kernel, `[side][tap][channel]` |
| `blk.N.attn_conv_proj`, `ffn_conv_proj` | 512 x 2048 | dynamic conv kernel, `[side][tap][group]` |
| `blk.N.attn_q` / `attn_k` / `attn_v` / `attn_output` | 2048 / 256 / 256 x 2048, 2048 x 2048 | |
| `blk.N.attn_q_norm`, `attn_k_norm` | 128 | per head |
| `blk.N.ffn_gate` / `ffn_up` / `ffn_down` | 6144 x 2048, 2048 x 6144 | |

The installer stores matrices as 8-bit affine in groups of 64, and norms and
conv bases as fp32. That costs no measurable acceptance: 3.67 against the
GGUF's 3.68 tokens a pass on code at k = 3. A target must be family
`qwen38flash`, hidden 2048, vocabulary 248320, with at least 37 layers.

### The forward pass

**Context path**, for each target token at position `t`, once it is final:

1. Taps: the attention sublayer's input (`blockInput`, after the gated
   hyper-connection read) at layers 20, 24, 28, 32 and 36.
2. `c = RMSNorm(fc(concat(taps)), enc.output_norm)`.
3. In each drafter layer, `K = rope(k_norm(attn_k(c)), t)` and `V = attn_v(c)`,
   written to that layer's ring at `t mod 2048`.

**Draft pass** at anchor position `p`, anchor token `a` (the last emitted token,
not yet in the ring):

1. Block tokens `[a, M, M, …]` (M = mask token) at `p … p+B-1`, embedded with
   the target's embedding into the residual `r`.
2. Per layer:
   - `x = RMSNorm(r, attn_norm)`; `dyn = attn_conv_proj(x)`
   - `xc = conv(x, base[0], dyn[0:256])`, a 2-tap conv along the block:
     `out[t] = (base[0][0][d] + dyn[t][0*128+g]) * x[t] + (base[0][1][d] + dyn[t][1*128+g]) * x[t-1]`,
     with `x[-1] = 0` and `g = d / 16`
   - `q, k, v` from `xc`; per-head norms; rope at `p+i`
   - attention, scale `128^-0.5`, q head `h` reading kv head `h / 8`: block
     query `i` sees ring keys `[max(0, p+i-2047), p)` and block keys `p … p+i`
   - `o = attn_output(attn)`; `r += conv(o, base[1], dyn[256:512])`
   - the same shape for the MLP: norm, `ffn_conv_proj`, conv, SwiGLU, conv, add
3. Positions 1…B-1: `RMSNorm(r, output_norm)`, the target's full LM head, top 16.
4. Selector: `h = selector_hidden(x_i)`. Each candidate `c` scores
   `logit(c) + Σ_r pred[prev][r] · h[r] · succ[c][r]`, where `prev` is the anchor
   and then the candidate just chosen. The best one is the draft. Its softmax
   over the 16 scores is the confidence used by the cuts.

### Settled questions

The numbers are the ones `benchmark/dflash/dflash_reference.py` refers to. Answers 1, 2,
4 and 7 come from SGLang's source, read 2026-12-12 at `9759145`.

1. **Tap point:** the attention input after the hyper-connection read.
2. **Attention inside the block:** causal. The warpgrid runtime lets every
   block position see every other, which does not match the reference.
3. **Head:** the full one. A 64K-row head loses 0.12 (code) and 0.06 (document)
   tokens a pass at k = 3; a prompt-adaptive shortlist loses 0.18 and 0.09.
4. **Selector:** as above. SGLang samples the draft path at temperature > 0;
   Stowaway always drafts the best candidate (see
   [Phase 6](#phase-6-sampling)).
5. **Q8_0 or Q4_K_M:** Q8_0. The importer stores 8-bit either way.
6. **Images:** open.
7. **Block length:** always draft 8 positions, and choose separately how many to
   check. With causal attention, a shorter block gives the same first drafts.
8. **Which SGLang:** public `main`. The build the model card names is not public.

## How it was built and checked

### Phase 3: the Metal drafter and shadow mode

Results of 2026-12-12. `TinyTitanBench dflash-replay` compares the Metal drafter
with the numpy reference on saved taps (235 code anchors). The first draft is
identical at every anchor, and 99.7% of all drafted tokens are identical. The
residual and two layer outputs overflow fp16, so they are fp32. A draft pass
takes 12.1 ms of GPU on code and 14.9 on the document, of which the head is 6.0.

Shadow mode drafts beside normal decoding, changes no output, and logs what a
check would have accepted. Tokens a pass, over 248 anchors:

| Run | k=1 | k=2 | k=3 | k=5 | k=7 |
|---|---|---|---|---|---|
| code, temperature 0, HotRod off | 1.96 | 2.84 | 3.61 | 4.89 | 5.82 |
| code, temperature 0.6, HotRod 0.05 | 1.90 | 2.67 | 3.34 | 4.42 | 5.21 |
| document, temperature 0, HotRod off | 1.73 | 2.23 | 2.58 | 2.96 | 3.12 |
| document, temperature 0.6, HotRod 0.05 | 1.72 | 2.23 | 2.58 | 2.98 | 3.17 |
| code, thinking high, temperature 1.0, HotRod 0.02, 88 slots (2 runs) | 1.74-1.77 | 2.31-2.32 | 2.74-2.75 | 3.27-3.42 | 3.60-3.80 |
| document, thinking high, temperature 1.0, HotRod 0.02, 80 slots (2 runs) | 1.81-1.83 | 2.45-2.46 | 2.93-2.96 | 3.56-3.61 | 3.96-3.98 |

Temperature costs little. Reasoning text drafts worse than answers: 2.74 against
3.61 tokens a pass on the code prompt at k = 3. A confidence cut of 0.7 reaches
nearly the tokens of k = 7 with fewer rows (code, temperature 0, HotRod off: 5.21
tokens from 4.86 drafts), so the cut decides the block length.

### Phase 4: rolling back rejected rows

`RealForwardRunner+DFlash.swift`. Every row of a block runs, then the state goes
back to the last kept row. The linear-attention state, its conv tails and the
n-gram window are copied aside and put back; the K/V cursor is rewound. The
sparse-attention indexer needs nothing. The drafter's context is committed for
kept rows only. Drafts stop before a stop token.

- `DFlashRollbackTests` rolls a block of 5 back to every length on a synthetic
  Qwen4. The next 12 steps match plain decoding bit for bit.
- With rows checked one at a time, output matched DFlash off on the golden
  prompts, on a 44-token code prompt and on prompts of 9,248, 9,722, 12,980 and
  21,206 tokens (temperature 0, HotRod off, 88 slots).

Long prompts accept less: 1.93 to 2.57 tokens a block against 4.72 on code. Why
is not established.

### Phase 5: checking all rows in one pass

`RealForwardRunner+DFlashPass.swift` runs a block's rows layer by layer on
decode's kernels. Each row's attention and router run first. The experts of all
rows are read once, as one union, and each row's routed MLP starts as soon as its
own experts are in. Each row's output is bit-identical to a decode step. Under
HotRod, each row applies decode's stand-in rule to its own router output.

A block does not raise the SSD bytes per token when its drafts are kept. The
distinct experts per layer for 2 to 5 tokens grow to 1.60 / 2.12 / 2.57 / 2.98
times one token's on code, about as fast as the tokens. Rejected rows waste
their reads (+52% misses on the document).

**Verify-cost table.** `TinyTitanBench verify-cost` runs a token's 412 resident
8-bit matrices (2.39 GB) for N rows at once, against decode's kernel for one row
(24.1 ms). All outputs are bit-identical. Median of 12 interleaved rounds:

| Rows N | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| R=2, one simdgroup a weight row pair | 1.032 | 1.041 | 1.061 | 1.102 | 1.355 | 1.614 | 1.976 |
| R=2, inputs split over 2 simdgroups | 1.044 | 1.149 | 1.155 | 1.371 | 1.376 | 1.693 | 1.696 |

So reading the weights once serves up to 5 rows almost free. The pass uses this
kernel for the LM head (32 ms a pass down to 12) and for the staged projections.
Staging helps under HotRod and hurts without it, because without HotRod it
exposes the expert reads that slower attention had hidden:

| Prompt, decode s (round 1 / 2) | DFlash off | row by row | staged |
|---|---|---|---|
| code, HotRod off | 27.00 / 26.64 | 19.67 / 19.63 | 21.60 / 21.19 |
| code, HotRod 0.05 | 15.67 / 15.29 | 16.36 / 16.34 | 14.29 / 13.96 |
| document 9.2k, HotRod 0.05 | 25.17 / 24.86 | 31.70 / 31.81 | 27.62 / 29.50 |
| source code 21k, thinking, HotRod 0.05 | 36.14 / 33.86 | 41.25 / 40.18 | 40.13 / 39.28 |

These runs are from 2026-12-12, before the adaptive switch.

### The adaptive switch

`DFlashAdaptiveSwitch` turns drafting on and off within a reply. It starts with 8
plain steps to learn what one costs. It then judges runs of 8 blocks. A run that
keeps fewer tokens per row than a row costs pauses drafting for 16 plain steps,
and the pause doubles up to 256 while runs keep losing. Both paths produce the
target's own tokens, so with HotRod off the switch cannot change output.

On code it never paused. On the document with HotRod off it paused 6 times a
run, which removed the earlier loss. On the document at HotRod 0.05 runs win and
lose on noise, and each win resets the pause, so a loss remains.

### Phase 6: sampling

Each row is sampled by the ordinary sampler at its own position, and drafts are
kept while the sample equals the draft. This is the exact speculative rule for a
single-token draft (`DFlashAcceptTests` checks the distribution to 1e-12). The
sampler's randomness is keyed by position, so a fixed seed gives the same bytes
with DFlash on or off. Code prompt, 256 tokens, `--seed 42`, HotRod off, single
runs, 2026-12-12:

| Sampling | Decode off → on | Tokens a block | Drafts kept |
|---|---|---|---|
| temperature 0.6, top-k 20, top-p 0.95, presence 1.5 | 27.27 → 21.93 s | 3.75 | 74.2% |
| model default (temperature 1.0) | 26.91 → 22.42 s | 3.54 | 72.6% |

## Cost model for the go/no-go

`benchmark/dflash/dflash_projection.py` prices a pass of N = k + 1 rows:

    t_pass ≈ t_draft + t_resident·f(N) + t_routed·U(N) + t_idle + t_host
             + t_snap(N) + t_ngram(N)
    tokens per pass = 1 + Σ_{i=1..k} P(first i drafts accepted)

`f(N)` is the verify-cost table, `U(N)` the growth of the expert union, and
`P(first i drafts accepted)` comes from shadow mode.

The gate was +15% at the low end, for thinking at temperature 1.0 and HotRod
0.02 with the 0.7 cut. The projection there was at least +54%, so the pass was
built. Speed was never measured on that setup. Where projection and measurement
can be compared, the projection was too high: +61% to +89% for the code prompt
with HotRod off (computed before the verify-cost table), against +24% measured. It leaves out the host time of the
accept-and-rollback loop. It also prices all resident weights as shared between
rows, while the pass runs attention row by row unless staging is on.

## Tried and dropped

| What | Result | Why |
|---|---|---|
| Reading the next layer's predicted experts during a pass | no gain at 1 or 2 reads a layer, slower at 4 (25.27 against 23.34 s) | the guess is right about 40% of the time, and reads are the bottleneck |
| Staged projections with HotRod off | slower than row by row | expert reads become the wait |
| 64K-row head, prompt shortlist | fewer tokens a pass (above) | the full head costs only 6.0 ms |
| Sampled drafts, as SGLang does | first-draft acceptance +0.025 at best (document, temperature 1.0) | loses byte-identity under a seed |
| Verify kernel with 1 or 4 weight rows a simdgroup | 3.0 and 2.2 times one row's cost at N = 8 | 2 weight rows: 1.696 |
| Qwen4's own MTP layer as the drafter | not built | needs one pass, with routing, per drafted token |

## Open

- Count the drafter, its rings and the state copies in the `--ram` plan (note:
  `OffRAMEmbedding` already disables itself under `TINYTITAN_DFLASH=1`, so the
  515 MiB embedding table is accounted for in `resident_floor`, while the
  420 MiB drafter weights are still outside `--ram`).
- Support `--reasoning-budget` (currently `RawCompletion.swift` turns DFlash
  off whenever a reasoning budget is active).
- Save the drafter's context in prompt-cache snapshots.
- Test requests with images, or switch drafting off for them.
- The remaining loss on long documents under HotRod.

[Inkling 2 Mini's DFlash2 study](inkling-dflash2.md) tried the same pass on
another model.
