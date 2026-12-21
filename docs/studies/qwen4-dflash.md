# Plan: DFlash2 speculative decoding for Qwen4 35B-A3B

**Status (2026-12-13): built, experimental and off by default.**
`TINYTITAN_DFLASH=1` turns it on. With HotRod off, output is byte-identical to
decoding without it. Code decodes 24% faster with HotRod off and 8% faster at
budget 0.05; a 9,200-token document is even with HotRod off and 4-15% slower at
0.05. The results are under [Phases](#phases). Part of phase 7 is open: the
drafter's memory is not in the `--ram` plan, and its context is not saved in
prompt-cache snapshots.

The rest of this document is the plan as written on 2026-12-10 and revised on
2026-12-12, with each phase's results added below it. Numbers marked *estimate*
are arithmetic from measurements elsewhere, not measurements of this feature.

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

Qwen4 under HotRod is a different regime (`docs/studies/qwen4.md`, "Where the time
goes" and "Where the GPU waits"): 99% expert hits, about 40 of 57 ms a token
reading resident weights, about 10 ms a token of GPU idle in the router round
trips, and routed experts about 8 ms. Resident reads, router idle and the LM
head are paid once per target pass, not once per token, which is what
speculation amortizes.

DFlash2 is a better draft source here than Qwen4's own MTP layer:

| | DFlash2 | Qwen4 MTP layer |
|---|---|---|
| Size | 240 MB (Q4_K_M) / 431 MB (Q8_0) | built into every Unsloth quant as `blk.40` (0.49-0.92 GB by quant; `GGUFQwen4ExpMap` skips it); 1.58-3.76 GB as the optional standalone `MTP/mtp-*.gguf` |
| Drafting k tokens | one pass of a 5-layer dense model over the block | k sequential passes, each with 256-expert routing and a CPU round trip |
| LM head reads a pass | one, over 64K rows (warpgrid) or all 248K | k full-vocabulary reads, ~5.3 ms each here |
| Reported acceptance | RadixArk, block 8 (anchor + 7): 4.66 tokens a verify step greedy, 4.35 at T=1.0 (six benchmarks pooled; MT-Bench 3.01 / 2.79); warpgrid 77% at k=5, greedy | Unsloth docs: "about 0.89 at `--spec-draft-n-max 1`, 0.68 at 2 and 0.48-0.51 at 3", 1.3x in llama.cpp, depth 2 recommended, 3 and 4 slower |

RadixArk's "acceptance length" is output tokens divided by verification steps,
so it includes the bonus token. Unsloth's figures are not labelled per-position
or cumulative; read as an average acceptance rate at each depth setting, they
are not the cumulative profile the cost model needs.

Unsloth updated the MTP weights after release and ships `MTP/graft_mtp.py`,
which splices the new `blk.40.*` bytes into GGUFs already downloaded (it changes
no draft settings). Stowaway's installs do not carry `blk.40` and keep the
n-gram table in their own `ngram_table.bin`, so grafting a source GGUF changes
nothing installed. It matters only if the MTP path is ever revisited.

## The bar

- Greedy output with DFlash on is **byte-identical** to DFlash off (HotRod
  off), on the qwen4-4 golden and on multi-chunk prompts. Verification decides
  every token, so the drafter's own precision affects only acceptance.
- Sampled output is distribution-exact. With a fixed request `seed` it is also
  **byte-identical** to DFlash off: phase 6's rule samples each verify row with
  the existing sampler, whose randomness is keyed by position, so every
  emitted token is the one non-speculative decode would have drawn.
- A speedup is reported per AGENTS.md's protocol on the client entries
  (Vision, Coder, Chat, Precise). Gains are expected on the HotRod entries
  only; see Risks.
- Off by default until it wins; every part has a switch.

## The files

Downloaded 2026-12-10:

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

RadixArk's Hugging Face repo holds only `config.json`, `model.safetensors`, the
card and the license: **no modeling code**. Its card serves the drafter through
SGLang with `--trust-remote-code`, build `radixark/sglang-day0-qwen4` at
`e5465283`, `--speculative-dflash-block-size 8`. That SGLang build is the
authoritative reference for open questions 1, 2, 4 and 7. The card itself says
"5 causal GQA layers", "Auxiliary target layers: `[19, 23, 27, 31, 35]`"
(0-based; the GGUF's `[20, 24, 28, 32, 36]` and warpgrid's `l - 1` convention
agree), a 2,048-token sliding window and "Selector: Rank 256, top-k 16".

## What the drafter is

### From the GGUF header

`general.architecture = dflash`, 395M parameters, 81 tensors. Metadata:

| Key | Value | Note |
|---|---|---|
| `block_count` | 5 | layers |
| `embedding_length` / `feed_forward_length` | 2048 / 6144 | dense SwiGLU MLP |
| `head_count` / `head_count_kv` / `key_length` | 16 / 2 / 128 | GQA 8 |
| `rope.freq_base` / `rope.dimension_count` | 1e7 / 128 | rope over all 128 dims, NeoX style (pairs `i`, `i + 64`; `config.json` `rope_is_neox_style`); `dimension_sections = [64,0,0,0]`, text positions only |
| `block_size` | 8 | anchor + 7 draft positions |
| `conv_kernel_size` / `conv_group_size` | 2 / 16 | 128 groups of 16 channels |
| `selector_rank` / `selector_top_k` | 256 / 16 | candidate re-ranker |
| `target_layers` | `[20, 24, 28, 32, 36]` | which target hidden states feed it |
| `attention.sliding_window` | 2048 | context window over target features |
| `attention.causal` | True | causal inside the block (open question 2, settled) |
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
| `blk.N.attn_conv_base`, `ffn_conv_base` | [side][tap][channel] = 2 x 2 x 2048, F32 | static conv kernel; side 0 convolves the sublayer input, side 1 its output |
| `blk.N.attn_conv_proj`, `ffn_conv_proj` | 512 x 2048 | dynamic conv kernel, output laid out [side][tap][group] (2 x 2 x 128) |
| `blk.N.attn_q` / `attn_k` / `attn_v` / `attn_output` | 2048 / 256 / 256 x 2048, 2048 x 2048 | attention |
| `blk.N.attn_q_norm`, `attn_k_norm` | 128 | per-head norms |
| `blk.N.ffn_gate` / `ffn_up` / `ffn_down` | 6144 x 2048, 2048 x 6144 | MLP |

Q8_0 file: all matrices Q8_0, norms and conv bases F32. Q4_K_M file: Q4_K, with
Q6_K for some `attn_v` and `ffn_down`; the selector codebooks are Q4_K too.

### The forward pass (as SGLang implements it; warpgrid agrees except the block mask)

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
     `out[t] = (base[0][0][d] + dyn[t][0*128+g]) * x[t]
             + (base[0][1][d] + dyn[t][1*128+g]) * x[t-1]`,
     `x[-1] = 0` (the tap never reaches across a block), `g = d / 16`
   - `q, k, v` from `xc`; `q_norm`/`k_norm` per head; rope at `p+i`
   - attention (scale `128^-0.5`, GQA: q head `h` reads kv head `h / 8`):
     block query `i` attends to ring keys `[max(0, p+i-2047), p)` plus block
     keys `p … p+i`, **causal** (warpgrid lets every block position see every
     other, which the reference does not)
   - `o = attn_output(attn)`; `oc = conv(o, base[1], dyn[256:512])` (same `dyn`)
   - `r += oc`; `x = RMSNorm(r, ffn_norm)`
   - the same shape for the MLP: `dyn2 = ffn_conv_proj(x)`, conv, SwiGLU,
     `ffn_down`, second conv, `r += …`
3. Positions 1…B-1: `RMSNorm(r, output_norm)` → target LM head → top-16.
   The reference uses the full head; warpgrid uses a 64K-row head (target rows
   `0 … 65,279` plus the specials from 248,044 up).
4. Selector: `h = selector_hidden(x_i)` (256); for each of the 16 candidates
   `c`, `score = logit(c) + Σ_r pred[prev][r] · h[r] · succ[c][r]`, where
   `prev` is the anchor for the first draft and the previous slot's chosen
   candidate after it. Greedy: the argmax, giving a one-hot draft. At
   temperature `T > 0` SGLang samples each step from `softmax(score / T)`
   and passes those rows on as `q` (open question 4).

**Bytes a draft pass reads** (*estimate*): ~250 MB of drafter matrices at
8 bits, plus 134 MB for the 64K head rows (508 MB for the full head), plus a few
KB of selector rows. That's 0.4-0.75 GB, about 6-12 ms here. Context commits
are small (`fc` plus 10 projections per accepted token).

## Open questions, to settle before or during phase 1

Questions 1, 2, 4 and 7 were settled from SGLang's source on 2026-12-12
(question 8 says which source).

1. **Tap convention. Settled: the attention input, after the gated
   hyper-connection read.** SGLang (`models/qwen4_exp.py`,
   `_prepare_attn_stage`) captures `attn_boundary.prepare(...)`'s output,
   the gated read that "normalize[s] the streams itself" (Qwen4 layers have
   no separate `input_layernorm`), at the start of layer `id + 1` for each
   `target_layer_ids` entry `[19, 23, 27, 31, 35]`
   (`qwen3_5_text.py`, `set_dflash_layers_to_capture`), so layers 20, 24, 28,
   32 and 36: what the GGUF's `target_layers` says. In Stowaway that is the
   attention sublayer's `blockInput`, the buffer decode dumps as
   `L{L}_attn_in`. All five are GDN layers (full attention is `L % 4 == 3`).
   fc's input is the five taps concatenated in layer order.
2. **Causal or bidirectional inside the block. Settled: causal.** RadixArk's
   `config.json` has `"is_causal": true` and every `layer_types` entry is
   `"sliding_attention"`, which SGLang maps to `AttentionType.DECODER`
   (`dflash.py`, `_get_dflash_layer_attention_params`); the GGUF and the card
   agree. Warpgrid's all-to-all `dflash2_block_attn_kernel` does not match
   the reference. The window is HF's: a query at position `q` sees keys
   `q - 2047 … q` (`get_dflash_attention_sliding_window_size` stores
   `sliding_window - 1`), so ring keys `[max(0, p+i-2047), p)` plus block keys
   `p … p+i`. The conv is causal and never crosses a block (`position mod
   block_size >= tap`). Keep `TINYTITAN_DFLASH_BLOCK_ATTN` only as a
   diagnostic.
3. **The 64K head** is warpgrid's shortcut, not the reference. Use the full
   head in the numpy reference and measure the acceptance cost of 64K. Measure
   a third option beside it: coastline-mlx's prompt-adaptive shortlist (the
   first 32K rows, the special tokens, and the 16-row tiles of every token in
   the prompt and output so far; `build_draft_shortlist_tiles` in its
   `mtp.py`). A narrower head costs only acceptance, never output.
4. **Selector inputs. Settled, and it changes phase 6.** SGLang
   (`dflash.py`, `CandidateSelector`, `DFlash2DraftModel.compute_candidates`;
   `dflash_worker_v2.py`, `_selector_lattice`):
   - Rows 1…B-1 of the drafter's final-normed output go through the
     **full** target LM head; the top 16 per row are the candidates, their raw
     logits the unary scores (`logit_scale` / `output_multiplier` 1.0, no
     softcap).
   - `h = selector_hidden(row)` (rank 256). Edge score for slot `e`,
     predecessor candidate `p`, candidate `c`:
     `unary[e][c] + Σ_r pred[prev(e,p)][r] · h_e[r] · succ[cand[e][c]][r]`,
     where `prev(0, ·)` is the anchor token and `prev(e, p) = cand[e-1][p]`.
     `pred` is `selector_predecessor`, `succ` is `selector_successor`.
   - The walk: greedy rows take the argmax at each step, following the chosen
     predecessor. **At temperature > 0 the path is sampled**: slot 0 from
     `softmax(score[0, ·, ·] / T)`, then each transition from
     `softmax(score[e, chosen, ·] / T)`, with the request's temperature and no
     top-p or top-k, and the realized rows are returned as the draft
     distribution `q` for verification (`sample_path`). Sampling is on by
     default (`_selector_sampling_enabled = not _is_npu`).
   - Verification then uses `q`: token-wise rejection sampling, or block
     verification when `--speculative-use-block-verification` is set, as
     every Qwen4 DFlash2 recipe in SGLang's cookbook does. SGLang's own
     comment: for a greedy (point-mass) draft "token-wise verification already
     accepts every prefix with its target probability" and block
     verification changes nothing. RadixArk's T = 1.0 acceptance (4.35
     tokens a step) is measured that way, with sampled drafts, so this
     plan's argmax-draft rule should be expected to accept less at T > 0.
     Phase 6 now weighs the two (see there).
   - SGLang also trims verification by confidence: `DSparkVerifyPlanner`
     with an `OnlineAcceptanceEstimator`, a per-position logistic model
     `p_k = sigmoid(slope · logit(q_max_k) + intercept_k)` refitted on verify
     outcomes while serving. The feature is the row's maximum `q`, never the
     drawn token's probability, which "would select on the proposal and bias
     the output". For argmax drafts any cut is lossless.
5. **Q8_0 or Q4_K_M.** Stowaway converts GGUF residents to 8-bit affine on
   import, so the Q4 file would not save memory without a 4-bit path. Start
   from Q8_0 (near-lossless requantization); compare Q4 acceptance later.
6. **Images.** The drafter ropes 1-D text positions. Qwen4 image prompts use
   interleaved mRoPE in the target. Disable DFlash for requests with images
   until checked.
7. **k = 3 against k = 7 (block_size 8), at temperature > 0. Partly
   settled.** SGLang serves shorter blocks: `--speculative-num-draft-tokens`
   overrides the checkpoint's `block_size`, and `set_block_size` passes it to
   the convolutions. With causal attention and a conv that only looks back
   (question 2), a block of `k + 1` gives exactly the first `k` drafts of the
   block of 8, so the two ways of drafting are the same and nothing is off
   the training distribution. What stays open is the cost side, plus
   acceptance by position at T > 0:
   - Draft the full block of 8 (the pass is weight-bound, so 8 positions cost
     about what 4 do) and choose the **verify** length separately: fixed k,
     or a confidence cut as in question 4. k is then purely a verify-cost
     choice, priced by the union table and the cost model.
   - Measure per-position acceptance for k = 3 and k = 7 in shadow mode at
     temperature 0, at 0.6 (the server's default) and at 1.0 (RadixArk's
     published setting, with top-p 0.95 and top-k 20, to check against the
     card's 4.35), for argmax drafts and for sampled drafts (phase 6).
8. **Which SGLang.** The card names `radixark/sglang-day0-qwen4` at
   `e5465283`; that is not a public GitHub repo, and `e5465283` is not in
   `sgl-project/sglang` (probably a Docker image tag). The answers above are
   from public `sgl-project/sglang` `main` as of 2026-12-12 (`9759145`).
   RadixArk's `config.json` records its export for SGLang `c19e9c7d`
   (2026-11-23). At that commit the drafter code (conv, edge scores, path
   walk, attention type) is the same as on `main`, but Qwen4 captured no aux
   hidden states at all: the tap above arrived with `0f853ba64` (2026-12-09,
   PR #55681), "split out of #55182 (Qwen4 day-0 support)", which captures
   "the attention-stage input of selected layers". So the tap is the day-0
   build's, not an inference.

## Where it plugs into Stowaway

| Concern | Today | Change |
|---|---|---|
| Import | `GGUFSnapshotConverter` dispatches by architecture; `GGUFQwen4ExpMap` skips the MTP block | New `GGUFDFlashMap` for `general.architecture = dflash`; drafter installed as its own model directory with `TinyTitanRepack --input-gguf` |
| Family and checks | `.qwen36MTP`, `.qwen38flashMTP` drafts; shape checks in `Model+Loading.swift` (`case .qwen36MTP`, ~line 463) | Done differently: its own manifest (`DFlashManifestV1`) and loader (`DFlashDrafterWeights`), no `ModelFamily` case; see phase 2 results |
| Catalogue and session | `TinyTitanServer/Core/ModelCatalog.swift:246` marks drafts "served only beside its target"; `ModelSessionPlan` carries `mtpModelDirectory`, `mtpMemoryMiB` | Same for the DFlash drafter, generalized to "draft model" |
| Taps | Decode HC read: `RealForwardRunner+Residual.swift:100`; prefill `encodeReadRows`: `:287` | When the sublayer is attention and the layer is a tap, copy `blockInput` rows into a `[5, rows, 2048]` buffer |
| Drafter runtime | none | New `DFlashDrafter`: weights, 5 rings (5 x 2048 x 256 x 2 x 2 B = 10 MiB at fp16), context commit, draft pass. New `dflash.metal` (conv, block attention, ring store, tap concat, top-16) with a Swift wrapper; reuses the 8-bit GEMV/GEMM, RMSNorm, rope, SwiGLU and embedding kernels |
| Verify | `verifyGreedyPair` (`RealForwardRunner+MTP.swift:103`) runs exactly 2 rows; `executePrefillChunk` refuses `snapshotGDNAfterFirstToken` unless `tokens.count == 2` (`RealForwardRunner+Prefill.swift:331`) | `verifyGreedy(tokens:)` for N ≤ 5: a GDN snapshot after every row but the last, restore to any row |
| GDN state | one speculative copy, written inside the delta kernel after row 0 (`gdn.metal`, `checkpointEnabled && t == 0u`) and copied back on rejection (`GDNStateManager.encodeSpeculativeRestore`, line 269) | N-1 copies, still written inside the kernel (`t < N - 1`, a snapshot stride): 60 MiB each in fp32 across 30 layers (32 x 128 x 128 x 4 B a layer). bf16 would halve that but break identity. Rollback picks the live copy by slot index, since state is already bound by (buffer, offset), so there is no 60 MiB copy back. The conv tail can be rebuilt from the old tail plus the pass's kept input rows instead of being saved per row |
| n-gram rows | read asynchronously one token ahead (`startPLEGather`, 16 rows a token) | The draft tokens' rows are known once the draft pass ends: read all N rows' rows then, overlapped with the end of drafting (~64 rows, ~1 ms at the SSD's ~58k rows/s) |
| Other carried state | `rewindPLE(acceptedRows:passRows:)` is general; `KVCacheManager.rewind(to:)` is general | Check the QSA indexer: a 4-token pooled block closed inside a partly rejected pass must be recomputed; the current comment relies on the replacing row, which holds for 2 rows |
| Expert plan | the pair schedule needs `slots >= 2 * topK` | Plan the union of N rows; need `slots >= N * topK` (40 at N=5; every entry has 80+) |
| Loop | `StreamingMTP` (`produce`, `advance`): greedy only (`config.isPureGreedy`, `RawCompletion.swift:91`) | A `StreamingDFlash` producer: draft k, verify k+1, accept prefix, rollback, commit context |
| Memory | elastic slots already off beside a draft | Count drafter weights, rings and GDN snapshots in the `--ram` plan |
| Timings | `GenerationTimings` has MTP drafted/accepted | Reuse; add per-position acceptance and the verify union |

Switches (proposed): `TINYTITAN_DFLASH=0|1`, `TINYTITAN_DFLASH_K` (verify
length; the default, 3 for now, is set at the go/no-go by open question 7),
`TINYTITAN_DFLASH_MIN_CONF` (optional confidence cut on the verify length),
`TINYTITAN_DFLASH_SHADOW=1`, `TINYTITAN_DFLASH_HOT_VOCAB`,
`TINYTITAN_DFLASH_BLOCK_ATTN=bidirectional|causal` (diagnostic only: the
reference is causal).

## Phases

Every phase that needs a model run waits until the machine is free; nothing
here runs beside a serving model. Each phase ends in a commit on `dflash`.

**0. Setup (done 2026-12-10).** Branch and worktree; files downloaded and
hashed; header read.

**1. Offline groundwork.** No Swift changes.
- Read SGLang's DFlash2 code for open questions 1, 2, 4 and 7. **Done
  2026-12-12** (the answers are in the questions; question 8 says which
  SGLang).
- `benchmark/dflash/dflash_reference.py`: a numpy drafter that reads the GGUF and
  takes taps from a `TINYTITAN_ACT_DUMP` run. This is the reference the Metal
  drafter is checked against. **Written 2026-12-12, not yet run.** The dump
  it needs (one CLI run, greedy, machine free):

      TINYTITAN_ACT_DUMP=<dir> TINYTITAN_ACT_DUMP_LAYERS=36 \
      TINYTITAN_ACT_DUMP_POSITIONS=<prompt + generated tokens> \
      TINYTITAN_SEQUENTIAL_PREFILL=1 \
      .build/release/TinyTitanCLI --model <Qwen4 install> \
        --prompt "$(cat <prompt file>)" --temperature 0 --max-new <n>

  `--temperature 0` because the CLI otherwise takes the family's sampling,
  and greedy generated tokens are what acceptance is scored against.
  `TINYTITAN_SEQUENTIAL_PREFILL=1` sends the prompt through the decode step,
  the only path that dumps `L{L}_attn_in` for GDN layers (the prefill dump
  `L{L}_in` covers full-attention layers only); `ACT_DUMP_LAYERS=36` reaches
  the deepest tap. Each position writes ~40 layers of stage dumps plus a
  0.5 MB `logits.f16` where the head runs, so keep the run to a few hundred
  tokens. Then `python3 benchmark/dflash/dflash_reference.py --dump <dir> --target
  <Qwen4 install> --prompt-tokens <prompt length> --json <out>`: greedy
  acceptance and tokens a pass for k = 1…7, full head vs 64K vs shortlist,
  selector vs plain top-1, split prompt / generated; with `logits.f16`
  present, `p(argmax)` and `Σ min(p, q_T)` at T 0.6 and 1.0;
  `--trace-anchor P` saves one block's intermediates for phase 3.
  Model-free tests: `test_dflash_reference`.
- `benchmark/dflash/route_union.py`: from one `TINYTITAN_ROUTE_TRACE` run (document
  and code prompts), the distinct experts per layer for windows of 2-5 tokens,
  and how many are cached at 80, 88 and 96 slots. This prices verification.
  **Written 2026-12-12, not yet run.** The trace is plain text, `position
  layer e0 … e7`, before HotRod stand-ins, prefill and decode both; it holds
  no residency, so the script replays the slot cache's own policy (LFU, LRU
  ties, empty slots first, counts reset at the prefill-to-decode switch;
  `PreadExpertStreamer.shouldEvictSlot`). `TINYTITAN_PREFETCH_TRACE` records
  real residency before each decode plan; given one, the script checks its
  replay against it (HotRod off: that trace records experts after
  stand-ins). Run: `python3 benchmark/dflash/route_union.py <trace> --manifest
  <install>/manifest.json [--emit <tokens a pass>] [--prefetch-trace <f>]
  --json <out>`. Verify passes reuse the real next tokens' routing for every
  row, so `--emit` below N prices rejected rows only approximately.
  Model-free tests: `test_route_union`.
- *Exit:* questions answered or switch-gated; reference drafts for one dumped
  prompt; the union table.

**Phase 1 results (2026-12-12, commit 7cb33d31, Qwen4 UD-Q4_K_M, CLI, chat
template, thinking off, HotRod off).** Prompts: the golden code prompt (44
tokens) and the first 1,136 words of the golden long document plus its
summary request (1,924 tokens); 256 generated tokens for the traces, 200 for
the dumps. Files: `.build/dflash-phase1/` in the dflash worktree
(`run_phase1.sh` reruns every capture).

*The taps are right.* The numpy drafter on Stowaway's `L{L}_attn_in` taps
drafts the target's own greedy output with first-draft acceptance 0.96 (code)
and 0.77 (document). Every generated token in both dumps is the argmax of the
previous position's dumped logits (no mismatch in 199 + 199).

*Acceptance*, greedy, on the generated region (193 anchors each), full head +
selector; tokens a pass (1 + accepted, capped at k):

| | k=1 | k=2 | k=3 | k=4 | k=5 | k=7 |
|---|---|---|---|---|---|---|
| code | 1.96 | 2.86 | 3.68 | 4.41 | 5.05 | 6.10 |
| document summary | 1.77 | 2.29 | 2.62 | 2.82 | 2.93 | 3.01 |

Cumulative acceptance: code 0.96 / 0.90 / 0.82 / 0.74 / 0.64 / 0.56 / 0.49;
document 0.77 / 0.52 / 0.33 / 0.20 / 0.11 / 0.05 / 0.03. The selector adds
+0.13 (code) and +0.04 (document) tokens a pass at k=3 over plain top-1; the
64K head costs 0.12 / 0.06 and the shortlist 0.18 / 0.09 at k=3 (open
question 3: keep the full head unless its cost says otherwise). Drafts over
prompt text (teacher-forced user turn and template) are rarely accepted
(0.17 first draft), which does not matter: only generated text is drafted.
At T = 0.6 / 1.0 the first draft's acceptance is `p(argmax)` 0.947 / 0.929
(code), 0.727 / 0.687 (document); sampled drafts' `Σ min(p, q_T)` is 0.939 /
0.922 and 0.730 / 0.712. Sampled drafts gain nothing on code and +0.003 /
+0.025 on the document's first draft: phase 6b is not justified by these.

*The union*, 255 decode tokens, distinct experts per layer for N consecutive
tokens: U(2..5) = 1.60 / 2.12 / 2.57 / 2.98 (code), 1.62 / 2.17 / 2.65 / 3.08
(document); U(8) ≈ 4.1. The replay of the slot cache matches the real one:
seeded from the prefetch trace's residency at the first decode token, it
agrees with the real hit/miss of 98.8-99.5% of planned experts and its
sequential load total is within 1.3% of the real one at 80, 88 and 96 slots
(real loads = planned experts not resident before the plan; the trace's
`misses` leave out the ~20% a predictive-prefetch buffer served).

SSD loads per emitted token, 88 slots, if every draft were accepted: code
37.7 (N=1) -> 36.3 / 35.4 / 34.7 / 34.2 (N=2..5); document 28.5 -> 28.2 /
28.1 / 27.8 / 27.5. **A verify pass does not raise the SSD bytes per token**:
the union of N rows grows about as fast as the tokens it emits, so DFlash
cannot cut expert I/O per token either; it amortizes everything else.
Rejected rows add reads the replay prices only approximately (it uses the
next real tokens' routing, which the next pass reuses): at the measured
acceptance the bounds are, per token at 88 slots, code k=3 34.9-37.6, document
k=3 28.1-42.3.

*Projection* (cost model with: today's measured ms/token at 88 slots,
HotRod off — code 119.5, document 92.9; I/O = loads x 2.31 MB / 2.26 GB/s,
serial; resident 40 ms x f(N); routed compute 8 ms x U(N); idle 10; the
remainder of today's token time as fixed per pass; draft 8; snapshots 0.5 ms a
row). Code k=3: +61% to +84%; code k=7: +73% to +118%. Document k=2: +8% to
+38%; k=3: +7% to +46%; k=7: -22% to +45%. The low ends take the prefill
path's f = 1.65 and the pessimistic reject bound. So phase 1's check passes;
the document case is where the verify kernels' f(N) and a confidence cut on k
decide the outcome. Phase 3's shadow mode measures acceptance in the real
loop, and HotRod's stand-ins change the I/O term, which this projection does
not model.

**2. Import and install.**
- `GGUFDFlashMap`, `.qwen4DFlash`, shape checks, receipt, catalogue entry.
- *Exit:* the drafter installs and verifies; unit tests for the map and checks
  (no model loaded, per the test rules); lint gates pass.

*Phase 2 results (2026-12-12, commits dc4f9f68, 21d02c21, 10ba44d8).* Built
differently from the bullet above in one respect: the drafter is **not** a
`ModelFamily` case. It never runs through `RealForwardRunner`, has no
tokenizer, experts or head of its own, and a family case would have to be
handled (or refused) in every switch over families. It has its own manifest
instead, `DFlashManifestV1` (magic `GTURBO-DFLASH`, family `qwen4_dflash2`),
which records the geometry, the target it needs (family `qwen38flash`, hidden
2048, vocabulary 248320, at least 37 layers for tap 36) and the tensor table.
`drafter_weights.bin` is the standard resident index format: matrices 8-bit
affine group 64 (as the GGUF route stores every non-expert matrix), norms and
conv bases fp32, exact. There is no `GGUFDFlashMap`; `GGUFDFlashImporter`
shape-checks every tensor against the manifest's table and refuses unknown
ones, partial rope, mixed sliding layers and a mask token config.json
contradicts.
- `TinyTitanRepack --input-gguf <dflash.gguf> --output <dir>` installs it
  (`--config-dir` optional; mask token from config.json, `--mask-token-id`, or
  248077 for the Qwen4 vocabulary). `--verify-install` re-hashes a drafter
  and checks its index against the manifest.
- `DFlashDrafterWeights.load` maps it as one no-copy Metal buffer after the
  receipt (or a full hash) and the index check; `checkPairing` refuses a
  target of the wrong family, width, vocabulary or depth. The server
  catalogue skips it as "a DFlash drafter, served only beside its target"
  (the installed release build skips it too, as an unreadable manifest, on
  stderr only).
- Installed: `~/.tinytitan/models/qwen4-35b-a3b-dflash2`, 420 MB, from the Q8_0
  GGUF, verified, in the model log.
- Requantization costs nothing measurable. `dflash_reference.py
  --drafter-install` on the installed weights, generated region, full head
  and selector: code 1.96 / 2.86 / 3.67 / 4.40 / 5.03 / 6.07 tokens a pass at
  k = 1, 2, 3, 4, 5, 7 (GGUF: 1.96 / 2.86 / 3.68 / 4.41 / 5.05 / 6.10); document
  1.77 / 2.29 / 2.62 / 2.82 / 2.94 / 3.02 (GGUF 1.77 / 2.29 / 2.62 / 2.82 / 2.93 /
  3.01). The first draft is the same token at every code anchor; 97% of all
  drafted tokens are.
- 12 new unit tests (toy GGUF through the real importer, the index encoder,
  manifest validation, the runtime loader's hash, receipt and pairing
  checks, the catalogue skip); the full package suite passes (1,936 tests);
  lint passes.

**3. Drafter on Metal, taps, shadow mode.**
- Tap capture in decode and prefill; context commit (prefill commits the
  last 2048 tokens); draft pass; selector.
- Shadow mode: the drafter proposes, the target decodes as today, and the
  server logs what verification would have accepted. Output is untouched.
  Per draft position it logs: whether the draft matched; the target's
  probability of the draft under the request's sampler; the drafter's own
  confidence (softmax over its 16 candidate scores); and the same for the 64K
  head and the shortlist (open question 3). Confidence is for a verify cut:
  verify cost grows with the union of N rows' experts, so stopping the block
  where confidence drops (coastline-mlx's `dynamic_mode`) may beat a fixed k.
- *Exit:* Metal drafts match the numpy reference on dumped taps (same top-1,
  logits within tolerance); per-position acceptance for k = 3 and k = 7 at
  temperature 0, 0.6 and 1.0 (open question 7) on cold and warm document and
  the code prompt, HotRod off and 0.05; acceptance against a confidence cut;
  the cost of shadow mode per token.
- **Go/no-go.** Put acceptance and the union table into the cost model below.
  Continue only if the projected gain on the Coder and Vision entries clears a
  threshold agreed with the maintainer (suggested +15%).

*Phase 3 results (2026-12-12, commits 7891f3ec, ef580be8, 35608a38,
e069af1a; Qwen4 UD-Q4_K_M, CLI, 256 new tokens, the phase-1 prompts).*
Files: `.build/dflash-phase1/` (`run_phase3.sh`, `run_ab.sh`, `run_entry.sh`,
`run_goldens.sh` rerun every arm); projection: `benchmark/dflash/dflash_projection.py`.

*The Metal drafter matches the reference.* `TinyTitanBench dflash-replay` on
the phase-1 dumps (235 code anchors): head top-1 identical at every slot, the
first draft identical at every anchor, 99.7% of all drafted tokens identical
(4 anchors differ, at slots 4-7), logits |diff| mean 0.003, max 0.36; tokens a
pass equal to numpy's on both prompts. Three of the drafter's sums do not fit
fp16 (MLP output reaches 9e4, the residual 7e6): the residual and the
`attn_output` and `ffn_down` outputs are fp32. A model-free test
(`DFlashDrafterTests`) checks the kernels against a CPU reference past two
ring wraps. Draft pass 12.1 ms GPU on code, 14.9 on the document (the block
attends over more context), of which the 248K head is 6.0; selector walk
0.04 ms; commit 0.3-0.7 ms a token.

*Output unchanged with shadow mode off:* `tools/golden-baseline.sh --check`
qwen4-4, gemma4-4, ornith-4 and qwen36-4 (the last three from the external drive) all
byte-identical at e069af1a, all four prompts each.

*Shadow mode* (`TINYTITAN_DFLASH_SHADOW=1` beside the target, or a path;
`TINYTITAN_DFLASH_SHADOW_LOG` writes one JSON line per anchor; the CLI prints
a summary). Taps are copied in decode and in chunked prefill; prefill commits
the context. Logged per anchor: the 7 drafts, the tokens the target emitted,
the drafter's confidence per slot, the head's own top-1, GPU and walk times.
Deviations from the bullet above: acceptance is measured directly (draft ==
emitted token; with the CLI's per-position seeded sampler that is the phase-6
sample-and-compare rule), not as the target's probability of the draft; the
64K head and the shortlist are not logged, phase 1 measured both offline and
both lose. "Warm document" was not run: the CLI starts cold, and warmth
changes acceptance only through HotRod's stand-ins (cold HotRod 0.05 against
HotRod off moves it by about 0.1 token a pass either way).

*Cost of shadow mode* (interleaved, 75 s cool-down, two rounds, decode
ms/token off -> on): code HotRod off 99.9 -> 105.7 (+5.9; output
byte-identical, md5 8a7b3b46 in all four runs); code HotRod 0.05 59.7 -> 74.3
(+14.6); document HotRod 0.05 63.5 -> 78.4 (+14.9). With few SSD waits to hide
behind, the draft pass costs its full time. HotRod 0.05 output differs run to
run with shadow on *and* off (its stand-ins depend on timing).

*Acceptance*, tokens a pass at k = 1…7 (248 anchors each; one run per arm
unless noted):

| arm | k=1 | k=2 | k=3 | k=4 | k=5 | k=7 | first draft |
|---|---|---|---|---|---|---|---|
| code T0, HotRod off | 1.96 | 2.84 | 3.61 | 4.29 | 4.89 | 5.82 | 0.956 |
| code T0.6 / T1.0, off (same output) | 1.93 | 2.77 | 3.54 | 4.23 | 4.84 | 5.90 | 0.927 |
| code T0, 0.05 (3 runs) | 1.91-1.93 | 2.72-2.76 | 3.42-3.51 | 4.05-4.17 | 4.60-4.77 | 5.48-5.71 | 0.91-0.93 |
| code T0.6, 0.05 | 1.90 | 2.67 | 3.34 | 3.92 | 4.42 | 5.21 | 0.899 |
| code T1.0, 0.05 | 1.91 | 2.73 | 3.44 | 4.09 | 4.65 | 5.56 | 0.907 |
| document T0, off | 1.73 | 2.23 | 2.58 | 2.81 | 2.96 | 3.12 | 0.734 |
| document T0.6, off | 1.73 | 2.21 | 2.54 | 2.77 | 2.92 | 3.04 | 0.734 |
| document T1.0, off | 1.73 | 2.21 | 2.54 | 2.75 | 2.88 | 3.00 | 0.726 |
| document T0, 0.05 (3 runs) | 1.75-1.83 | 2.29-2.43 | 2.67-2.87 | 2.92-3.21 | 3.11-3.44 | 3.31-3.73 | 0.75-0.83 |
| document T0.6, 0.05 | 1.72 | 2.23 | 2.58 | 2.82 | 2.98 | 3.17 | 0.722 |
| document T1.0, 0.05 | 1.69 | 2.12 | 2.42 | 2.63 | 2.77 | 2.90 | 0.685 |
| **Coder**: code, thinking high, T1.0, 0.02, 88 slots (2 runs) | 1.74-1.77 | 2.31-2.32 | 2.74-2.75 | 3.04-3.11 | 3.27-3.42 | 3.60-3.80 | 0.74-0.77 |
| **Vision**: document, thinking high, T1.0, 0.02, 80 slots (2 runs) | 1.81-1.83 | 2.45-2.46 | 2.93-2.96 | 3.29-3.33 | 3.56-3.61 | 3.96-3.98 | 0.82-0.84 |

Temperature costs little (open question 7): code loses 0.07 tokens a pass at
k=3 from T0 to T1.0, the document 0.04. **Reasoning text drafts much worse
than answers**: with thinking on, 256 tokens of reasoning give 2.74 tokens a
pass at k=3 on the code prompt against 3.61 for the code answer. The entries
run with thinking on, so the entry rows are the ones that decide.

*Confidence cut* (stop the block at the first slot whose confidence is below
the cut, at most 7 drafts): it reaches k=7's tokens with fewer rows. Coder at
0.7: 3.14 tokens a pass from 2.88 drafts (k=3: 2.74 from 3); Vision 3.48 from
3.23 (k=3: 2.94 from 3); code T0 HotRod off 5.21 from 4.86.

*Projection* (`dflash_projection.py`; baseline = the A/B's shadow-off ms/token
for that arm; I/O = the run's own SSD loads a token scaled by the replay's
union growth, re-run to N = 8; draft = the measured in-loop shadow cost, 14.6
code / 14.9 document; resident 40 ms x f(N), routed 8 x U(N), idle 10,
snapshots 0.5 ms a row. Low end f = 1.65 and the whole N-row union loaded
every pass; high end f = 1.0 and SSD loads per token as at N = 1):

| entry (today) | k=2 | k=3 | k=4 | k=7 | cut 0.7 |
|---|---|---|---|---|---|
| **Coder** 68.5 ms (14.6 tok/s) | +13..+48% | +22..+64% | +25..+73% | +22..+85% | +42..+82% |
| **Vision** 71.6 ms (14.0 tok/s) | +17..+51% | +25..+65% | +28..+74% | +21..+83% | +46..+85% |
| code T0, HotRod off, 99.9 ms | +29..+50% | +40..+65% | +46..+76% | +45..+93% | +61..+89% |
| code T0, HotRod 0.05, 59.7 ms | +37..+78% | +62..+109% | +80..+131% | +110..+173% | +110..+165% |
| document T0, HotRod 0.05, 63.5 ms | +17..+54% | +27..+68% | +31..+77% | +27..+81% | +44..+86% |

So at k = 3 the Coder entry projects 17.8-23.9 tok/s against 14.6, and Vision
17.5-23.0 against 14.0; with a 0.7 confidence cut, 20.7-26.6 and 20.4-25.8.
k = 1 alone does not pay (-4..+26%). The low end rests on f(N), which nothing
has measured on decode kernels yet: at f = 2.0 and a 20 ms draft pass the
Coder's k=3 low end falls to +8%. Phase 5 measures f(N); phase 4 by itself
verifies rows sequentially and is no faster than today.

What the projection does not model: HotRod's stand-in rate for verify rows
(assumed equal to the measured per-token rate); rejected rows' reads beyond
the replay's bound; the host time of the accept/rollback loop; GDN snapshot
cost beyond the estimate; 256-token runs on one prompt per entry, and only
the opening of the reasoning.

*f(N) measured, and the gate (2026-12-12, maintainer's rule: +15% on the
low end, with the 0.7 confidence cut).* Split kernel timing
(`TINYTITAN_KERNEL_SPLIT=1 TINYTITAN_KERNEL_STATS=all`, Coder configuration)
puts the resident decode path at ~35.4 ms a token: ~33.1 ms of 8-bit GEMV
traffic (GDN projections 11.9, LM head 5.4, QSA 4.1, hyper-connection gates
and router ~9.7, shared expert 2.0) and ~2.3 ms of small kernels (GDN
recurrence 1.1, sampler 0.5, norms, conv, the attention core).
`TinyTitanBench verify-cost` runs every 8-bit resident matrix of a token (412
matrices, 2.39 GB, from the install's own buffer) through decode's
`dequant_int8_gemv_vec` and through `verify_int8_gemv` (`Metal/Verify/`) for
N = 1…8 rows, after checking every output row of every N bit-identical to the
decode kernel (57.3 M outputs). Decode kernel: 24.1 ms (95 GB/s). Median of
12 interleaved rounds, two A/B runs each, within 0.5%:

| rows N | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| R=2, one simdgroup a weight row pair | 1.032 | 1.041 | 1.061 | 1.102 | 1.355 | 1.614 | 1.976 |
| R=2, inputs split over 2 simdgroups | 1.044 | 1.149 | 1.155 | 1.371 | 1.376 | 1.693 | 1.696 |

Each simdgroup computes two weight rows (R=2) for all N inputs, reusing one
conversion of x for both; past N = 5 it is ALU-bound (the ten FMAs a weight
block and row that identity requires). Forced unrolling of the row loops
matters (without it R=2 jumped to 1.6 at N = 5). Measured and dropped: R=1
(3.0 at N = 8), R=4 (2.2), x staged in threadgroup memory as half (2.1-2.3)
or as float with precomputed sums (2.5-2.8), a separate x-to-float pre-pass
(2.6).

Taking the better layout per N, g(N) = 1.032 / 1.041 / 1.061 / 1.102 /
1.355 / 1.614 / 1.696, and f(N) = (33.1 g(N) + 2.3 s(N)) / 35.4 with the
small kernels at s = N (low end: run N times) or s = 1 (high end: N-step
kernels; GDN snapshots are priced separately): f low 1.10 / 1.17 / 1.25 /
1.36 / 1.66 / 1.97 / 2.11, f high 1.03 / 1.04 / 1.06 / 1.10 / 1.33 / 1.57 /
1.65. The prefill path's 1.65 is therefore right at N = 6-7 and far too
pessimistic below.

Projection with those tables (everything else as above; low end also loads
the whole N-row union every pass):

| entry (today) | k=3 | k=4 | k=7 | cut 0.7, k <= 4 | **cut 0.7, k <= 7** |
|---|---|---|---|---|---|
| Coder (14.6 tok/s) | +36..+61% | +35..+68% | +12..+55% | +50..+66% | **+54..+73%** (22.5-25.3 tok/s) |
| Vision (14.0 tok/s) | +38..+62% | +36..+69% | +12..+57% | +50..+67% | **+54..+75%** (21.6-24.4 tok/s) |

**Gate passed** (+54% against +15% on the low end, both entries): go to
phases 4 and 5. With f climbing past N = 6, the cut is worth more than a long
fixed k (k = 7 alone is +12% on the low end); capping the cut at k <= 5
costs 2 points. The model still leaves out the host time of the
accept/rollback loop, which phase 4 measures, and the earlier Qwen3.8 attempt
lost ~200 ms a pass there.

**4. Verification bookkeeping.** The accept/rollback loop, proved against
plain decode. The prefill path cannot be the oracle: its kernels sum in a
different order from decode's, and the Qwen3.8 pair verify through it
diverged from scalar decode at character 553
(`docs/qwen38-speculation-and-compression-verdict.md`). So this phase verifies
the N rows **sequentially with the decode kernels**: run every row whatever the
drafts, save the GDN state after each, then accept and roll back. The numerics
are decode's by construction, so any mismatch is a bookkeeping bug.
- Covers: GDN slot-index rollback and conv tail, `KVCacheManager.rewind`,
  `rewindPLE`, the QSA indexer's pooled blocks across a partly rejected pass,
  the sampler's penalty history, timings.
- A unit test on the synthetic Qwen4 (no model loaded), after coastline-mlx's
  `test_exact_gdn_and_kv_rollback_parity` but bitwise: verify a block of 5, roll
  back to n for each n in 0...4, and require state and the next token's logits
  to equal n + 1 sequential decode steps exactly.
- *Exit:* byte-identical greedy output with DFlash on and off (HotRod off) on
  the qwen4-4 golden, the 8k/12k-token prompts and a 20k+ multi-chunk prompt.
  Slower than off by design; speed is phase 5's job.

*Phase 4 results (2026-12-12, commits 8774fbe8, 97a4b084).* Built as
`RealForwardRunner+DFlash.swift`, on with `TINYTITAN_DFLASH=1` (cut
`TINYTITAN_DFLASH_CUT`, default 0.7; cap `TINYTITAN_DFLASH_KMAX`, default 7).
Every row of a block runs through the decode step; after the first row whose
output disagrees with the next draft, the GDN state and conv tails (the
speculative copy, now captured by a blit), the n-gram window (a blit) and its
hashed context are saved; the rows after it still run, then everything is put
back and the K/V cursor rewound. The QSA indexer needs nothing: decode
appends and repools a block before scoring, and scores only blocks up to its
own position, so a rejected row's raw keys and pooled blocks are never read.
The drafter's context is committed for kept rows only. Drafts stop before any
stop token, and a block drafts at most the tokens still allowed, so a stop
token or max tokens always ends on the block's unfed last token and the
prompt cache sees the same K/V-backed tokens as with DFlash off.
- The CLI and server apply the family's presence penalty at temperature 0,
  which takes the logits head, not the fused greedy one. Row j samples with
  the drafts before it in its history, and the sampler unfolds the rejected
  drafts from its incremental penalty table (`unfoldPenaltyHistory`).
- Unit test (`DFlashRollbackTests`): the synthetic Qwen4 at indexer budget 8,
  a block of 5 rolled back to n = 0...4, then 12 more steps; their logits
  equal n + 1 plain steps' bit for bit. Leaving out the GDN, window or context
  restore each fails it (~1,020 of 1,024 logits differ).
- Identity on Qwen4 UD-Q4_K_M, temperature 0, HotRod off, 88 slots, all exit 0:

  | Prompt | Tokens | New | md5 off = on | tokens a block | drafts kept | decode off → on |
  |---|---|---|---|---|---|---|
  | qwen4-4 golden (4 prompts) | | | identical to baseline | | | |
  | code, thinking off | 44 | 256 | 8a7b3b46 | 4.72 | 81.7% | 25.6 → 29.4 s |
  | long document, thinking off | 9,248 | 384 | bd9c8dd0 | 2.41 | 63.6% | 36.8 → 49.4 s |
  | engine source, thinking on | 9,722 | 512 | 3f95aacf | 2.10 | 64.7% | 45.1 → 62.3 s |
  | engine source, thinking on | 12,980 | 512 | bd01233d | 1.93 | 57.2% | 44.5 → 63.2 s |
  | engine source, thinking on, 6 chunks | 21,206 | 512 | cfc9a371 | 2.57 | 71.4% | 55.0 → 66.9 s |

  Slower, as planned: every row is a full decode step. Note the long prompts
  accept less than phase 3's entry prompts did (1.9-2.6 tokens a block at cut
  0.7 against 2.7-3.0 at k = 3), and the 0.7 cut drafts only 1.6-2.2 rows a
  block there. Why is not established (the drafter attends to its last 2,048
  positions only; the content also differs); it bears on phase 5's payoff.

**5. Verification, fast path.** Decode-style kernels for N ≤ 5 rows, each
reading weights once:
- the 8-bit resident GEMV (`dequant_int8_gemv_vec`), with fused HC gates;
- the GGUF expert kernels for every format the installs use (Q4_K, Q5_K, Q6_K
  and IQ4_XS for Q4; IQ3_S, IQ4_XS and Q4_K for Q3), with experts de-duplicated across
  rows (warpgrid's `qwen4_moe_nvfp4_gate_up_dedup_kernel` is the pattern);
- GDN: N sequential steps in one dispatch, writing the per-step snapshots from
  registers (the existing row-0 checkpoint generalized; coastline-mlx's
  `fused_gated_delta_with_snapshots` is the same pattern, though checked only
  to 1e-5);
- QSA/attention for N queries; the LM head over N rows;
- host: one command buffer chain and one cache plan a pass.

Each row must sum in the same order as the decode kernel, or identity is lost.
- *Exit:* identity as in phase 4; speed by the protocol against DFlash off.

*Phase 5 progress (2026-12-12, commits 5b5c9a1c … 3decc568).* The pass
(`RealForwardRunner+DFlashPass.swift`, on whenever `TINYTITAN_DFLASH=1`;
`TINYTITAN_DFLASH_PASS=0` goes back to phase 4's row-by-row verify) runs a
block's rows layer-major on decode's kernels: per layer, each row's attention
and router, then every row's experts as one union read once, then each row's
routed MLP. Identity: the pass equals row-by-row verify on every row's logits
and the 12 steps after, at 4- and 8-bit residents (`DFlashRollbackTests`), and
every real run below printed DFlash off's md5.
- First timing, 2x slower a row than row by row, was two bugs, found with a
  per-pass time breakdown and a GPU timeline (`[dflash-pass]` line,
  `TINYTITAN_DFLASH_PASS_TRACE=<pass>`): the per-row hyper-connection and
  n-gram saves were sized like the runner's prefill-chunk buffers, so every
  row copied ~64 MB twice a layer; and every expert read waited until all
  rows' attention had run. Row buffers are one decode row now, and each row's
  new experts are planned, pinned and read as soon as its router has run, so
  the reads overlap the later rows' attention.
- The logits head runs once over all rows (`verify_int8_gemv`, R=2): 32 → 12
  ms a pass.
- Linear layers can run staged, with the input and output projections as
  N-row GEMVs (`TINYTITAN_DFLASH_PASS_GEMV=1`; decode's GDN step split into
  `encodeGDNInputProjectionsDecode` / `encodeGDNRecurrenceDecode`,
  unchanged). Correct, but slower: once the attention is fast, the expert
  reads it used to hide are exposed. Off by default.

Interleaved A/B, 75 s cool-downs, 2 rounds; Qwen4 UD-Q4_K_M, the code prompt
(44 tokens, thinking off), 256 new tokens, temperature 0, HotRod off, 88
slots; every arm md5 8a7b3b46:

| Arm | Round 1 | Round 2 | io ms a pass |
|---|---|---|---|
| DFlash off | 27.16 s | 26.54 s | |
| pass, layers row by row (default) | 23.46 s | 23.90 s | 103 |
| pass, staged GDN | 27.82 s | 28.85 s | 143-146 |
| staged GDN, no I/O wake buffer | 28.90 s | 29.00 s | 140-142 |

So the pass is now 11-14% faster than DFlash off on this prompt (4.6 tokens a
block), with the projections still row by row. What limits it is the expert
reads: a pass of 5.6 rows reads a union of ~25 experts a layer, and nothing
can start them before the layer's routers have run. The next layer's router
on this layer's MLP input (decode's probe) could predict them.

*Each row's routed MLP as soon as its experts are in.* Row r needs only the
reads started for rows 0…r, so its routed buffer is committed when those
land and runs under the later rows' reads (`TINYTITAN_DFLASH_PASS_ROW_ROUTED=0`
restores one buffer after every read). Same protocol, every arm md5 8a7b3b46:

| Arm | Round 1 | Round 2 |
|---|---|---|
| DFlash off | 27.00 s | 26.64 s |
| pass, one routed buffer a layer | 23.68 s | 23.69 s |
| pass, routed row by row (default) | 19.67 s | 19.63 s |
| pass, staged GDN + routed row by row | 21.60 s | 21.19 s |

The pass decodes this prompt 1.36x as fast as DFlash off (13.0 against 9.5-9.6
tok/s), at 4.72 tokens a block. Staging the linear layers still loses, by
less: its reads are still exposed.

*Long prompts (commit bcf8b056, same protocol, temperature 0).* Where the
drafter accepts little, the pass loses: every row's experts are read, kept
or not (misses +52% on the document), and the reads are what a pass waits on.

| prompt | tokens a block | DFlash off | DFlash on | change |
|---|---|---|---|---|
| code, 44 tokens, 256 new | 4.72 | 27.00 / 26.64 s | 19.67 / 19.63 s | 1.36x faster |
| document, 9,248 tokens, thinking off, 384 new | 2.41 | 36.91 / 36.47 s | 40.08 / 39.87 s | 8.6-9.3% slower |
| engine source, 21,206 tokens, thinking on, 512 new | 2.57 | 56.08 / 56.19 s | 54.68 / 54.04 s | 2.5-3.8% faster |

Break-even is therefore near 2.5 tokens a block. Next: let the pass turn
itself off while recent blocks accept less than that, and probe again later.

*Under HotRod 0.05 (commit e777dc7b, same protocol, 88 slots).* The pass
now takes HotRod: each row gets decode's stand-in rule (`HotRodPlan`) on its
own router logits, over the layer's resident experts plus those the earlier
rows started reading; the synthetic test is bit-identical to row-by-row
decode under HotRod (64 slots, prefetch ring off). Decode time, round 1 / 2:

| prompt | DFlash off | pass | pass + staged GDN (`_PASS_GEMV=1`) |
|---|---|---|---|
| code T0, 256 | 15.67 / 15.29 s | 16.36 / 16.34 s (-5%) | 14.29 / 13.96 s (+10%) |
| code seeded T1.0, 256 | 15.65 / 15.89 s | 16.08 / 16.02 s (-2%) | 13.86 / 13.44 s (+16%) |
| document 9.2k, 384 | 25.17 / 24.86 s | 31.70 / 31.81 s (-21%) | 27.62 / 29.50 s (-12%) |
| source 21k, thinking, 512 | 36.14 / 33.86 s | 41.25 / 40.18 s (-14%) | 40.13 / 39.28 s (-12%) |
| source 21k + "write Swift", thinking off | 34.66 / 34.04 s | 38.15 / 39.21 s (-11%) | 37.10 / 37.65 s (-8%) |
| same, thinking on (512 tokens all reasoning) | 34.04 / 34.84 s | 41.47 / 42.17 s (-18%) | 39.97 / 37.85 s (-12%) |

HotRod cuts the pass's reads to 16-34 ms, so each row's own resident work is
exposed: a row costs 0.73-0.99 plain decode tokens under HotRod against
0.62-0.82 with HotRod off. In all 13 arms measured (HotRod off and on) the
pass won exactly when tokens kept per row run exceeded that row cost, which
is the quantity an adaptive switch should watch. Staged GDN beats the plain
pass under HotRod everywhere (it loses with HotRod off). Report:
https://claude.ai/artifact/KFiGHix8xC5beyg4r2yMB7

*Opt-in wrap-up (commit 5d89dda7).* Three changes, then a sanity grid:
- A block whose first draft is below `TINYTITAN_DFLASH_CUT0` (0.5) drafts
  nothing and runs as one plain decode step. Before, the first draft was fed
  whatever its confidence, so no block ever drafted nothing (the 0 in the
  kept-per-block histograms counts rejected first drafts, not empty blocks).
- `TINYTITAN_DFLASH_PASS_GEMV` defaults to HotRod's setting; `=1`/`=0` override.
- `DFlashAdaptiveSwitch`: 8 plain warm-up steps, then runs of 8 blocks; a run
  keeping fewer tokens per row than a row costs (block wall time per row over
  the recent plain step, both timed start to next start in the loop) pauses
  drafting for 16 plain steps, doubling to 256 while probes lose.
  `TINYTITAN_DFLASH_ADAPTIVE=0` drafts every step.

Golden checks qwen4-4 (DFlash off and on), ornith-4, gemma4-4: all identical.
Full package suite: 1,951 tests pass. Lint exit 0. Sanity grid, T0, 88 slots,
interleaved, 75 s cool-downs, decode round 1 / 2, all 16 runs exit 0:

| prompt | HotRod | DFlash off | DFlash on | change | switch |
|---|---|---|---|---|---|
| code, 256 | off | 24.86 / 25.80 s | 20.64 / 20.24 s | +24% (same md5) | 0 pauses; row cost 0.47-0.52 |
| code, 256 | 0.05 | 15.34 / 15.20 s | 14.36 / 13.88 s | +8% | 0 pauses; row cost 0.43-0.64 |
| document 9.2k, 384 | off | 36.65 / 36.24 s | 36.51 / 36.70 s | -0.4% (same md5) | 6 pauses each; 152 / 184 plain steps |
| document 9.2k, 384 | 0.05 | 24.70 / 24.59 s | 25.59 / 28.40 s | -4% / -15% | 5 / 6 pauses; 291 / 170 plain steps |

The HotRod-off document regression is gone (-9% before). Under HotRod 0.05
the document still loses: kept per row (0.86-0.95) sits just under the row
cost (0.96-1.01), so runs flip between winning and losing on noise and each
win resets the pause to 16; misses rise 2,235 -> 3,669 in round 2, which
slows the plain steps after a pass and is charged to them, not the pass.
The code prompt's +24% is below phase 5's 1.36x mostly through a faster
off arm (25.3 against 26.8 s); the on arm is 20.4 against 19.65 s (warm-up
steps, two empty blocks).

*Next-layer prediction, measured and dropped.* Each row's tail ran layer
L+1's router on its layer-L MLP input; once layer L's own reads were queued,
the pass planned, pinned and read the predicted experts not resident, and
layer L+1 waited for them before planning. Same protocol, row-by-row arm,
predictions ranked by how many rows agree, then by rank:

| reads a layer (cap) | 0 | 1 | 2 | 4 | all (~4.4) |
|---|---|---|---|---|---|
| round 1 | 23.34 s | 23.80 s | 24.48 s | 25.27 s | 27.08 s (one run) |
| round 2 | 24.10 s | 23.95 s | 24.22 s | 25.33 s | |
| predicted reads used | | 42% | 41% | 39% | 36% |

The probe is right about 40% of the time whatever the cap, and the reads
are the bottleneck, so a wrong read costs what a right one saves (misses
9,904 → 11,231 / 12,406 / 14,330 / 17,546). Removed; decode's own ring stays
at depth 1 for, presumably, the same reason.

**6. Sampling.** Drafts are one-hot, so no new probability code is needed:
**sample each verify row with the existing sampler and accept while the
sampled token equals the draft**; the first mismatch is emitted as the
correction, and if every draft matches, the last row's sample is the bonus
token. With a one-hot draft `d` this is exactly the Leviathan/Chen rule:
acceptance has probability `p(d)`, and on rejection the token is `p` with `d`
removed and renormalized, which is what coastline-mlx's general residual
`(p - q)+` reduces to.
- The sampler keys its randomness by position (`Sampler.seedFor(config:position:)`,
  `lmhead_gumbel_for(seed, position, row)`), so row `i` must be sampled at
  position `p + i`. Then, with a fixed seed, each emitted token is the one
  DFlash off would emit, given bit-identical logits (phase 5).
- Row `i`'s penalty history assumes drafts `1 … i-1` were accepted (it is used
  only if they were); rollback drops the rejected rows from it.
- The reasoning budget: a pass stops at the row where the budget forces its
  message.
- All N samples go in the pass's command buffer; the prefix is taken on the
  CPU.
- *Exit:* the seeded identity check (same seed, DFlash on and off, identical
  bytes, HotRod off) at the server's default sampling with presence penalty
  on; a unit test on synthetic logits with the marginal computed exactly, as
  coastline-mlx's `test_stochastic_shortlist_rejection_exact_marginal` does,
  for the unseeded path; HotRod-entry speed at the default sampling.

*Phase 6 results (2026-12-12).* Lifting the temperature-0 gate was all it
took: the loop already sampled every row with the ordinary sampler at
position `generated + row`, with the drafts before it in its history, and
kept drafts while the sample equalled them. The rule is factored as
`dflashEmitted(drafts:targets:)`; `DFlashAcceptTests` enumerates every
sample outcome of a two-draft block over a three-token toy target and finds
the emitted joint equal to the target's to 1e-12 (a rule that emits the
draft instead of the correction fails it, 97 issues). Seeded identity, code
prompt, 256 tokens, `--seed 42`, HotRod off, single runs:

| sampling | md5 off = on | decode off → on | tokens a block | drafts kept |
|---|---|---|---|---|
| T 0.6 (top-k 20, top-p 0.95, presence 1.5) | d689f101 | 27.27 → 21.93 s | 3.75 | 74.2% |
| model default (T 1.0) | 846c6d01 | 26.91 → 22.42 s | 3.54 | 72.6% |

HotRod is not covered: the pass refuses it (stand-ins depend on what is
resident, so a pass's union plan would pick different ones than decode) and
falls back to phase 4's row-by-row verify.

**The alternative, from the reference (open question 4).** SGLang samples
the draft path at the request's temperature and verifies against that `q`,
with block verification in every Qwen4 recipe. That accepts more at T > 0:
token-wise, the chance of accepting a draft is `Σ_x min(p(x), q(x))` instead
of `p(argmax)`, and block verification adds to that. It costs two things this
plan values. Sampled output is then distribution-exact only, not
byte-identical under a seed, because the draft consumes randomness and the
rejection residual `(p - q)+` is a new distribution. And it needs real
probability code: the target's filtered distribution per row, the residual,
and the block rule. Phase 3's shadow mode logs both, so the choice is made on
numbers: per draft position, `p(argmax draft)` (argmax drafts) and
`Σ min(p, q_T)` (sampled drafts, token-wise) at T = 0.6 and 1.0. If the
sampled arm wins by enough to matter, it becomes phase 6b, behind its own
switch, with the identity bar replaced by the exact-marginal test.

**7. Integration.** Memory planner; the drafter's rings stored in prompt-cache
snapshots (~10 MiB; without it a restored conversation drafts with no context
until it rebuilds 2048 tokens); images off; server timings; docs and README
section; goldens for every family unchanged with DFlash off.

## Cost model for the go/no-go

Per target pass, verifying N = k + 1 rows:

    t_pass ≈ t_draft + t_resident·f(N) + t_routed·U(N) + t_idle + t_host
             + t_snap(N) + t_ngram(N)
    tokens per pass = 1 + Σ_{i=1..k} P(first i drafts accepted)

`P(first i accepted)` is cumulative: a per-position rate profile `a_1, a_2, …`
gives `a_1`, `a_1·a_2`, …. `t_snap(N)` writes (N-1) x 60 MiB of GDN state, about
1.5-2 ms at N = 4 (*estimate*); `t_ngram` is ~1 ms of SSD reads that should
overlap the draft pass and so mostly cost nothing.

From `docs/studies/qwen4.md` (Q4, 80 slots, HotRod 0.05, warm document): resident
~40 ms, routed ~8, idle ~10. `U(2) = 1.585` was measured on Qwen3.6 (same 256
experts, top-8); `U(3..5)` comes from phase 1, and `f(N)` from phase 5's
kernels (1.0 is the ideal; the prefill path measured 1.6-1.7).

*Estimate, for scale only:* k = 3, `f = 1.1`, `U = 2.5`, `t_draft = 8`, host
2 ms, snapshots 2 ms, and the MTP acceptance figures first quoted here
(0.85 / 0.68 / 0.54) read as cumulative, 1 + 0.85 + 0.68 + 0.54 = 3.07 tokens a
pass; read as per-position rates they give 1 + 0.85 + 0.58 + 0.31 = 2.74:
`t_pass ≈ 8 + 44 + 20 + 10 + 2 + 2 = 86 ms`, about 36 tok/s (32 at 2.74) against
17.5 today, greedy, with every expert cached. Sampling lowers acceptance
(RadixArk: 4.35 against 4.66 tokens a step at T = 1.0 with k = 7); misses in the
union raise `U`. Price k = 7 the same way: RadixArk's greedy 4.66 tokens a pass
against `U(8)` and `f(8)`. Phase 3 and phase 1 replace each assumption with a
measurement.

## Measuring

AGENTS.md's protocol throughout: interleaved arms, 75 s cool-downs, two or
more rounds, `/bin/bash`, the commit and exact command. Quote drafted and
accepted counts per position, the verify union (distinct experts per layer),
expert hits and bytes read, `TINYTITAN_KERNEL_STATS=1` roles, and an output
hash per arm. Identity checks run with HotRod off: under HotRod the output
depends on timing by design.

## Risks

- **Precise (HotRod off) may not lose after all.** The worry was that a
  union of 2.5x multiplies the SSD reads. Phase 1 measured that it does per
  pass but not per emitted token (the union grows as fast as the tokens it
  emits), so the I/O term stays flat per token while the rest amortizes. The
  risk that remains is rejected rows: at low acceptance (document summaries,
  k large) their reads are wasted. A confidence cut on k addresses that.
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
