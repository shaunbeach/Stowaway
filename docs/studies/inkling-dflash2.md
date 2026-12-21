# DFlash2 speculative decoding for Inkling 2 Mini: study and verdict

**Status (2026-12-14): stopped. The verify pass is built and byte-identical to
decoding without it, but it is slower: 9.1 against 11.7 tok/s at HotRod 1.**
The work is not in `main`; it is kept at tag `archive/inkling-dflash2`, called the
branch below. Everything is
opt-in: without `TINYTITAN_DFLASH`, Inkling decodes exactly as on `main`, and
the golden check `inkling-nvfp4` passes on the branch build.

This follows the Qwen4 DFlash2 work ([qwen4-dflash.md](qwen4-dflash.md)) and
the earlier DSpark replay (*Speculative decoding* in
[inkling-2-mini.md](inkling-2-mini.md)).

## The drafter

The drafter is [incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)
(revision `4f9088ea`, 990 MB of BF16 safetensors in SGLang's layout). It is
the same architecture as RadixArk's Qwen4 DFlash2 drafter (5 layers, blocks of
8, a selector lattice), sized for Inkling, with these differences:

| | Qwen4 drafter | Inkling drafter |
|---|---|---|
| Taps | layers | **layer visits** 5, 23 and 41 of the 48 (prelude 0-5, core passes 6-41, coda 42-47), plus 48, the final-norm output: the target needs 49 tap points |
| Block attention | causal | **bidirectional** (`is_causal: false`) |
| Selector score | as walked | **softcapped after the correction**: `30 · tanh((unary + correction) / 30)` |
| Embedding | plain | through the target's `embed_norm` |
| Vocabulary | 248,320 | 201,024 rows, drafts only from the unpadded 200,058; mask token 200056 |

RedHatAI's `Inkling-2-Mini-speculator.dflash2` (3 layers, taps 0/41/42/47/48)
was not tried.

### Installing it

The safetensors are converted to a `dflash` GGUF in RadixArk's tensor names,
then installed with the existing GGUF route. The converter is only on the branch:

```bash
python3 benchmark/dflash_hf_to_gguf.py <hf-dir> <out>.gguf        # BF16 matrices, F32 norms
.build/release/TinyTitanRepack --input-gguf <out>.gguf \
  --output ~/.tinytitan/models/inkling-2-mini-dflash2 \
  --model-id inkling-2-mini-dflash2 --config-dir <hf-dir>
```

The converter refuses a `before_correction` softcap, a non-default rope and a
non-sliding layer. The importer chooses the families from the vocabulary:
Inkling's 201,024 gives target `inkling2_loop` and drafter `inkling2_dflash2`,
and any other gives Qwen4's. It also reads `selector_softcap` into the
manifest. The install is 526 MB (8-bit). At run time a drafter is chosen by
its manifest's target family, so a Qwen4 install never picks it up. A model
in another folder (base Inkling on an external drive) needs the drafter's
path: `TINYTITAN_DFLASH=<drafter dir>`.

## Phase 1: acceptance, offline

Inkling's decode wrote the four taps for every token
(`TINYTITAN_INKLING_TAP_VISITS`). `benchmark/dflash/dflash_reference.py --drafter-hf`
then ran the drafter in numpy over them, and
`benchmark/inkling_dflash_phase1.sh` (on the branch) runs one arm. The tap check matched
64/64 positions in every arm.

Tokens per verify pass with greedy drafts (k = drafts checked; T 1.0 is a
lower bound for sampling at k3):

| Arm | k1 | k2 | k3 | k7 | T 1.0, k3 |
|---|---|---|---|---|---|
| Swift Inkling, code, HotRod off | 1.93 | 2.77 | 3.53 | 6.00 | 3.44 |
| Swift, code, HotRod 1 + 8-bit KV | 1.94 | 2.77 | 3.49 | 5.59 | 3.34 |
| Swift, code, thinking medium, HotRod 1 | 1.95 | 2.83 | 3.65 | 6.40 | 3.48 |
| Swift, 1.9k-token document, HotRod off | 1.86 | 2.55 | 3.13 | 4.58 | 2.89 |
| Base NVFP4, code, HotRod off | 1.87 | 2.61 | 3.19 | 4.65 | 2.91 |
| Base NVFP4, code, HotRod 1 | 1.86 | 2.54 | 3.09 | 4.53 | 2.77 |
| Base NVFP4, code, thinking, HotRod 1 | 1.90 | 2.70 | 3.41 | 5.52 | 3.12 |

The drafter was trained on base Inkling, but its drafts are accepted more
often on Swift Inkling. Compared with one token, the experts a layer needs grow
the same way in every arm:

| Tokens checked | 2 | 3 | 4 |
|---|---|---|---|
| prelude and coda layers | 1.65x | 2.19x | 2.65x |
| core layers (3 passes) | 1.49x | 1.86x | 2.15x |

Each checked row keeps 0.92 tokens at k2 and 0.87 at k3. On Qwen4 under
HotRod, a row cost 0.85-0.99 of a decode token. Phase 1 therefore projected
0-15% from a Qwen4-style pass at HotRod 1, and at best ~1.5x if the rows
shared nearly everything (a rough model).

## Phase 2: the pass on Metal

What the branch adds:

- **Drafter.** `DFlashDrafter` and `dflash.metal`, already driven by the
  manifest, gain the embed norm (`dflash_rmsnorm_f32_inplace`), bidirectional
  block attention (a `causal` argument to `dflash_block_attention`), the
  selector softcap, and drafting from the unpadded vocabulary.
- **Taps.** Inkling's decode and chunked prefill copy the hidden state entering
  visits 5, 23 and 41, and the final-norm output, into the drafter's tap ring
  (`encodeInklingDecodeTap`, `encodeInklingFinalNormTap`). The shadow
  (`TINYTITAN_DFLASH_SHADOW`) pairs 49 tap points.
- **Rollback.** A block's checkpoint also copies Inkling's short-conv state
  aside. The KV rewind fits in the sliding-window ring's 64-row margin.
- **Decode refactor (no output change).** `runInkling2Layer` is split into
  `encodeInkling2AttentionSide` (steps 1-7 through the router, with `part:`
  entry / projections / core / exit) and `encodeInkling2MLPTail`. Decode
  calls them in the same order as before.
- **The pass.** `verifyRowsPassInkling`
  (`RealForwardRunner+InklingDFlashPass.swift`) runs a block's rows visit by
  visit on decode's own kernels:
  - Per row: entry, the attention core, and the exit through the router.
  - The 8-bit q/r/gate/k/v/o projections run over all rows at once with
    `verify_int8_gemv`. It gives bit-identical output to decode's
    `dequant_int8_gemv_vec` for every Inkling projection and 1-8 rows
    (`TINYTITAN_INKLING_PASS_GEMV_CHECK=1` checks this at run time).
  - Each visit's routers are read back, and HotRod's stand-in rule is applied
    per row; the experts already loaded for earlier rows are also allowed.
  - The union of experts is read once, and each row runs decode's routed MoE
    kernels over it.
  - The sampled head runs over all rows at once; the greedy path keeps decode's
    fused head per row.
  - The short-conv state is snapshotted per row, so a rejected suffix rolls
    back.
  - The work is committed in pieces with the awake and I/O wake buffers of
    the Qwen4 pass, and the pass uses its own completion spinner so decode's
    learned waits stay clean.

Settings: `TINYTITAN_DFLASH=1` (or a drafter path) turns it on, and
`TINYTITAN_DFLASH_PASS=0` checks rows one at a time. The other settings,
mainly for diagnosis:

| Setting | Effect |
|---|---|
| `TINYTITAN_DFLASH_PASS_GEMV=0` | projections row by row |
| `TINYTITAN_DFLASH_PASS_HEAD=0` | per-row head |
| `TINYTITAN_INKLING_PASS_PIECES=0` | one buffer per visit |
| `TINYTITAN_DFLASH_KMAX`, `TINYTITAN_DFLASH_ADAPTIVE` | as for Qwen4 |

### Output

Byte-identical to DFlash off in every check:

| Check | Output |
|---|---|
| Swift Inkling, code, 128 tokens, greedy | `f6f00968…` |
| The same, sampled at T 0.6, seed 1234 | `12931fa7…` |
| Base NVFP4 Inkling, code, 64 tokens, greedy | `fbc3aee3…` |
| `tools/golden-baseline.sh --check inkling-nvfp4` (branch build) | all four prompts identical |

HotRod runs are not comparable by hash: their output depends on timing, and
three plain HotRod runs gave three different hashes.

### Speed

Swift Inkling, the code prompt, 128 new tokens, 72 expert slots, CLI, branch
build. Each figure is **one run, without the interleaved cool-down protocol**:
a screening measurement, not a final A/B.

| Arm | tok/s |
|---|---|
| HotRod 1 + 8-bit KV, T 0.6, DFlash off | 11.4 / 11.7 / 11.8 |
| the same, pass (final build) | 9.1 |
| the same, pass, at most 3 drafts | 11.3 |
| the same, pass, at most 2 drafts | 10.3 |
| HotRod off, greedy, DFlash off | 7.2 / 8.3 |
| the same, rows checked one at a time (`TINYTITAN_DFLASH_PASS=0`) | 6.7 |
| the same, pass, unbatched projections | 6.1 |
| the same, pass, batched projections | 6.2 |
| the same, pass, batched projections + pieces (final build) | 6.6 |
| Base NVFP4 on the external drive, greedy, 64 tokens: off / pass | 3.95 / 3.56 |

One pass at HotRod 1 (final build, T 0.6):
- **Rows and tokens:** 5.8 rows checked, 3.7 tokens produced, 56% of drafts
  kept.
- **Wall time, ms:** encode 38, wait for the attention side 307, expert reads
  70, head 22.
- **GPU busy, ms:** attention side 146, routed experts 155.

### Why it does not pay

- **Routed experts cost more per row than in decode.** A pass's routed work is
  ~27 ms per row against ~20 ms per decode token (18 routed + 2.4 fix-ups,
  `TINYTITAN_KERNEL_STATS=1`). Each row still runs decode's single-token
  kernels and so reads its own experts' weights. The union only saves SSD
  reads, not GPU memory traffic. It also grows: ~22 experts a visit for 5.8
  rows against 8 for a token.
- **Batching the projections saved less than hoped.** The attention side fell
  to ~25 ms per row against ~33 in decode. The controllers, short convs,
  norms and attention itself stay per row.
- **Acceptance under sampling is lower than the greedy replay.** 56-64% of
  drafts were kept live, against 0.87 tokens a row at k3 in phase 1.
  Together, a kept token costs ~82 ms of GPU alone against ~85 ms wall for a
  whole decode token at HotRod 1.
- **Pausing helps but does not win.** The adaptive switch paused drafting in
  every run. Capping drafts at 3 came within noise of plain decode (11.3
  against 11.7).

## What it would take

The remaining lever is a **multi-row NVFP4 routed-MoE kernel**. It would load
each expert block once and apply it to every row that routes to it, with each
row's operations in decode's order, as `verify_int8_gemv` does for the
projections, so output stays bit-identical. *Estimate*: routed GPU time per
pass falls ~40%. That brings the pass to about even, perhaps +10% at HotRod 1;
a gain at HotRod off is less likely. Batching the controllers would add a
little more.

A batched MoE that changes the reduction order would be cheaper to write.
But it is a numerics change, which needs the user's agreement and a quality
comparison.

## Files

- **On the branch:**
  - `benchmark/dflash_hf_to_gguf.py`, `benchmark/dflash/dflash_reference.py`
    (Inkling target) and its tests, `benchmark/inkling_dflash_phase1.sh`.
  - `sources/TinyTitan/Runtime/Inference/RealForwardRunner+InklingDFlashPass.swift`.
  - The drafter, shadow and decode changes listed above.
  - Unit tests in `tests/TinyTitanRepack/Core/GGUF/GGUFDFlashImportTests.swift`:
    the families from the vocabulary, the softcap from the GGUF, and manifest
    validation.
- **Installed:** `~/.tinytitan/models/inkling-2-mini-dflash2` (526 MB). Its
  source download, the model log entries and the benchmark logs (both phases,
  with `arm.sh` and `kmax.sh` for phase 2) are kept outside the tree, on the
  maintainer's machine.
