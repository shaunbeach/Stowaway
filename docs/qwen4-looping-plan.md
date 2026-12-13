# Qwen4 looping: plan, build and result (2026-12-05; built, no gain on Q4, stopped)

Idea from the user: Looped-Qwen4-35B-A3B (sliderforthewin on Hugging Face, code at
github.com/jasontitus/loopedqwen) runs the middle of Qwen4 more than once per token. Two hopes:

- **A.** Looping makes the model tolerant enough of HotRod stand-ins that the budget can go up with
  no KLD cost, so it gets faster at no loss.
- **B.** Looping an Unsloth Q2/Q3 restores the coding ability the low-bit quant lost, while the smaller
  experts make it faster.

Both are hypotheses to test. This file records what the sources say, what Stowaway already has, the
arithmetic that decides the speed question, and a staged plan with stop points.

## What Looped-Qwen4 is (from its model card and repo, read 2026-12-05; self-reported, unverified)

- A **22.8 MB BF16 sidecar** on top of untouched Qwen4 weights: an `HCWorkspaceEntry` (4 streams,
  rank 128) and four `HCCrossPassMixers` at L15/19/23/27 (rank 128). Its layer LoRAs are all zero.
  "Phase A" checkpoint, chosen at step 40 by held-out NLL: 0.16205 at T=1, 0.15474 at T=2,
  0.15450 at T=3.
- It loops **L12..27** (four [3 GDN + 1 QSA] blocks). L0..11, including the L2 3-gram PLE, and
  L28..39 run once. T=2 visits 56 layers per token and T=3 visits 72 (stock: 40).
- From the repo's Qwen4 plan and its 27B code: each pass has **its own KV/GDN state** for the looped
  layers, and the router appears to run on every pass, so a later pass can pick different experts.
  Expert weights are shared.
- **LoopCD**: an optional extrapolation of the hidden state at inference time, applied before the
  last block of layers while the model is thinking.
- **Qwen4 results** (vLLM, FP8 base, one run each, no confidence intervals):
  - LiveCodeBench v6 29/60 → 40/60, LCB Hard 6/33 → 10/33.
  - AIME 24 26 → 28/30, AIME 25 26 → 27/30.
  - BFCL 108 → 112/120, HumanEval+ 127 → 128/164.
  - Totals: 561/681 → 585/681.
  - Token savings are reported only as "-13.9% tok" on AIME 25.
- The "half the thinking tokens" headline and **all low-bit evidence come from the dense
  Qwen3.8-27B version**:
  - 4-bit not looped scored 7/18; looped scored 9/18 (Hard-18, n = 18: two problems).
  - KL "vs 8-bit" fell from 0.217 to 0.160 on a 1.76-bit build.
  - Nothing on Qwen4 quants or Unsloth GGUFs.
- The sidecar was trained against the **FP8** base. We run UD-Q4_K_M (KLD 0.037 against Q8_0), so
  the gains may be smaller on our weights.
- Not yet read: the Qwen4 implementation (`looped_qwen38_flash.py`, `qwen4_exp_mlx.py`), the "sushi"
  Apple runtime's loop code, and the Qwen4 scorecard docs (`SCORECARD_QWEN4_35B.md`, committed
  2026-12-05 as "6-arm (48/48)").

## What Stowaway already has

- **A looped model runs today.** Inkling 2 Mini executes three passes, so the engine already handles
  per-pass KV, repeated expert visits per token, and HotRod across passes. The pass count is
  hardcoded for Inkling (see the varloop note: `executionLayerSequence`, the runner's sconv sizes,
  the Inkling decode and prefill loops), so Qwen4 needs that generalised, not built from nothing.
- **HotRod already does two of the three guardrails Gemini suggested**
  (docs/hotrod-reference.md):
  - **Protect the top slot:** rank 0 is never substituted (`min_rank=1`, the default);
    `--hotrod-min-rank` can raise it.
  - **Margin gate:** a stand-in is used only when `routing weight × (logit gap) ≤ budget`.
  - **Pass-aware** (strict pass 1, looser later passes) is the only new guardrail, and it only
    means something with looping.

## The arithmetic that decides the speed question (estimates, to be measured)

- **GPU cost:** a Qwen4 token costs ~50 ms of GPU time. Each extra pass adds 16 of the 40 layers,
  about 15-17 ms. At high hit rates decode is GPU-bound, so:
  - T=2 ≈ **-25% tok/s**, T=3 ≈ **-40%**, before any extra expert misses.
  - Coder at 0.02 would go from ~9 tok/s on code to ~6.8 (T=2) or ~5.4 (T=3).
- **HotRod can't buy that back:** above 0.05 there is little speed left to gain. Unbounded HotRod is
  only ~2% faster than 0.05 on the warm document (15.2 vs 14.9 tok/s, 2026-12-04). So
  **hypothesis A cannot win per token.**
- **The only route to faster answers is fewer tokens per answer.** Break-even needs ~25% fewer
  tokens at T=2 and ~40% at T=3. The Qwen4 evidence so far is -14% on one benchmark.
- **KV memory:** 4 of Qwen4's 10 attention layers are in the looped range. T=3 gives each pass its
  own KV, about **+80% KV**, which comes out of the expert cache under `--ram 11`.
- **KLD needs care:** the looped model is meant to differ from stock, as Swift differs from Inkling.
  KLD against stock Q8_0 rises by design and says nothing about quality.
  - Quantization and HotRod damage under looping must be measured against a **looped reference**:
    Stowaway running looped Q8_0 with HotRod off (the Unsloth Q8_0 is on the external drive).
  - Whether looping helps at all is a task-test question.
- **The realistic prize is quality, not speed.** For example, looped Q4 with HotRod 0.05 at ~9 tok/s
  could beat stock Precise (HotRod off, 5.8 tok/s, KLD 0.037) on code. That would put the loop's
  compute where exactness costs SSD time today.

## Step 1 findings (2026-12-05)

Sources: github.com/jasontitus/loopedqwen cloned at 6eb74bd (2026-12-05) and the Hugging Face repo at
7b08957d (2026-12-05), both in <external drive>/LLMs/looped-qwen4/ (`loopedqwen/`, `hf/`). No code from them
was run.

**The add-on** (`hf/loop/loop_adapter_mlx.safetensors`, sha256 c589e2b9…, identical to
`sushi/default_t3`):
- 36 tensors, 11.7 M parameters, T=3 trained (`max_trained_passes` 3), core L12..27, mixers only at the
  QSA layers 15/19/23/27, `mixer_source = core_exit`, `delta_rms_match = true`. Gates are pre-folded
  (tanh already applied).
- Shared across passes: `workspace_entry.{entry_a_t [16384,128], entry_b_t [128,8192], norm_a, norm_s}`
  and `mixer.{15,19,23,27}.{mix_a_t [8192,128], mix_b_t [128,8192], norm}`. Per pass (p = 1, 2):
  `workspace_entry.{gs_tanh, gm}` and `mixer.L.{gamma, one_plus_dkappa}`, each [4, 2048].

**The math** (vLLM plugin `layers.py`, which ran the scorecard; all FP32, per-stream = each of the 4
HC streams of 2048, eps 1e-6):
- Pass 0: run L12..27 once on the anchor (the 4-stream residual after L11, fully combined): `m0`.
- Pass p ≥ 1, entry: `ns = norm_s(m_prev)`, `na = norm_a(anchor)` (per-stream RMSNorm with weight);
  `s_hat = ns · rms_stream(anchor)`; `d = [ns, na] · entry_a_t · entry_b_t`;
  `d' = d · rms_stream(anchor) / rms_stream(d)`; `x = anchor + gs_tanh · (s_hat − anchor) + gm · d'`.
- Pass p ≥ 1, at the input of L15/19/23/27 (HC state fully combined first): `u = norm(m_prev)`;
  `d = u · mix_a_t · mix_b_t`; `d' = d · rms_stream(x) / rms_stream(d)`;
  `x = one_plus_dkappa · x + gamma · d'`. `m_prev` is the previous pass's core exit for every mixer.
- Each pass has its **own** KV, indexer and GDN state for L12..27 (vLLM builds separate layer objects
  sharing weights). The router runs again each pass (no router LoRA in this checkpoint).
- The coda (L28..39) runs once, on the last pass's output. LoopCD (off in the scorecard's main arms,
  ω = 0) extrapolates `m_last + ω (m_last − m0)`, RMS-matched, while thinking only.
- Note: sushi v1.9.1 loads this bundle but ignores `delta_rms_match`, so it is not an exact reference;
  follow the vLLM math.

**Gate sizes** (measured from the file): `gs_tanh` |mean| 0.015, max 0.034; `gm` ~0.002; `gamma`
~0.001; `one_plus_dkappa` within 0.003 of 1. So each extra pass starts from ~98.5% anchor: later
passes should route almost the same experts as pass 0 (mostly cache hits), and the loop's effect per
pass is small. Their validation NLL: 0.1621 (T=1), 0.1547 (T=2), 0.1545 (T=3), a 0.0075-nat gain.
That gain is smaller than our Q4's KLD to Q8_0 (0.037) and HotRod 0.05's (0.08), and the add-on was
trained on FP8, so **whether it survives on Q4 + HotRod is the main open question**.

**The Qwen4 scorecard** (`docs/SCORECARD_QWEN4_35B.md`, H100 vLLM FP8, one run per arm):
- Their d=1 control is mathematically identical to stock, yet scored 24/60 vs 29/60 on LiveCodeBench
  and 10/33 vs 6/33 on LCB-hard: sampling noise alone moves these suites by 4-5 problems.
- Beyond that noise: **LiveCodeBench v6 29 → 40/60 at T=3** (paired +14 / −3). T=2 is 29/60 (no gain).
  Everything else is +1 to +4 problems, within noise. T=2 + LoopCD 33/60.
- Tokens per answer at T=3: −5.3% (LCB), −3.4% (LCB-hard), −13.9% (AIME 25). H100 throughput at T=3 is
  ~45% of T=1 (1,121 vs 2,495 tok/s on LCB).

**Verdict for this Mac:** speed (hypothesis A) is out: T=3 costs ~40% per token here and saves 3-14%
of tokens, so answers take ~1.5x longer. Quality (B) has one coding signal above noise (LCB v6) and is
worth one cheap test. Build cost is small (the add-on ops are ~3 M multiply-adds per token; per-pass
caches follow Inkling's multi-pass code; the HC "fully combined" points match our staged commits).

**Parity without a full reference model:**
1. T=1 byte-identical (golden `qwen4-4`).
2. T=3 with the gates forced to identity: every pass must reproduce pass 0 exactly and the logits must
   equal T=1. This tests the per-pass cache plumbing. Their own "anchor-only T=2 = base NLL" is the
   same identity.
3. Entry and mixer outputs checked against NumPy on states dumped from Stowaway at T=3.
4. Loop gain: perplexity on the code corpus must fall from T=1 to T=3 on the Q8_0 GGUF. This is the
   decisive cheap test, then on our UD-Q4_K_M, then with HotRod 0.05. No gain on Q4 means stop before
   the long task tests.

## The build (2026-12-05, branch `qwen4-loop`)

**Switches** (environment, read when a runner is created; off when unset, and then the layer schedule
and every state index are the same as before):

| Variable | Meaning |
|---|---|
| `TINYTITAN_LOOP_ADAPTER=<file>.safetensors` | the sidecar (its `.json` beside it); the loop runs at the sidecar's own pass count |
| `TINYTITAN_LOOP_ADAPTER=identity` | gates under which every extra pass equals pass 0 (parity test) |
| `TINYTITAN_LOOP_PASSES=<n>` | 1 turns the loop off; otherwise must equal the sidecar's `num_passes` (its gates are folded for that count) |

A runner with the loop on prints `Stowaway loop passes=3 core=12..<28 mixers=15,19,23,27 rank=128 adapter=...`
on stderr. Sidecars on the external drive: `<external drive>/LLMs/looped-qwen4/hf/loop/` (T=3, sushi-compatible, sha
`c589e2b9`), `mlx/default_t3/` (T=3, full v4 export, `524a7968`), `mlx/default_t2/` (T=2, `28aa4d1c`),
plus the training checkpoint `ckpt_best.safetensors` (rev `7b08957d`).

**What it does.** `ArchConfig.coreLoop` (set on the runner's copy of the config only) makes
`executionVisits` run 0..<12, then 12..<28 once per pass, then 28..<40. Pass p >= 1 of core layer L reads
and writes *state layer* `40 + 16 (p - 1) + (L - 12)`: its own K/V rows (`KVCacheManager` already sizes
from `kvLayersCount`), its own indexer keys (`QSAIndexer` buffers are keyed by layer) and its own
gated-DeltaNet state (`GDNStateManager` now covers `stateLayerCount`). The runner's `coreLoopPass` is set
per visit and `stateLayer(L)` maps every state access; weights, routing, expert cache and softmax offsets
keep the physical layer. A visit's prologue (`RealForwardRunner+CoreLoop.swift`) saves the anchor on
pass 0, saves the previous exit and runs the entry on later passes, and runs the mixer at L15/19/23/27
on later passes. Decode gives the prologue its own command buffer committed before the layer's (the
sparse-attention entry of exactly those layers may commit a buffer of its own early); prefill encodes it
into the chunk's buffer between layers. Kernels: `Metal/Loop/coreloop.metal`, compiled only when the
loop is on; one threadgroup per token row, float32, the down projection split over rank columns x
input slices. The ANE prefill path is off under a loop.

**Two facts about the sidecar settled while building:**
- The entry and mixer norm weights are ~0.001 (`norm_s` max 0.0011), in the training checkpoint as
  well, although the MLX module initialises them at 1. Every reference runtime (vLLM `layers.py`,
  MLX `GroupedRMSNorm`, sushi `loop_ops.zig`) multiplies by the stored weight directly, so Stowaway does
  too. Consequence: `s_hat` is ~0.1% of the anchor's size, so on pass p >= 1 the entry is in effect
  `anchor * (1 - gs) + gm * d'`, and the previous pass reaches the next one through the low-rank,
  RMS-matched `d'` terms only.
- The sidecar's gates are the checkpoint's per-pass gates folded for T=3: pass 1 = slot (pass 0,
  remaining 1), pass 2 = slot (1, 0), with tanh applied (`gm`, `gamma`) and `one_plus_dkappa` =
  1 + tanh(delta_kappa); checked against `ckpt_best.safetensors` to 1e-7. Its matrices are the
  checkpoint's rounded to bf16. All 202 LoRA pairs and their per-pass deltas in the checkpoint are
  exactly zero, so the entry and the mixers are the whole loop.

**Checks (all on the UD-Q4_K_M install, commit `aff4b880`):**

| Check | Result |
|---|---|
| Golden `qwen4-4`, loop off | all 4 prompts byte-identical |
| Golden `qwen4-4`, `identity` x 3 passes (64 layer visits, 2 prefill chunks on `longdoc`) | all 4 byte-identical. Catches recurrent-state sharing between passes (a shared GDN state would be updated twice per token); it cannot catch shared K/V or indexer rows (identical passes write identical values), so every state access was audited by hand as well |
| Entry and mixers vs a float64 NumPy reference (`check_loop_dump.py`, 250 prologues over 25 positions, sequential prefill, real sidecar) | worst 0.998 half-precision ulp, 99.98-100% of values equal to the rounded reference, residual copies exact |
| Batched vs sequential prefill, next-token KL over 23 positions | loop on 4.7e-4 mean, loop off 5.9e-4 (median ratio 1.14): the batched prefill computes the same loop |

The loop's own effect on a next-token distribution here is of the same order (KL ~1e-4 to 1e-3) as
batched-vs-sequential arithmetic, which is why the gain test needs many tokens and a paired comparison.

**Costs and gaps:** each extra pass adds 12 GDN states (~25 MB), 4 layers of K/V, and 4 indexer key
buffers sized to the full context on first use (~84 MB each at 262k); the `--ram` planner does not
count any of these. The next-layer prefetch probe at L27 predicts L28, not the next pass's L12. Prompt
cache snapshots are not restorable for Qwen4 at all (the indexer is not snapshotted), so a different
pass count can never restore a stale one. LoopCD and the router/LoRA variants are refused, not
approximated.

## Step 2 result: no measurable gain on Q4 (2026-12-05)

`TinyTitanCLI --kld-base <ref> --kv-bits 8 --expert-cache-slots 80` on the UD-Q4_K_M install,
HotRod off, commit `9a0031c0`, loop off vs the T=3 sidecar (`loop/`), 4 chunks of 4,096 tokens, 8,188
scored positions per text, per-token NLL written by `TINYTITAN_KLD_NLL_OUT` and compared pairwise
(`paired_nll.py`; block bootstrap over 128-token blocks). All four runs exit 0; the loop runs printed
their `Stowaway loop passes=3` banner.

| Text | PPL T=1 | PPL T=3 | Paired NLL change (nats/token) | 95% interval | Tokens better / worse |
|---|---|---|---|---|---|
| WikiText-2 (Q8_0 reference file) | 5.6295 | 5.6199 | -0.0017 (SE 0.0020) | -0.0057 .. +0.0023 (bootstrap -0.0054 .. +0.0023) | 51.6% / 47.5% |
| Held-out code (C/Python written Dec 2026) | 1.2891 | 1.2892 | +0.00003 (SE 0.0008) | -0.0015 .. +0.0016 (bootstrap -0.0015 .. +0.0012) | 47.7% / 43.4% |

WikiText KLD to the stock Q8_0: 0.0367 at T=1, 0.0372 at T=3 (paired +0.0005, SE 0.0005), the same.
Per-chunk changes flip sign on both texts.

**Reading.** Both intervals contain zero and exclude the 0.0075-nat gain the model card reports (and
its relative size, 4.6%, which would be 0.012 nats on this code and 0.08 on WikiText). So on our Q4
the adapter changes individual predictions in both directions and leaves the average where it was.
Two explanations fit and this test cannot tell them apart: the card's validation NLL of 0.16 is far
below what held-out text gives (0.25 here even on easy code), which suggests its validation set was
text like its training data (model-generated reasoning traces), and the gain may not transfer to other
text; or the gain was specific to the FP8 base it was trained on and does not survive Q4. Their only
gain beyond noise was one benchmark (LiveCodeBench v6), and the card's own identical-model control
moved that suite by 4-5 problems.

**The implementation is not the doubt.** The parity checks above cover the plumbing and the arithmetic,
and the near-zero norm weights are explained by the math: the delta terms are RMS-matched, so they do
not change when the norm weights are scaled together, and weight decay can shrink those weights
towards zero at almost no cost (only the `s_hat` term, gated at ~1.5%, notices). A "+1" convention would
contradict every reference runtime and is not worth a run.

**Cost, rough only** (the runs went back to back with no cool-downs, so this is not a protocol
measurement): a 4,096-token chunk (2,049 prefilled, 2,047 decoded one at a time) took 1.37x as long at
T=3 on WikiText and 1.27x on code.

**Decision (per the stop rule):** stop the loop line here. No task benchmark, no speed study, no
looped low-bit quants. The code stays on branch `qwen4-loop` behind its switch (off by default, golden
unchanged) in case a future adapter is trained on a Q4 or with held-out gains; T=2 was not run (its
sidecar is downloaded, `mlx/default_t2/`).

## Plan, with stop points

**Step 0: read, no model runs (1-2 h).**
- **Read:** the reference Qwen4 code, the sushi loop code and the Qwen4 scorecard.
- **Write down:**
  - the exact math (workspace entry, cross-pass mixers, gates, LoopCD);
  - the sidecar tensor names and shapes;
  - per-pass cache handling, and whether the router runs every pass;
  - the Qwen4 token counts per arm.
- **Stop if** the math isn't fully specified, or the Qwen4 gains are within noise and come with no
  token savings.

**Step 1: test guardrail 1 without looping (~1.5 h, no code).**
- KLD and speed at 80 slots for `--hotrod-min-rank 2` at budgets 0.05 and 0.1, against today's
  min-rank 1 at 0.02 and 0.05.
- This answers the part of A that doesn't need looping: does protecting rank 1 as well buy a better
  KLD/speed trade-off?

**Step 2: build looping for Qwen4 behind a switch (dev branch).**
- Download the sidecar: 22.8 MB, user's OK first.
- Load the sidecar.
- Run prelude, then the looped layers T times, then the coda, reusing and generalising Inkling's
  multi-pass code.
- Give each pass its own QSA, indexer and GDN state.
- Add the HC entry and mixer kernels. They are small: rank 128 on 4×2048.
- Key the prompt cache on T.
- **T=1 must stay byte-identical:** golden `qwen4-4` unchanged.
- **Parity for T=2/3:** use the method chosen in Step 0, for example a NumPy single-token reference
  from the Q8_0 GGUF plus the sidecar. Sanity check: NLL on code text falls T1 > T2 > T3, as their
  0.162 > 0.155 > 0.1545 does.
- **Stop if** parity fails.

**Step 3: measure.**
- **Cost:** T=1/2/3 × HotRod off/0.02/0.05: tok/s, hit rates, bytes read, and distinct experts per
  token in L12..27 per pass. The last one checks Gemini's premise that later passes reuse pass 1's
  experts.
- **Noise damping (Gemini's claim):** against the looped Q8_0 reference, does HotRod raise KLD less
  at T=3 than at T=1? Try pass-aware HotRod only if it does.
- **Tasks:**
  - Suites: the shelved 9-task C/Python/Rust suite (hidden tests,
    ~/Documents/stowaway-bench/code-test-2026-12-05) plus the Dec 3 hard set.
  - Arms: looped Q4 at 0.05 vs stock Precise (off) vs stock Coder (0.02).
  - Recorded: pass rate, thinking tokens, time per answer.
  - Use thinking medium or a capped budget: thinking high ran over 35 min a task in the pilot.

**Step 4: hypothesis B, only if Step 3 shows a real loop gain.**
- Unsloth UD-Q3_K_XL (and maybe a Q2): download with the user's OK.
- Measure T=1 vs T=2/3: KLD against both the stock and the looped Q8_0 references, speed and tasks.
- Expect per-token speed below Q4 T=1. Smaller experts help I/O, but low-bit kernels are slower
  (Inkling IQ3_S: 25.7 vs 20.2 ms/token in the MoE) and the loop adds compute.

Stop rules: each step reports before the next starts. Downloads (sidecar, Q3/Q2 GGUFs) and any
conversion need the user's go-ahead. Measurements follow AGENTS.md (interleaved arms, cool-downs,
counters, output hashes).
