# Tempo

Tempo is an optional decode mode that trades a little accuracy for speed. When
the router picks an expert that is not in memory, Tempo may use the closest
expert that is, instead of waiting for the SSD. It is off by default.

## When it helps

In normal operation every token waits for the experts it needs. At the SSD's
~2.2 GB/s, those reads take longer than the GPU work whenever the cache misses
often, which happens most on new topics, short prompts and small memory targets.
Tempo removes most of those waits, so speed depends on the GPU rather than the
disk.

| | Off (default) | `--tempo` |
|---|---|---|
| Missing expert | Read from the SSD | Read, or replaced by a resident one |
| Output | Exact; greedy output is reproducible | Approximate; can differ between runs |
| More memory buys | Speed | Accuracy, and some speed |

It affects writing only. Prompts are always read exactly.

## The rule

The router ranks the experts it picks for a token; rank 0 is the most important.
A missing expert may be replaced only when both hold:

1. **Its rank is at least the minimum rank** (`--tempo-min-rank`, default 1). By
   default, then, the top expert is never replaced, only read.
2. **The substitution is cheap enough:** routing weight × gap ≤ effective budget
   (`--tempo-budget`, scaled slightly by layer expert byte size on mixed-quant
   builds). On softmax routers the gap is `origLogit − standInLogit` and the
   stand-in is the resident or prefetched expert with the highest logit; on
   sigmoid + selection-bias routers (Inkling 2 Mini, LFM2.5, Flint and Maxwell)
   both ranking and gap use the router's own key
   `4 × Δ(sigmoid(logit) + selection_bias)`.

On top of that threshold, Tempo plans each layer as a whole:

- **Two-regime SSD cost:** when a layer already has an unavoidable SSD read
  (such as a rank-0 miss), extra misses tighten to `0.5×` budget so they
  piggyback onto the batch; when substituting every miss avoids waking the SSD
  at all, ranks ≥ 2 get up to `1.35×` budget (rank 1 is never loosened past
  `1.0×` budget), and summed per-layer regret is capped at `2.5×` budget.
- **Anti-starvation & unpoisoned cache accounting:** true pre-substitution
  router picks drive rank-weighted Ghost-LFU with periodic halving decay so
  stand-ins cannot lock themselves into RAM, and repeatedly substituted experts
  accumulate decayed ghost regret until promoted into the cache.

Otherwise the expert is read as usual. `--tempo-min-rank 0` allows replacing
the top expert too. It is slightly faster, but on code and multi-step reasoning
it has caused drift and repetition loops.

## The budget

The budget caps how far a substitution may stray from the router's choice. Its
scale depends on the model family, so each has its own default:

| Model | Default with `--tempo` |
|---|---|
| Qwen4 35B-A3B, Qwen 3.6, Ornith, Qwen3.8 | 0.02 |
| Gemma 4 26B-A4B, LFM2.5, Flint, Maxwell | 0.04 |
| Inkling 2 Mini | 1.0 (NVFP4 and mixed), 0.25 (all 4-bit) |

All routed families now take a finite default so the layer-level knapsack and
regret planner stay active. Pass `--tempo-budget 1e30` if you specifically want
unbounded substitution past the minimum rank. Unbounded is fast but costs the
most accuracy: on Qwen 3.6 it raised the KL divergence from the 8-bit model
from 0.018 to 0.082 on the calibrated build, and from 0.073 to 0.167 on the plain
4-bit one (23 November 2026).

On Qwen4 35B-A3B UD-Q4_K_M at `--ram 11.2 --prompt-cache-ram 0 --no-mmproj`
(96-slot RAM budget with the `qwen4-sensitivity` layout, measured 25 December
2026 against Unsloth's Q8_0):

| Budget | Slots a layer | KLD, code | KLD, WikiText | tok/s, short code prompt |
|---|---:|---:|---:|---:|
| off | 96 | 0.0069 | 0.0367 | 7.1 |
| **0.02 (default)** | **96** | **0.0102** | **0.0494** | **16.1** |
| 0.03 | 96 | 0.0109 | 0.0545 | 16.8 |
| 0.04 | 96 | 0.0122 | 0.0570 | 17.4 |

A larger expert cache also lowers the loss, because fewer experts are missing in
the first place: at budget 0.05, WikiText KLD went from 0.093 at 64 slots to 0.081
at 80. Details are in [qwen4.md](../studies/qwen4.md) and
[inkling-2-mini.md](../studies/inkling-2-mini.md).

## Selective exact rollback (opt-in)

`--tempo-rollback` (off by default) checkpoints recurrent state and the K/V
cursor before each decode step, reads back the single FP32 top-1 probability
`p_top1` from the softmax head, and re-runs the token with exact experts
whenever Tempo substituted at least one expert and `p_top1 < --tempo-rollback-p`
(default `0.65`, also configurable via `STOWAWAY_TEMPO_ROLLBACK=1`,
`STOWAWAY_TEMPO_ROLLBACK_P`, and `STOWAWAY_TEMPO_ROLLBACK_MIN_REGRET`). Ghost-LFU
decay and regret accumulators are restored on replay so rolled-back tokens are
never double-counted.

Measured on the 16 GB M4 Air (1 January 2027):

- **Qwen4 35B-A3B** (96 slots, budget `0.02`, `p=0.65`): cut mean KLD by
  **30.9%** on code (`0.0343 → 0.0237`) and **33.3%** on prose
  (`0.0144 → 0.0096`, top-1 agreement `95.3% → 98.4%`), but `0.65` rolled back
  30–59% of tokens and Qwen4's 30 GDN layers pay a pre-token state checkpoint
  blit, dropping raw-text speed below exact mode (`17.4 → 10.9 tok/s`). On
  Qwen4, use a tighter threshold (`--tempo-rollback-p 0.35–0.45`) or
  `STOWAWAY_TEMPO_ROLLBACK_MIN_REGRET`.
- **Gemma 4 26B-A4B** (UD-Q4_K_XL, internal SSD, budget `0.05`, `p=0.45` with
  `STOWAWAY_GEMMA4_FAST_SWA=1`): Gemma 4 has no GDN layers, so rollback cost
  only ~5% (`20.0 → 19.0 tok/s`, still well above `15.0 tok/s` exact and
  `16.7 tok/s` baseline Tempo).

## Choosing a mode

- **Off** when the output must be exact or reproducible, and for comparing builds.
- **The family's budget** for everyday chat and coding.
- **A lower budget, a higher `--ram`, or `--tempo-rollback --tempo-rollback-p 0.45`**
  when accuracy matters but exact mode is too slow.

## Commands

```bash
stowaway --tempo                                  # the family's default budget
stowaway --ram 10 --tempo-budget 0.04             # an explicit budget; implies --tempo
stowaway --tempo --tempo-rollback --tempo-rollback-p 0.45  # selective exact replay
stowaway --slot-layout cpp-code --tempo           # a saved or built-in per-layer slot layout
STOWAWAY_TEMPO=1 stowaway                         # the same switch for existing scripts
```

`StowawayCLI` and `StowawayServer` take `--tempo`, `--tempo-min-rank`,
`--tempo-budget`, `--tempo-rollback`, `--tempo-rollback-p` and `--slot-layout`
too. The rule lives in `TempoPlan.swift`, and the defaults in
`RealForwardRunner.defaultTempoBudget`. Custom per-layer
layouts can be fitted from route traces (`--from-trace`) or recorded telemetry
(`--from-telemetry`) and saved under `~/.stowaway/slot-layouts/<name>.json`
with `stowaway-layouts` ([slot_layout_tool.py](../../tools/slot_layout_tool.py)).
Chat Completions responses and `GET /metrics` report stand-ins separately from
exact cache hits.
