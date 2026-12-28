# HotRod

HotRod is an optional decode mode that trades a little accuracy for speed. When
the router picks an expert that is not in memory, HotRod may use the closest
expert that is, instead of waiting for the SSD. It is off by default.

## When it helps

In normal operation every token waits for the experts it needs. At the SSD's
~2.2 GB/s, those reads take longer than the GPU work whenever the cache misses
often, which happens most on new topics, short prompts and small memory targets.
HotRod removes most of those waits, so speed depends on the GPU rather than the
disk.

| | Off (default) | `--hotrod` |
|---|---|---|
| Missing expert | Read from the SSD | Read, or replaced by a resident one |
| Output | Exact; greedy output is reproducible | Approximate; can differ between runs |
| More memory buys | Speed | Accuracy, and some speed |

It affects writing only. Prompts are always read exactly.

## The rule

The router ranks the experts it picks for a token; rank 0 is the most important.
A missing expert may be replaced only when both hold:

1. **Its rank is at least the minimum rank** (`--hotrod-min-rank`, default 1). By
   default, then, the top expert is never replaced, only read.
2. **The substitution is cheap enough:** routing weight × gap ≤ effective budget
   (`--hotrod-budget`, scaled slightly by layer expert byte size on mixed-quant
   builds). On softmax routers the gap is `origLogit − standInLogit` and the
   stand-in is the resident or prefetched expert with the highest logit; on
   Inkling 2 Mini's sigmoid + selection-bias router both ranking and gap use
   the router's own key `4 × Δ(sigmoid(logit) + selection_bias)`.

On top of that threshold, HotRod plans each layer as a whole:

- **Two-regime SSD cost:** when a layer already has an unavoidable SSD read
  (such as a rank-0 miss), extra misses tighten to `0.5×` budget so they
  piggyback onto the batch; when substituting every miss avoids waking the SSD
  at all, ranks ≥ 2 get up to `1.35×` budget (rank 1 is never loosened past
  `1.0×` budget), and summed per-layer regret is capped at `2.5×` budget.
- **Anti-starvation & unpoisoned cache accounting:** true pre-substitution
  router picks drive rank-weighted Ghost-LFU with periodic halving decay so
  stand-ins cannot lock themselves into RAM, and repeatedly substituted experts
  accumulate decayed ghost regret until promoted into the cache.

Otherwise the expert is read as usual. `--hotrod-min-rank 0` allows replacing
the top expert too. It is slightly faster, but on code and multi-step reasoning
it has caused drift and repetition loops.

## The budget

The budget caps how far a substitution may stray from the router's choice. Its
scale depends on the model family, so each has its own default:

| Model | Default with `--hotrod` |
|---|---|
| Qwen4 35B-A3B | 0.02 |
| Gemma 4 26B-A4B | 0.04 |
| Inkling 2 Mini | 1.0 (NVFP4 and mixed), 0.25 (all 4-bit) |
| Every other family | Unbounded: anything past the minimum rank may be replaced |

Set a budget yourself on the families without one. Unbounded is fast but costs
the most accuracy: on Qwen 3.6 it raised the KL divergence from the 8-bit model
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
[inkling-2-mini.md](../studies/inkling-2-mini.md#hotrod-on-inkling).

## Choosing a mode

- **Off** when the output must be exact or reproducible, and for comparing builds.
- **The family's budget** for everyday chat and coding.
- **A lower budget and a higher `--ram`** when accuracy matters but the exact mode
  is too slow.

## Commands

```bash
stowaway --hotrod                             # the family's default budget
stowaway --ram 10 --hotrod-budget 0.04        # an explicit budget; implies --hotrod
stowaway --slot-layout cpp-code --hotrod      # a saved or built-in per-layer slot layout
TINYTITAN_HOTROD=1 stowaway                   # the same switch for existing scripts
```

`TinyTitanCLI` and `TinyTitanServer` take `--hotrod`, `--hotrod-min-rank`,
`--hotrod-budget` and `--slot-layout` too. The rule lives in `HotRodPlan.swift`,
and the defaults in `RealForwardRunner.defaultHotRodBudget`. Custom per-layer
layouts can be fitted from route traces (`--from-trace`) or recorded telemetry
(`--from-telemetry`) and saved under `~/.tinytitan/slot-layouts/<name>.json`
with `stowaway-layouts` ([slot_layout_tool.py](../../tools/slot_layout_tool.py)).
Chat Completions responses and `GET /metrics` report stand-ins separately from
exact cache hits.
