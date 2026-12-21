# Documentation

Start with the [README](../README.md), which says what Stowaway is and what it
supports, and the [quickstart](../QUICKSTART.md). This folder has the rest: guides,
reference, Stowaway's studies and plans, and the design history inherited from
[TinyTitan](https://github.com/Pummelchen/TinyTitan), the project Stowaway was
forked from at 5.10.

## Guides

| Document | What |
|---|---|
| [models.md](guides/models.md) | Installing models: every route, the GGUF formats, and notes and measurements for each model |
| [managing-models.md](guides/managing-models.md) | Moving models between drives, and the history of changes |
| [memory.md](guides/memory-targets.md) | What `--ram` covers, each model's minimum, small Macs |
| [images.md](guides/images.md) | Setting up image input, resolution, cost and limits |
| [hotrod-reference.md](guides/hotrod.md) | HotRod, the faster approximate mode: how it works and how to tune it |
| [reasoning-budget.md](guides/reasoning-budget.md) | Capping how long a model thinks (`--reasoning-budget`) |
| [add-model-errors.md](guides/add-model-errors.md) | Every `add-model` error code and its fix |

## Stowaway's studies and plans

Dated engineering records, including the experiments that were stopped. They say
what was measured at the time.

| Document | What |
|---|---|
| [qwen4.md](studies/qwen4.md) | Qwen4 35B-A3B lab notebook: quality and speed of every setup, and the speed and memory work |
| [plan-dflash.md](studies/qwen4-dflash.md) | DFlash2 speculative decoding for Qwen4: built, experimental, off by default |
| [inkling-2-mini.md](studies/inkling-2-mini.md) | Inkling 2 Mini: what runs, how it was built, what it measures |
| [gemma4.md](studies/gemma4.md) | Gemma 4 26B-A4B: the UD-Q4_K_XL panel (memory, quality, speed on both drives, GPU profile) |
| [inkling-dflash2.md](studies/inkling-dflash2.md) | DFlash2 speculative decoding for Inkling 2 Mini: acceptance, the verify pass, why it was stopped |
| [gguf-import-plan.md](studies/gguf-import.md) | The GGUF install route: formats, status and results |
| [parity.md](contributing/parity.md) | Checking output against transformers and llama.cpp |
| [qwen36-4bit-quality-study.md](studies/qwen36-4bit-quality.md) | How lossy the 4-bit Qwen 3.6 was against a Q8_0 reference, and the calibrated build that replaced it |
| [upstream-audit-sweep.md](studies/upstream-audit-sweep.md) | Which of upstream's later fixes were taken, and why |
| [qwen4-looping-plan.md](studies/qwen4-looping.md) | Looped Qwen4: built, no gain on Q4, stopped |
| [qwen4-readiness.md](qwen4-readiness.md) | Preparing for Qwen4 before its release (superseded by qwen4.md) |
| [plan-turboquant-kv-inkling.md](studies/inkling-turboquant.md) | TurboQuant K/V for Inkling 2: written, not built |
| [plan-flint.md](studies/flint.md) | Flint 40B-A2.5B: implemented, not validated or supported |

## Reference

Inherited from TinyTitan and still describing running code. The server, layout
and model documents are kept current; in the others a detail may predate
Stowaway's changes.

| Document | What |
|---|---|
| [adding-a-model.md](contributing/adding-a-model.md) | Runbook for wiring a new checkpoint into the family |
| [gturbo-format.md](reference/gturbo-format.md) | The `.gturbo` install format |
| [repository-layout.md](contributing/repository-layout.md) | Where things live; `tests/` mirrors `sources/` |
| [server-api.md](reference/server-api.md) | The server's OpenAI and Anthropic APIs, timings and metrics |
| [openresponses-conformance.md](reference/openresponses-conformance.md) | Open Responses conformance |
| [structured-output.md](reference/structured-output.md) | Grammar-constrained (JSON) output |
| [agent-memory.md](reference/agent-memory.md) | The persistent agent-memory feature (off by default) |
| [watchdogs.md](reference/watchdogs.md) | Generation watchdogs |
| [side-engine-tasks.md](reference/side-engine-tasks.md) | What the CPU side-engine is asked, and how |
| [benchmark-master-prompts.md](contributing/benchmark-master-prompts.md) | The master prompts the benchmarks use |
| [swift-language-standard.md](contributing/swift-language-standard.md) | The Swift language-mode policy |

## Upstream history

Context, not instructions: these describe upstream's 24 GB M3 and its plans,
and numbers in them were measured on that machine. They are kept because
source comments, scripts or the golden prompts point to them. Upstream's
release notes, release tooling, paper and other plans were removed on
2026-12-13 and are in git at tag `pre-cleanup-2026-12-13`; tag `upstream-5.10`
is the tree as forked.

- **Handover:** [handover-tinytitan.md](handover-tinytitan.md), upstream's last
  handover after 5.9 (also part of `benchmark/quality/quant_perplexity_ab.py`'s corpus).
- **Engine design and versions:** `v4-core-design.md`, `v4.1-…` through
  `v4.5-ane-prefill.md`, `modularity-refactor.md`.
- **Qwen3.8-Flash-Next studies and verdicts:** the `qwen38-*.md` files.
- **Plans:** `plan-cpu-side-engine.md`, `plan-memory-guard-and-shadow.md`,
  `plan-watchdogs.md`, `cpu-coexecution-plan.md`, `ane-gather-graph-sizing.md`.
- **Memory evaluations:** `memory-evaluation-2026-09-06.md`,
  `memory-database-v2-comparison-2026-09-07.md`, `test-plan.md`.
