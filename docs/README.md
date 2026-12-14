# Documentation

Stowaway is a fork of [TinyTitan](https://github.com/Pummelchen/TinyTitan) taken
at 5.10. This folder holds Stowaway's own documents, upstream's documents that
still describe running code, and the part of upstream's history that code
still points to. The [top-level README](../README.md) is the authority on what
is supported.

## Stowaway's own

| Document | What |
|---|---|
| [qwen4.md](qwen4.md) | Qwen4 35B-A3B: installs, KLD and speed for every setup, HotRod budgets, the speed and memory work, and how to go back |
| [plan-dflash.md](plan-dflash.md) | DFlash2 speculative decoding for Qwen4: plan, phase results, the opt-in wrap-up |
| [inkling-2-mini.md](inkling-2-mini.md) | Inkling 2 Mini: what runs, how it was built, what it measures |
| [inkling-dflash2.md](inkling-dflash2.md) | DFlash2 speculative decoding for Inkling 2 Mini: acceptance, the verify pass, why it was stopped |
| [hotrod-reference.md](hotrod-reference.md) | How HotRod (resident stand-ins for missing experts) works and how to tune it |
| [gguf-import-plan.md](gguf-import-plan.md) | The GGUF install route: formats, status and results |
| [add-model-errors.md](add-model-errors.md) | Every `add_model.sh` error code and its fix |
| [parity.md](parity.md) | Checking output against transformers and llama.cpp |
| [reasoning-budget.md](reasoning-budget.md) | The thinking budget (`--reasoning-budget`) |
| [qwen36-4bit-quality-study.md](qwen36-4bit-quality-study.md) | How lossy the 4-bit Qwen 3.6 was against a Q8_0 reference, and the calibrated build that replaced it |
| [upstream-audit-sweep.md](upstream-audit-sweep.md) | Which of upstream's later fixes were taken, and why |
| [qwen4-looping-plan.md](qwen4-looping-plan.md) | Looped Qwen4: built, no gain on Q4, stopped |
| [qwen4-readiness.md](qwen4-readiness.md) | Preparing for Qwen4 before its release |
| [plan-turboquant-kv-inkling.md](plan-turboquant-kv-inkling.md) | TurboQuant K/V for Inkling 2: written, not built |

## Reference: still describes the code

Inherited from upstream. They describe code this fork still runs, but were
written before Stowaway's changes, so a detail may predate them.

| Document | What |
|---|---|
| [adding-a-model.md](adding-a-model.md) | Runbook for wiring a new checkpoint into the family |
| [gturbo-format.md](gturbo-format.md) | The `.gturbo` install format |
| [repository-layout.md](repository-layout.md) | Where things live; `tests/` mirrors `sources/` |
| [server-api.md](server-api.md) | The loopback server's OpenAI and Anthropic APIs |
| [openresponses-conformance.md](openresponses-conformance.md) | Open Responses conformance |
| [structured-output.md](structured-output.md) | Grammar-constrained (JSON) output |
| [agent-memory.md](agent-memory.md) | The persistent agent-memory feature (off by default) |
| [watchdogs.md](watchdogs.md) | Generation watchdogs |
| [side-engine-tasks.md](side-engine-tasks.md) | What the CPU side-engine is asked, and how |
| [benchmark-master-prompts.md](benchmark-master-prompts.md) | The master prompts the benchmarks use |
| [swift-language-standard.md](swift-language-standard.md) | The Swift language-mode policy |

## Upstream history

Context, not instructions: these describe upstream's 24 GB M3 and its plans,
and numbers in them were measured on that machine. They are kept because
source comments, scripts or the golden prompts point to them. Upstream's
release notes, release tooling, paper and other plans were removed on
2026-12-13 and are in git at tag `pre-cleanup-2026-12-13`; tag `upstream-5.10`
is the tree as forked.

- **Handover:** [handover-tinytitan.md](handover-tinytitan.md), upstream's last
  handover after 5.9 (also part of `benchmark/quant_perplexity_ab.py`'s corpus).
- **Engine design and versions:** `v4-core-design.md`, `v4.1-…` through
  `v4.5-ane-prefill.md`, `modularity-refactor.md`.
- **Qwen3.8-Flash-Next studies and verdicts:** the `qwen38-*.md` files.
- **Plans:** `plan-cpu-side-engine.md`, `plan-memory-guard-and-shadow.md`,
  `plan-watchdogs.md`, `cpu-coexecution-plan.md`, `ane-gather-graph-sizing.md`.
- **Memory evaluations:** `memory-evaluation-2026-09-06.md`,
  `memory-database-v2-comparison-2026-09-07.md`, `test-plan.md`.
