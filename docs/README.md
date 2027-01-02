# Documentation

Start with the [README](../README.md) for what Stowaway is and what it supports,
and the [quickstart](../QUICKSTART.md) to get it running. The rest is here, in
four folders:

| Folder | What belongs in it |
|---|---|
| `guides/` | How to do something, for a person using Stowaway |
| `reference/` | How something behaves: APIs, formats, optional features |
| `contributing/` | How to change Stowaway |
| `studies/` | What was measured, and why something was built or dropped |

## Guides

| Document | What |
|---|---|
| [models](guides/models.md) | Installing models: every route, the GGUF formats, and notes for each model |
| [managing-models](guides/managing-models.md) | Models on several drives, and the history of changes |
| [memory-targets](guides/memory-targets.md) | What `--ram` covers, each model's minimum, small Macs |
| [images](guides/images.md) | Setting up image input, resolution, cost and limits |
| [tempo](guides/tempo.md) | Tempo, the faster approximate mode: how it works and how to tune it |
| [app](guides/app.md) | The Stowaway app: live readings, layers, every past request, trends and comparisons |
| [reading-statistics](guides/reading-statistics.md) | What every Stowaway statistic means, its exact formula, and how the numbers connect |
| [profiling](guides/profiling.md) | `stowaway-stats`: finding what limits a model's speed, and asking the model itself |
| [reasoning-budget](guides/reasoning-budget.md) | Capping how long a model thinks |
| [add-model-errors](guides/add-model-errors.md) | Every `add-model` error code and its fix |

## Reference

| Document | What |
|---|---|
| [server-api](reference/server-api.md) | The OpenAI and Anthropic APIs, timings, metrics and live readings |
| [telemetry-pipeline](reference/telemetry-pipeline.md) | How the telemetry fits together, and how the app connects to the server |
| [telemetry-records](reference/telemetry-records.md) | The record kept of every run, request and sample: every field |
| [structured-output](reference/structured-output.md) | Grammar-constrained (JSON) output |
| [openresponses-conformance](reference/openresponses-conformance.md) | How `/v1/responses` scores on the Open Responses suite |
| [gturbo-format](reference/gturbo-format.md) | The `.gturbo` install format |
| [watchdogs](reference/watchdogs.md) | What stops a runaway generation |
| [agent-memory](reference/agent-memory.md) | Persistent agent memory (off by default) |
| [side-engine-tasks](reference/side-engine-tasks.md) | What agent memory asks the small CPU model, and how well it answers |

## Contributing

| Document | What |
|---|---|
| [repository-layout](contributing/repository-layout.md) | Where things live and how files are named |
| [adding-a-model](contributing/adding-a-model.md) | Runbook for wiring in a new checkpoint |
| [parity](contributing/parity.md) | Checking output against transformers and llama.cpp |
| [swift-language-standard](contributing/swift-language-standard.md) | The Swift language mode and features |

[AGENTS.md](../AGENTS.md) has the working rules, and
[audit-phase3-4-roadmap.md](plans/audit-phase3-4-roadmap.md) tracks the
completed and remaining Phase 3/4 runtime optimizations from the M4 Air
hardware audit. The benchmarks have their own [index](../benchmark/README.md).

## Studies

One page for each subject: the result first, how it was measured, and what was
tried and dropped. Numbers are from a 16 GB MacBook Air M4 unless a page says
otherwise, and are what was true on the date given.

| Document | Subject | Outcome |
|---|---|---|
| [qwen4](studies/qwen4.md) | Qwen4 35B-A3B: quality, speed and memory | supported |
| [qwen4-dflash](studies/qwen4-dflash.md) | DFlash2 speculative decoding for Qwen4 | built, off by default |
| [qwen4-looping](studies/qwen4-looping.md) | Running Qwen4's middle layers three times | no gain, stopped |
| [tier3-kv-paging-research](studies/tier3-kv-paging-research.md) | Cold-SSD Tier-3 KV paging for 128k+ context | deferred research note |
| [inkling-2-mini](studies/inkling-2-mini.md) | Inkling 2 Mini: builds, quality, speed | supported |
| [inkling-dflash2](studies/inkling-dflash2.md) | DFlash2 speculative decoding for Inkling | slower, stopped |
| [inkling-turboquant](studies/inkling-turboquant.md) | TurboQuant K/V for Inkling | plan, not built |
| [gemma4](studies/gemma4.md) | Gemma 4 26B-A4B: quality, speed and memory | supported |
| [qwen36-4bit-quality](studies/qwen36-4bit-quality.md) | A better 4-bit Qwen 3.6 | four times closer to the 8-bit model |
| [qwen38-flash-next-port](studies/qwen38-flash-next-port.md) | Qwen3.8-Flash-Next 125B-A6B on a 24 GB M3 (upstream) | supported |
| [gguf-import](studies/gguf-import.md) | Installing from GGUF files | shipped |
| [flint](studies/flint.md) | Flint 40B-A2.5B | in the tree, never validated |
| [upstream-audit-sweep](studies/upstream-audit-sweep.md) | Which of upstream's later fixes were taken | done |

A finished study is condensed to a page like these. The dated notebook it came
from stays in git, and the page ends with the command that shows it.

## What is no longer here

Historical pre-fork design documents, plans and evaluations for a 24 GB M3
remain in git at tag `pre-cleanup-2026-12-13`; tag `upstream-5.10` is the
original branch point.
