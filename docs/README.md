# Documentation

Stowaway is a fork of [TinyTitan](https://github.com/Pummelchen/TinyTitan) taken
at 5.10, so most of this folder is upstream's. It is grouped here by what it is
for you now. The [top-level README](../README.md) is the authority on what is
supported.

## Stowaway's own

| Document | What |
|---|---|
| [qwen36-4bit-quality-study.md](qwen36-4bit-quality-study.md) | How lossy the 4-bit Qwen 3.6 was (KL divergence against a Q8_0 reference), the calibrated build that replaced it, its validation, and the work that recovered its speed. Raw logs in [`benchmark/results/qwen36-kld-2026-10/`](../benchmark/results/qwen36-kld-2026-10/). |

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
| [agent-memory.md](agent-memory.md) | The persistent agent-memory feature |
| [watchdogs.md](watchdogs.md) | Generation watchdogs |
| [side-engine-tasks.md](side-engine-tasks.md) | What the CPU side-engine is asked, and how |
| [benchmark-master-prompts.md](benchmark-master-prompts.md) | The master prompts the benchmarks use |
| [swift-language-standard.md](swift-language-standard.md) | The Swift language-mode policy |
| [task-table-standard.md](task-table-standard.md) | The task-table format |

## Upstream history

Context, not instructions: these describe upstream's 24 GB M3, its releases and
its plans. Numbers in them were measured on that machine.

- **Release notes:** `release-notes-v5.0.md` … `release-notes-v5.10.md`,
  [release-process.md](release-process.md) and the top-level `RELEASE.md`
  (Stowaway does not cut releases).
- **Handover:** [handover-tinytitan.md](handover-tinytitan.md), upstream's last
  handover after 5.9.
- **Engine design and versions:** `v4-core-design.md`, `v4.1-…` through
  `v4.6-optimization-inventory.md`, `modularity-refactor.md`.
- **Qwen3.8-Flash-Next studies and verdicts:** the `qwen38-*.md` files.
- **Plans:** the `plan-*.md` files, `cpu-coexecution-plan.md`,
  `ngram-table-sharing-plan.md`, `ane-gather-graph-sizing.md`.
- **Memory evaluations:** `memory-evaluation-2026-09-06.md`,
  `memory-database-v2-comparison-2026-09-07.md`, `test-plan.md`,
  `master-benchmark-results.md`.
- **DeepSeek Harness:** `dsh-plugin-publication.md`, `dsh-upstream-asks.md`.
- **Paper:** `paper/`, the ContinuityCore (agent memory) write-up and its figures.
