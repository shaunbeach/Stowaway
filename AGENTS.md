# Stowaway

<!-- agent-harnesses:begin -->
> **One instruction file.** This is it. Codex, DeepSeek Harness, OpenCode,
> Qwen Code, Qoder and Zed read `AGENTS.md` directly, and Claude Code reads it
> through the committed `CLAUDE.md`, which contains nothing but `@AGENTS.md`.
> **Edit only this file** — do not add a second set of instructions anywhere.
> The one companion is `AGENTS.local.md`: git-ignored, per-machine *facts*
> (drives, personal commands, client config), never rules. `CLAUDE.md` imports
> it when present; other harnesses do not read it, so nothing in it may be
> needed to work correctly here.
>
> Do **not** add `.rules`, `.cursorrules`, `.windsurfrules`, `.clinerules`,
> `.github/copilot-instructions.md` or `AGENT.md`. Zed takes the *first match*
> from that list, **ahead of `AGENTS.md`**, so any one of them silently
> replaces this file for every Zed user.
<!-- agent-harnesses:end -->

## What this project is

Stowaway is a fork of [TinyTitan](https://github.com/Pummelchen/TinyTitan)
(taken at 5.10): a Swift and Metal engine for Apple Silicon that runs
mixture-of-experts models larger than RAM by streaming routed experts from the
SSD, plus its loopback OpenAI- and Anthropic-compatible server. It serves
Qwen4 / Ornith 1.5 / Qwen 3.6 / MiniCPM-V 4.7 35B-A3B, Inkling 2 Mini,
Qwen3.8-Flash-Next, Gemma 4 26B-A4B, LFM2.5 and the dense Qwen 3.5, with images.
**The README is the authority on what is supported**; `docs/guides/models.md` has the
details.

**This is the only source tree.** There is no second copy to keep in step: the
programs in `~/.tinytitan/bin` are built from this checkout by
`tools/install_optimized.sh`, which also writes a `stowaway` command that runs
this checkout's launcher (only where there is none, or one it wrote). The
maintainer's wrapper commands (listed in `AGENTS.local.md` when present) run
this checkout's `tools/` too. A change reaches the running server only after
that script has been run again.

**What a person sees is called Stowaway; the TinyTitan names underneath are
deliberate.** The `stowaway` command, the ready banner (`Stowaway 1.0
(TinyTitan 5.10) ready at …`), the server's log lines (`Stowaway generation …`,
`Stowaway prompt_cache …`), tool messages and the display names written into
client configs say Stowaway. Binaries (`TinyTitanServer`, `TinyTitanCLI`, …),
the install folder `~/.tinytitan`, the `TINYTITAN_*` settings, the source
module names and the client-config keys (`tinytitan` providers,
`~/.codex-tinytitan`) were kept so existing installs, scripts and configs keep
working. New user-facing text names the product Stowaway and a binary,
folder or setting by its real name. Scripts that read log lines accept both
prefixes (`(?:Stowaway|TinyTitan) generation`) so older logs still parse.
Never rename the fingerprint domains (`TinyTitan.RemoteInstallPlan.v1`, …) or
receipt fields, and never edit the golden prompts, which mention TinyTitan.
"TinyTitan" in this tree means the inherited name, not the other project. When
the other project is meant, say "upstream TinyTitan".

**Upstream** is the git remote `upstream` (fetch only; pushing to it is
disabled and must stay disabled). What was removed from the tree is in git: tag
`upstream-5.10` is the tree as forked, `pre-cleanup-2026-12-13` the tree before
upstream's release tooling and plans went, and `pre-cleanup-2026-12-21` the tree
before its unused benchmarks went and the studies were condensed.

## The machine

The reference Mac is a **16 GB MacBook Air M4 (8-core GPU, fanless)** on macOS 26
with only the Command Line Tools (no Xcode). Upstream's tuning was measured on
a 24 GB M3, and much of it does not transfer:

- Expert-sized random SSD reads top out at **~2.2–2.3 GB/s** here (upstream: ~3.2).
- The GPU **throttles after ~20 minutes** of back-to-back model runs: identical
  work has been seen to take twice as long. See *Measuring* below.

| What | Where |
|---|---|
| Source | this checkout (remote `mine` is the fork on GitHub) |
| Installed programs + bundles | `~/.tinytitan/bin` |
| Models in daily use (which ones: `AGENTS.local.md`) | `~/.tinytitan/models` |
| Models too big for the internal drive, or parked there | a models folder on an external drive (`AGENTS.local.md`) |
| mmproj / vision packs | `~/.tinytitan/mmproj` |
| Prompt-cache snapshots (spill) | `~/.tinytitan/prompt-cache` |
| Personal launch commands, cheat sheet, client config | `AGENTS.local.md` |

Only one model server fits in memory at a time. `stowaway` serves on port 8081;
the maintainer's other ports are in `AGENTS.local.md`.

## Working here

A change is finished when it is tested, not when it compiles. Report results as
measurements, not as ceilings, and treat an unexplained slowdown as a finding.
Performance work, runtime defaults and numerics are in scope when the user
asks for them; say so when a change alters output, and prefer changes that
keep greedy output bit-identical.

**Scope: an LLM engine and its local server, and nothing else.** The supported
way to use a model is the loopback server with a client the user already has
(Zed, Codex, Claude Code, `curl`). `ui/` is the one set of screens: the server
offers it at `/` as a dashboard, with a prompt box to test with, and
`Stowaway.app` (`sources/StowawayApp`) shows it in a window with the recorded
history. The app watches; it sends a model nothing. Do not add another app, or
turn either into a chat client.

## Layout and commands

`sources/` holds one directory per SwiftPM target. `sources/TinyTitan/` is the
runtime; `sources/TinyTitanFormat/` plus `sources/TinyTitanKernelsC/` are its
format types and C kernels. `sources/TinyTitanRepack/`, `sources/TinyTitanCLI/`
and `sources/TinyTitanServer/` hold the installer, CLI and loopback server.
`sources/TinyTitanMemory/` and `sources/ContinuityCore/` are persistent agent
memory, `sources/TinyTitanBench/` plus `sources/TinyTitanValidation/` are the
benchmark driver and the validation/reference target. `tests/` mirrors
`sources/` path for path and never loads a model; `tests/tools/` covers `tools/`.
`ui/` holds the screens (`npm ci && npm run build` there). **`ui/dist` is
committed**, so that a clone needs no Node: commit it with every change to `ui/`. `docs/contributing/repository-layout.md` has the conventions.

`docs/` has four folders: `guides/` (how to use it), `reference/` (how it
behaves), `contributing/` (how to change it) and `studies/` (what was measured).
A finished experiment is **one page in `studies/`**: outcome first, then how it was
measured, then a "tried and dropped" table. Update the subject's page rather than
adding a dated file; raw logs and notes with this machine's paths stay out of the
tree. Losing code goes to a branch tagged `archive/<name>`, not into `main`.

```bash
swift build -c release                     # build everything
tools/install_optimized.sh                 # build + install the programs and the app into ~/.tinytitan/bin
.build/release/TinyTitanCLI --model ~/.tinytitan/models/qwen4-35b-a3b-ud-q4_k_m \
  --prompt "The capital of France is" --max-new 64
```

The build is portable (`arm64-apple-macos26.0`, no CPU flag). Never build or
ship x86_64 or a universal binary; `install_optimized.sh` refuses anything
`lipo -archs` does not report as exactly `arm64`. The C kernels are built `-O2`
through `.unsafeFlags` in `Package.swift`, which is why this package cannot be
consumed as a dependency.

**Tests under the Command Line Tools need the swift-testing plugin path**, or
the build fails with `plugin for module 'TestingMacros' not found`:

```bash
swift test --no-parallel \
  -Xswiftc -plugin-path -Xswiftc /Library/Developer/CommandLineTools/usr/lib/swift/host/plugins/testing \
  [--filter <pattern>]
```

Always run the package tests serially (`--no-parallel`).

## Models

**Installing or converting a model is a separate, user-requested job**: never
run it to satisfy a check, a gate or a benchmark. `tools/add_model.sh <hf-url>`
adds a model; `tools/model_manager.sh` lists, moves, swaps and deletes installs
between the internal drive and an external one (the maintainer's wrappers for
both are in `AGENTS.local.md`).
`docs/contributing/adding-a-model.md` is the runbook for wiring a new checkpoint.

**What happened to an install is in the model history, not to be guessed.**
Both tools append every add, move, swap, delete, verify and clean to
`~/.tinytitan/model-log.jsonl` with each install's manifest SHA-256.
Read it (`tools/model_manager.sh log`, and `check` to find changes made by
hand) before reasoning about which build is where. Record a change you make to
models outside the tools (a download, a copy, a deletion) with
`tools/model_manager.sh log note "<text>"`, and run the tools with
`TINYTITAN_LOG_VIA=<agent name>` so the history says who acted. Tests point
`TINYTITAN_MODEL_LOG` at a temporary file and never write the real one.

An install's `verified-install.json` receipt is bound to the absolute path it
was installed to, so moving a model directory by hand makes it fail with
`trusted receipt invalid: model directory mismatch`. That is not corruption.
Re-issue it in place (`tools/model_manager.sh verify <model>`, or
`TinyTitanRepack --verify-install --input-gturbo <dir>`). Never hand-edit a
receipt: the path binding is what detects a swapped directory.

## Test and run rules

Before a model run, check: enough free disk, acceptable `memory_pressure -Q`,
the selected install complete, and no running
`pgrep -fl 'TinyTitanServer|TinyTitanCLI|TinyTitanPackageTests|swiftpm-testing-helper|mlx_lm|mlx-lm'`.
If a check fails, tell the user and stop; never kill a server you did not start,
never delete or reinstall a model. Run one model process at a time.

Ad-hoc model runs here use **Qwen4 35B-A3B UD-Q4_K_M**
(`~/.tinytitan/models/qwen4-35b-a3b-ud-q4_k_m`), run as the client runs it:
`--ram 11.2 --prompt-cache-ram 0 --no-mmproj --hotrod-budget 0.04` (96 expert
slots). `AGENTS.local.md` lists the other installs and where they are.

`tools/lint.sh` runs the gates CI enforces beyond the compiler (`tools/lint.sh
<gate>` runs one): no `as!`/`try!` under `sources/` without a
`lint:allow-force <reason>` above it; no function or initialiser over 120 lines
without an inline `lint:allow-long <reason>` in its doc comment (keep that note
directly above it); every `@unchecked Sendable` carrying an
`unchecked-invariant:` note; the converter expert-order probe; no hardcoded
SwiftPM triple in a build path; every shell script parsing under `/bin/bash`
3.2.57 without newer syntax; and `docs`, which checks that links, headings and
every repository path named in prose or a comment exist (name the git tag beside
a path that is only in history). On 3.2, write an empty-safe array expansion as
`${a[@]+"${a[@]}"}`.

`tests/run_python.sh` runs every Python suite in parallel, in about a minute. The
`converter` gate and the converter suites need `numpy`, `safetensors` and
`ml_dtypes` in the `python3` they run under (`TINYTITAN_PYTHON` picks another;
`AGENTS.local.md` says which one has them here). Where it lacks them, report them
*not checked* rather than installing packages unasked.

**Output quality is guarded by the golden check, and every runtime change must
pass it.** `tools/golden-baseline.sh --check qwen4-4` runs four greedy prompts (a
short answer, code, step-by-step arithmetic, and a pinned ~8k-token document that
takes two prefill chunks) and requires the output to be **byte-identical** to
`benchmark/golden/<hw.model>/` (this Mac is `Mac16,12`; upstream's M3 files are
under `Mac15,3/`). Each file's header names the commit it was captured at.

| Target | What only it reaches |
|---|---|
| `qwen4-4` | hyper-connections, the sparse-attention indexer, the n-gram block, K-quant experts |
| `ornith-4`, `qwen36-4` | the Qwen 3.5/3.6 family; affine experts |
| `gemma4-4` | ungated attention, sandwich norms, sliding windows |
| `inkling-nvfp4` | the looped core, relative attention, NVFP4 experts |

Run every target whose install is here, and all of them for a change to the shared
decode loop: a staged-commit change once broke only Gemma. Say which could not
run. The script looks in `~/.tinytitan/models`; for an install on the external
drive, set `TINYTITAN_MODELS_DIR=<that models folder>`. Gemma's raw-prompt
`longdoc` output degrades by itself, and Flash-Next's is empty; both are what the
models do ([golden outputs](benchmark/golden/README.md)).

A speed change that keeps output byte-identical cannot change quality, and
that is the bar to aim for. A change that cannot be byte-identical (a different
reduction order, lower precision) is a numerics change: it needs the user's
agreement, a quality comparison beyond the hash (e.g.
`benchmark/quality/quant_perplexity_ab.py`), and only then a deliberate re-capture.
Never re-capture (`--capture`) to make a mismatch go away.

## Measuring

The protocol that gives repeatable numbers on this fanless Air:

- Interleave arms (A, B, A, B…) with a **~75 s cool-down** between runs, and at
  least two rounds. With that, baseline runs repeat within ~0.1%. Back-to-back
  runs without it are not evidence.
- Run benchmark scripts with `/bin/bash`, not zsh: zsh does not word-split
  `set -- $var`, which has silently run every arm as the baseline.
- Quote counters (expert hit/miss, bytes read, I/O wait, per-role GPU time
  from `TINYTITAN_KERNEL_STATS=1`, prefill phases from `TURBO_FIELDFARE_PHASES=1`)
  next to wall clock, and an output hash per arm to show numerics did not move.
- Remember the server samples at temperature 0.6 by default. A temperature-0
  run of the CLI measures the fused greedy head, which the server never uses:
  it computes full logits at every temperature, so a temperature-0 request
  there leaves out only the sampler's own cost.

Report the commit, the exact command, exit code, the counters, and every
deviation from this protocol.

Every server run also leaves records of its settings and requests in
`~/.tinytitan/telemetry` (no prompt or reply text). `stowaway-stats schema`, or
`python3 tools/stowaway_stats.py schema`, says how to query them; they show what
daily use did, and do not replace a measured A/B run. A new field goes into
`docs/reference/telemetry-records.md` too.

## Local server

Keep the server on `127.0.0.1`; it has no authentication or TLS, so do not
proxy, tunnel or expose it (the user's own SSH tunnel is theirs to run). A tool
call from the local model never bypasses the client's permission policy. Stop
only a server you started.

The prompt cache keeps 1 GiB of conversation snapshots in RAM (512 MiB under a
`--ram` target, which counts it) and spills to
`~/.tinytitan/prompt-cache` (8 GiB) only when a snapshot is pushed out of RAM,
is too large for it, or is still in RAM when the server stops; a snapshot is
~64 MB plus 11-14 KB a token. `--prompt-cache-disk off` makes it RAM-only.

## Publishing

Publishing means pushing `main` to the remote `mine`. Commit or push only when
the user asks. Never push to `upstream`. Stowaway's version is
`ServerVersion.current` (1.0; `ServerVersion.upstreamBase` records the
upstream release it was taken from). It has no release archives, release
tooling or wiki.

## Issues

An issue report is a claim until it is checked: verify it against current
`main` (it may already be fixed), fix only what is true, test the fix (a unit
test wherever possible, a real run where the defect only shows in one), look
for the same mistake elsewhere, and reply with evidence: what was and was not
reproduced, and the commit that fixes it.
