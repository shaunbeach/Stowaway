# Repository layout

What lives where, why it is arranged this way, and the conventions a new file
has to follow.

## Top level

| Path | What it is | Committed |
| --- | --- | --- |
| `sources/` | The Swift package's targets, one directory per target | yes |
| `tests/` | Test targets, mirroring `sources/` path for path | yes |
| `docs/` | `guides/`, `reference/`, `contributing/` and `studies/` ([index](../README.md)) | yes |
| `tools/` | Build, install, verification and conversion drivers (`*.sh`, `*.py`) | yes |
| `ui/` | The app's screens, which the server also offers a browser (React, TypeScript, Vite). `ui/dist` is generated and committed, so that a clone needs no Node; CI checks that it is current. `ui/node_modules` is ignored | yes |
| `benchmark/` | The golden outputs, and measurement scripts by subject ([index](../../benchmark/README.md)) | yes |
| `.build/`, `models/` | SwiftPM's build directory, and models installed into the checkout | **no** — ignored, and never a source of truth |

Nothing else in the tree is generated. The `stowaway` command keeps its models
outside the checkout, in `~/.tinytitan/models`.

## Targets

`sources/` holds one directory per SwiftPM target, and the name of the
directory is the name of the target:

- **`TinyTitan`** — the runtime: the model, the forward runner, the kernels, the
  tokenizer. Subdirectories are *concerns*, not layers:
  `Kernels/` (Swift dispatch over the shaders), `Metal/` (the `.metal`
  sources), `Runtime/{Inference,Prefill,KVCache,Generation,Configuration,Family}`,
  `Infrastructure/{ModelIO,Streaming,Metal}`, `Vision/` (image encoders),
  `CPUEngine/`, `Tokenization/`.
- **`TinyTitanServer`, `TinyTitanRepack`, `TinyTitanCLI`** — the server, the
  installer and the command line. Each has its entry point in `Command/` and the
  rest as a library the tests import (in `Core/`, except the CLI's).
  `Package.swift` declares two targets for each.
- **`StowawayApp`** — the window: `Command/` is the window and its menus, `Core/`
  hands it the page, the recorded history and the readings of this Mac, and
  records the samples. It depends on nothing of the
  engine. **`StowawayPage`** reads the built page's files, for the app and the server.
- **`TinyTitanMemoryTool`, `ContinuityDemo`** — small executables that inspect
  agent memory and the continuity engine's journals.
- **`TinyTitanFormat`, `TinyTitanMemory`, `ContinuityCore`** — the `.gturbo` and
  GGUF format types, the memory layer, and the session/continuity engine.
- **`TinyTitanBench`, `TinyTitanValidation`, `TinyTitanKernelsC`** — the benchmark
  harness, the validation/reference target, and the C kernels.

Two naming conventions follow from this:

1. **`main.swift` means top-level code.** A file with top-level statements is
   named `main.swift` (`TinyTitanCLI/Command`, `TinyTitanServer/Command`,
   `TinyTitanRepack/Command`, `TinyTitanMemoryTool`). A file whose entry point is
   `@main` is named after its type (`TinyTitanBench/TinyTitanBench.swift`,
   `ContinuityDemo/ContinuityDemo.swift`): `@main` in a `main.swift` stops
   compiling when a second file joins the target.
2. **Feature files are named for the type or the axis they extend**:
   `Model.swift` + `Model+Loading.swift`, `HTTPServerHandler.swift` +
   `HTTPServerHandler+{Routes,Chat,Responses,Anthropic,Compact,Metrics,Telemetry,Dashboard,Plumbing}.swift`. A
   `+` name means "another file's type, one concern".

## Tests mirror sources

`tests/<Target>/...` mirrors the target's own directory shape, so a test is
found the same way the code is: a file in `sources/TinyTitan/Runtime/Prefill/` is
tested in `tests/TinyTitan/Runtime/Prefill/`. Where a target has a `Core/`
library half, the test path repeats it (`sources/TinyTitanServer/Core` ↔
`tests/TinyTitanServer/Core`).

`tests/tools/` tests the scripts in `tools/`, in Python. A benchmark script's own
tests sit beside it. `tests/run_python.sh` finds and runs every Python suite.

`tests/TinyTitan/Runtime/qwen38_tensor_names.txt` and
`tests/TinyTitanRepack/Core/Support/qwen38_tensor_names.txt` are byte-identical
200 KB fixtures. **That duplication is required, not an oversight:** SwiftPM
resources belong to one target, the two files are resources of two different
test targets, and neither target may read the other's `Bundle.module`.
Removing one means one suite silently loses its fixture, so leave them.

## File size

There is no line-count ceiling on a *file*; the gate is on functions
and initialisers (`tools/lint.sh`, 120 lines, with an inline
`lint:allow-long <reason>` exemption for ones that are genuinely one sequence).
File size is a readability question, and the convention is:

- **A file should hold one type, or one type plus the value types it speaks
  in.** When a file held a type and its supporting value types, those moved
  out (`ExpertCacheTypes.swift` out of `PreadExpertStreamer.swift`;
  `HTTPServerSupport.swift` out of `HTTPServer.swift`).
- **A file should hold one API surface or one phase.** `HTTPServerHandler` is
  split by API surface. The forward runner is split by phase (`+Decode`,
  `+Prefill`, `+Residual`, `+MTP`), which is why those files
  stay large: each *is* one phase, and splitting a pipeline
  mid-sequence trades one long read for several functions with unwieldy
  signatures — the same argument its `lint:allow-long` comments already make.
- **Extracting a method to another file widens its access.** `private` is
  file-scoped in Swift, so a member reached from a new file of the same module
  becomes `internal`. That is the price of the split and the reason it is done
  only where the read improves.

The largest files are `ServerInference.swift`, `RealForwardRunner.swift` and its
`+Decode` and `+Prefill` phases, at about 1,900 to 2,700 lines each.

The rule for the next split: move a *cluster*
— an entry point with its own helpers — never half of one pipeline, and check
for `private` members on both sides of the seam first, because a file-scoped
`private` reached from another file has to become `internal`.

## Generated and local files

`models/`, `.build/`, `.swiftpm/`, `.claude/`, `docs/personal/`,
`AGENTS.local.md`, `memory/`, `benchmark/results/` and every `__pycache__` are
ignored. Notes with a machine's own paths, and raw logs, belong in
`docs/personal/` or outside the tree.

## A finished experiment

Its result goes on one page in `docs/studies/`: outcome first, then how it was
measured, then a "tried and dropped" table. Raw logs stay out of the tree. Code
that lost stays on a branch tagged `archive/<name>`, which the page names.

## Where to start reading

- The runtime's entry point is `Model+Loading.swift` (`Model.load`) →
  `RealForwardRunner` → the phase files.
- The server's is `HTTPServer.swift` (the actor) → `HTTPServerHandler.swift`
  (the per-connection handler) → `HTTPServerHandler+Routes.swift`.
- The format is `docs/reference/gturbo-format.md`; the memory layer is
  `sources/ContinuityCore/README.md` and `docs/reference/agent-memory.md`.
