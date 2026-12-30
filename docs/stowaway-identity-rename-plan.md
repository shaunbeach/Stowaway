# Stowaway Identity & `Tempo` Rename Plan

> **Approved Plan (Finalized for Phases 2–4)** — Isolated sibling clone: `/Users/sbeach/documents/Stowaway-rename` (branch `refactor/stowaway-identity`).
>
> **Finalized `HotRod` replacement stem (`tempo`):**
> - CLI / subcommand stem: `--tempo`, `--tempo-budget`, `--tempo-min-rank`, `tempo-summary`
> - Env var stem: `STOWAWAY_TEMPO`, `STOWAWAY_TEMPO_BUDGET`, `STOWAWAY_TEMPO_MIN_RANK`, `STOWAWAY_TEMPO_*`
> - Telemetry / SQLite / Python / Metal snake_case: `tempo`, `tempo_budget`, `tempo_min_rank`, `tempo_standins`, `tempo_enabled`
> - Swift / TypeScript symbols: `TempoPlan`, `TempoTuning`, `tempoBudget`, `TempoSetting`
> - UI label: `Tempo` (e.g. `Tempo 0.02`)
> - Collision audit across `sources/`, `tests/`, `tools/`, and `ui/src/`: **0 real identifier, CLI flag, env var, JSON/SSE key, or SQLite column collisions** (only unrelated English word `temporaries` in one comment).

---

## 1. Baseline Snapshot

| Field | Value |
| --- | --- |
| **Isolated clone path** | `/Users/sbeach/documents/Stowaway-rename` |
| **Active branch** | `refactor/stowaway-identity` |
| **HEAD commit** | `fd99fb05149c77b774baf790cc34524920ec9efd` |
| **Base branch lineage** | Branched from `main` (`5f98fafbe037712e5f16fb06851b8c31aaa75e22`) + clean cherry-pick of unmerged `feat/engine-bay-live-ignition` (`71515580` — *Add Engine Bay Live ignition mode, auto-kill switches, and true WebGL teardown*) |
| **Remote (`origin`)** | `https://github.com/shaunbeach/Stowaway.git` (fetch & push; `upstream` and `mine` intentionally omitted) |
| **Working tree** | Clean except this uncommitted plan file (`docs/stowaway-identity-rename-plan.md`) |
| **Tracked files** | 1,069 |

### Phase 2–4 Exit-Gate Inventory (Exact Commands & Targets)

All commands below run from `/Users/sbeach/documents/Stowaway-rename` (use `/bin/bash`, not `zsh`, for benchmark scripts):

1. **Release build (0-warning gate, matching `.github/workflows/ci.yml`):**
   ```bash
   set -o pipefail
   swift build -c release 2>&1 | tee /tmp/build.log
   perl -pe 's/\e\[[0-9;]*m//g; s/\e\]8;;.*?\e\\//g' /tmp/build.log > /tmp/build.plain.log
   ! grep -qE '^[^ ]+\.(swift|metal|c|h|m|mm):[0-9]+:[0-9]+: warning:' /tmp/build.plain.log
   ```
2. **Swift unit tests (6 test targets, 310 Swift test files — must run serially with CLT plugin path):**
   - Current targets: `TinyTitanTests`, `TinyTitanRepackTests`, `ContinuityCoreTests`, `TinyTitanMemoryTests`, `StowawayAppTests`, `TinyTitanServerTests`
   - Post-Phase 2 targets: `StowawayTests`, `StowawayRepackTests`, `ContinuityCoreTests`, `StowawayMemoryTests`, `StowawayAppTests`, `StowawayServerTests`
   ```bash
   swift test --no-parallel \
     -Xswiftc -plugin-path -Xswiftc /Library/Developer/CommandLineTools/usr/lib/swift/host/plugins/testing
   ```
3. **ThreadSanitizer gate (CI parity):**
   ```bash
   TSAN_OPTIONS="suppressions=$(pwd)/tools/tsan-suppressions.txt" \
     swift test --no-parallel --sanitize=thread \
     -Xswiftc -plugin-path -Xswiftc /Library/Developer/CommandLineTools/usr/lib/swift/host/plugins/testing
   ```
4. **Repository lint gates (`force-cast`, `func-length`, `sendable`, `converter`, `arch-path`, `shell`, `docs`):**
   ```bash
   tools/lint.sh
   ```
   *(Note: `converter` requires `numpy`, `safetensors`, `ml_dtypes` in `$TINYTITAN_PYTHON` / `$STOWAWAY_PYTHON`.)*
5. **Python test suites (30 suites across `tests/tools/` and `benchmark/`):**
   ```bash
   tests/run_python.sh
   ```
   *(Includes `tests/tools/test_docs_match_code.py`, which cross-checks telemetry JSONL fields, living-doc env vars, CLI flags, and `stowaway-stats` SQL queries against source code!)*
6. **Dashboard UI tests & production bundle build (`ui/dist` is committed):**
   ```bash
   (cd ui && npm test && npm run build)
   ```
   *(16 test files under `ui/src/*.test.ts` run via `node --test "src/*.test.ts"`; `npm run build` runs `tsc --noEmit && vite build`.)*
7. **Golden byte-identical output checks (on Mac16,12 against `benchmark/golden/Mac16,12/`):**
   ```bash
   /bin/bash tools/golden-baseline.sh --check qwen4-4
   /bin/bash tools/golden-baseline.sh --check gemma4-4
   /bin/bash tools/golden-baseline.sh --check inkling-nvfp4
   /bin/bash tools/golden-baseline.sh --check ornith-4 qwen36-4   # whichever installs are present
   /bin/bash tools/golden-baseline.sh --server qwen4-4            # CLI vs server parity
   ```
   *(Set `TINYTITAN_MODELS_DIR` / `STOWAWAY_MODELS_DIR` for models parked on external storage.)*
8. **Interleaved A/B parity & throughput benchmark (`tools/speed-check.sh`):**
   ```bash
   /bin/bash tools/speed-check.sh --model qwen4-35b-a3b-ud-q4_k_m_4-Bit \
     --models-dir ~/.tinytitan/models --rounds 2 --cool 75 \
     --arm pre=/path/to/pre-rename-TinyTitanServer \
     --arm post=.build/release/StowawayServer \
     -- --kv-bits 8 --ram-budget 11.2G --no-mmproj
   ```
9. **Build / App / Launcher scripts:**
   - `tools/install_optimized.sh` — builds release products, enforces `arm64`-only via `lipo`, installs binaries + `.bundle` resources + `Stowaway.app`, writes `~/.local/bin/{stowaway,stowaway-stats,stowaway-layouts,stowaway-app}`.
   - `tools/build_app.sh` — assembles `Stowaway.app` (`Info.plist`, `ui/dist` -> `Resources/page`, Python tools -> `Resources/tools`, ad-hoc codesign).
   - `tools/build_stamp.sh` & `plugins/BuildStamp/plugin.swift` — prebuild git-commit stamp.
   - `tools/server_launcher.sh` & `tools/tinytitan_models.sh` — interactive/flag server & client launcher.

---

## 2. Exhaustive Repository Inventory

Verified directly across all 1,069 tracked files in `/Users/sbeach/documents/Stowaway-rename`.

### 2.1 High-Level Match Totals

| Pattern | Tracked Paths | Files with Content Matches | Matching Lines |
| --- | ---: | ---: | ---: |
| `tiny[_ -]?titan` (case-insensitive) | 710 | 646 | 3,153 |
| `hot[_ -]?rod` (case-insensitive) | 6 | 121 | 1,295 |
| `\.tinytitan` / `\.codex-tinytitan` | 0 | 61 | 151 |
| `TINYTITAN_*` env vars / macros (non-frozen) | — | — | 290 unique tokens |
| `TURBO_FIELDFARE_*` env vars | — | 4 | 2 unique tokens |
| `HOTROD_*` shell vars | — | 1 | 2 unique tokens |
| `STOWAWAY_*` env vars (already present) | — | 3 | 2 unique tokens (`STOWAWAY_COMMAND`, `STOWAWAY_URL`) |
| `tt_[a-z0-9_]+` (`tt_call`) | 0 | 2 | 4 |
| `TT_[A-Z0-9_]+` / `HR_[A-Z0-9_]+` | 0 | 0 | 0 |
| `pummelchen` | 0 | 4 | 7 |
| `TinyTitan.*` domains / queue labels | 0 | 7 | 7 |
| `metallib` / `Bundle.module` / `.bundle` | 0 | 17 | 25 |
| `UserDefaults` / `CFBundleIdentifier` / `Info.plist` | 0 | 4 | 11 |
| `g?turbo` (model format — mostly Do-Not-Touch) | 14 | 119 | 670 |

### 2.2 Breakdown by Repository Area

| Area | `tinytitan` (files / lines) | `hotrod` (files / lines) |
| --- | ---: | ---: |
| Root (`Package.swift`, `README.md`, `AGENTS.md`, `QUICKSTART.md`, `NOTICE`, `THIRD_PARTY_NOTICES.md`, `CLAUDE.md`) | 7 / 161 | 3 / 19 |
| `.github/workflows/ci.yml` | 1 / 4 | 0 / 0 |
| `sources/TinyTitan/` | 78 / 381 | 22 / 206 |
| `sources/TinyTitanBench/` | 7 / 46 | 1 / 1 |
| `sources/TinyTitanCLI/` | 4 / 13 | 3 / 44 |
| `sources/TinyTitanFormat/` | 8 / 61 | 0 / 0 |
| `sources/TinyTitanKernelsC/` | 5 / 77 | 0 / 0 |
| `sources/TinyTitanMemory/` | 4 / 37 | 0 / 0 |
| `sources/TinyTitanMemoryTool/` | 1 / 14 | 0 / 0 |
| `sources/TinyTitanRepack/` | 19 / 33 | 0 / 0 |
| `sources/TinyTitanServer/` | 55 / 176 | 11 / 80 |
| `sources/TinyTitanValidation/` | 6 / 6 | 0 / 0 |
| `sources/StowawayApp/` | 2 / 4 | 1 / 1 |
| `sources/StowawayPage/` | 1 / 1 | 0 / 0 |
| `tests/TinyTitan/` | 207 / 441 | 8 / 76 |
| `tests/TinyTitanMemory/` | 13 / 101 | 0 / 0 |
| `tests/TinyTitanRepack/` | 28 / 46 | 0 / 0 |
| `tests/TinyTitanServer/` | 53 / 248 | 5 / 35 |
| `tests/StowawayApp/` | 1 / 3 | 1 / 2 |
| `tests/tools/` + `tests/run_python.sh` | 17 / 111 | 4 / 51 |
| `tools/` (52 scripts/libs) | 52 / 613 | 6 / 106 |
| `ui/src/` | 7 / 14 | 37 / 381 |
| `ui/dist/` (generated; rebuilt in Phase 2/3) | 1 / 2 | 2 / 4 |
| `benchmark/` (incl. frozen `golden/` and `quality/corpus/`) | 34 / 251 | 1 / 2 |
| `docs/` (`guides/`, `reference/`, `contributing/`, `studies/`, root) | 35 / 309 | 16 / 287 |

### 2.3 Exact Basenames Matching `tinytitan` or `hotrod`

- `benchmark/quality/tinytitan_quant_fidelity.py`
- `docs/guides/hotrod.md`
- `sources/TinyTitan/Runtime/Inference/HotRodPlan.swift`
- `sources/TinyTitan/Runtime/Inference/HotRodTuning.swift`
- `sources/TinyTitanBench/TinyTitanBench.swift`
- `sources/TinyTitanKernelsC/include/tinytitan_expert_io.h`
- `sources/TinyTitanKernelsC/include/tinytitan_kernels.h`
- `tests/TinyTitan/Infrastructure/Streaming/HotRodPhase1CacheTests.swift`
- `tests/TinyTitan/Runtime/Inference/HotRodBudgetDefaultTests.swift`
- `tests/TinyTitan/Runtime/Inference/HotRodPlanTests.swift`
- `tools/tinytitan_models.sh`

Plus 14 top-level `TinyTitan*` target directories (`sources/TinyTitan{,Bench,CLI,Format,KernelsC,Memory,MemoryTool,Repack,Server,Validation}` and `tests/TinyTitan{,Memory,Repack,Server}`).

### 2.4 Leftover macOS, Bundle, IPC, Temp & Filesystem Identifiers

| Category | Verified Findings | Status / Action |
| --- | --- | --- |
| **macOS Bundle ID / `Info.plist`** | Generated in `tools/build_app.sh`: `CFBundleIdentifier = io.github.shaunbeach.Stowaway`, `CFBundleName = Stowaway`, `CFBundleExecutable = Stowaway`. Zero `com.tinytitan.*` or `com.pummelchen.*` bundle IDs exist. | Already Stowaway. Update hardcoded `sources/TinyTitanServer/Core/ServerVersion.swift` path inside `tools/build_app.sh`. |
| **`UserDefaults` & `localStorage`** | `sources/StowawayApp/Command/AppDelegate.swift` uses `UserDefaults.standard` keys `"theme"` and `"recordSamples"`. `ui/src/App.tsx` uses `stowaway.server` and `stowaway.page`. | Already clean; no rename needed. |
| **`Library/Application Support` / `Caches`** | Zero references in repo. | Clean. |
| **Metal Shader Bundle** | `sources/TinyTitan/Infrastructure/Metal/MetalContext.swift` loads `.metal` source files via `Bundle.module.url(forResource:withExtension:subdirectory:)` and compiles with `device.makeLibrary(source:options:)` (no precompiled `.metallib`). SwiftPM generates `<PackageName>_<TargetName>.bundle` (`TinyTitan_TinyTitan.bundle` today -> `Stowaway_Stowaway.bundle` after Phase 2). | **Runtime hazard:** `tools/install_optimized.sh` copies `$built/*.bundle` but never removes old `TinyTitan_TinyTitan.bundle` from the target bin dir. Update comment & clean stale bundle at install. |
| **DispatchQueue labels** | `"TinyTitan.expert-io.\(index)"` (`ExpertLoadOperation.swift:184`), `"TinyTitan.expert-streamers"` (`Model.swift:332`) | Rename to `"Stowaway.expert-io.\(index)"`, `"Stowaway.expert-streamers"`. |
| **Default `~/.tinytitan` subpaths** | `.tinytitan` root (15x), `/models` (26x), `/bin` (22x), `/telemetry` (16x), `/slot-layouts` (16x), `/prompt-cache` (10x), `/mmproj` (9x), `/converter-venv` (7x), `/model-log.jsonl` (6x), `/memory` (5x), `/logs` (4x), `/server.log` (4x), `/dsh` (1x in docs) | Move all defaults to `~/.stowaway/*` in Phase 3. |
| **Client-config homes & backups** | `~/.codex-tinytitan` (`CODEX_HOME_TinyTitan`), `~/.qwen-tinytitan` (`QWEN_HOME_TinyTitan`), `<file>.tinytitan-backup`, mkstemp prefix `.tinytitan-`, provider key `"tinytitan"` in Codex / OpenCode / Zed | Rename to `~/.codex-stowaway`, `~/.qwen-stowaway`, `CODEX_HOME_STOWAWAY`, `QWEN_HOME_STOWAWAY`, `.stowaway-backup`, `.stowaway-`, provider `"stowaway"` in Phase 3. |
| **Temp paths & range files** | `/tmp/tinytitan-stub-port`, `/tmp/tinytitan-memory-test`, `/tmp/tinytitan-cache`, `/tmp/tinytitan-memory`, `/tmp/TinyTitanServer.base`, `/tmp/tt-converter` (`.github/workflows/ci.yml`), `tinytitan-range-<uuid>.tmp` (`HuggingFaceRemote.swift:200,217`) | Rename to `/tmp/stowaway-*`, `/tmp/StowawayServer.base`, `/tmp/stowaway-converter`, `stowaway-range-<uuid>.tmp`. |
| **HTTP headers & API owners** | `X-TinyTitan-Workspace`, `X-TinyTitan-Client` (`HTTPServer.swift:250,265`); `ownedBy: "tinytitan"` (`HTTPServerHandler+Routes.swift:66,68,217,253`); `createdBy: "tinytitan"` (`HTTPServerHandler+Compact.swift:71`); `ANTHROPIC_API_KEY=tinytitan` | Rename to `X-Stowaway-Workspace`, `X-Stowaway-Client`, `"stowaway"`. |
| **Template identifier** | `tt_call` in `sources/TinyTitan/Tokenization/Tokenizer.swift:402,419` and `tests/TinyTitan/Tokenization/Qwen4TemplateTests.swift:80,81` (internal Jinja loop-variable rename avoiding `call` keyword clash) | Rename to `sw_call` or `stowaway_call` in Phase 2 (purely internal to Jinja rendering; verify bit-identical rendered prompt!). |

---

## 3. Categorized Rename Map & Risk Analysis

### Bucket A — SwiftPM, Build & Install Plumbing

#### A.1 `Package.swift` Package, Products, Targets & Directory Moves

| Current Name / Path | Target Name / Path | Kind |
| --- | --- | --- |
| Package `"TinyTitan"` (`tinytitanLanguageStandard`) | Package `"Stowaway"` (`stowawayLanguageStandard`) | Package |
| `sources/TinyTitan` (`TinyTitan`) | `sources/Stowaway` (`Stowaway`) | Library target & product |
| `sources/TinyTitanFormat` (`TinyTitanFormat`) | `sources/StowawayFormat` (`StowawayFormat`) | Library target & product |
| `sources/TinyTitanKernelsC` (`TinyTitanKernelsC`) | `sources/StowawayKernelsC` (`StowawayKernelsC`) | C target (`-O2` unsafeFlags) |
| `sources/TinyTitanRepack/Core` (`TinyTitanRepackCore`) | `sources/StowawayRepack/Core` (`StowawayRepackCore`) | Target |
| `sources/TinyTitanRepack/Command` (`TinyTitanRepack`) | `sources/StowawayRepack/Command` (`StowawayRepack`) | Executable target & product |
| `sources/TinyTitanCLI` (`TinyTitanCLICore`) | `sources/StowawayCLI` (`StowawayCLICore`) | Target |
| `sources/TinyTitanCLI/Command` (`TinyTitanCLI`) | `sources/StowawayCLI/Command` (`StowawayCLI`) | Executable target & product |
| `sources/TinyTitanMemory` (`TinyTitanMemory`) | `sources/StowawayMemory` (`StowawayMemory`) | Target |
| `sources/TinyTitanMemoryTool` (`TinyTitanMemoryTool`, product `tinytitan-memory`) | `sources/StowawayMemoryTool` (`StowawayMemoryTool`, product `stowaway-memory`) | Executable target & product |
| `sources/TinyTitanServer/Core` (`TinyTitanServerCore`) | `sources/StowawayServer/Core` (`StowawayServerCore`) | Target |
| `sources/TinyTitanServer/Command` (`TinyTitanServer`) | `sources/StowawayServer/Command` (`StowawayServer`) | Executable target & product |
| `sources/TinyTitanBench` (`TinyTitanBench`) | `sources/StowawayBench` (`StowawayBench`) | Executable target & product |
| `sources/TinyTitanValidation/Support` (`TinyTitanValidationSupport`) | `sources/StowawayValidation/Support` (`StowawayValidationSupport`) | Target |
| `tests/TinyTitan` (`TinyTitanTests`) | `tests/Stowaway` (`StowawayTests`) | Test target |
| `tests/TinyTitanRepack/Core` (`TinyTitanRepackTests`) | `tests/StowawayRepack/Core` (`StowawayRepackTests`) | Test target |
| `tests/TinyTitanMemory` (`TinyTitanMemoryTests`) | `tests/StowawayMemory` (`StowawayMemoryTests`) | Test target |
| `tests/TinyTitanServer` (`TinyTitanServerTests`) | `tests/StowawayServer` (`StowawayServerTests`) | Test target |
| `ContinuityCore`, `ContinuityDemo`, `StowawayPage`, `StowawayAppCore`, `StowawayApp`, `BuildStamp`, `ContinuityCoreTests`, `StowawayAppTests` | *(Unchanged)* | Already clean |

> **Module-import blast radius:** Every Swift file importing `TinyTitan`, `TinyTitanFormat`, `TinyTitanKernelsC`, `TinyTitanMemory`, `TinyTitanRepackCore`, `TinyTitanCLICore`, `TinyTitanServerCore`, or `TinyTitanValidationSupport` updates in Phase 2 (all compiler-checked).

#### A.2 C Kernels Module (`sources/StowawayKernelsC/`)
- Rename headers: `include/tinytitan_kernels.h` -> `include/stowaway_kernels.h`, `include/tinytitan_expert_io.h` -> `include/stowaway_expert_io.h`.
- Rename include guards & macros: `TINYTITAN_KERNELS_H`, `TINYTITAN_EXPERT_IO_H`, `TINYTITAN_IO_MAX_THREADS`, `TINYTITAN_GROUP_SIZE`, `TINYTITAN_MAX_GROUPS`, `TINYTITAN_MAX_GROUPS_8` -> `STOWAWAY_*`.
- Rename C structs & functions: `tinytitan_expert_reader` and `tinytitan_expert_reader_{create,destroy,fetch,fetch_offsets,fetch_direct,threads}`, `tinytitan_int4_affine_gemv`, `tinytitan_int8_affine_gemv`, `tinytitan_bf16`, `tinytitan_bf16_8` -> `stowaway_*`.
- Update callers: `ParallelExpertReader.swift`, `CPUTensorOps.swift`, `CPUExpertFFN.swift`, `Int8AffineGEMV.swift`.

#### A.3 Build, Install, Launcher & Gate Scripts
- **`tools/install_optimized.sh`:**
  - `products="StowawayServer StowawayCLI StowawayRepack StowawayBench"` (optionally add `StowawayMemoryTool` / `stowaway-memory` if desired; currently not installed into `bin/`).
  - Default bin dir: `STOWAWAY_BIN_DIR` (default `$HOME/.stowaway/bin`).
  - Wrapper generated at `~/.local/bin/stowaway`: export `STOWAWAY_BIN_DIR`, `STOWAWAY_MODELS_DIR`, `STOWAWAY_PORT`.
  - Clean stale `TinyTitan_*.bundle` when installing `Stowaway_Stowaway.bundle`.
- **`tools/build_app.sh`:**
  - **Hazard:** Line 18 hardcodes `sources/TinyTitanServer/Core/ServerVersion.swift` -> MUST update to `sources/StowawayServer/Core/ServerVersion.swift` in Phase 2!
- **`tools/server_launcher.sh` & `tools/tinytitan_models.sh` -> `tools/stowaway_models.sh`:**
  - Binary path `$BIN_DIR/StowawayServer`, `pgrep`/`ps` guard `grep -q StowawayServer` (lines 1423–1437).
  - Rename all `tinytitan_*` shell functions (188 hits in `tools/tinytitan_models.sh`, 129 in `tools/server_launcher.sh`) and `TINYTITAN_*` shell catalog arrays (`TINYTITAN_CAT_*`, `TINYTITAN_CLIENTS`, `TINYTITAN_MODEL_*`) -> `stowaway_*` / `STOWAWAY_*`.
- **Other scripts referencing binaries / process guards:**
  - `tools/golden-baseline.sh`: `CLI` (`StowawayCLI`), `SERVER` (`StowawayServer`), `pgrep` pattern (`StowawayServer|StowawayCLI|StowawayPackageTests|...`), `STOWAWAY_PREFILL_ANE=off`, `STOWAWAY_MODELS_DIR`.
  - `tools/speed-check.sh`: `pgrep` pattern, `STOWAWAY_RUNNER_STATS=1`, `STOWAWAY_WARM_START=0`, default `~/.stowaway/models`.
  - `tools/add_model.sh`, `tools/model_manager.sh`, `tools/install_models.sh`, `tools/repack_dense.sh`, `tools/verify_cpu_models.sh`, `tools/ane_sidecars.sh`, `tools/lib/{model_locations,model_log,python}.sh`: binary names (`StowawayRepack`, `StowawayCLI`, `StowawayServer`), default paths (`~/.stowaway/*`), env vars (`STOWAWAY_*`), and process guards.
  - **Hazard in `tools/lib/model_locations.sh:33`:** Auto-discovers `/Volumes/*/TinyTitan/models` and `tinytitan/models`. Update to `Stowaway/models` and `stowaway/models` (keep legacy scan or document external-drive rename in Bucket E).
  - `tests/tools/test_docs_match_code.py`: **Hazard!** Hardcodes `sources/TinyTitanServer/Core/Telemetry/Records/`, `sources/TinyTitanServer/Core/ServerArguments.swift`, and `~/.tinytitan/bin/TinyTitanServer` — must update in lockstep with Phase 2/3!
  - `.github/workflows/ci.yml`: `/tmp/tt-converter` -> `/tmp/stowaway-converter`, `TINYTITAN_PYTHON` -> `STOWAWAY_PYTHON`, comment references.
  - `tools/tsan-suppressions.txt`: comments reference `TinyTitanServerTests.xctest`; the actual suppression rule `race_top:UnsafeContinuation.resume` is symbol-independent and stays valid.
- **Note on external helper names:** `stowaway-dev` is NOT tracked in this repository (it is a local wrapper outside the repo, tracked in Bucket E); `stowaway-layouts` IS installed by `tools/install_optimized.sh` and points at `tools/slot_layout_tool.py`.

#### A.4 Subtle Runtime Hazards in Bucket A
1. **SwiftPM Resource Bundle Rename (`Bundle.module`):** `MetalContext.swift` uses `Bundle.module`, which resolves `Stowaway_Stowaway.bundle` adjacent to the executable. Any script copying binaries without `*.bundle` (e.g., copying `StowawayServer` to `/tmp` for `tools/speed-check.sh`!) will fail at startup with `missingShaderResource` unless the `.bundle` is copied beside it or the binary runs from `.build/release/` or `~/.stowaway/bin/`.
2. **Test target resources (`Bundle.module`):** `StowawayTests`, `StowawayRepackTests`, and `StowawayServerTests` each copy resource fixtures via `Bundle.module`; SwiftPM auto-regenerates their bundles on clean build, so no hardcoded bundle path exists in Swift test code.
3. **`tools/check_docs.py` enforces every path in prose and comments:** Renaming `sources/TinyTitan*` immediately breaks `tools/lint.sh docs` for any doc or code comment still citing `sources/TinyTitan/...` or `tools/tinytitan_models.sh`.
4. **Bash 3.2 compatibility (`tools/lint.sh shell`):** Every edited shell script must stay valid under `/bin/bash` 3.2.57 (keep `${arr[@]+"${arr[@]}"}` empty-safe array expansions).

---

### Bucket B — Internal Code Symbols (Swift, Metal, App, UI)

#### B.1 Core Swift Types, Files & Properties (51 audited declarations)

| Location | Current Symbol / File | Target Symbol / File |
| --- | --- | --- |
| `sources/TinyTitanFormat/GTurboFormatV1.swift` | `enum TinyTitanFormatError` | `enum StowawayFormatError` |
| `sources/TinyTitanServer/Core/HTTPServer.swift` | `actor TinyTitanHTTPServer` | `actor StowawayHTTPServer` |
| `sources/TinyTitanBench/TinyTitanBench.swift` | File & `struct TinyTitanBench` | `StowawayBench.swift` & `struct StowawayBench` |
| `sources/TinyTitan/Runtime/Inference/HotRodPlan.swift` | File & `enum HotRodPlan` | `TempoPlan.swift` & `enum TempoPlan` |
| `sources/TinyTitan/Runtime/Inference/HotRodTuning.swift` | File & `enum HotRodTuning` | `TempoTuning.swift` & `enum TempoTuning` |
| `sources/TinyTitan/Runtime/Configuration/RuntimeConfiguration.swift` | `hotrodMode`, `hotrodMinRank`, `hotrodBudget`, `envHotrod` | `tempoMode`, `tempoMinRank`, `tempoBudget`, `envTempo` |
| `sources/TinyTitan/Runtime/Inference/ModelTelemetry.swift` | `activeHotRodBudget` | `activeTempoBudget` |
| `sources/TinyTitan/Runtime/Inference/RealForwardRunner.swift` | `hotrodMode`, `hotrodMinRank`, `hotrodBudget`, `isHotRodActive`, `activeHotRodMinRank`, `struct HotRodTelemetryFlags`, `hotrodTelemetryFlags`, `layerHotRodBudgetScales`, `hotRodGhostRegret`, `defaultHotRodBudget(...)`, `totalHotRodSubstitutions`, `hotRodSubstitutionsByRank`, `resetHotRodGhostRegret()` | `tempoMode`, `tempoMinRank`, `tempoBudget`, `isTempoActive`, `activeTempoMinRank`, `struct TempoTelemetryFlags`, `tempoTelemetryFlags`, `layerTempoBudgetScales`, `tempoGhostRegret`, `defaultTempoBudget(...)`, `totalTempoSubstitutions`, `tempoSubstitutionsByRank`, `resetTempoGhostRegret()` |
| `sources/TinyTitan/Runtime/Inference/RealForwardRunner+Decode.swift` | `hotrodCoarseStageRoles`, `chooseHotRodStandIns(...)`, `applyHotRodStandIns(...)` | `tempoCoarseStageRoles`, `chooseTempoStandIns(...)`, `applyTempoStandIns(...)` |
| `sources/TinyTitan/Kernels/MoE/MoE.swift` | `var hotrodEnabled: UInt32` (in GPU select params struct) | `var tempoEnabled: UInt32` |
| `sources/TinyTitanCLI/Args.swift`, `Run.swift` | `hotrod`, `hotrodMinRank`, `hotrodBudget` | `tempo`, `tempoMinRank`, `tempoBudget` |
| `sources/TinyTitanServer/Core/ServerArguments.swift`, `ModelSessionPlan.swift`, `ServerInference.swift` | `hotrod`, `hotrodMinRank`, `hotrodBudget`, `hotRodSubstitutions` | `tempo`, `tempoMinRank`, `tempoBudget`, `tempoSubstitutions` |
| `sources/TinyTitanServer/Core/Telemetry/Records/RunRecord.swift` | `hotrod`, `hotrodMinRank`, `hotrodFlags` | `tempo`, `tempoMinRank`, `tempoFlags` |
| `sources/TinyTitanServer/Core/Telemetry/TelemetryEvents.swift` | `hotrodBudget`, `hotrodStandins` | `tempoBudget`, `tempoStandins` |
| `sources/TinyTitanServer/Core/ServerVersion.swift` | `ServerVersion.upstreamBase = "TinyTitan 5.10"` | **Approved (Decision 3):** Remove `upstreamBase` from `ServerVersion.swift`, startup banner, `/metrics`, and `run` telemetry records. |
| `sources/TinyTitan/Tokenization/Tokenizer.swift` | `tt_call` Jinja variable substitution | `stowaway_call` (verify `Qwen4TemplateTests` & golden prompts) |
| `sources/TinyTitan/Infrastructure/Streaming/ExpertLoadOperation.swift`, `Model.swift` | DispatchQueue labels `"TinyTitan.expert-io.\(index)"`, `"TinyTitan.expert-streamers"` | `"Stowaway.expert-io.\(index)"`, `"Stowaway.expert-streamers"` |

#### B.2 Metal Shaders (`sources/TinyTitan/Metal/`)
- **`Metal/MoE/moe.metal` (lines 159, 170–173, 237, 317):**
  - Struct field `uint hotrod_enabled;` -> `uint tempo_enabled;`
  - **Subtle ABI hazard:** The MSL struct layout in `moe.metal` MUST stay byte-for-byte identical in field order and type (`uint` / `UInt32`) to the Swift struct in `MoE.swift` (`var tempoEnabled: UInt32`). Zero behavior change, verified by `Inkling2FastPathTests` and golden `inkling-nvfp4`.
- **Comments only:** `fused.metal` (`TINYTITAN_HC_FUSED`, TurboFieldfare note), `gdn.metal` (`TinyTitanBench`), `moe.metal` (`TinyTitanBench`, upstream TinyTitan note), `prefill.metal` (TurboFieldfare note), `utility.metal` (`TINYTITAN_DECODE_AWAKE`), `dequant_int4.metal` (`TinyTitanBench`).

#### B.3 Native App (`StowawayApp` & `StowawayPage`)
- `sources/StowawayPage/DashboardFiles.swift:11`: `environmentKey = "TINYTITAN_UI_DIR"` -> `"STOWAWAY_UI_DIR"`.
- `sources/StowawayApp/Core/SampleLog.swift:55,58`: `environment["TINYTITAN_TELEMETRY_RECORDS"]` -> `"STOWAWAY_TELEMETRY_RECORDS"`; default `.tinytitan/telemetry` -> `.stowaway/telemetry`.
- `sources/StowawayApp/Core/HistoryTool.swift:13`: allowed query option `"hotrod_budget"` -> `"tempo_budget"` (and update `tests/StowawayApp/Core/PageSchemeHandlerTests.swift`).
- `sources/StowawayApp/Core/LayoutTool.swift:7`: doc comment `~/.tinytitan/slot-layouts/` -> `~/.stowaway/slot-layouts/`.
- `sources/StowawayApp/Command/AppDelegate.swift`: already clean (`theme`, `recordSamples`, `Stowaway`, `stowaway:show`).

#### B.4 Dashboard UI (`ui/src/` — 38 files, 395 lines + rebuild `ui/dist/`)
- **Wire / API / History TS types & keys:**
  - `ui/src/telemetry.ts`: `hotrod_budget` -> `tempo_budget`, `hotrod_standins` -> `tempo_standins`.
  - `ui/src/history.ts`: `hotrod`, `hotrod_budget`, `hotrod_budgets`, `hotrod_min_rank`, `hotrod_knapsack`, `hotrod_regret_promote`, `hotrod_ghost_lfu`, `hotrod_prefill_seed`, `hotrod_prefetch_gate_threshold`, `hotrod_byte_scale`, `hotrod_standins`, `hotrodBudget`.
  - `ui/src/explore.ts` & `ui/src/TradeOff.tsx` & `ui/src/ExplorePage.tsx`: `interface HotRodSetting` -> `TempoSetting`, `hotrod`, `hotrod_budget`, `hotrod_min_rank`, copy strings (`"What does Tempo buy..."`, `"Hold Tempo constant"`).
  - `ui/src/trends.ts` & `ui/src/TrendsPage.tsx` & `ui/src/ComparePage.tsx`: `hotrod`, `hotrod_budget`, labels (`"Tempo off"`, `"Tempo stand-ins"`).
  - `ui/src/layers.ts`, `ui/src/LayerHeatmap.tsx`, `ui/src/LayersPage.tsx`, `ui/src/LivePage.tsx`, `ui/src/Recorder.tsx`, `ui/src/TotalsTable.tsx`, `ui/src/RequestDetail.tsx`, `ui/src/RequestsPage.tsx`, `ui/src/totals.ts`: `hotrod_standins`, `hotrod_budget`, UI badges/labels.
  - `ui/src/recording.ts`: CSV export headers `hotrod_standins`, `hotrod_budget` -> `tempo_standins`, `tempo_budget`.
- **3D Engine Bay (`ui/src/engineBay.ts`, `EngineBayCanvas.tsx`, `EngineBayPage.tsx`, `engineBayLive.ts`, `runReplay.ts`, `ShopManualDrawer.tsx`, `SyncedLayerMap.tsx`):**
  - Mode / Preset / Subsystem IDs: `PathMode` `'hotrod'` -> `'tempo'`, `OperatingPreset` `'hotrod_bypass'` -> `'tempo_bypass'`, subsystem `'hotrod_turbo'` -> `'tempo_turbo'` (or `'tempo_manifold'`), state key `state.hotrod` -> `state.tempo`, group `hotrodGroup`.
  - Shop manual copy (`engineBay.ts`): `~/.tinytitan/{models,prompt-cache,slot-layouts}`, `TINYTITAN_PLE_GATHER`, `TINYTITAN_LAYER_SLOTS`, `TINYTITAN_ROUTE_TRACE` (`RunReplayTransport.tsx`, `runReplay.ts`).
- **Fit Layout & Export Build (`ui/src/FitLayoutModal.tsx`, `ui/src/exportBuild.ts`):**
  - Saved path notices: `~/.tinytitan/slot-layouts/` -> `~/.stowaway/slot-layouts/`.
  - `ExportBuildConfig`: `hotrod`, `hotrodBudget`, `hotrodMinRank` -> `tempo`, `tempoBudget`, `tempoMinRank`; emitted flags `--tempo`, `--tempo-budget`, `--tempo-min-rank`; guard comment/test `TINYTITAN_ELASTIC_SLOTS` -> `STOWAWAY_ELASTIC_SLOTS`.
- **UI tests (16 files, incl. `engineBay.test.ts`, `engineBayLive.test.ts`, `explore.test.ts`, `exportBuild.test.ts`, `history.test.ts`, `recording.test.ts`, `runReplay.test.ts`, `telemetry.test.ts`, `totals.test.ts`, `trends.test.ts`)** + **mandatory `npm run build`** to regenerate committed `ui/dist/`.

---

### Bucket C — External Interface (CLI, Env Vars, HTTP/SSE, Exports)

#### C.1 CLI Flags & Subcommands

| Surface | Current Flag / Command | Target Flag / Command | Alias Recommendation |
| --- | --- | --- | --- |
| `StowawayServer`, `StowawayCLI`, `server_launcher.sh` (`stowaway`) | `--hotrod` | `--tempo` | **Clean break** (no upstream compat; optional short-lived error hint `"--hotrod was renamed to --tempo"` if helpful) |
| `StowawayServer`, `StowawayCLI`, `server_launcher.sh` | `--hotrod-budget <x>` | `--tempo-budget <x>` | Clean break (same error hint optional) |
| `StowawayServer`, `StowawayCLI`, `server_launcher.sh` | `--hotrod-min-rank <n>` | `--tempo-min-rank <n>` | Clean break |
| `stowaway-stats` (`tools/stowaway_stats.py`) | `hotrod-summary` subcommand | `tempo-summary` | Clean break |
| `stowaway_history.py` & App `/history/requests` | `--hotrod_budget` / `?hotrod_budget=` | `--tempo_budget` / `?tempo_budget=` | Clean break (UI & App ship together) |
| `Package.swift` / `TinyTitanMemoryTool` | `tinytitan-memory` | `stowaway-memory` | Clean break |
| `StowawayRepack` / `StowawayCLI` / `StowawayServer` | `--input-gturbo` | **Keep `--input-gturbo`** (model format name, Bucket F) | Unchanged |

#### C.2 Environment Variables (294 non-frozen unique tokens)

All 290 `TINYTITAN_*` + 2 `TURBO_FIELDFARE_*` + 2 `HOTROD_*` tokens break down as:

| Group | Count | Examples (Current -> Target) | Notes / Hazards |
| --- | ---: | --- | --- |
| **Core operator / launcher / path env vars** | 15 | `TINYTITAN_BIN_DIR`, `TINYTITAN_MODELS_DIR`, `TINYTITAN_MODEL_LOCATIONS`, `TINYTITAN_MODEL_LOG`, `TINYTITAN_LOG_VIA`, `TINYTITAN_MMPROJ_DIR`, `TINYTITAN_SLOT_LAYOUT`, `TINYTITAN_SLOT_LAYOUTS_DIR`, `TINYTITAN_TELEMETRY_RECORDS`, `TINYTITAN_UI_DIR`, `TINYTITAN_PORT`, `TINYTITAN_SERVER_LOG`, `TINYTITAN_PYTHON`, `TINYTITAN_THINKING_MODE`, `TINYTITAN_REASONING_EFFORT` -> `STOWAWAY_*` | **Hazard:** `RunRecord.swift:36` filters `environment.filter { $0.key.hasPrefix("TINYTITAN_") }` — MUST update to `hasPrefix("STOWAWAY_")`! |
| **`TEMPO` mode & overhaul tuning vars** | 7 (+2 shell locals) | `TINYTITAN_HOTROD` -> `STOWAWAY_TEMPO`, `TINYTITAN_HOTROD_BUDGET` -> `STOWAWAY_TEMPO_BUDGET`, `TINYTITAN_HOTROD_MIN_RANK` -> `STOWAWAY_TEMPO_MIN_RANK`, `TINYTITAN_HOTROD_KNAPSACK` -> `STOWAWAY_TEMPO_KNAPSACK`, `TINYTITAN_HOTROD_BYTE_SCALE` -> `STOWAWAY_TEMPO_BYTE_SCALE`, `TINYTITAN_HOTROD_GEMMA_SCALE` -> `STOWAWAY_TEMPO_GEMMA_SCALE`, `TINYTITAN_HOTROD_SIGMOID_BIAS` -> `STOWAWAY_TEMPO_SIGMOID_BIAS` (plus launcher locals `HOTROD_BUDGET`, `HOTROD_MIN_RANK`) | Related overhaul levers (`TINYTITAN_GHOST_LFU`, `TINYTITAN_LFU_DECAY`, `TINYTITAN_PREFILL_SEED`, `TINYTITAN_DECOUPLE_PREFETCH`, `TINYTITAN_PREFETCH_GATE`, `TINYTITAN_L0_PREFETCH`, `TINYTITAN_REGRET_PROMOTE`) only rename prefix `TINYTITAN_` -> `STOWAWAY_`. |
| **Agent memory & side-engine vars** | 21 | `TINYTITAN_MEMORY`, `TINYTITAN_MEMORY_*`, `TINYTITAN_WORKSPACE_DIR`, `TINYTITAN_SIDE_ENGINE` -> `STOWAWAY_*` | Also `MemoryConfiguration.swift:179` default `namespace: String = "tinytitan"` -> `"stowaway"` (warn if user has existing `~/.tinytitan/memory` project files keyed under `tinytitan`!). |
| **Watchdogs, prompt cache, warm-start, elastic slots** | 12 | `TINYTITAN_WATCHDOGS`, `TINYTITAN_WATCHDOG_*`, `TINYTITAN_WARM_START`, `TINYTITAN_ELASTIC_SLOTS`, `TINYTITAN_LAYER_SLOTS`, `TINYTITAN_EXPERT_CACHE_SLOTS`, `TINYTITAN_STRIP_CLI_PROMPT`, `TINYTITAN_STRIP_TAGS`, `TINYTITAN_CONCISE_MODE`, `TINYTITAN_SYSTEM_CHECKPOINT`, `TINYTITAN_EDIT_CHECKPOINT`, `TINYTITAN_NO_PIN` -> `STOWAWAY_*` | Note: `NamedSlotLayout.swift:128` error string cites `TINYTITAN_ELASTIC_SLOTS=1`. |
| **Runtime kernel / prefill / ANE / DFlash / MTP / diagnostic vars** | ~125 | `TINYTITAN_PREFILL_ANE`, `TINYTITAN_KERNEL_STATS`, `TINYTITAN_RUNNER_STATS`, `TINYTITAN_ROUTE_TRACE`, `TINYTITAN_DFLASH*`, `TINYTITAN_INKLING_*`, `TINYTITAN_QSA_*`, `TINYTITAN_HC_*`, `TINYTITAN_GDN_*`, `TINYTITAN_MTP_*`, `TINYTITAN_BENCH_*`, `TINYTITAN_ACT_DUMP*`, etc. -> `STOWAWAY_*` | Purely `TINYTITAN_` -> `STOWAWAY_` mechanical rename in Swift + tests + tools. |
| **Inherited `TURBO_FIELDFARE_*` vars** | 2 | `TURBO_FIELDFARE_PHASES` (`RealForwardRunner+Prefill.swift:473`, `TinyTitanCLI/Run.swift:328`, `AGENTS.md`) -> `STOWAWAY_PREFILL_PHASES`; `TURBO_FIELDFARE_TOKENIZER_DIR` (`Tokenizer.swift:286`) -> `STOWAWAY_TOKENIZER_DIR` | Cleanly retires the last pre-TinyTitan upstream env vars. |
| **Internal shell / tool / test / benchmark vars** | 101 | `TINYTITAN_CAT_*`, `TINYTITAN_CLIENTS`, `TINYTITAN_DEFAULT_PORT`, `TINYTITAN_MERGE_*`, `TINYTITAN_FREE_KB_OVERRIDE`, `TINYTITAN_LAUNCHER_*`, `TINYTITAN_MEMVAL_*`, `TINYTITAN_TEST_*`, `TINYTITAN_TEST_JOBS`, etc. -> `STOWAWAY_*` | Keep `STOWAWAY_COMMAND` and `STOWAWAY_URL` as-is (already Stowaway). |
| **C preprocessor macros (in `TinyTitanKernelsC`)** | 6 | `TINYTITAN_{EXPERT_IO_H,KERNELS_H,IO_MAX_THREADS,GROUP_SIZE,MAX_GROUPS,MAX_GROUPS_8}` -> `STOWAWAY_*` | Handled in Phase 2. |
| **Docs/studies-only retired vars** | 5 | `TINYTITAN_ADMISSION_BYPASS`, `TINYTITAN_INKLING_PASS_GEMV_CHECK`, `TINYTITAN_INKLING_PASS_PIECES`, `TINYTITAN_INKLING_TAP_VISITS`, `TINYTITAN_TIER2_POLICY` | Only in historical `docs/studies/` — leave as historical record (Bucket F). |

> **Deprecation-alias policy for Env Vars:** Clean break (`STOWAWAY_*` only) is strongly recommended to eliminate silent fallback hazards (where a forgotten `TINYTITAN_*` in `~/.zshrc` silently overrides or shadows a `STOWAWAY_*` setting). If desired during the Phase 3–4 transition, `tools/server_launcher.sh` can emit a loud stderr warning whenever any `TINYTITAN_*` variable is detected in the environment without honoring it.

#### C.3 HTTP Headers, REST API, `/metrics`, `/v1/telemetry` SSE & Export Build

| Endpoint / Surface | Current Key / Value | Target Key / Value | Notes |
| --- | --- | --- | --- |
| Request headers (`HTTPServer.swift:250,265`) | `X-TinyTitan-Workspace`, `X-TinyTitan-Client` | `X-Stowaway-Workspace`, `X-Stowaway-Client` | Clean break. |
| `GET /v1/models` (`HTTPServerHandler+Routes.swift`) | `owned_by: "tinytitan"` | `owned_by: "stowaway"` | Clean break. |
| `POST /v1/responses/compact` (`HTTPServerHandler+Compact.swift:71`) | `created_by: "tinytitan"` | `created_by: "stowaway"` | Clean break. |
| `GET /metrics` (`ServerMetrics.swift`) | `"object": "stowaway.metrics"`, `"server.name": "Stowaway"`, `"experts.stand_ins"`, `"server.upstream_base": "TinyTitan 5.10"` | Already Stowaway except `server.upstream_base` (decide keep vs remove). | Note: `/metrics` does **not** use `hotrod_standins`; it uses `stand_ins`. |
| Chat Completions `timings` (`GenerationTimings.swift:287`) | `"expert_stand_ins"` | Already neutral; keep unchanged. | Clean. |
| `GET /v1/telemetry` SSE (`TelemetryEvents.swift`) | `init.config.hotrod_budget`, `tick.layers.hotrod_standins` | `init.config.tempo_budget`, `tick.layers.tempo_standins` | Updated atomically with `ui/src/telemetry.ts` in Phase 3 (bump `schema_version` 2 -> 3 optional; since app and server ship from same checkout, coordinated rename suffices). |
| `StowawayApp` `/history/requests` (`HistoryTool.swift`) | `?hotrod_budget=` | `?tempo_budget=` | Coordinated with `stowaway_history.py` and `ui/src/history.ts`. |
| Export Build (`ui/src/exportBuild.ts`, `FitLayoutModal.tsx`) | CLI `--hotrod`, `--hotrod-budget`, `--hotrod-min-rank` inside CLI/YAML/JSON snippets; `~/.tinytitan/slot-layouts/` | `--tempo`, `--tempo-budget`, `--tempo-min-rank`; `~/.stowaway/slot-layouts/` | Provider prefix is already `stowaway-<profileName>`. |
| Server startup ready banner (`TinyTitanServer/Command/main.swift:309,311`) | `Stowaway 1.0 (TinyTitan 5.10) ready at http://127.0.0.1:<port>...` | `Stowaway 1.0 ready at http://127.0.0.1:<port>...` (if dropping `upstreamBase` — see Decision 3!) | **Hazard:** `tools/backfill_telemetry.py:60` parses `READY = re.compile(r"^Stowaway (\S+) \(TinyTitan (\S+)\) ready at ...")` — update regex to make `\(TinyTitan \S+\) ` optional so both old and new logs parse! |
| Server error message (`HTTPServerHandler+Plumbing.swift:106`) | `"generation failed; see TinyTitanServer stderr"` | `"generation failed; see StowawayServer stderr"` | Clean break. |

---

### Bucket D — Telemetry & SQLite Persistence (`.stats.sqlite` & JSONL)

#### D.1 Affected JSONL Channels (`~/.tinytitan/telemetry` -> `~/.stowaway/telemetry`)

| Channel | Current JSONL Key(s) | Target JSONL Key(s) | Writer(s) |
| --- | --- | --- | --- |
| **`run`** | `hotrod`, `hotrod_budget`, `hotrod_min_rank`, `hotrod_knapsack`, `hotrod_regret_promote`, `hotrod_ghost_lfu`, `hotrod_prefill_seed`, `hotrod_prefetch_gate_threshold`, `hotrod_byte_scale` | `tempo`, `tempo_budget`, `tempo_min_rank`, `tempo_knapsack`, `tempo_regret_promote`, `tempo_ghost_lfu`, `tempo_prefill_seed`, `tempo_prefetch_gate_threshold`, `tempo_byte_scale` | `RunRecord.swift`, `tools/backfill_telemetry.py` |
| **`run`** | `env` map (filtered by `hasPrefix("TINYTITAN_")`) | `env` map (filtered by `hasPrefix("STOWAWAY_")`) | `RunRecord.swift:36`, `backfill_telemetry.py:147` |
| **`run`** | `upstream_base` (`"TinyTitan 5.10"`) | Remove per Decision 3 (update `RunRecord.swift`, `docs/reference/telemetry-records.md`, and `tools/backfill_telemetry.py`) | `RunRecord.swift:117` |
| **`request`** | `experts.hotrod_standins`, `layers.hotrod_standins` | `experts.tempo_standins`, `layers.tempo_standins` | `RequestRecord.swift:179,204` |
| **`request`** | `experts.standin_rate` | *(Already neutral — keep `standin_rate`)* | `RequestRecord.swift:183` |
| **`sample`** | *(None — zero `tinytitan` or `hotrod` keys)* | *(Unchanged)* | `SampleLog.swift` |

#### D.2 Affected SQLite Tables, Views & Columns (`tools/stowaway_stats.py`)

Current `CACHE_VERSION = 3` (stored in `PRAGMA user_version`). Every affected table/view:

- **`runs_read` / `runs` view (9 columns):**
  `hotrod`, `hotrod_budget`, `hotrod_min_rank`, `hotrod_knapsack`, `hotrod_regret_promote`, `hotrod_ghost_lfu`, `hotrod_prefill_seed`, `hotrod_prefetch_gate_threshold`, `hotrod_byte_scale`
  -> `tempo`, `tempo_budget`, `tempo_min_rank`, `tempo_knapsack`, `tempo_regret_promote`, `tempo_ghost_lfu`, `tempo_prefill_seed`, `tempo_prefetch_gate_threshold`, `tempo_byte_scale`.
- **`requests_read` / `requests` view (1 column):**
  `hotrod_standins` -> `tempo_standins`. *(Note: `standin_rate` is already neutral and stays unchanged.)*
- **`layers_read` / `layers` view (1 column):**
  `hotrod_standins` -> `tempo_standins`.
- **`samples_read` / `samples` view (0 columns):** Unchanged.
- **Query / JSON output consumers to update in lockstep:**
  - `tools/stowaway_stats.py`: `DEFAULT_DIR`, `CACHE_VERSION`, `RUNS`, `REQUESTS`, `LAYERS`, `SCHEMA`, `compare()`, `regressions()`, `hotrod_summary()` -> `tempo_summary()`, CLI subcommand `hotrod-summary` -> `tempo-summary`, `os.environ.get("STOWAWAY_TELEMETRY_RECORDS")`.
  - `tools/stowaway_history.py`: `LISTED`, `filter_where()`, `filtered_summary()`, `requests_page()`, `request_detail()`, `setups()`, `trends()`, `compare()`, `explore()`, `layout_fit()`, `run_replay()`, CLI `--tempo_budget`, `os.environ.get("STOWAWAY_TELEMETRY_RECORDS")`.
  - `tools/backfill_telemetry.py`: `DEFAULT_OUT`, `RAM_TARGET`, `READY`, `RUN_FIELDS`, flag parsing (accept BOTH `--tempo*` and legacy `--hotrod*` when reading historical logs, emit new `tempo*` keys!).
  - `docs/reference/telemetry-records.md`: **must update in the same commit as `RunRecord.swift` / `RequestRecord.swift`** or `tests/tools/test_docs_match_code.py` fails immediately!

#### D.3 Recommended Migration Strategy for Existing `.stats.sqlite` and JSONL History

**Recommended: Bump `CACHE_VERSION = 4` + Dual-Key JSONL Read Compatibility (zero data loss, zero mutation of historical JSONL files)**

1. **`.stats.sqlite` auto-rebuilds automatically:** `stowaway_stats.py:391` (`update_cache`) already checks `if cached_version(path) not in (None, 0, CACHE_VERSION): os.unlink(path)` and cleanly recreates the cache from `*.jsonl`. Bumping `CACHE_VERSION` from `3` to `4` guarantees every existing `.stats.sqlite` is seamlessly rebuilt with the new column names on first open—no manual `rm` needed.
2. **Dual-key read fallback in `stowaway_stats.py` (`field()` and `layer_rows()`):**
   - Allow `RUNS`, `REQUESTS`, and `LAYERS` mappings to specify a `(new_path, legacy_path)` fallback tuple (e.g., `("tempo_budget", "hotrod_budget")`, `("experts.tempo_standins", "experts.hotrod_standins")`).
   - When ingesting append-only historical `server*.jsonl` / `backfill.jsonl` written before the rename, `stowaway_stats.py` reads the legacy `hotrod*` JSON keys into the new `tempo*` SQLite columns.
   - New records written by `StowawayServer` emit **only** the new `tempo*` keys.
   - Result: Months of historical telemetry in `Stowaway.app` (Trends, Compare, Explore, Requests, Engine Bay Replay) remain 100% intact with zero destructive JSONL editing, while SQLite, Python APIs, and the UI speak exclusively the new schema.
3. **Alternative (Clean Break / One-Shot JSONL Migration):** Rewrite existing `*.jsonl` keys in place via a migration script and omit dual-key reader support. Cleaner long-term code in `stowaway_stats.py` (~10 lines simpler), at the cost of mutating historical logs and breaking if an unmigrated backup log is dropped in later. *(See Decision 2.)*

---

### Bucket E — External / Downstream Callers Checklist (At Phase 4 Cutover)

Everything living **outside** this repository that must be updated during cutover:

1. **State directory migration (`~/.tinytitan` -> `~/.stowaway`) — CRITICAL `verified-install.json` HAZARD:**
   - **Why symlink-then-`mv` needs a verification pass:** Every installed model's `verified-install.json` binds `modelDirectoryPath` to its exact `standardizedFileURL.path` (`VerifiedInstallReceipt.swift:182`). `standardizedFileURL` does **not** resolve symlinks.
     - During **Phase 3 testing** (while `~/.tinytitan` is untouched): pass `--models-dir ~/.tinytitan/models` (or `STOWAWAY_MODELS_DIR=~/.tinytitan/models`) directly rather than accessing models through a `~/.stowaway/models -> ~/.tinytitan/models` symlink, OR the receipt check will fail with `trusted receipt invalid: model directory mismatch`!
     - At **Phase 4 cutover**:
       1. Stop any running server and `Stowaway.app`.
       2. `mv ~/.tinytitan ~/.stowaway`
       3. Optionally create a temporary compatibility symlink `ln -s ~/.stowaway ~/.tinytitan` only if external tools still reference `~/.tinytitan` (remember: models opened via the symlink path will fail receipt verification; open them via `~/.stowaway/models`).
       4. **Re-issue receipts in place** for every model in `~/.stowaway/models/` (re-hashes on disk, no re-download):
          ```bash
          for d in ~/.stowaway/models/*/; do
            [ -f "$d/manifest.json" ] && ~/.stowaway/bin/StowawayRepack --verify-install --input-gturbo "${d%/}"
          done
          ```
       5. Models on an **external drive** keep their existing mount path, so their receipts stay valid **unless** you also rename `/Volumes/<Drive>/tinytitan/models` -> `/Volumes/<Drive>/stowaway/models` (if renamed, re-run `--verify-install` on them too).
       6. Record the migration in `~/.stowaway/model-log.jsonl`: `tools/model_manager.sh log note "Migrated ~/.tinytitan to ~/.stowaway"`.
2. **Installed binaries & wrappers (`~/.local/bin/` & `~/.stowaway/bin/`):**
   - Run `tools/install_optimized.sh` from the new checkout to populate `~/.stowaway/bin/{StowawayServer,StowawayCLI,StowawayRepack,StowawayBench,Stowaway_Stowaway.bundle,Stowaway.app}` and regenerate `~/.local/bin/{stowaway,stowaway-stats,stowaway-layouts,stowaway-app}`.
   - Remove stale `TinyTitan*` binaries and `TinyTitan_TinyTitan.bundle` from `~/.stowaway/bin/` after `mv`.
   - Update any personal/untracked wrapper commands in `~/.local/bin/` or `~/bin/` (e.g., `stowaway-dev`, `StowawayAdd`, `StowawayModels`, etc.) and personal `AGENTS.local.md` (which lives outside git).
3. **Shell startup files (`~/.zshrc`, `~/.zprofile`, `~/.bashrc`):**
   - Update any exported `TINYTITAN_*` env vars (`TINYTITAN_MODELS_DIR`, `TINYTITAN_MODEL_LOCATIONS`, `TINYTITAN_BIN_DIR`, `TINYTITAN_PYTHON`, `TINYTITAN_PORT`, `TINYTITAN_HOTROD*`, etc.) to `STOWAWAY_*`.
   - Update any hardcoded `~/.tinytitan/...` aliases, functions, or `PATH` entries.
4. **External coding-agent & client configs:**
   - **Arc `models.yml`** (and any Export Build YAML/JSON configs): update `stowaway --hotrod*` commands to `--tempo*`, and any `TINYTITAN_*` env prefixes.
   - **Codex:** `~/.codex-tinytitan/config.toml` -> `~/.codex-stowaway/config.toml` (`model_provider = "stowaway"`, `[model_providers.stowaway]`), plus `CODEX_HOME_TinyTitan` -> `CODEX_HOME_STOWAWAY`.
   - **Qwen Code:** `~/.qwen-tinytitan/settings.json` -> `~/.qwen-stowaway/settings.json`, plus `QWEN_HOME_TinyTitan` -> `QWEN_HOME_STOWAWAY`.
   - **OpenCode:** `~/.config/opencode/opencode.jsonc` — migrate `provider.tinytitan` -> `provider.stowaway` (remove old `tinytitan` entry).
   - **Zed:** `~/.config/zed/settings.json` — migrate `language_models.openai_compatible.tinytitan` -> `stowaway` (remove old `tinytitan` entry).
   - **Claude Code:** update any shell wrappers exporting `ANTHROPIC_API_KEY=tinytitan` or referencing `TINYTITAN_*`.
   - **Any HTTP client sending `X-TinyTitan-Workspace` / `X-TinyTitan-Client`:** switch to `X-Stowaway-Workspace` / `X-Stowaway-Client`.
5. **macOS Dock / Spotlight / Login Items / Automations:**
   - Re-pin `Stowaway.app` from `~/.stowaway/bin/Stowaway.app` (replacing the old `~/.tinytitan/bin/Stowaway.app` reference).
6. **Persistent Agent Memory (`~/.stowaway/memory/`):**
   - If you have active project memory files under `~/.tinytitan/memory/tinytitan/...`, note that changing the default namespace in `MemoryConfiguration.swift:179` from `"tinytitan"` to `"stowaway"` moves lookup to `~/.stowaway/memory/stowaway/...` — rename that subdirectory alongside `mv ~/.tinytitan ~/.stowaway`!

---

### Bucket F — Explicit Do-Not-Touch List

| Item | Reason It Must Stay Untouched |
| --- | --- |
| [`LICENSE`](../LICENSE) | Verbatim Apache License 2.0 text. |
| [`NOTICE`](../NOTICE) | Apache License 2.0 §4(d) legally mandates preserving the attribution notices for **TinyTitan** (André Borchert) and **turbo-fieldfare**. |
| [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md) | Third-party dependency & origin attribution notice. |
| **Git history & tags** | Never rewrite history; tags `upstream-5.10` / `pre-cleanup-2026-12-13` (if present in archived repo) remain untouched. |
| **Origins attribution in [`README.md`](../README.md)** | Keep a concise "Origins / Credits" note crediting TinyTitan 5.10 (André Borchert) and turbo-fieldfare (remove the outdated sentence saying binaries/env/folders keep TinyTitan names). |
| **Frozen golden prompts & baselines** | `benchmark/golden/prompts/long-document.txt` (explicitly mentions TinyTitan & `TINYTITAN_*` env vars!), `benchmark/golden/Mac16,12/*`, `benchmark/golden/Mac15,3/*`, `benchmark/quality/corpus/held-out-prose.txt`, `tools/testdata/speed-check/document.txt`. Editing any prompt invalidates byte-identical golden verification (`FROZEN` in `tools/check_docs.py`). |
| **On-disk model weight container format (`GTurbo` / `GGUF`)** | `GTurboFormatV1.magic` (`"GTURBO"`), `DFlashManifestV1.magic` (`"GTURBO-DFLASH"`), `.gturbo` layout filenames (`manifest.json`, `packed_experts/layout.json`, `verified-install.json`), `--input-gturbo` flag, `VerifiedInstallReceipt` Codable JSON field names, and `GGUF` constants. Changing these would break every installed model on disk and require full multi-hundred-GB reconversions. |
| **Resumable-download fingerprint domains** *(decision note)* | `"TinyTitan.RemoteInstallPlan.v1"` (`RangeCopyPlanner.swift:293`) and `"TinyTitan.RemoteRangeDestination.v1"` (`SourceByteProvider.swift:237`). Note: these only govern in-progress `.partial` remote download resumes (not completed installs!). Default: leave untouched per existing repo invariant (and unit tests that pin exact hex digests), OR change deliberately in Phase 2 with updated test digests if you want literal zero-occurrence across `sources/`. *(See Decision 4.)* |
| **Historical study benchmarks (`docs/studies/*.md`)** | Factual historical comparisons against TinyTitan 5.10 and retired experiment logs (`TINYTITAN_ADMISSION_BYPASS`, etc.) stay historically accurate; only live broken file paths flagged by `tools/check_docs.py` are updated. |
| **Third-party model / paper terms** | `TurboQuant` (`docs/studies/inkling-turboquant.md`), `DFlash` / `DFlash2`, `GGUF`, `Qwen4`, `Ornith`, `Inkling`, `Gemma 4`, `LFM2.5`, `llama.cpp`, `macmon`. |

---

## 4. `HotRod` Semantic Summary & Naming Candidates

### 4.1 Exact Surface Area Controlled by `HotRod` Today

`HotRod` is Stowaway's **opt-in, bounded-regret approximate MoE routing mode for decode** (never used during prefill):

1. **Core substitution rule (`HotRodPlan.swift`):**
   - For any decode router pick at rank `>= minRank` (default `1`, keeping top-ranked rank-0 expert exact) that misses the layer's RAM cache (and is not a completed speculative prefetch), select the highest-scoring available resident/prefetched expert not already picked in that layer.
   - Substitute if `routingWeight(rank) * gapScale * max(0, costScore(orig) - costScore(standIn)) <= effectiveBudget`.
   - **Router-family scoring:** Softmax routers (Qwen4, Gemma 4, Qwen 3.6, Ornith) score by raw logit (`gapScale = 1.0`). Sigmoid + selection-bias routers (Inkling 2 Mini) score by `sigmoid(logit) + selection_bias` with `gapScale = 4.0` (`STOWAWAY_TEMPO_SIGMOID_BIAS`). Gemma 4 rescales stand-in weights by `per_expert_scale[standIn] / per_expert_scale[orig]` (`STOWAWAY_TEMPO_GEMMA_SCALE`).
2. **Layer-level two-regime marginal-time planner (`HotRodPlan.applyStandInsKnapsack`, `STOWAWAY_TEMPO_KNAPSACK`):**
   - **Zero-miss cliff (`m -> 0`):** If substituting every miss avoids waking the SSD at all, ranks `>= 2` loosen up to `1.35×` budget (rank `1` stays clamped at `1.0×`), subject to a `2.5×` cumulative layer regret cap.
   - **Sunk-cost tightening (`m >= 1`):** Once at least one SSD read is unavoidable, remaining misses tighten to `0.50×` budget to piggyback on the disk batch.
   - **Per-layer byte scaling (`STOWAWAY_TEMPO_BYTE_SCALE`):** Scales each layer's budget by `stride[L] / meanStride` clamped to `[0.75, 1.35]`.
3. **Unpoisoned Ghost-LFU & anti-starvation regret promotion (`HotRodTuning.swift`, `PreadExpertStreamer.swift`, `RealForwardRunner+Decode.swift`):**
   - Rank-weighted Ghost-LFU (`[30, 20, 14, 10, 8, 7, 6, 5]`, fallback `4`; halved every 256 steps) tracks **true pre-substitution router picks** so stand-ins cannot poison cache residency.
   - Per-expert decayed `ghostRegret` (`*= 0.985`) triggers piggyback promotion (`1.5×` budget when `m >= 1`) or hard demand promotion (`4.0×` budget) to prevent eternal starvation.
4. **GPU-side fast path (`Metal/MoE/moe.metal` + `MoE.swift`):**
   - Inkling 2 Mini runs the zero-miss cliff stand-in planner directly on GPU (`hotrod_enabled`), eliminating the GPU->CPU->GPU sync bubble when all picks resolve to resident slots.
5. **Family default budgets (`RealForwardRunner.defaultHotRodBudget`):**
   - Qwen4 35B-A3B: `0.02`; Gemma 4 26B-A4B: `0.04`; Inkling 2 Mini: `1.0` (NVFP4/mixed) / `0.25` (4-bit); others: unbounded (`1e30`).
6. **Telemetry, CLI & UI surface:**
   - 3 CLI flags (`--hotrod`, `--hotrod-budget`, `--hotrod-min-rank`), 7 env vars, 9 `runs` columns, 2 `standins` counters (`requests` + `layers`), 2 SSE fields (`hotrod_budget`, `hotrod_standins`), 1 `stowaway-stats` subcommand (`hotrod-summary`), Export Build presets (`daily` 0.02, `fast` 0.03, `precise` off), and 3D Engine Bay bypass/volute subsystem + 37 `ui/src/` files.

### 4.2 Five Concrete, Zero-Collision Naming Candidates

All five candidates below were verified against every tracked file in `sources/`, `tools/`, and `ui/src/` (**0 substring hits** across all Swift types, Metal shaders, CLI flags, SQLite columns, and UI TypeScript symbols):

| Candidate | Style / Vibe | CLI Flags | Env Vars | Telemetry / SQLite | Swift / TS Stems | UI Label & Badge | Collisions / Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **1. `slipstream`** *(Recommended)* | Nautical / aero drafting — riding the wake of resident experts instead of breaking out to SSD | `--slipstream`<br>`--slipstream-budget`<br>`--slipstream-min-rank` | `STOWAWAY_SLIPSTREAM`<br>`STOWAWAY_SLIPSTREAM_BUDGET`<br>`STOWAWAY_SLIPSTREAM_MIN_RANK` | `slipstream`<br>`slipstream_budget`<br>`slipstream_min_rank`<br>`slipstream_standins` | `SlipstreamPlan`<br>`SlipstreamTuning`<br>`slipstreamBudget` | **Slipstream**<br>`Slipstream 0.02` | **0 repo hits.** Pairs naturally with *Stowaway* and *Engine Bay* airflow/volute visual; semantically accurate ("drafting behind cached experts"). |
| **2. `glide`** | Ultra-terse, smooth speed (5 letters — shorter than `hotrod`) | `--glide`<br>`--glide-budget`<br>`--glide-min-rank` | `STOWAWAY_GLIDE`<br>`STOWAWAY_GLIDE_BUDGET`<br>`STOWAWAY_GLIDE_MIN_RANK` | `glide`<br>`glide_budget`<br>`glide_min_rank`<br>`glide_standins` | `GlidePlan`<br>`GlideTuning`<br>`glideBudget` | **Glide**<br>`Glide 0.02` | **0 repo hits.** Shortest and cleanest to type in CLI commands, badges, and SQL queries (`glide_budget`). |
| **3. `overdrive`** | Mechanical / automotive — direct heir to HotRod for the 3D Engine Bay | `--overdrive`<br>`--overdrive-budget`<br>`--overdrive-min-rank` | `STOWAWAY_OVERDRIVE`<br>`STOWAWAY_OVERDRIVE_BUDGET`<br>`STOWAWAY_OVERDRIVE_MIN_RANK` | `overdrive`<br>`overdrive_budget`<br>`overdrive_min_rank`<br>`overdrive_standins` | `OverdrivePlan`<br>`OverdriveTuning`<br>`overdriveBudget` | **Overdrive**<br>`Overdrive 0.02` | **0 repo hits.** Preserves the 3D Engine Bay's mechanical gauge/manifold aesthetic cleanly, though slightly more "speed boost" than "approximate routing". |
| **4. `soft-route`** | Literal / engineering-first — zero metaphor, immediately clear to ML engineers | `--soft-route`<br>`--soft-route-budget`<br>`--soft-route-min-rank` | `STOWAWAY_SOFT_ROUTE`<br>`STOWAWAY_SOFT_ROUTE_BUDGET`<br>`STOWAWAY_SOFT_ROUTE_MIN_RANK` | `soft_route`<br>`soft_route_budget`<br>`soft_route_min_rank`<br>`soft_route_standins` | `SoftRoutePlan`<br>`SoftRouteTuning`<br>`softRouteBudget` | **Soft Route**<br>`Soft Route 0.02` | **0 repo hits.** Highest technical clarity ("soft vs. exact routing"), slightly longer flags due to hyphenation (`--soft-route-min-rank`). |
| **5. `tailwind`** | Nautical / travel companion to *Stowaway* | `--tailwind`<br>`--tailwind-budget`<br>`--tailwind-min-rank` | `STOWAWAY_TAILWIND`<br>`STOWAWAY_TAILWIND_BUDGET`<br>`STOWAWAY_TAILWIND_MIN_RANK` | `tailwind`<br>`tailwind_budget`<br>`tailwind_min_rank`<br>`tailwind_standins` | `TailwindPlan`<br>`TailwindTuning`<br>`tailwindBudget` | **Tailwind**<br>`Tailwind 0.02` | **0 repo hits** (`ui/` uses plain CSS, not Tailwind CSS). *Caveat:* external web developers may momentarily associate the word with Tailwind CSS. |

#### Tempting Names Audited & Explicitly Ruled Out (Collisions Found)
- **`bypass`** — **103 substring hits** (`hotrod_bypass`, `bypassPct`, `lm-bypass`, `admission-bypass`, `BYPASS MANIFOLD`); would create awkward `bypass_bypass` in Engine Bay.
- **`standin` / `stand-in`** — **369 hits** (`standin_rate`, `hotrod_standins`, `stand_ins`, `expert_stand_ins`); would create redundant `standin_standins`.
- **`turbo`** — collides with `GTurbo` (`GTurboFormatV1`, `--input-gturbo`), `TurboQuant`, and `TurboFieldfare`.
- **`draft`** — collides with `--drafter`, `DFlashDraft`, `DFlashDrafter`.
- **`shadow`** — collides with `DFlashShadow`.
- **`surrogate`** — minor overlap with UTF-16 JSON surrogate pair terminology in `LFMToolCallParser.swift` and `stowaway_stats.py`.

---

## 5. Commit-Gated Blueprint for Phases 2–4

Every phase lands as focused, reviewable commits on `refactor/stowaway-identity` inside `/Users/sbeach/documents/Stowaway-rename`. Do not start the next phase until every exit gate of the current phase is green.

### Phase 2 — SwiftPM Targets, Modules, Metal/Swift/App/UI Internals

**Goal:** Eliminate `TinyTitan*` and `HotRod*` from the internal architecture (package graph, directories, modules, C kernels, Metal shader struct, Swift symbols, App internals, and UI internal code/labels) **while keeping external CLI flags, env var names, `~/.tinytitan` paths, and JSONL/SQLite/SSE wire keys temporarily unchanged** so Phase 2 is purely a behavior-preserving structural refactor.

- **Commit 2.1 — SwiftPM Package, Directories, C Kernels & Module Imports:**
  - Rename `Package.swift` package/products/targets (`TinyTitan*` -> `Stowaway*`, `tinytitan-memory` -> `stowaway-memory`).
  - `git mv` all 10 `sources/TinyTitan*` and 4 `tests/TinyTitan*` directories + `TinyTitanBench.swift` -> `StowawayBench.swift` + `sources/StowawayKernelsC/include/tinytitan_*.h` -> `stowaway_*.h`.
  - Rename C symbols/macros in `sources/StowawayKernelsC/` and update Swift callers (`ParallelExpertReader`, `CPUTensorOps`, `CPUExpertFFN`, `Int8AffineGEMV`).
  - Rename `TinyTitanFormatError` -> `StowawayFormatError`, `TinyTitanHTTPServer` -> `StowawayHTTPServer`, `TinyTitanBench` -> `StowawayBench`, DispatchQueue labels, and `tt_call` -> `stowaway_call`.
  - Update build/test script paths that reference renamed source paths or executable names needed for Phase 2 gates: `tools/build_app.sh` (`ServerVersion.swift` path), `tools/golden-baseline.sh` (binary names `StowawayCLI`/`StowawayServer`), `tests/tools/test_docs_match_code.py` (`sources/StowawayServer/...` paths), `.github/workflows/ci.yml`.
- **Commit 2.2 — Internal `Tempo` Symbols & Metal Shader Struct:**
  - `git mv` `HotRodPlan.swift` -> `TempoPlan.swift`, `HotRodTuning.swift` -> `TempoTuning.swift`, and the 3 `HotRod*Tests.swift` files.
  - Rename all Swift `HotRod*` / `hotrod*` internal types, properties, methods, and `MoE.swift` / `Metal/MoE/moe.metal` struct field (`hotrod_enabled` -> `tempo_enabled`), keeping `CodingKeys`, CLI flags, and env var strings intact until Phase 3.
- **Commit 2.3 — Internal `ui/src/` Symbols & Labels (Pre-Wire Rename):**
  - Rename internal TS types/variables/components (`HotRodSetting` -> `TempoSetting`, `hotrodGroup`, UI display copy/badges) while keeping wire keys (`hotrod_budget`, `hotrod_standins`) matching the server until Phase 3, OR defer all `ui/src/` changes to Phase 3 Commit 3.3 so `ui/dist` is rebuilt once cleanly. *(Recommended: update `ui/src/` once atomically with wire/telemetry keys in Phase 3 Commit 3.3 to avoid double-churning `ui/dist`!)*

**Mandatory Phase 2 Exit Gates:**
1. Release build compiles with **0 compiler warnings** (`swift build -c release` + warning grep from CI).
2. Full serial Swift test suite passes across all 6 test targets (`swift test --no-parallel -Xswiftc -plugin-path ...`).
3. `tools/lint.sh force-cast`, `func-length`, `sendable`, `arch-path`, `shell` pass (note `docs` gate will finish in Phase 4 once doc paths update, or update source-path comments in Phase 2 so `tools/lint.sh docs` stays green throughout!).
4. **All available golden checks pass byte-identically:**
   - `/bin/bash tools/golden-baseline.sh --check qwen4-4`
   - `/bin/bash tools/golden-baseline.sh --check gemma4-4`
   - `/bin/bash tools/golden-baseline.sh --check inkling-nvfp4`
   - Plus `ornith-4` / `qwen36-4` if installed (point `TINYTITAN_MODELS_DIR` at external drive as needed).
   - `/bin/bash tools/golden-baseline.sh --server qwen4-4`

---

### Phase 3 — CLI Flags, Env Vars, `~/.stowaway` Paths, Telemetry/SQLite, Installers & UI Wire Cutover

**Goal:** Switch the entire external surface (CLI, env vars, HTTP/SSE, `/metrics`, JSONL/SQLite, `~/.stowaway` default paths, launchers/installers, and `ui/src/` + `ui/dist/`) atomically.

- **Commit 3.1 — CLI Flags, Env Vars, HTTP Headers, Default `~/.stowaway` Paths & Server Telemetry Writers:**
  - Rename CLI flags (`--hotrod*` -> `--tempo*`) in `ServerArguments.swift`, `Args.swift`, and `Run.swift`.
  - Rename all `TINYTITAN_*` and `TURBO_FIELDFARE_*` env vars to `STOWAWAY_*` (including `STOWAWAY_TEMPO*` and `RunRecord.swift` env filter `hasPrefix("STOWAWAY_")`).
  - Rename default paths `~/.tinytitan/*` -> `~/.stowaway/*` in `ServerArguments.swift`, `ServerVision.swift`, `NamedSlotLayout.swift`, `MemoryConfiguration.swift` (plus default namespace `"stowaway"`), `SampleLog.swift`, `DashboardFiles.swift`.
  - Rename HTTP headers (`X-Stowaway-Workspace`, `X-Stowaway-Client`), `owned_by`/`created_by` (`"stowaway"`), `TelemetryEvents.swift` SSE keys (`tempo_budget`, `tempo_standins`), and `RunRecord.swift`/`RequestRecord.swift` JSONL keys (`tempo*`).
  - Update `StowawayApp/Core/HistoryTool.swift` (`tempo_budget`).
  - Update all Swift unit tests to match.
- **Commit 3.2 — Telemetry SQLite v4 Migration, Python Tools & Shell Scripts:**
  - `tools/stowaway_stats.py`: `DEFAULT_DIR = "~/.stowaway/telemetry"`, bump `CACHE_VERSION = 4`, rename SQLite columns/views/schema/subcommand (`tempo-summary`), add dual-key JSONL read fallback (per Decision 2), read `STOWAWAY_TELEMETRY_RECORDS`.
  - `tools/stowaway_history.py`, `tools/backfill_telemetry.py`, `tools/slot_layout_tool.py`: rename all `hotrod*` / `tinytitan*` keys, paths, env vars, and flags (keep legacy log-line parsing in `backfill_telemetry.py`).
  - `git mv tools/tinytitan_models.sh tools/stowaway_models.sh` and `git mv benchmark/quality/tinytitan_quant_fidelity.py benchmark/quality/stowaway_quant_fidelity.py`.
  - Update `tools/install_optimized.sh`, `tools/server_launcher.sh`, `tools/add_model.sh`, `tools/model_manager.sh`, `tools/install_models.sh`, `tools/golden-baseline.sh`, `tools/speed-check.sh`, `tools/lib/*`, and remaining `tools/*.py` / `benchmark/*` scripts.
  - Update `docs/reference/telemetry-records.md` in this commit (required by `tests/tools/test_docs_match_code.py`) and all 30 Python test suites under `tests/tools/` and `benchmark/`.
- **Commit 3.3 — Dashboard `ui/src/` & Rebuilt `ui/dist/`:**
  - Rename all 38 `ui/src/` files' `hotrod*` / `tinytitan*` wire keys, Engine Bay subsystem/preset IDs, CSV recording columns, Fit Layout paths, Export Build CLI/YAML/JSON templates (`--tempo*`), labels, and 16 UI test files.
  - Run `cd ui && npm test && npm run build` and commit regenerated `ui/dist/`.

**Mandatory Phase 3 Exit Gates:**
1. `swift build -c release` (0 warnings) + `swift test --no-parallel` (all 6 targets green).
2. `tests/run_python.sh` (all 30 Python suites green).
3. `(cd ui && npm test && npm run build)` clean & `ui/dist` up to date.
4. `tools/lint.sh` (all gates except any remaining Phase 4 doc updates).
5. **Pre-rename vs. post-rename greedy `temperature=0` token-for-token parity & tok/s comparison** (per AGENTS.md Measuring protocol: interleaved arms A, B, B, A with 75 s cool-down, 2 rounds, using `/bin/bash tools/speed-check.sh` against `~/.tinytitan/models` directly so `verified-install.json` stays valid while `~/.tinytitan` remains untouched!):
   - Arm A (`pre`): saved pre-rename binary from `~/.tinytitan/bin/TinyTitanServer` (with its adjacent `TinyTitan_TinyTitan.bundle`!).
   - Arm B (`post`): `.build/release/StowawayServer` (with `.build/release/Stowaway_Stowaway.bundle`).
   - Pass `--models-dir ~/.tinytitan/models` (or test via a throwaway copy with re-issued receipt if testing `~/.stowaway/models` path lookup directly — remember symlinking breaks `verified-install.json`!).
   - Exact mode (`temperature=0`, `tempo` off): output SHA-256 hashes MUST match **token-for-token** across arms, and decode tok/s / prefill s / hit rate / bytes read MUST show zero regression.
   - `Tempo` mode smoke check: run `--tempo` + `--tempo-budget 0.02` and verify `/v1/telemetry` SSE, `/metrics`, and `~/.stowaway/telemetry/server.jsonl` (into a temp `STOWAWAY_TELEMETRY_RECORDS` dir) ingest cleanly into `.stats.sqlite` v4 alongside copied historical JSONL!

---

### Phase 4 — Docs, Final Zero-Leak Audit & Downstream Cutover

**Goal:** Update all living documentation, run the final zero-leak `git grep` audit, and execute the out-of-repo cutover checklist.

- **Commit 4.1 — Living Documentation & Guides:**
  - `git mv docs/guides/hotrod.md docs/guides/tempo.md`.
  - Update `README.md` (keep short "Origins / Credits" attribution; remove "keeps TinyTitan names" caveat; update commands/links/charts captions), `QUICKSTART.md`, `AGENTS.md`, `docs/guides/*`, `docs/reference/*`, `docs/contributing/*`, `benchmark/README.md`, `benchmark/golden/README.md`.
  - Update broken repo paths inside `docs/studies/*.md` (if any flagged by `tools/check_docs.py`), leaving historical benchmark text intact.
- **Commit 4.2 — Final Verification & Zero-Leak Audit:**
  - Run full CI equivalent locally:
    1. `swift build -c release` (0 warnings)
    2. `tools/lint.sh` (all 7 gates, including `docs`!)
    3. `tests/run_python.sh` (30 suites)
    4. `(cd ui && npm test && npm run build)` + clean `git status ui/dist`
    5. `swift test --no-parallel` (6 targets)
    6. `TSAN_OPTIONS="suppressions=$(pwd)/tools/tsan-suppressions.txt" swift test --no-parallel --sanitize=thread`
  - **Zero-leak `git grep` audit:**
    ```bash
    git grep -niE 'tiny[_ -]?titan|hot[_ -]?rod|TURBO_FIELDFARE|\btt_call\b' -- \
      ':!LICENSE' ':!NOTICE' ':!THIRD_PARTY_NOTICES.md' \
      ':!benchmark/golden/' ':!benchmark/quality/corpus/' ':!tools/testdata/' \
      ':!docs/studies/' ':!docs/stowaway-identity-rename-plan.md'
    ```
    Every remaining hit MUST be explicitly accounted for in Bucket F (e.g., `README.md` Credits section, `backfill_telemetry.py` legacy-log regex, `stowaway_stats.py` dual-key legacy JSONL fallback if approved, `RangeCopyPlanner`/`SourceByteProvider` fingerprint domains if kept, and `ServerVersion.upstreamBase` if kept).
- **Cutover Execution (Manual / User-Approved, Outside Repo):**
  - Walk through Bucket E (Steps 1–6): archive `/Users/sbeach/documents/stowaway_dev`, migrate `~/.tinytitan` -> `~/.stowaway`, re-issue `verified-install.json` for internal models, run `tools/install_optimized.sh`, update shell env vars & external client configs (Arc `models.yml`, Codex, Zed, OpenCode, Qwen, `stowaway-dev`), and remove this plan file (or move it to `docs/studies/` if desired) before merging `refactor/stowaway-identity` -> `main`.

---

## 6. Approved Decisions (Signed Off Before Phase 2)

1. **`HotRod` replacement stem:** **`tempo`** (`--tempo*`, `STOWAWAY_TEMPO*`, `tempo_*`, `Tempo*`/`tempo*`, UI label `Tempo`) — verified **0 collisions** across `sources/`, `tests/`, `tools/`, and `ui/src/`.
2. **Telemetry & SQLite migration (Phase 3):** Bump `CACHE_VERSION = 4` in `tools/stowaway_stats.py` and add **dual-key read fallback** so historical `server*.jsonl` and `backfill.jsonl` records remain readable without mutating append-only JSONL files.
3. **`ServerVersion.upstreamBase` (`"TinyTitan 5.10"`):** **Remove** from `ServerVersion.swift`, startup banner, `/metrics`, and `run` telemetry records. Keep upstream attribution strictly in `LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES.md`, and the `README.md` Origins note. (Banner/`/metrics`/`run` removal lands cleanly with `RunRecord.swift` / `telemetry-records.md` / `backfill_telemetry.py`.)
4. **Resumable-download fingerprint domains:** **Rename** `"TinyTitan.RemoteInstallPlan.v1"` -> `"Stowaway.RemoteInstallPlan.v1"` and `"TinyTitan.RemoteRangeDestination.v1"` -> `"Stowaway.RemoteRangeDestination.v1"` in Phase 2, updating any pinned test digests.
5. **CLI & env var cutover policy (Phase 3):** **Clean break** to `STOWAWAY_*` and `--tempo*` only, plus a stderr warning in `tools/server_launcher.sh` whenever legacy `TINYTITAN_*` environment variables are detected.
