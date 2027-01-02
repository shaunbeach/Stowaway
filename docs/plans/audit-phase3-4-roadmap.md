# Architecture Audit Roadmap: Phases 3 & 4

Follow-on roadmap from the Stowaway runtime/hardware audit on the 16 GB MacBook
Air M4 (`Mac16,12`). Phase 1 (bug and hygiene sweep) and Phase 2 (memory
lifecycle and stranded RAM) landed ahead of this document; every item below is
scoped, referenced to exact code locations, and gated by its verification
contract so each can be picked up independently.

---

## Phase 3 — Bit-Identical Throughput Wins (Temporary `STOWAWAY_*` A/B Toggles)

Every Phase 3 item preserves exact greedy output against
`tools/golden-baseline.sh`. Implement behind a temporary environment switch
(`0` default during interleaved A/B measurement, then promote or drop per the
`AGENTS.md` protocol).

### 3.1 Post-Router Exact Miss Prefetch (`STOWAWAY_PREFILL_DEMAND_PREFETCH`)

- **Problem:** `PrefillExpertStager` only activates for long chunks
  (`>= minimumChunkTokens`, e.g. 512–1,024 tokens) because pre-router staging
  blindly reads all non-resident experts. For 50–500 token agent continuations
  (tool results, multi-turn follow-ups), `beginPrefillStaging` is a no-op, so
  the SSD sits completely idle while `sharedCB` and the resident-first tiles run
  on the GPU, then stalls synchronously on the miss tiles.
- **Exact locations:**
  - `sources/Stowaway/Runtime/Inference/RealForwardRunner+Prefill.swift`
    (`encodeRoutedMoEPrefill`, lines 1180–1310; `beginPrefillStaging`, lines
    1700–1718)
  - `sources/Stowaway/Runtime/Prefill/PrefillExpertStager.swift`
- **Implementation sketch:**
  1. Immediately after `PrefillMoEGrouping.groupTokenExpertPairs` returns the
     exact active experts for layer `L` (when `t < minimumChunkTokens` and
     pre-router staging did not run), compute `exactMisses = activeExperts - resident`,
     sorted in tile order (physical offset order).
  2. Kick off `prefillStager.begin(model:device:layer:experts:exactMisses)`
     *right before* `sharedCB.commit()`, so the SSD fetches the exact non-resident
     experts while the GPU runs `sharedCB` and the resident-first tiles.
  3. Keep `PrefillStreamedTileBinding` consuming staged views identically to
     the long-chunk path, and clear the layer binding in `finishLayer()`.
- **Toggle:** `STOWAWAY_PREFILL_DEMAND_PREFETCH=0|1` (implemented, kept default `0`).
- **Status / M4 Air A/B:** Implemented, bit-identical across 16/16 goldens, but
  regressed cold 286-token Qwen4 prefill (`7.50 -> 7.77 s`) because queuing all
  20 batches upfront into `PrefillExpertStager` with zero resident tiles adds
  head-of-line SSD contention and 6.5 GB of cache-seeding `memcpy`. Keep
  default-off until refined with a warm-turn resident gate and a bounded
  lookahead window.
- **Verification gate:**
  - Byte-identical `tools/golden-baseline.sh --check qwen4-4 gemma4-4 ornith-4 inkling-nvfp4`.
  - Interleaved A/B (`~75 s` cool-down, 2+ rounds) on 64 / 256 / 512-token
    continuations reporting `STOWAWAY_PREFILL_PHASES=1` (`expert fetch + tiles`
    ms) and output hashes.

### 3.2 Small-Row Multi-Row MoE GEMV + Dual-Half Phase-1 Loader (`STOWAWAY_PREFILL_SMALL_ROW_MOE`)

- **Problem:** In `prefill.metal`, `prefill_routed_moe_sgmm_phase1` (line 757)
  and `prefill_routed_moe_sgmm_down` (line 871) tile over `BM = 16` or `32`
  rows using `simdgroup_half8x8`, wasting 75–94% of FLOPs and threadgroup
  bandwidth on experts hit by only 1–8 tokens in short-chunk prefills. On top
  of that, phase-1 loads gate and up weights serially per K-tile instead of
  splitting the 256-thread TG across both halves, and `out_d` scratch does not
  union with phase-1 TG memory.
- **Exact locations:**
  - `sources/Stowaway/Metal/Prefill/prefill.metal`
    (`prefill_routed_moe_sgmm_phase1` at line 757,
    `prefill_routed_moe_sgmm_down` at line 871)
  - `sources/Stowaway/Kernels/Prefill/MoE/PrefillGroupedRoutedMoE.swift`
    (`encodeStreamedSgmm` at line 473)
- **Implementation sketch:**
  1. Add a 1–8 row multi-row MoE GEMV path (affine 4/8-bit, GGUF K-quant,
     NVFP4) that loads each weight block once from device memory and multiplies
     by all `1...8` active token rows in registers, dispatching per-expert when
     `expertRowCount <= 8`.
  2. In `prefill_routed_moe_sgmm_phase1`, split phase-1 cooperative tile loads
     so `tid 0..127` loads the gate weight tile while `tid 128..255` loads the
     up weight tile concurrently, and union `out_d` threadgroup scratch with
     the phase-1 staging arrays to cut TG occupancy pressure.
  3. Match the exact FP32 accumulation order (or prove bit-identity on all
     golden prompts; if reduction order differs for `1...8` rows, move that
     sub-part to Phase 4).
- **Toggle:** `STOWAWAY_PREFILL_SMALL_ROW_MOE=0|1` (implemented and promoted to
  **default `1`**; set `=0` to disable).
- **Status / M4 Air A/B:** Bit-identical across 16/16 goldens (`qwen4-4`,
  `gemma4-4`, `ornith-4`, `inkling-nvfp4`); cut `prefill_routed_tile` GPU time
  by 23% (`1,509 -> 1,161 ms`) on Qwen4 286-token turns.
- **Verification gate:**
  - Unit tests in `PrefillGroupedRoutedMoE` comparing small-row vs. SGMM
    reference outputs across 1, 2, 4, 8 rows and all quant formats.
  - Byte-identical `tools/golden-baseline.sh --check qwen4-4 gemma4-4 ornith-4 inkling-nvfp4`.
  - Interleaved A/B with `STOWAWAY_KERNEL_STATS=1` (`prefill_routed_tile` GPU ms).

### 3.3 PLE N-Gram Table LRU Cache + Earlier Decode Gather (`STOWAWAY_PLE_LRU`)

- **Problem:** `NgramTableReader` performs uncached `F_NOCACHE` random 4 KiB
  SSD reads for every n-gram hash lookup on Qwen4 (`qwen4-35b-a3b-ud-q4_k_m`),
  re-reading high-frequency code/syntax n-grams (whitespace, brackets, keywords)
  every decode step. In addition, `beginPLEGather(token:)` in
  `RealForwardRunner+Decode.swift` (line 212) starts *after* `embedCB` encoding,
  leaving embed + layer-0 preamble overlap on the table.
- **Exact locations:**
  - `sources/Stowaway/Infrastructure/Streaming/NgramTableReader.swift`
  - `sources/Stowaway/Runtime/Inference/RealForwardRunner+Decode.swift` (line 212)
  - `sources/Stowaway/Runtime/Inference/RealForwardRunner+Residual.swift`
    (`beginPLEGather` at line 777, `gatherPLERowsPrefill` at line 869)
- **Implementation sketch:**
  1. Add a bounded 8–16 MiB fixed-capacity RAM LRU cache (keyed by row index)
     inside `NgramTableReader` (counted in resident runtime reserve or
     configurable via `STOWAWAY_PLE_LRU_MIB`), populating on miss and serving
     hot n-gram rows with zero syscalls.
  2. Kick off `beginPLEGather(token:)` *before* encoding `embedCB` in
     `RealForwardRunner+Decode.swift` so any remaining SSD misses overlap with
     token embedding and layer-0 attention submission.
- **Toggle:** `STOWAWAY_PLE_LRU=0|1` (implemented and promoted to **default `1`**,
  `STOWAWAY_PLE_LRU_MIB` default `16`; set `=0` to disable).
- **Status / M4 Air A/B:** Bit-identical across 16/16 goldens; improved Qwen4
  decode by +2.0% (`13.39 -> 13.65 tok/s`) with 0 swap growth.
- **Verification gate:**
  - Unit tests verifying LRU hit/eviction returns byte-identical rows to raw
    `pread`.
  - Byte-identical `tools/golden-baseline.sh --check qwen4-4`.
  - Interleaved A/B reporting `STOWAWAY_RUNNER_STATS=1` (`gather` / `pleWait` ms).

---

## Phase 4 — Numerics / KLD-Changing Optimizations (CLI Flags or Deliberate Golden Recapture)

Every Phase 4 item alters either floating-point reduction order, quantization
precision, or approximate routing decisions. Per `AGENTS.md`, each requires
user agreement, a quality/perplexity/KLD comparison via
`benchmark/quality/quant_perplexity_ab.py`, and either an opt-in CLI flag or a
deliberate `--capture` golden update.

### 4.1 Tempo Phase 3B Selective Exact Rollback (`--tempo-rollback` / `--tempo-rollback-p`)

- **Problem:** Tempo stand-ins occasionally trigger on high-entropy tokens
  (e.g. a critical syntax token or arithmetic digit where `max_prob < 0.65` and
  a low-rank stand-in shifted the top-1 choice). Re-evaluating only the
  uncertain tokens with exact experts over Stowaway's existing DFlash rollback
  plumbing recovers most of Tempo's KLD at minimal I/O cost.
- **Exact locations:**
  - `sources/Stowaway/Runtime/Inference/RealForwardRunner+Decode.swift`
  - `sources/Stowaway/Runtime/Inference/TempoTuning.swift`
  - `sources/Stowaway/Runtime/DFlash/DFlashShadow.swift`
  - `sources/Stowaway/Runtime/Inference/RealForwardRunner+DFlash.swift`
  - `sources/Stowaway/Runtime/Inference/RealForwardRunner+DFlashPass.swift`
  - `sources/Stowaway/Runtime/Configuration/RuntimeConfiguration.swift`
- **Implementation sketch:**
  1. Expose `--tempo-rollback` (bool, default off) and `--tempo-rollback-p`
     (float, default `0.65`) on CLI and server.
  2. When a decode step substituted at least one expert under Tempo and the
     post-softmax top-1 probability drops below `tempoRollbackP`, roll back the
     KV cursor + GDN/ShortConv speculative checkpoint (reusing DFlash's
     existing checkpoint/restore path) and re-run that single token with Tempo
     disabled for exact experts.
  3. Record rollback rate and recovered-token stats in telemetry
     (`docs/reference/telemetry-records.md`).
- **Status / M4 Air A/B:** Implemented default-off (`--tempo-rollback`,
  `--tempo-rollback-p 0.65`, `STOWAWAY_TEMPO_ROLLBACK_MIN_REGRET`). Measured on
  Qwen4 (96 slots, budget `0.02`): cut mean KLD by 30.9% on code
  (`0.0343 -> 0.0237`) and 33.3% on prose (`0.0144 -> 0.0096`, `same top`
  `95.3% -> 98.4%`), but `p=0.65` rolled back 30–59% of tokens (`17.43 -> 10.91
  tok/s` on raw text). Kept default-off for live threshold tuning.
- **Verification gate:**
  - Quality A/B via `benchmark/quality/quant_perplexity_ab.py` comparing exact,
    Tempo-only, and Tempo+rollback across Qwen4, Gemma 4, and Inkling 2 Mini.
  - Interleaved throughput A/B on the 16 GB M4 Air.

### 4.2 Gemma 4 Fast SWA + BF16 Router + Int8 Shared-Expert Vectorization

Three related Gemma 4 / int8 optimizations whose numerics differ from current
goldens:

1. **Barrier-free shared-KV SWA (`STOWAWAY_GEMMA4_FAST_SWA`):**
   - **Location:** `sources/Stowaway/Metal/Attention/attention.metal`,
     `sources/Stowaway/Metal/Prefill/prefill.metal`
   - **Idea:** On Gemma 4 sliding-window layers (`headDim = 256`, `window = 1024`,
     shared K/V heads), fuse online softmax across simdgroups without
     per-tile threadgroup barriers where head geometry permits.
   - **Toggle:** `STOWAWAY_GEMMA4_FAST_SWA=0|1` (implemented, default `0`).
   - **Status / M4 Air A/B:** Cut `attn_softmax_swa` GPU time by 84.9%
     (`706 -> 106 ms`, 6.6× faster on wrapped 1,024-tok SWA rings) at median
     KLD `2.4e-5` (`same top` `98.44%`). Kept opt-in pending golden refresh.
2. **Keep Gemma 4 `router.proj.weight` in BF16 (deferred):**
   - **Location:** `tools/prepare_gemma.py` (line 418 currently quantizes
     `router.proj.weight` at `bits=8`),
     `sources/Stowaway/Runtime/Family/Gemma4Family.swift` (line 26).
   - **Idea:** `router.proj.weight` is tiny (`128 × 2816` per layer = ~21 MiB
     total across 30 layers in BF16 vs ~11 MiB in 8-bit) yet directly controls
     discrete top-8 expert selection. Keeping it in BF16 at convert time
     eliminates quantization flips in expert routing for ~10 MiB RAM.
   - **Gate:** Re-convert test install and run `benchmark/quality/quant_perplexity_ab.py`
     vs. current 8-bit router install before changing the converter default.
3. **Vectorize `DequantInt8GEMV` / `SharedExpertInt8` (`dequant_int8_gemv_vec`) — DROPPED:**
   - **Location:** `sources/Stowaway/Metal/Quant/dequant_int8.metal` (line 139),
     `sources/Stowaway/Kernels/Quant/DequantInt8GEMV.swift`,
     `sources/Stowaway/Kernels/MoE/SharedExpertInt8.swift`.
   - **Outcome:** Prototyped behind an opt-in flag and benchmarked on Gemma 4
     `UD-Q4_K_XL` (interleaved 2-round A/B, isolated `shared_expert` GPU
     timing): `dequant_int8_gemv_simd` already saturates M4 unified DRAM
     bandwidth on the 17.8 MB/layer shared weights (`shared_expert` GPU
     `808.1 -> 789.4 ms`, −2.3% within noise; decode `4.305 -> 4.317 tok/s`,
     +0.3%; non-bit-identical numerics with median KLD `2.2e-5`, max KLD
     `0.29`). Dropped rather than carrying a non-bit-identical path for zero
     wall-clock gain.
- **Verification gate:** `benchmark/quality/quant_perplexity_ab.py` +
  interleaved Gemma 4 and Qwen4 decode tok/s A/B + deliberate `--capture`
  golden refresh upon approval.

### 4.3 Inkling 2 Mini Asymmetric `K16/V8` KV + Q8_0 Coda Layers 20–23

- **Problem:** `KVCachePrecisionPair` (`sources/Stowaway/Runtime/Configuration/RuntimeConfiguration.swift`,
  line 117) currently exposes symmetric pairs plus `K8/V4`, not `K16/V8`. On
  Inkling 2 Mini (which has 48 layer visits and relative attention where key
  precision dominates long-context perplexity, see
  `docs/studies/inkling-turboquant.md`), `K16/V8` cuts V memory in half while
  preserving exact FP16 key dots. Separately, keeping coda layers 20–23 in Q8_0
  in `tools/prepare_inkling2.py` targets the highest-sensitivity tail layers at
  small RAM/disk cost.
- **Exact locations:**
  - `sources/Stowaway/Runtime/Configuration/RuntimeConfiguration.swift`
    (`KVCachePrecisionPair`, lines 117–175)
  - `sources/Stowaway/Runtime/KVCache/KVCacheManager.swift`
  - `sources/Stowaway/Metal/Attention/attention.metal`,
    `sources/Stowaway/Metal/Prefill/prefill.metal`
  - `tools/prepare_inkling2.py`
- **Toggle:** `--kv-k-bits 16 --kv-v-bits 8` (implemented opt-in for Inkling 2;
  coda Q8_0 layers 20–23 remain deferred).
- **Status / M4 Air A/B:** Measured on Inkling 2 Mini (`ctx=2048` KLD, 1,686-tok
  speed A/B): +3.1% decode (`4.98 -> 5.14 tok/s`), −23.7% attention GPU ms
  (`474 -> 362 ms`), −23.4% KV RAM vs `K16/V16` (`3,136` vs `4,096 B/tok`), and
  −18.1% mean / −56.5% max KLD vs `K8/V8` (`0.00954` vs `0.01165`, `same top`
  `96.88%` vs `95.31%`).
- **Verification gate:**
  - Unit tests verifying `K16/V8` KV quantization, attention kernels, and
    snapshot round-trip.
  - Perplexity/KLD A/B via `benchmark/quality/quant_perplexity_ab.py` against
    FP16 KV and symmetric K8/V8 at 8k–32k context.

### 4.4 GDN Chunkwise Parallel Prefill (WY Transform) + QSA Tiled Block Scores & Early-Exit Radix

- **Problem:**
  1. `gdn_delta_step_prefill` (`sources/Stowaway/Metal/GDN/gdn.metal`, lines
     668–847; `sources/Stowaway/Kernels/GDN/GDN.swift`, line 348) iterates
     token-by-token sequentially through `t` rows for each `[dv, dk]` state
     tile, bottlenecking long-chunk prefill on Qwen4 and Qwen 3.6 linear layers
     (30 of 40 layers).
  2. `qsa_block_scores_rows` and `qsa_select_prefill_rows`
     (`sources/Stowaway/Metal/Attention/qsa.metal`, lines 107 and 248;
     `sources/Stowaway/Kernels/Attention/QSAIndexer.swift`, line 839) compute
     block scores without tiled Q×K reuse and always run all radix passes even
     after the top-`budget` bucket is isolated.
- **Implementation sketch:**
  1. **GDN chunkwise WY transform:** Partition each prefill chunk into
     sub-chunks of `C = 64` tokens, form the intra-chunk triangular decay/Gram
     system + WY representation (`W`, `U`), and execute inter-chunk state
     updates and intra-chunk outputs via `simdgroup_half8x8` matmuls. Gate
     behind a default-off chunkwise-GDN env toggle (numerics differ slightly in
     FP16/FP32 reduction order from sequential recurrence).
  2. **QSA tiled block scores & early-exit radix:** Tile query rows × block
     keys in threadgroup memory inside `qsa_block_scores_rows`, and add an
     early-exit check in `qsa_select_decode` / `qsa_select_prefill_rows` once
     the remaining candidate count in the tie bucket equals the remaining
     budget (strictly bit-identical if score ordering is unchanged; numerics
     gate if tiled dot-product order changes).
- **Expected impact:** 2×–4× speedup on linear-attention prefill GPU time
  (`prefill_gdn_router`) on 4,096-token chunks, plus faster sparse selection
  at 32k–131k context.
- **Verification gate:**
  - Numerical error test comparing chunkwise WY vs. sequential
    `gdn_delta_step_prefill` (max abs/rel error across 64..4,096 tokens) and
    `benchmark/quality/quant_perplexity_ab.py` on Qwen4 / Ornith.
  - Interleaved prefill A/B with `STOWAWAY_KERNEL_STATS=1` and
    `STOWAWAY_PREFILL_PHASES=1`.
