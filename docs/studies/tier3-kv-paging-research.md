# Note: Cold-SSD Tier-3 KV Paging (Deferred / Research Note)

Status: **Deferred / Research Note** (written 2026-12-30, deliberately not built).
Derived from the TinyTitan_Datacenter (TTDD) review alongside Phases 1 and 2.
Revisit only if daily workflows regularly exceed 128k+ tokens or future models /
hardware carry substantially heavier KV-to-RAM ratios.

## Problem and motivation

On the reference 16 GB MacBook Air M4 (`--ram 11.2`, `--kv-bits 8`), Qwen4's
KV cache plus sparse-attention indexer keys grow at ~11–14 KB per token across
its 10 full-attention layers. At short-to-medium contexts (<64k tokens), that
footprint sits comfortably inside the RAM budget without disturbing the 96-slot
per-layer expert cache.

Past ~128k–256k tokens (or on models/machines with tighter RAM budgets), KV
growth forces elastic slot retirement (`STOWAWAY_ELASTIC_SLOTS=1`,
`sources/Stowaway/Runtime/Inference/RealForwardRunner+ElasticSlots.swift`) to
evict active routed-expert slots (for example 96 → 75 slots per layer). Losing
expert cache slots raises SSD miss rates across all 40 layers, compounding
decode slowdown far beyond the direct cost of attention itself.

## Reference architecture (TTDD `NanoSparseKVStore` / `V2RadixCoWStatePool`)

TTDD's long-context design separates sparse key selection from full KV storage
across a RAM hot tier and a cold SSD tier:

1. **RAM-resident compressed indexer + hot ring:** Keep the sparse-attention
   indexer keys (already compact in
   `sources/Stowaway/Kernels/Attention/QSAIndexer.swift`) resident in RAM so
   top-`K` key selection (top 2,048 keys on Qwen4) stays purely on-GPU, and
   keep a resident RAM ring buffer for the most recent KV pages.
2. **Page-aligned `F_NOCACHE` cold KV spill file:** Spill older KV pages out of
   the hot ring into a page-aligned `F_NOCACHE` backing file (keeping cold KV
   out of the unified buffer cache, matching `ParallelExpertReader`'s bounded
   RAM contract). On decode, gather only the cold rows selected by the sparse
   indexer into a small scratch buffer rather than paging full context history.
3. **Overlapped cold-page reads + online softmax merge:** Issue parallel
   `F_NOCACHE` `pread`s for selected cold KV pages while the GPU runs attention
   over the resident hot ring, then merge the hot-ring and cold-page attention
   outputs via online softmax (`m_new = max(m_hot, m_cold)`, rescaled
   accumulators and log-sum-exp denominators).

## Stowaway-specific integration points and risks

- **Shared NVMe bus contention:** On a 16 GB M4 Air, expert-sized random SSD
  reads top out at ~2.2–2.3 GB/s and already dominate exact decode (`~23 ms/tok`
  in `CausalProfiler` runs). Trading MoE expert cache misses for cold KV reads
  only nets a speedup if per-token cold KV reads are small (well-clustered pages
  or low churn across consecutive tokens) and cleanly overlapped with GPU work;
  otherwise cold KV reads directly contend with `ParallelExpertReader` demand
  misses.
- **Rollback and branching safety:** Speculative decoding / DFlash verification
  rollback (`sources/Stowaway/Runtime/Inference/RealForwardRunner+DFlash.swift`),
  batched multi-slot decode, and prompt-cache prefix branching must never
  overwrite or alias cold page offsets that another live branch or rollback
  checkpoint still references. Copy-on-write page reference counts (as in
  TTDD's radix CoW pool) or strict single-writer tail appends are required.
- **`InferenceStateSnapshot` compatibility:** Prompt-cache save/restore in
  `sources/Stowaway/Runtime/KVCache/InferenceStateSnapshot.swift` and
  `sources/Stowaway/Runtime/KVCache/KVCacheManager.swift` currently serialize
  contiguous RAM KV segments. Tier-3 paging would need either a streaming
  snapshot reader/writer that stitches cold disk pages back into the snapshot
  payload or a versioned descriptor format that keeps older snapshots
  backward-compatible.
- **Exact-parity surface:** Splitting attention into hot-ring and cold-page
  online-softmax reductions can change floating-point summation order relative
  to single-pass full attention, requiring a dedicated quality/KLD check rather
  than assuming bit-identical output.

## Decision and when to revisit

**Deferred.** Below ~64k–80k context on Qwen4, KV fits in RAM without retiring
expert slots, so Tier-3 KV paging yields zero speedup while adding substantial
storage, rollback, and snapshot complexity. Revisit if:

- daily Stowaway workloads regularly sustain 128k–256k+ token sessions on 16 GB
  hardware where `STOWAWAY_ELASTIC_SLOTS=1` measurably degrades expert hit rate;
- a future supported model family has a much larger per-token KV footprint
  relative to RAM (for example, dense full attention without GDN linear layers).
