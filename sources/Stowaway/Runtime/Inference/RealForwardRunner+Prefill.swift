import Foundation
import StowawayFormat
import Metal

/// Chunked prefill: the chunk executor, both attention encoders, the KV cache writes, the routed-MoE tile stage, and the final head.
extension RealForwardRunner {
    /// Prefill-to-decode transition: forget prefill's LFU counts so decode's
    /// working set can take the slots. Opt-in (STOWAWAY_EXPERT_USE_RESET=1):
    /// measured decode-only on a 3.7k-token prompt, the first 64 decode
    /// tokens hit 68% / 82% / 87% (tokens 0-16 / 16-32 / 32-64) with and
    /// without it, identical to three decimals. The cache is not cold after
    /// prefill -- the "52%" that suggested it was the runner's cumulative
    /// statistic with prefill's tile misses mixed in -- and the leftovers
    /// decode reuses outweigh the ones it has to evict.
    var expertUseResetEnabled: Bool {
        ProcessInfo.processInfo.environment["STOWAWAY_EXPERT_USE_RESET"] == "1"
    }
    func resetExpertUseCountsAfterPrefill() {
        guard expertUseResetEnabled else { return }
        model.resetRoutedExpertUseCounts()
    }

    /// The one-token-at-a-time prefill a hyper-connection family started
    /// on, kept as the oracle the batched path is checked against.
    ///
    /// It runs the verified decode path per token, so it produces the KV
    /// state and logits the batched path must reproduce. It is also
    /// unusably slow -- every token pays a full pass over the routed
    /// experts, where a chunk amortizes them -- so it is not the default.
    private func prefillSequentialHyperConnection(
        tokens: ArraySlice<Int32>, startPosition: Int, slot: Int,
        outputMode: PrefillOutputMode, into logits: MTLBuffer,
        onProgress: (Int) -> Void
    ) async throws -> PrefillResult {
        var position = startPosition
        for (offset, token) in tokens.enumerated() {
            try Task.checkCancellation()
            try await produceToken(token: token,
                                   position: position,
                                   slot: slot,
                                   into: logits,
                                   emitHead: offset == tokens.count - 1,
                                   outputMode: outputMode)
            position += 1
            onProgress(offset + 1)
        }
        let seed: PrefillSeed = (outputMode == .greedyIfAvailable && useFusedGreedyHead)
            ? .greedyToken(lastGreedyToken)
            : .logitsWritten
        return PrefillResult(newPosition: position, seed: seed)
    }

    /// Intended to release the slot-cache wiring for prefill, which streams
    /// experts in bulk and, on the ANE path, has to leave Core ML room for
    /// its arenas.
    ///
    /// In practice this is a no-op and has always been: the cache is not
    /// wired until the first decode token, so `slotsPinned` is already
    /// false when prefill asks. Measured with `STOWAWAY_WIRE_TRACE=1` over a
    /// full ANE-prefill request: 40 `mlock` calls at the handover, zero
    /// `munlock` calls anywhere. The shipped behaviour is "wire once, at
    /// the handover", not the release/re-apply cycle `703f35a`'s message
    /// describes.
    ///
    /// Kept because it is correct for any future path that does wire
    /// earlier, and because removing it would silently change that path's
    /// behaviour. It is not load-bearing today.
    ///
    /// Skipped when the profile keeps the cache wired: pinning at allocation
    /// and then releasing here is self-defeating, and cost one wrong
    /// conclusion already. For a row that does not wire it, this call is what
    /// makes the cache pageable through prefill (TT-008).
    private func releasePrefillCacheWiring() {
        if !profile.keepExpertCacheWired {
            model.setExpertCachePinned(false)
        }
    }

    private func validateChunkedPrefill(tokens: ArraySlice<Int32>,
                                        startPosition: Int,
                                        config: PrefillRuntimeConfig,
                                        slot: Int = 0) throws {
        guard config.mode == .chunked else {
            throw PrefillError.chunkedUnsupported(
                "prefillChunked requires PrefillRuntimeConfig.mode == .chunked")
        }
        guard startPosition >= 0 else {
            throw PrefillError.chunkedUnsupported(
                "chunked prefill startPosition must be non-negative")
        }
        let kvPosition = kv?.position(slot: slot) ?? 0
        guard kvPosition == startPosition else {
            throw PrefillError.chunkedUnsupported(
                "chunked prefill cursor \(kvPosition) != startPosition \(startPosition) for slot \(slot)")
        }
        guard tokens.count <= maxContext - startPosition else {
            throw PrefillError.chunkedUnsupported(
                "chunked prefill range starting at \(startPosition) with \(tokens.count) tokens exceeds maxContext \(maxContext)")
        }
    }

    public func prefillChunked(tokens: ArraySlice<Int32>,
                               startPosition: Int,
                               outputMode: PrefillOutputMode,
                               config: PrefillRuntimeConfig,
                               into logits: MTLBuffer,
                               onProgress: (Int) -> Void) async throws -> PrefillResult {
        try await prefillChunked(tokens: tokens, startPosition: startPosition, slot: 0,
                                 outputMode: outputMode, config: config, into: logits,
                                 onProgress: onProgress)
    }

    /// Slot-aware chunked prefill: the chunk lands in `slot`'s KV and GDN
    /// regions, so every sequence takes the same (golden) prefill path instead
    /// of the numerically different decode-as-prefill fallback.
    public func prefillChunked(tokens: ArraySlice<Int32>,
                               startPosition: Int,
                               slot: Int,
                               outputMode: PrefillOutputMode,
                               config: PrefillRuntimeConfig,
                               into logits: MTLBuffer,
                               onProgress: (Int) -> Void) async throws -> PrefillResult {
        // Prefill shares the runner's scratch with decode, so a batched slot
        // must not run a chunk while another slot is decoding. One gate covers
        // both; a prefill holds it for its whole burst.
        try await forwardStepGate.acquire()
        do {
            let result = try await runPrefillChunked(
                tokens: tokens, startPosition: startPosition, slot: slot,
                outputMode: outputMode, config: config, into: logits,
                onProgress: onProgress)
            await forwardStepGate.release()
            return result
        } catch {
            await forwardStepGate.release()
            throw error
        }
    }

    func runPrefillChunked(tokens: ArraySlice<Int32>,
                           startPosition: Int,
                           slot: Int = 0,
                           outputMode: PrefillOutputMode,
                           config: PrefillRuntimeConfig,
                           into logits: MTLBuffer,
                           onProgress: (Int) -> Void) async throws -> PrefillResult {
        try prefillChunkState.requireClean(operation: "prefillChunked")
        defer {
            resetExpertUseCountsAfterPrefill()
            prefillStager?.release()
        }
        // The chunked path does not go through `produceToken`, so it needs
        // the sparse-attention gate of its own. The chunk's last query sees
        // the most keys and decides the whole chunk.
        try requireQSADensePrefill(visibleKeys: startPosition + tokens.count)
        // The one-token-at-a-time prefill a hyper-connection family started
        // on, kept as the oracle the batched path is checked against.
        //
        // It runs the verified decode path per token, so it produces the KV
        // state and logits the batched path must reproduce. It is also
        // unusably slow -- every token pays a full pass over the routed
        // experts, where a chunk amortizes them -- so it is not the default.
        // STOWAWAY_SEQUENTIAL_PREFILL=1 sends any family through the same
        // one-token-at-a-time oracle (LFM2's batched path is checked
        // against it).
        if (cfg.hyperConnections.enabled && Self.sequentialHyperConnectionPrefill)
            || Self.sequentialPrefill {
            return try await prefillSequentialHyperConnection(
                tokens: tokens, startPosition: startPosition, slot: slot,
                outputMode: outputMode, into: logits, onProgress: onProgress)
        }
        releasePrefillCacheWiring()
        try validateChunkedPrefill(tokens: tokens, startPosition: startPosition,
                                   config: config, slot: slot)
        guard !tokens.isEmpty else {
            return PrefillResult(newPosition: startPosition, seed: .logitsWritten)
        }
        // Images ride on this prefill only; the positions are planned once,
        // from where any cached prefix left them, and each chunk takes its slice.
        let carriesVision = try beginVisionPrefill(tokenCount: tokens.count,
                                                   startPosition: startPosition,
                                                   slot: slot)

        let scratch = try ensurePrefillScratch(config: config)
        do {
            let spans = try visionPrefillSpans(tokenCount: tokens.count,
                                               startPosition: startPosition,
                                               config: config)
            for (spanIndex, span) in spans.enumerated() {
                try Task.checkCancellation()
                let lower = tokens.index(tokens.startIndex, offsetBy: span.tokenOffset)
                let upper = tokens.index(lower, offsetBy: span.tokenCount)
                try await executePrefillChunk(
                    tokens: tokens[lower..<upper],
                    startPosition: span.startPosition,
                    slot: slot,
                    outputMode: outputMode,
                    logits: logits,
                    scratch: scratch,
                    config: config,
                    writeFinalHead: spanIndex == spans.count - 1)
                try Task.checkCancellation()
                onProgress(span.completedCount)
                // A real suspension ends the task's current job, and the
                // concurrency runtime drains the job's autorelease pool.
                // Without one, nothing is drained until the request ends: a
                // prompt that never waits on the SSD (a warm expert cache)
                // kept every buffer a chunk replaced allocated -- each old K/V
                // store and host-selection scratch, to the MiB on Qwen4 at 80
                // slots. With it, one is gone by the end of the chunk that
                // replaced it.
                if Self.prefillYieldsPerChunk { await Task.yield() }
                // After the suspension, so the trace shows what the next chunk starts with.
                if Self.prefillMemoryTrace {
                    StandardError.write(Data(String(
                        format: "[prefill-mem] end=%d device_allocated_mib=%.1f qsa_scratch_mib=%.1f kv_mib=%.1f footprint_mib=%.1f\n",
                        span.startPosition + span.tokenCount,
                        Double(ctx.device.currentAllocatedSize) / 1_048_576,
                        Double(qsaIndexer?.prefillScratchBytes ?? 0) / 1_048_576,
                        Double(kvAllocatedBytes) / 1_048_576,
                        ProcessMemory.physFootprintMiB()).utf8))
                }
            }
            if carriesVision { finishVisionPrefill(slot: slot) }
            if slot == 0 {
                try dflashShadow?.afterPrefill(range: startPosition..<(startPosition + tokens.count))
            }
        } catch {
            // Any failure — cancellation, a GPU command-buffer error, an I/O
            // error mid-routed-fetch — may have written partial KV rows and
            // left the chunk state dirty. Reset so the next request does not
            // trip `chunkedRunnerDirty` on a stale in-flight chunk.
            reset()
            throw error
        }
        if outputMode == .greedyIfAvailable, useFusedGreedyHead {
            return PrefillResult(newPosition: startPosition + tokens.count,
                                 seed: .greedyToken(lastGreedyToken))
        }
        return PrefillResult(newPosition: startPosition + tokens.count,
                             seed: .logitsWritten)
    }

    /// `STOWAWAY_PREFILL_YIELD=0` skips the suspension after each prefill
    /// chunk (see `runPrefillChunked`), for A/B runs. Output is the same.
    static let prefillYieldsPerChunk =
        ProcessInfo.processInfo.environment["STOWAWAY_PREFILL_YIELD"] != "0"

    /// `STOWAWAY_PREFILL_MEMTRACE=1` prints the Metal allocation, the QSA
    /// indexer's prefill scratch, the K/V and the process footprint after each
    /// prefill chunk (diagnosing memory that grows with the prompt).
    static let prefillMemoryTrace =
        ProcessInfo.processInfo.environment["STOWAWAY_PREFILL_MEMTRACE"] == "1"

    func ensurePrefillScratch(config: PrefillRuntimeConfig) throws -> PrefillChunkScratchBuffers {
        // Deferred activation dumps read attention buffers at the end of the
        // layer after MoE has run, so keep scratch unaliased when dumping.
        let heapAliased = (prefillHeapAliasOverride
            ?? PrefillChunkScratchLayout.heapAliasEnabled())
            && activationDumpDirectory == nil
        let layout = PrefillChunkScratchLayout(
            config: cfg, runtime: config, heapAliased: heapAliased)
        if let scratch = prefillScratch, scratch.layout == layout {
            return scratch
        }
        let scratch = try PrefillChunkScratchBuffers.allocate(device: ctx.device, layout: layout)
        prefillScratch = scratch
        return scratch
    }

    /// lint:allow-long the orchestrator for one prefill chunk: scratch setup,
    /// the per-layer dispatch, and the head. Each stage it calls is its own
    /// method; what remains is the sequence, and inlining less of it would
    /// only hide the order the stages must run in.
    func executePrefillChunk(tokens: ArraySlice<Int32>,
                                     startPosition: Int,
                                     slot: Int = 0,
                                     outputMode: PrefillOutputMode,
                                     logits: MTLBuffer,
                                     scratch: PrefillChunkScratchBuffers,
                                     config: PrefillRuntimeConfig,
                                     writeFinalHead: Bool,
                                     preparedHidden: MTLBuffer? = nil,
                                     snapshotGDNAfterFirstToken: Bool = false,
                                     useTwoRowProjection: Bool = false,
                                     pairRoutedMoE: Bool = false) async throws {
        // Layer-major prefill (one band of chunks walked layer by layer, with
        // a residual per chunk) is gone: every call runs the whole stack in
        // order, so the prologue and epilogue are unconditional.
        let runPrologue = true
        let runEpilogue = true
        guard !tokens.isEmpty else { return }
        guard kv != nil else {
            throw PrefillError.chunkedUnsupported("chunked prefill attention requires a KV cache")
        }
        let kvPosition = kv?.position(slot: slot) ?? 0
        // Chunk-major advances the cursor per chunk, so it always equals this
        // chunk's start. Layer-major writes a whole band ahead of the cursor
        // and advances once at the end, so the cursor is at or behind the
        // start. Writes themselves are position-addressed and validateRange
        // only bounds against maxContext, so running ahead is safe; this guard
        // is an invariant, not a mechanism.
        guard kvPosition == startPosition else {
            throw PrefillError.chunkedUnsupported(
                "chunked prefill cursor \(kvPosition) != startPosition \(startPosition)")
        }
        // KV grows on demand rather than reserving maxContext, so make room for
        // this chunk before anything writes into it.
        try reserveStores(tokens: startPosition + tokens.count, slot: slot)
        if cfg.family == .inkling2 {
            try await executePrefillChunkInkling2(
                tokens: tokens,
                startPosition: startPosition,
                slot: slot,
                outputMode: outputMode,
                logits: logits,
                scratch: scratch,
                config: config,
                writeFinalHead: writeFinalHead)
            if runEpilogue {
                kv?.advance(slot: slot, by: tokens.count)
                prefillChunkState.markCommitted()
            }
            return
        }
        guard startPosition >= 0, startPosition + tokens.count <= maxContext else {
            throw PrefillError.chunkedUnsupported(
                "chunked prefill range [\(startPosition), \(startPosition + tokens.count)) exceeds maxContext \(maxContext)")
        }
        guard tokens.count <= scratch.layout.chunkTokens else {
            throw PrefillError.chunkedUnsupported(
                "chunked prefill token count \(tokens.count) exceeds scratch chunk size \(scratch.layout.chunkTokens)")
        }
        guard !snapshotGDNAfterFirstToken || tokens.count == 2 else {
            throw PrefillError.chunkedUnsupported(
                "Gated-DeltaNet speculative checkpoint requires two rows")
        }
        if let kv, kv.fp16RingEnabled, let ringLayer = (0..<cfg.numLayers).first(where: {
            kv.ringCapacity(layer: $0) > 0
        }) {
            let requiredCapacity = min(maxContext, cfg.slidingWindow + config.chunkTokens)
            // A compact ring reads its chunks against the shared ring.
            let ringCapacity = kv.usesCompactRings
                ? kv.prefillRingCapacity : kv.ringCapacity(layer: ringLayer)
            guard requiredCapacity <= ringCapacity else {
                throw PrefillError.chunkedUnsupported(
                    "KV ring capacity \(ringCapacity) cannot hold required capacity \(requiredCapacity) for maxContext \(maxContext), slidingWindow \(cfg.slidingWindow), and prefillChunkTokens \(config.chunkTokens)")
            }
        }


        let layerViews = try makeLayerPrefillViews()

        // Reused UInt32 token-ID buffer, sized to the largest chunk seen so
        // far and grown on demand (R23); the prefill hot path never allocates
        // a Metal buffer per chunk.
        let tokenBytes = tokens.count * MemoryLayout<UInt32>.stride
        let tokenBuffer: MTLBuffer
        if let existing = prefillTokenBuffer, existing.length >= tokenBytes {
            tokenBuffer = existing
        } else {
            guard let made = ctx.device.makeBuffer(length: tokenBytes,
                                                   options: .storageModeShared) else {
                throw ModelError.residentBufferWrapFailed
            }
            made.label = "prefill.tokenIDs"
            prefillTokenBuffer = made
            tokenBuffer = made
        }
        let D = cfg.hiddenSize
        let eps = Float(cfg.rmsNormEps)
        let embedOutScale = cfg.embeddingScaledBySqrtHidden
            ? Float(D).squareRoot()
            : 1.0
        let t = tokens.count

        if runPrologue {
            prefillChunkState.markDirty(startPosition: startPosition,
                                        tokenCount: tokens.count)
        }
        // The n-gram rows depend only on token ids, so the whole chunk's
        // gather runs before any layer needs it.
        let tPLEGather = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        plePrefillWaitNanos = 0
        try gatherPLERowsPrefill(tokens: tokens)
        let pleGatherNanos = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tPLEGather
        // A vision prefill's positions for this chunk; nil otherwise.
        try prepareVisionChunk(startPosition: startPosition, tokenCount: t)
        defer { prefillMRoPEChunk = nil; prefillBidirectionalBlock = nil }

        guard var cb = ctx.queue.makeCommandBuffer() else {
            throw ModelError.residentBufferWrapFailed
        }
        // The prologue seeds the residual once per chunk.
        if runPrologue {
            if let preparedHidden {
                // The caller hands over `[t, D]` rows -- an MTP draft's fused
                // hidden. A hyper-connection stack starts every stream from that
                // same vector, so it lands in the narrow staging buffer and is
                // widened exactly the way an embedding would be.
                let target = !cfg.hyperConnections.enabled ? scratch.hidden : scratch.normed
                guard let blit = cb.makeBlitCommandEncoder() else {
                    throw ModelError.residentBufferWrapFailed
                }
                blit.copy(from: preparedHidden,
                          sourceOffset: 0,
                          to: target,
                          destinationOffset: 0,
                          size: t * D * MemoryLayout<Float16>.stride)
                blit.endEncoding()
                if cfg.hyperConnections.enabled {
                    try elementwise!.encodeHCExpand(
                        commandBuffer: cb,
                        source: scratch.normed, destination: scratch.hidden,
                        dim: D, streamCount: residualStreamCount, tokens: t)
                }
            } else {
                // A hyper-connection stack starts every stream from the token
                // embedding, so the lookup lands in a one-stream staging buffer
                // and is widened from there. `normed` is free until the first
                // layer's read gate writes it.
                let embedTarget = !cfg.hyperConnections.enabled ? scratch.hidden : scratch.normed
                let rows = try model.embeddingRows(for: Array(tokens))
                let emb = rows.view
                tokenBuffer.contents().copyMemory(from: rows.ids, byteCount: tokenBytes)
                try prefillEmbed.encode(commandBuffer: cb,
                                    table: emb.buffer,
                                    tableOffset: Int(emb.offset),
                                    scales: emb.buffer,
                                    scalesOffset: Int(emb.scaleOffset),
                                    biases: emb.buffer,
                                    biasesOffset: Int(emb.biasOffset),
                                    tokens: tokenBuffer,
                                    out: embedTarget,
                                    t: UInt32(t),
                                    d: UInt32(D),
                                    outScale: embedOutScale,
                                    vocab: rows.rowCount)
                try encodeVisionEmbeddings(commandBuffer: cb,
                                           target: embedTarget,
                                           startPosition: startPosition,
                                           tokenCount: t)
                if cfg.hyperConnections.enabled {
                    try elementwise!.encodeHCExpand(
                        commandBuffer: cb,
                        source: scratch.normed, destination: scratch.hidden,
                        dim: D, streamCount: residualStreamCount, tokens: t)
                }
            }
        }

        // Track A: whether this chunk's full-attention layers run on the ANE.
        // The MTP verify (two-row projection / GDN snapshot), MTP adapter
        // chunks (preparedHidden), non-4096 chunk configs, and prompts beyond
        // the sidecar's history variants all stay on the GPU; continuity is
        // enforced inside eligibleChunk so a fallback mid-prompt sticks for
        // the rest of the request.
        let aneChunk: ANEPrefillAttention? = {
            guard let ane = anePrefill,
                  slot == 0,
                  // The sidecar's attention has no copies for a loop's passes.
                  cfg.coreLoop == nil,
                  !snapshotGDNAfterFirstToken,
                  !useTwoRowProjection,
                  !pairRoutedMoE,
                  preparedHidden == nil,
                  // The sidecar rotates by KV index; image positions and the
                  // offset they leave are the GPU path's.
                  prefillMRoPEChunk == nil,
                  prefillBidirectionalBlock == nil,
                  ropePositionOffset(slot: slot) == 0,
                  ane.eligibleChunk(startPosition: startPosition,
                                    tokenCount: tokens.count,
                                    configChunkTokens: config.chunkTokens)
            else { return nil }
            return ane
        }()

        let prefillProfile = ProcessInfo.processInfo.environment["STOWAWAY_PREFILL_PHASES"] != nil
        var prefillRouteNanos: UInt64 = 0
        var prefillTileNanos: UInt64 = 0
        var prefillTailNanos: UInt64 = 0
        var prefillActiveExperts: UInt64 = 0

        // Each visit sets the core-loop pass its state accesses use.
        defer { coreLoopPass = 0 }
        for visit in cfg.executionVisits {
            coreLoopPass = visit.pass
            try encodeCoreLoopProloguePrefill(commandBuffer: cb, visit: visit,
                                              hidden: scratch.hidden, rows: t)
            try await runPrefillLayer(
                visit.layer, cb: &cb, scratch: scratch, layerViews: layerViews,
                tokens: tokens, startPosition: startPosition, t: t, D: D,
                eps: eps, useTwoRowProjection: useTwoRowProjection,
                snapshotGDNAfterFirstToken: snapshotGDNAfterFirstToken,
                aneChunk: aneChunk, pairRoutedMoE: pairRoutedMoE,
                prefillRouteNanos: &prefillRouteNanos,
                prefillTileNanos: &prefillTileNanos,
                prefillTailNanos: &prefillTailNanos,
                prefillActiveExperts: &prefillActiveExperts,
                slot: slot)
        }

        if prefillProfile {
            let prefillTotal = prefillRouteNanos + prefillTileNanos + prefillTailNanos
            print("[prefill phases over \(t) tokens, \(prefillTotal / 1_000_000) ms total]")
            print("  route readback + GPU: \(String(format: "%.1f", Double(prefillRouteNanos) / 1e6)) ms")
            print("  expert fetch + tiles: \(String(format: "%.1f", Double(prefillTileNanos) / 1e6)) ms")
            print("  tail + residual:      \(String(format: "%.1f", Double(prefillTailNanos) / 1e6)) ms")
            if pleBlock != nil {
                print("  n-gram gather: \(String(format: "%.1f", Double(pleGatherNanos) / 1e6)) ms"
                    + " before the layers, \(String(format: "%.1f", Double(plePrefillWaitNanos) / 1e6)) ms"
                    + " waited at the n-gram layer")
            }
            let perLayer = Double(prefillActiveExperts) / Double(max(1, cfg.numLayers))
            if let stager = prefillStager {
                print("  staged experts so far: \(stager.usedCount) used of \(stager.stagedCount) read")
            }
            print("  active experts/layer: \(String(format: "%.2f", perLayer))"
                + " (topK=\(cfg.topKExperts), max possible \(t * cfg.topKExperts))")
        }

        if writeFinalHead, runEpilogue {
            try encodeFinalHead(logits: logits, scratch: scratch,
                                tokenCount: t, hiddenSize: D, rmsEps: eps,
                                outputMode: outputMode)
        }

        if runEpilogue {
            aneChunk?.finishChunk(startPosition: startPosition,
                                  tokenCount: tokens.count)
            kv?.advance(slot: slot, by: tokens.count)
            prefillChunkState.markCommitted()
        }
    }

    /// Per-layer tensor views resolved once before the chunk loop.
    struct LayerPrefillQKVViews {
        let inputNorm: TensorView
        let postAttention: TensorView
        /// The router, or nil for a family with no routed mixture (dense).
        let router: TensorView?
        // Softmax-attention layers only (nil on linear-attention layers).
        let q: TensorView?
        let k: TensorView?
        let v: TensorView?
        let o: TensorView?
        let qNorm: TensorView?
        let kNorm: TensorView?
        // Gated-DeltaNet linear-attention layers only.
        let linQKV: TensorView?
        let linZ: TensorView?
        let linA: TensorView?
        let linB: TensorView?
        let linOut: TensorView?
        let linConv: TensorView?
        let linALog: TensorView?
        let linDtBias: TensorView?
        let linNorm: TensorView?
    }

    /// Chunks of at least this many tokens take the matrix projection kernel;
    /// shorter ones go row by row, which rounds differently.
    public static let prefillMatrixProjectionMinimumTokens = 32

    /// Inkling 2's tiled prefill attention takes queries in groups of this
    /// many from the start of the chunk, and its sliding-window layers start
    /// their key tiles at each group's first window. A chunk that starts at a
    /// multiple of it therefore sums in the same order as a one-piece read.
    /// `kInklingFlashQ` in inkling2.metal.
    public static let inklingPrefillQueryTile = 8

    /// `weightBits` is the *role's* width, not the attention slot's: the dense
    /// Qwen 3.5 installs keep k/v at 8 bits with q/o at 4, and the int4-only
    /// batched paths below would read an 8-bit tensor as packed nibbles.
    /// lint:allow-long a dispatch table: one branch per projection kernel
    /// (MPP matmul, batched int4/int8, per-row fallback), each guarded by its
    /// own shape and width conditions and followed by its trace line; a helper
    /// per branch would scatter the conditions that decide which one runs.
    func encodeAffineProjection(commandBuffer: MTLCommandBuffer,
                              family: PrefillProjectionFamily,
                              weightBits: Int,
                              weights: TensorView,
                              x: MTLBuffer,
                              y: MTLBuffer,
                              rows: Int,
                              columns: Int,
                              tokenCount: Int,
                              xStrideElements: Int,
                              yStrideElements: Int,
                              useTwoRowProjection: Bool) throws {
        // A promoted tensor carries no scales or biases, so none of the
        // batched paths below can read it -- they would take the companions
        // from offset zero, which is the file header. Fall straight to the
        // per-row GEMV, which dispatches on dtype.
        //
        // The batching lost here is cheap: every promoted family is among the
        // smallest tensors in the model, which is why they were chosen.
        //
        // Not the dispatches, though: one per token per tensor is 110,000 a
        // 1,833-token Qwen4 prompt (GDN in_proj_a/b, 32 rows, 30 layers). With
        // contiguous rows the batched kernel does the same arithmetic per token
        // in one dispatch.
        if weights.dtype == 1, xStrideElements == columns, yStrideElements == rows {
            tracePrefillProjection("bf16-tokens", family: family, bits: weightBits, dtype: Int(weights.dtype),
                                   rows: rows, columns: columns, tokens: tokenCount)
            try bf16Projection.encodeTokens(commandBuffer: commandBuffer,
                                            weights: weights.buffer,
                                            weightsOffset: Int(weights.offset),
                                            x: x, y: y,
                                            m: UInt32(rows), n: UInt32(columns),
                                            tokenCount: tokenCount)
            return
        }
        if weights.dtype == 1 {
            tracePrefillProjection("bf16-per-row", family: family, bits: weightBits, dtype: Int(weights.dtype),
                                   rows: rows, columns: columns, tokens: tokenCount)
            for row in 0..<tokenCount {
                try encodeRoleGEMV(
                    commandBuffer: commandBuffer,
                    projection: weights,
                    weightBits: weightBits,
                    x: x,
                    xOffset: row * xStrideElements * MemoryLayout<Float16>.stride,
                    y: y,
                    yOffset: row * yStrideElements * MemoryLayout<Float16>.stride,
                    m: UInt32(rows),
                    n: UInt32(columns))
            }
            return
        }
        // The MPP pipeline is compiled for the attention slot's width (4 or 8,
        // both covered by MPPPrefillInt4QMMTests), so any role at that width
        // can take it. Gating on 4 alone sent an 8-bit attention install
        // (Unsloth's UD-MLX layout) to per-row GEMV for every `q`-family
        // projection, GDN in_proj_qkv included: 18.1 s of a 1,822-token
        // prefill against 2.4 s at 4 bits.
        let mppCandidate: MPPPrefillInt4QMM? = weightBits == model.attentionWeightBits
            ? prefillMPPAffineInt4
            : (weightBits == model.qoProjectionWeightBits ? prefillMPPAffineRoleWidth : nil)
        if tokenCount >= Self.prefillMatrixProjectionMinimumTokens,
           family == .q || family == .kv || family == .o,
           let candidate = mppCandidate {
            let path = try candidate.encode(
                commandBuffer: commandBuffer,
                weights: weights.buffer,
                weightsOffset: Int(weights.offset),
                scales: weights.buffer,
                scalesOffset: Int(weights.scaleOffset),
                biases: weights.buffer,
                biasesOffset: Int(weights.biasOffset),
                x: x,
                y: y,
                m: tokenCount,
                n: rows,
                k: columns)
            if path == .affineThreadgroupF16 {
                tracePrefillProjection("mpp", family: family, bits: weightBits, dtype: Int(weights.dtype),
                                       rows: rows, columns: columns, tokens: tokenCount)
                return
            }
        }
        if useTwoRowProjection && tokenCount == 2
            && xStrideElements == columns && yStrideElements == rows {
            if weightBits == 4 {
                try int4.encodeTwoRows(
                    commandBuffer: commandBuffer,
                    weights: weights.buffer,
                    weightsOffset: Int(weights.offset),
                    scales: weights.buffer,
                    scalesOffset: Int(weights.scaleOffset),
                    biases: weights.buffer,
                    biasesOffset: Int(weights.biasOffset),
                    x: x,
                    y: y,
                    m: UInt32(rows),
                    n: UInt32(columns))
            } else {
                try affine!.encodeTwoRows(
                    commandBuffer: commandBuffer,
                    weights: weights.buffer,
                    weightsOffset: Int(weights.offset),
                    scales: weights.buffer,
                    scalesOffset: Int(weights.scaleOffset),
                    biases: weights.buffer,
                    biasesOffset: Int(weights.biasOffset),
                    x: x,
                    y: y,
                    m: UInt32(rows),
                    n: UInt32(columns))
            }
            return
        }
        if weightBits == model.attentionWeightBits,
           PrefillProjectionDispatchPolicy.selectedDispatch(
                for: family,
                chunkTokens: tokenCount) == .qmm {
            tracePrefillProjection("naive-qmm", family: family, bits: weightBits, dtype: Int(weights.dtype),
                                   rows: rows, columns: columns, tokens: tokenCount)
            try prefillQMM.encode(commandBuffer: commandBuffer,
                              weights: weights.buffer,
                              weightsOffset: Int(weights.offset),
                              scales: weights.buffer,
                              scalesOffset: Int(weights.scaleOffset),
                              biases: weights.buffer,
                              biasesOffset: Int(weights.biasOffset),
                              x: x,
                              y: y,
                              t: tokenCount,
                              n: rows,
                              k: columns)
            return
        }
        tracePrefillProjection("per-row-gemv", family: family, bits: weightBits, dtype: Int(weights.dtype),
                               rows: rows, columns: columns, tokens: tokenCount)
        for row in 0..<tokenCount {
            try encodeRoleGEMV(
                commandBuffer: commandBuffer,
                projection: weights,
                weightBits: weightBits,
                x: x,
                xOffset: row * xStrideElements * MemoryLayout<Float16>.stride,
                y: y,
                yOffset: row * yStrideElements * MemoryLayout<Float16>.stride,
                m: UInt32(rows),
                n: UInt32(columns))
        }
    }

    func copyPrefillKV(commandBuffer: MTLCommandBuffer,
                       source: MTLBuffer,
                       destination: (buffer: MTLBuffer, offset: Int, stride: Int),
                       sourceTokenOffset: Int,
                       tokenCount: Int,
                       bytesPerToken: Int) throws {
        guard tokenCount > 0 else { return }
        guard let blit = commandBuffer.makeBlitCommandEncoder() else {
            throw ModelError.residentBufferWrapFailed
        }
        blit.copy(from: source,
                  sourceOffset: sourceTokenOffset * bytesPerToken,
                  to: destination.buffer,
                  destinationOffset: destination.offset,
                  size: tokenCount * bytesPerToken)
        blit.endEncoding()
    }

    func copyPrefillKVToCache(commandBuffer: MTLCommandBuffer,
                              kv: KVCacheManager,
                              layer: Int,
                              startPosition: Int,
                              tokenCount: Int,
                              slot: Int = 0,
                              keySource: MTLBuffer,
                              valueSource: MTLBuffer,
                              bytesPerToken: Int,
                              intoPrefillRing: Bool = false) throws {
        let capacity = intoPrefillRing ? kv.prefillRingCapacity : kv.capacity(layer: layer)
        let physicalStart = startPosition % capacity
        let firstSpan = min(tokenCount, capacity - physicalStart)
        let spans: [(start: Int, count: Int, sourceTokenOffset: Int)] = firstSpan < tokenCount
            ? [(startPosition, firstSpan, 0),
               (startPosition + firstSpan, tokenCount - firstSpan, firstSpan)]
            : [(startPosition, firstSpan, 0)]
        for span in spans {
            let views: (key: KVView, value: KVView) = intoPrefillRing
                ? kv.prefillRingRangeViews(layer: layer, start: span.start,
                                           count: span.count, slot: slot)
                : (kv.keyRangeView(layer: layer, start: span.start, count: span.count, slot: slot),
                   kv.valueRangeView(layer: layer, start: span.start, count: span.count, slot: slot))
            try writePrefillKVSpan(commandBuffer: commandBuffer,
                                   source: keySource,
                                   destination: views.key,
                                   sourceTokenOffset: span.sourceTokenOffset,
                                   tokenCount: span.count,
                                   bytesPerToken: bytesPerToken)
            try writePrefillKVSpan(commandBuffer: commandBuffer,
                                   source: valueSource,
                                   destination: views.value,
                                   sourceTokenOffset: span.sourceTokenOffset,
                                   tokenCount: span.count,
                                   bytesPerToken: bytesPerToken)
        }
    }

    private func writePrefillKVSpan(commandBuffer: MTLCommandBuffer,
                                    source: MTLBuffer,
                                    destination: KVView,
                                    sourceTokenOffset: Int,
                                    tokenCount: Int,
                                    bytesPerToken: Int) throws {
        if destination.precision.isQuantized {
            guard let kvQuantizer else {
                throw ModelError.internalInconsistency(
                    detail: "quantized KV cache has no quantizer")
            }
            let elements = bytesPerToken / MemoryLayout<Float16>.stride
            try kvQuantizer.encode(
                commandBuffer: commandBuffer,
                source: source,
                sourceOffset: sourceTokenOffset * bytesPerToken,
                sourceTokenStrideElements: elements,
                destination: destination,
                tokenCount: tokenCount,
                elementCount: elements)
        } else {
            try copyPrefillKV(commandBuffer: commandBuffer,
                              source: source,
                              destination: (destination.buffer, destination.offset, destination.stride),
                              sourceTokenOffset: sourceTokenOffset,
                              tokenCount: tokenCount,
                              bytesPerToken: bytesPerToken)
        }
    }

    func encodeQuantizedKV(commandBuffer: MTLCommandBuffer,
                                   kv: KVCacheManager,
                                   layer: Int,
                                   position: Int,
                                   slot: Int = 0,
                                   keySource: MTLBuffer,
                                   valueSource: MTLBuffer,
                                   elementCount: Int) throws {
        guard let kvQuantizer else {
            throw ModelError.internalInconsistency(
                detail: "quantized KV cache has no quantizer")
        }
        if kv.keyPrecision.isQuantized {
            try kvQuantizer.encode(
                commandBuffer: commandBuffer,
                source: keySource,
                sourceTokenStrideElements: elementCount,
                destination: kv.keyRangeView(layer: layer, start: position, count: 1,
                                             slot: slot),
                tokenCount: 1,
                elementCount: elementCount)
        }
        if kv.valuePrecision.isQuantized {
            try kvQuantizer.encode(
                commandBuffer: commandBuffer,
                source: valueSource,
                sourceTokenStrideElements: elementCount,
                destination: kv.valueRangeView(layer: layer, start: position, count: 1,
                                               slot: slot),
                tokenCount: 1,
                elementCount: elementCount)
        }
    }


    /// Resolve every layer's tensor views once, before the chunk loop.
    func makeLayerPrefillViews() throws -> [LayerPrefillQKVViews] {
        try (0..<cfg.numLayers).map { L in
            let isFull = cfg.fullAttentionLayerMask[L] == 1
            // A short-convolution layer has none of the attention roles; its
            // own tensors are read where it runs. Treated like a GDN layer here.
            let isLinear = cfg.layerIsLinear(L) || cfg.layerIsShortConv(L)
            let gdn = cfg.layerIsLinear(L)
            return LayerPrefillQKVViews(
                inputNorm: try model.inputNorm(layer: L),
                postAttention: try model.postAttnNorm(layer: L),
                router: cfg.layerHasDenseFFN(L) ? nil : try model.router(layer: L),
                q: isLinear ? nil : try model.qProj(layer: L),
                k: isLinear ? nil : try model.kProj(layer: L),
                v: isLinear ? nil
                    : ((isFull && cfg.attentionKEqV)
                        ? (try model.kProj(layer: L))
                        : (try model.vProj(layer: L))),
                o: isLinear ? nil : try model.oProj(layer: L),
                qNorm: isLinear ? nil : try model.qNorm(layer: L),
                kNorm: isLinear ? nil : try model.kNorm(layer: L),
                linQKV: gdn ? try model.linearInProjQKV(layer: L) : nil,
                linZ: gdn ? try model.linearInProjZ(layer: L) : nil,
                linA: gdn ? try model.linearInProjA(layer: L) : nil,
                linB: gdn ? try model.linearInProjB(layer: L) : nil,
                linOut: gdn ? try model.linearOutProj(layer: L) : nil,
                linConv: gdn ? try model.linearConv1d(layer: L) : nil,
                linALog: gdn ? try model.linearALog(layer: L) : nil,
                linDtBias: gdn ? try model.linearDtBias(layer: L) : nil,
                linNorm: gdn ? try model.linearNorm(layer: L) : nil)
        }
    }

    /// Final norm and lm_head for the last chunk, writing logits or a fused
    /// greedy token depending on the output mode.
    func encodeFinalHead(
        logits: MTLBuffer,
        scratch: PrefillChunkScratchBuffers,
        tokenCount t: Int,
        hiddenSize D: Int,
        rmsEps eps: Float,
        outputMode: PrefillOutputMode
    ) throws {
        let finalNorm = try model.finalNorm()
        let lm = try model.lmHead()
        guard let finalCB = ctx.queue.makeCommandBuffer() else {
            throw ModelError.residentBufferWrapFailed
        }
        if cfg.family == .maxwell, let mhc = mhcKernels, let hPre = mhcHPre, let agg = mhcAggregated {
            try encodeMaxwellPrefillHead(
                finalCB: finalCB, logits: logits, scratch: scratch,
                t: t, D: D, eps: eps, finalNorm: finalNorm, lm: lm,
                mhc: mhc, hPre: hPre, agg: agg)
            return
        }
        if let hc = hyperConnection {
            // The stack ends by collapsing the streams through the
            // model-level mixer, and only the last row feeds the head, so the
            // one-row decode gate serves here. `normed` is free once the last
            // layer has run.
            let rowBytes = D * residualStreamCount * MemoryLayout<Float16>.stride
            try hc.encodeRead(commandBuffer: finalCB,
                              streamsBuffer: scratch.hidden,
                              streamsOffset: (t - 1) * rowBytes,
                              hcNorm: finalNorm.buffer,
                              hcNormOffset: Int(finalNorm.offset),
                              down: gateWeightsPublic(try model.hcMixerDown()),
                              up: gateWeightsPublic(try model.hcMixerUp()),
                              blockInput: scratch.normed, eps: eps)
            try encodeHeadGEMV(commandBuffer: finalCB,
                               weights: lm.buffer, weightsOffset: Int(lm.offset),
                               scales: lm.buffer, scalesOffset: Int(lm.scaleOffset),
                               biases: lm.buffer, biasesOffset: Int(lm.biasOffset),
                               x: scratch.normed, y: logits,
                               m: UInt32(cfg.vocabSize), n: UInt32(D))
            finalCB.commit()
            try waitForCompletion(finalCB)
            recordKernelGPU(role: "prefill_head", finalCB)
            if activationDumpDirectory != nil {
                dumpActivation("prefill_logits", logits, count: cfg.vocabSize,
                               position: 0)
            }
            return
        }
        if outputMode == .greedyIfAvailable, useFusedGreedyHead {
            try fusionHead.encodeGreedyDecode(
                commandBuffer: finalCB,
                hidden: scratch.hidden,
                hiddenOffset: (t - 1) * D * MemoryLayout<Float16>.stride,
                normWeight: finalNorm.buffer,
                normOffset: Int(finalNorm.offset),
                weights: lm.buffer,
                weightsOffset: Int(lm.offset),
                scales: lm.buffer,
                scalesOffset: Int(lm.scaleOffset),
                biases: lm.buffer,
                biasesOffset: Int(lm.biasOffset),
                outToken: greedyTokenBuf,
                d: UInt32(D),
                vocab: UInt32(cfg.vocabSize),
                rmsEps: eps)
        } else {
            try prefillFinalRowHead.encodeLogits(commandBuffer: finalCB,
                                             hiddenBlock: scratch.hidden,
                                             row: t - 1,
                                             rowStrideElements: D,
                                             normWeight: finalNorm.buffer,
                                             normWeightOffset: Int(finalNorm.offset),
                                             weights: lm.buffer,
                                             weightsOffset: Int(lm.offset),
                                             scales: lm.buffer,
                                             scalesOffset: Int(lm.scaleOffset),
                                             biases: lm.buffer,
                                             biasesOffset: Int(lm.biasOffset),
                                             logits: logits,
                                             d: UInt32(D),
                                             vocab: UInt32(cfg.vocabSize),
                                             rmsEps: eps)
        }
        finalCB.commit()
        try waitForCompletion(finalCB)
        if activationDumpDirectory != nil {
            // The head has run and is complete, so these are the numbers the
            // reference's top-k printout compares against.
            dumpActivation("prefill_logits", logits, count: cfg.vocabSize,
                           position: 0)
            dumpActivationPrivate("final_normed", scratch.normed,
                                  count: D, position: 0)
        }
        if outputMode == .greedyIfAvailable, useFusedGreedyHead {
            lastGreedyToken = greedyTokenBuf.contents().load(as: UInt32.self)
        }
    }

    private func encodeMaxwellPrefillHead(
        finalCB: MTLCommandBuffer,
        logits: MTLBuffer,
        scratch: PrefillChunkScratchBuffers,
        t: Int,
        D: Int,
        eps: Float,
        finalNorm: TensorView,
        lm: TensorView,
        mhc: MHCKernels,
        hPre: MTLBuffer,
        agg: MTLBuffer
    ) throws {
        let rowBytes = D * residualStreamCount * MemoryLayout<Float16>.stride
        let headFn = try model.mhcHeadFn()
        let headBase = try model.mhcHeadBase()
        let headScale = try model.mhcHeadScale()
        try mhc.encodeHCHeadWeights(
            commandBuffer: finalCB,
            x: scratch.hidden, xOffset: (t - 1) * rowBytes,
            headFn: headFn.buffer, headFnOffset: Int(headFn.offset),
            isBF16: headFn.dtype == 1,
            headBase: headBase.buffer, headBaseOffset: Int(headBase.offset),
            headScale: headScale,
            outWeights: hPre,
            tokens: 1,
            eps: eps)
        try mhc.encodeAggregate(
            commandBuffer: finalCB,
            x: scratch.hidden, xOffset: (t - 1) * rowBytes,
            hPre: hPre,
            out: agg,
            tokens: 1)
        try rms.encodeBF16W(
            commandBuffer: finalCB,
            x: agg,
            weight: finalNorm.buffer, weightOffset: Int(finalNorm.offset),
            out: scratch.normed, d: UInt32(D), eps: eps)
        try encodeHeadGEMV(
            commandBuffer: finalCB,
            weights: lm.buffer, weightsOffset: Int(lm.offset),
            scales: lm.buffer, scalesOffset: Int(lm.scaleOffset),
            biases: lm.buffer, biasesOffset: Int(lm.biasOffset),
            x: scratch.normed, y: logits,
            m: UInt32(cfg.vocabSize), n: UInt32(D))
        finalCB.commit()
        try waitForCompletion(finalCB)
        recordKernelGPU(role: "prefill_head", finalCB)
        if activationDumpDirectory != nil {
            dumpActivation("prefill_logits", logits, count: cfg.vocabSize, position: 0)
        }
    }

    /// The dense family's prefill FFN.
    ///
    /// The shared-expert block *is* this family's feed-forward network, so this
    /// is that block plus the residual add the MoE tail performs for the shared
    /// branch -- the same arithmetic, without a mixture to route, fetch or
    /// reduce. `sharedExpertGated` is false for the family and its schema has no
    /// gate tensor, so the scalar-gate step the MoE path applies has nothing to
    /// read here.
    func encodeDenseFFNPrefill(
        cb: inout MTLCommandBuffer,
        layer L: Int,
        scratch: PrefillChunkScratchBuffers,
        tokenCount t: Int,
        hiddenSize D: Int
    ) throws {
        // Commit and drain the incoming buffer first: it carries this layer's
        // attention and its MLP entry norm. The MoE stage does the same at the
        // top of its pipeline (it needs the routing readback), and without it
        // the layer's attention work is never submitted -- the buffers below
        // stay zero and the stack produces a zero hidden state, which reads as
        // confident nonsense rather than as an error.
        cb.commit()
        try waitForCompletion(cb)
        guard let sharedCB = ctx.queue.makeCommandBuffer() else {
            throw ModelError.residentBufferWrapFailed
        }
        let sharedProj = try sharedProjections(layer: L)
        try prefillSharedExpert.encodeBlock(commandBuffer: sharedCB,
                                            x: scratch.routedX,
                                            y: scratch.h1,
                                            gate: sharedProj.gate,
                                            up: sharedProj.up,
                                            down: sharedProj.down,
                                            scratchGate: scratch.sharedGateScratch,
                                            scratchUp: scratch.sharedUpScratch,
                                            scratchAct: scratch.sharedActScratch,
                                            queryCount: t,
                                            d: D,
                                            intermediate: cfg.layerIntermediateSize(L),
                                            xStrideElements: D,
                                            yStrideElements: D)
        sharedCB.commit()
        try waitForCompletion(sharedCB)
        recordKernelGPU(role: "prefill_shared_expert", sharedCB)

        guard let tailCB = ctx.queue.makeCommandBuffer() else {
            throw ModelError.residentBufferWrapFailed
        }
        if hyperConnection != nil || mhcKernels != nil {
            try encodeResidualExitPrefill(commandBuffer: tailCB,
                                          hidden: scratch.hidden,
                                          delta: scratch.h1,
                                          sublayer: .mlp, layer: L,
                                          tokens: t)
        } else {
            try elementwise!.encodeResidualAdd(commandBuffer: tailCB,
                                               hidden: scratch.hidden,
                                               delta: scratch.h1,
                                               count: t * D)
        }
        tailCB.commit()
        try waitForCompletion(tailCB)
        recordKernelGPU(role: "prefill_dense_ffn_tail", tailCB)
        if L + 1 < cfg.numLayers {
            guard let nextCB = ctx.queue.makeCommandBuffer() else {
                throw ModelError.residentBufferWrapFailed
            }
            cb = nextCB
        }
    }

    /// Router, routed-expert fetch and the MoE tail for one prefill layer.
    ///
    /// lint:allow-long one layer's MoE stage is a single ordered pipeline:
    /// route readback, expert streaming, tiled phase-1/phase-2, then the
    /// residual tail. It rebinds the command buffer partway through (the
    /// resident buffer wraps between layers), so the stages share mutable
    /// encoding state and cannot be separated without threading it back out.
    func encodeRoutedMoEPrefill(
        cb: inout MTLCommandBuffer,
        layer L: Int,
        views: LayerPrefillQKVViews,
        scratch: PrefillChunkScratchBuffers,
        tokenCount t: Int,
        startPosition: Int,
        hiddenSize D: Int,
        layerStart prefillLayerStart: UInt64,
        routeNanos prefillRouteNanos: inout UInt64,
        tileNanos prefillTileNanos: inout UInt64,
        tailNanos prefillTailNanos: inout UInt64,
        activeExperts prefillActiveExperts: inout UInt64
    ) async throws {
        // A dense model has no routed mixture: its FFN is the shared-expert
        // block, so the router, the readback and the routed tiles do not exist
        // for it. Taken here, at the top, so none of them is encoded.
        if cfg.layerHasDenseFFN(L) {
            try encodeDenseFFNPrefill(cb: &cb, layer: L, scratch: scratch,
                                      tokenCount: t, hiddenSize: D)
            return
        }
        // LFM2's routed layers have no shared expert: no stage, and the tail
        // adds the routed branch alone.
        let runsShared = cfg.layerRunsSharedStage(L)
        guard let routerView = views.router else {
            throw ModelError.internalInconsistency(
                detail: "routed prefill stage reached for a model with no router")
        }
        var prefillRouteEnd = prefillLayerStart
        var prefillTileEnd = prefillLayerStart
        let sandwich = cfg.ffnSandwichNorms
        let perExpertScale: (buffer: any MTLBuffer, offset: Int)
        if sandwich {
            let view = try model.routerPerExpertScale(layer: L)
            perExpertScale = (view.buffer, Int(view.offset))
        } else {
            perExpertScale = (onesPerExpertScale!, 0)
        }
        try prefillRouter.encodeBlock(
                    commandBuffer: cb,
                    weights: routerView.buffer,
                    weightsOffset: Int(routerView.offset),
                    scales: routerView.buffer,
                    scalesOffset: Int(routerView.scaleOffset),
                    biases: routerView.buffer,
                    biasesOffset: Int(routerView.biasOffset),
                    hidden: sandwich ? scratch.routerX : scratch.routedX,
                    effectiveScale: effectiveScaleBuffers[L],
                    perExpertScale: perExpertScale.buffer,
                    perExpertScaleOffset: perExpertScale.offset,
                    outIndices: scratch.routeIDs,
                    outWeights: scratch.routeWeights,
                    queryCount: UInt32(t),
                    numExperts: UInt32(cfg.numExperts),
                    d: UInt32(D),
                    topK: UInt32(cfg.topKExperts),
                    hiddenStrideElements: UInt32(D),
                    selectionBias: cfg.routerSigmoidBias
                        ? try model.routerExpertBias(layer: L).asBufferOffset : nil,
                    routeScale: cfg.family == .inkling2 ? 8.0 : 1.0)

                cb.commit()
                // The SSD is idle while attention runs; start the layer's
                // likely misses now (see PrefillExpertStager).
                try beginPrefillStaging(layer: L, tokenCount: t)
                try waitForCompletion(cb)
                // Prefill had no occupancy instrumentation at all: these buffers
                // never reached recordKernelGPU, so STOWAWAY_KERNEL_STATS reported
                // only the decode tokens of a request and prefill looked idle.
                // Split by layer kind: the Track A go/no-go needs to know how
                // the attention-block time divides between full-attention
                // layers (whole block is ANE-expressible) and Gated-DeltaNet
                // layers (only the dense projections are; the recurrent scan
                // is not representable in a static Core ML graph).
                recordKernelGPU(role: cfg.layerIsLinear(L) ? "prefill_gdn_router"
                                    : "prefill_attn_router", cb)

                let routeCount = t * cfg.topKExperts
                let idPtr = scratch.routeIDs.contents()
                    .bindMemory(to: UInt32.self, capacity: routeCount)
                let weightPtr = scratch.routeWeights.contents()
                    .bindMemory(to: Float16.self, capacity: routeCount)
                // Reused per-chunk host scratch (R38): cleared in place so
                // the routed-tile planner never allocates per chunk.
                routeIDScratch.removeAll(keepingCapacity: true)
                routeWeightScratch.removeAll(keepingCapacity: true)
                routeIDScratch.reserveCapacity(routeCount)
                routeWeightScratch.reserveCapacity(routeCount)
                for i in 0..<routeCount {
                    routeIDScratch.append(min(idPtr[i], UInt32(cfg.numExperts - 1)))
                    routeWeightScratch.append(weightPtr[i])
                }
                if routeTraceFD >= 0 {
                    // Same line format as the decode trace, prefixed with
                    // the token's absolute position, so tail-window routing
                    // can be compared with the response's.
                    let k = cfg.topKExperts
                    for row in 0..<t {
                        recordRouteTrace(layer: L, position: startPosition + row,
                                         experts: routeIDScratch[row * k ..< (row + 1) * k].map { Int($0) })
                    }
                }
                let pairs = PrefillRouter.makeTokenExpertPairs(indices: routeIDScratch,
                                                               weights: routeWeightScratch,
                                                               queryCount: t,
                                                               topK: cfg.topKExperts)
                let schedulerConfig: PrefillRoutedTileSchedulerConfig
                let routeTileExpertCount: Int
                if let slotCount = model.routedExpertActiveSlotCount(layer: L) {
                    guard let fitted = Self.prefillRoutedTileSchedulerConfig.fitting(
                        slotCount: slotCount) else {
                        throw PrefillError.chunkedUnsupported(
                            "prefill routed tiles cannot fit the \(slotCount)-slot expert cache")
                    }
                    schedulerConfig = fitted
                    routeTileExpertCount = fitted.tileExperts
                } else {
                    schedulerConfig = Self.prefillRoutedTileSchedulerConfig
                    routeTileExpertCount = schedulerConfig.tileExperts
                }
                let demandPrefetchActive = prefillDemandPrefetchOverride
                    ?? Self.prefillDemandPrefetchEnabled
                let residentIDs: [Int] = (Self.prefillResidentFirst || demandPrefetchActive)
                    ? try model.routedExpertResidentIDs(layer: L) : []
                let routes = try PrefillMoEGrouping.groupTokenExpertPairs(
                    pairs,
                    queryCount: t,
                    topK: cfg.topKExperts,
                    numExperts: cfg.numExperts,
                    tileExpertCount: routeTileExpertCount,
                    expertSortKeys: Self.prefillResidentFirst
                        ? PrefillMoEGrouping.residentFirstSortKeys(
                            physicalOffsets: model.routedExpertPhysicalOffsets(layer: L),
                            resident: residentIDs)
                        : model.routedExpertPhysicalOffsets(layer: L))
                prefillRouteEnd = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
                prefillRouteNanos &+= prefillRouteEnd - prefillLayerStart
                // One group per *distinct* expert this chunk touches. For a
                // 1-token chunk this is topK; for a speculative 2-token verify
                // it is the union of the two tokens' routes, which is what
                // decides whether the extra row rides along on weights the
                // first row already pulled in or pays for its own.
                prefillActiveExperts &+= UInt64(routes.groups.count)
                // Phase 3.1 (STOWAWAY_PREFILL_DEMAND_PREFETCH=1): on short and
                // medium chunks where pre-router staging did not run, start
                // reading the exact non-resident misses in tile order right
                // before `sharedCB` commits so SSD reads overlap `sharedCB`
                // and the resident-first tiles.
                if demandPrefetchActive,
                   t >= Self.prefillDemandPrefetchMinTokens,
                   let stager = prefillStager,
                   stager.layer != L {
                    let exactMisses = Self.demandPrefetchMissOrder(
                        routes: routes, resident: Set(residentIDs))
                    if !exactMisses.isEmpty {
                        try stager.begin(model: model, device: ctx.device,
                                         layer: L, experts: exactMisses)
                    }
                }

                guard let sharedCB = ctx.queue.makeCommandBuffer() else {
                    throw ModelError.residentBufferWrapFailed
                }
                if runsShared {
                let sharedProj = try sharedProjections(layer: L)
                try prefillSharedExpert.encodeBlock(commandBuffer: sharedCB,
                                                    x: sandwich ? scratch.denseX : scratch.routedX,
                                                    y: scratch.h1,
                                                    gate: sharedProj.gate,
                                                    up: sharedProj.up,
                                                    down: sharedProj.down,
                                                    scratchGate: scratch.sharedGateScratch,
                                                    scratchUp: scratch.sharedUpScratch,
                                                    scratchAct: scratch.sharedActScratch,
                                                    queryCount: t,
                                                    d: D,
                                                    intermediate: cfg.intermediateSize,
                                                    xStrideElements: D,
                                                    yStrideElements: D)
                if sandwich {
                    let postFFN1 = try model.postFFN1(layer: L)
                    try prefillRMS.encodeBF16W(commandBuffer: sharedCB, x: scratch.h1,
                                               weight: postFFN1.buffer,
                                               weightOffset: Int(postFFN1.offset),
                                               out: scratch.h1, t: UInt32(t),
                                               d: UInt32(D), eps: 1e-6)
                }
                if cfg.sharedExpertGated {
                    // out = sigmoid(shared_expert_gate(moeX)) * shared_mlp(moeX),
                    // per chunk row.
                    let gateView = sharedProj.scalarGate!
                    try encodeScalarGateRows(commandBuffer: sharedCB,
                                             view: gateView,
                                             x: scratch.routedX,
                                             y: scratch.h1,
                                             gateScratch: scratch.sharedScalarGate,
                                             rows: t,
                                             n: D)
                }
                }
                sharedCB.commit()
                // The shared expert runs on the GPU while the first tiles'
                // experts are read from the SSD: nothing below reads its
                // output (h1) until the tail, which waits for it first.
                // Waiting here put that GPU time in front of the reads.
                if !Self.prefillSharedOverlap {
                    try waitForCompletion(sharedCB)
                    recordKernelGPU(role: "prefill_shared_expert", sharedCB)
                }

                let metadata = try prefillGroupedMoE.makeStreamedMetadataBuffers(
                    device: ctx.device,
                    routes: routes)
                let routedOffsets = try model.routedExpertOffsets(layer: L)
                struct PendingPrefillTile {
                    let tileIndex: Int
                    let commandBuffer: MTLCommandBuffer
                    let fetch: PrefillStreamedTileFetchResult
                    let argumentBuffer: PrefillStreamedTileArgumentBuffer
                }
                var pendingTiles: [PendingPrefillTile] = []
                var tileLifetime = PrefillStreamedTileSlotLifetime()
                // `withExtendedLifetime` below takes a non-throwing closure,
                // so the wait error is captured here and rethrown after the
                // fetched blobs are released.
                var pendingTileError: Error?
                var tailError: Error?
                func drainOldestPendingTile() throws {
                    guard !pendingTiles.isEmpty else { return }
                    let pending = pendingTiles.removeFirst()
                    withExtendedLifetime((pending.fetch, pending.argumentBuffer)) {
                        do {
                            try waitForCompletion(pending.commandBuffer)
                            recordKernelGPU(role: "prefill_routed_tile",
                                            pending.commandBuffer)
                        } catch {
                            // Rethrown after the fetched blobs are released.
                            pendingTileError = error
                        }
                    }
                    if let error = pendingTileError {
                        pendingTileError = nil
                        throw error
                    }
                    if !pending.fetch.plannedMissSlots.isEmpty {
                        try tileLifetime.complete(tileIndex: pending.tileIndex)
                    }
                }

                let routedTileScheduler = PrefillRoutedTileScheduler(config: schedulerConfig)
                let shortShieldActive = PreadExpertStreamer.shortPrefillShieldEnabled
                    && prefillStager?.layer != L
                    && t < PrefillExpertStager.minimumChunkTokens(for: cfg.family)
                if shortShieldActive,
                   let activeSlots = model.routedExpertActiveSlotCount(layer: L) {
                    let shielded = Self.shortPrefillShieldSet(
                        routeIDs: routeIDScratch,
                        tokenCount: t,
                        topK: cfg.topKExperts,
                        numExperts: cfg.numExperts,
                        activeSlots: activeSlots,
                        tileExpertCount: routeTileExpertCount)
                    try model.beginShortPrefillShield(layer: L, experts: shielded)
                }
                defer {
                    if shortShieldActive {
                        model.endShortPrefillShield(layer: L)
                    }
                }
                for (tileIndex, tile) in routes.tiles.enumerated() {
                    let tileExperts = try PrefillStreamedTileBinding.expertIDs(
                        forTile: tileIndex,
                        routes: routes)
                    let stagedIDs = prefillStager?.stagedExperts(in: tileExperts, layer: L) ?? []
                    // Only experts not already staged go through the cache.
                    let expertIDs = tileExperts.filter { !stagedIDs.contains($0) }
                    var plannedFetch: RoutedExpertFetchPlan?
                    if expertIDs.isEmpty {
                        // Fully staged: no slots to plan or to keep apart.
                    } else if !pendingTiles.isEmpty {
                        let pendingAssignedSlots = pendingTiles.flatMap(\.fetch.plannedAssignedSlots)
                        if !pendingAssignedSlots.isEmpty {
                            let pendingSlots = Set(pendingAssignedSlots)
                            let plan = try model.planRoutedExpertsIfPossible(
                                layer: L,
                                experts: expertIDs,
                                avoidingSlots: pendingSlots)
                            let decision = routedTileScheduler.decide(
                                PrefillRoutedTileSchedulerInput(
                                    hasPendingTile: true,
                                    pendingDepth: pendingTiles.count,
                                    pendingAssignedSlots: pendingAssignedSlots,
                                    avoidingSlotPlanAvailable: plan != nil))
                            switch decision {
                            case .prefetchNext:
                                guard let plan else {
                                    throw ModelError.indexCorrupt(
                                        detail: "routed tile scheduler requested missing plan")
                                }
                                plannedFetch = plan
                            case .drainBeforeIssue:
                                try drainOldestPendingTile()
                            case .issueWithoutPending:
                                throw ModelError.indexCorrupt(
                                    detail: "routed tile scheduler ignored pending tile")
                            }
                        } else {
                            let decision = routedTileScheduler.decide(
                                PrefillRoutedTileSchedulerInput(
                                    hasPendingTile: true,
                                    pendingDepth: pendingTiles.count,
                                    pendingAssignedSlots: [],
                                    avoidingSlotPlanAvailable: false))
                            switch decision {
                            case .drainBeforeIssue:
                                try drainOldestPendingTile()
                            case .issueWithoutPending, .prefetchNext:
                                throw ModelError.indexCorrupt(
                                    detail: "routed tile scheduler failed to drain empty-slot pending tile")
                            }
                        }
                    } else {
                        let decision = routedTileScheduler.decide(
                            PrefillRoutedTileSchedulerInput(
                                hasPendingTile: false,
                                pendingAssignedSlots: [],
                                avoidingSlotPlanAvailable: false))
                        switch decision {
                        case .issueWithoutPending:
                            break
                        case .prefetchNext, .drainBeforeIssue:
                            throw ModelError.indexCorrupt(
                                detail: "routed tile scheduler requested pending action without pending tile")
                        }
                    }
                    let stagedViews = try await prefillStager?.views(for: stagedIDs, layer: L) ?? [:]
                    let fetch = try await PrefillStreamedTileBinding.fetchBindingForTile(
                        model: model,
                        layer: L,
                        tileIndex: tileIndex,
                        routes: routes,
                        plannedFetch: plannedFetch,
                        avoidingSlots: Set(pendingTiles.flatMap(\.fetch.plannedAssignedSlots)),
                        staged: stagedViews)
                    try fetch.binding.validateCoversPairs(routes.sortedPairs,
                                                          pairStart: Int(tile.pairStart),
                                                          pairCount: Int(tile.pairCount))
                    if !fetch.plannedMissSlots.isEmpty {
                        try tileLifetime.begin(tileIndex: tileIndex,
                                               plannedSlots: fetch.plannedMissSlots)
                    }
                    let argumentBuffer = try prefillGroupedMoE.makeStreamedArgumentBuffer(
                        device: ctx.device,
                        binding: fetch.binding)
                    let layerNVFP4 = routedExpertNVFP4.indices.contains(L) && routedExpertNVFP4[L]
                    let layerGGUF = routedExpertGGUF.indices.contains(L) ? routedExpertGGUF[L] : nil
                    let streamedParams = PrefillGroupedRoutedMoEStreamedParams(
                        pairStart: tile.pairStart,
                        pairCount: tile.pairCount,
                        d: UInt32(D),
                        routedIntermediate: UInt32(cfg.moeIntermediateSize),
                        topK: UInt32(cfg.topKExperts),
                        hiddenStrideElements: UInt32(D),
                        binding: fetch.binding,
                        offsets: routedOffsets)
                    guard let tileCB = ctx.queue.makeCommandBuffer() else {
                        throw ModelError.residentBufferWrapFailed
                    }
                    let sgmmEncoded = try prefillGroupedMoE.encodeStreamedSgmm(
                        commandBuffer: tileCB,
                        hidden: scratch.routedX,
                        sortedPairs: metadata.sortedPairs,
                        hostPairs: routes.sortedPairs,
                        routePartials: scratch.routePartials,
                        argumentBuffer: argumentBuffer,
                        binding: fetch.binding,
                        params: streamedParams,
                        nvfp4: layerNVFP4,
                        gguf: layerGGUF)
                    if !sgmmEncoded && (layerNVFP4 || layerGGUF != nil) {
                        // The batched kernels below read affine experts only.
                        throw ModelError.internalInconsistency(
                            detail: "layer \(L): NVFP4 and GGUF experts need the simdgroup-matrix prefill kernels "
                                + "(STOWAWAY_ROUTED_SGMM=0, or a shape they do not cover)")
                    }
                    if !sgmmEncoded {
                    _ = try prefillGroupedMoE.encodeStreamedBatched(
                        commandBuffer: tileCB,
                        hidden: scratch.routedX,
                        sortedPairs: metadata.sortedPairs,
                        routePartials: scratch.routePartials,
                        gateUpActScratch: scratch.routedGateUpActScratch,
                        downScratch: scratch.routedDownScratch,
                        argumentBuffer: argumentBuffer,
                        binding: fetch.binding,
                        params: streamedParams,
                        pairMicrobatchRows: scratch.layout.routedPairMicrobatchRows)
                    }
                    tileCB.commit()
                    pendingTiles.append(PendingPrefillTile(tileIndex: tileIndex,
                                                           commandBuffer: tileCB,
                                                           fetch: fetch,
                                                           argumentBuffer: argumentBuffer))
                    while pendingTiles.count > schedulerConfig.maxPendingDepth {
                        try drainOldestPendingTile()
                    }
                }
                while !pendingTiles.isEmpty {
                    try drainOldestPendingTile()
                }
                prefillTileEnd = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
                prefillTileNanos &+= prefillTileEnd - prefillRouteEnd
                guard let tailCB = ctx.queue.makeCommandBuffer() else {
                    throw ModelError.residentBufferWrapFailed
                }
                try prefillMoE.encodeReduceTokenMajor(commandBuffer: tailCB,
                                                  routePartials: scratch.routePartials,
                                                  routeWeights: scratch.routeWeights,
                                                  h2: scratch.h2,
                                                  queryCount: UInt32(t),
                                                  topK: UInt32(cfg.topKExperts),
                                                  d: UInt32(D))
                if sandwich, let prefillLayerTail {
                    let postFFN2 = try model.postFFN2(layer: L)
                    let postFFN = try model.postFFN(layer: L)
                    let d32 = UInt32(D)
                    try prefillLayerTail.encode(
                        commandBuffer: tailCB, h2: scratch.h2, h1: scratch.h1,
                        hidden: scratch.hidden,
                        postFFN2Weight: postFFN2.buffer,
                        postFFN2WeightOffset: Int(postFFN2.offset),
                        postFFNWeight: postFFN.buffer,
                        postFFNWeightOffset: Int(postFFN.offset),
                        queryCount: UInt32(t), d: d32,
                        h2StrideElements: d32, h1StrideElements: d32,
                        hiddenStrideElements: d32, eps: 1e-6,
                        layerScalar: sandwichLayerScalars[L])
                } else if cfg.hyperConnections.enabled {
                    // The gated write injects one block output per stream, so
                    // the two MLP branches are summed first and written once.
                    // Adding them separately would apply the inject gate
                    // twice.
                    try elementwise!.encodeResidualAdd(commandBuffer: tailCB,
                                                   hidden: scratch.h2,
                                                   delta: scratch.h1,
                                                   count: t * D)
                    try encodeResidualExitPrefill(commandBuffer: tailCB,
                                                  hidden: scratch.hidden,
                                                  delta: scratch.h2,
                                                  sublayer: .mlp, layer: L,
                                                  tokens: t)
                } else if cfg.family == .inkling2 {
                    // Inkling 2 MoE output in scratch.h2 is passed through mlpSConv
                    // and added to hidden by runInkling2LayerPrefill.
                } else {
                    // Plain pre-norm tail: hidden += gated shared branch
                    // + routed branch.
                    if runsShared {
                    try elementwise!.encodeResidualAdd(commandBuffer: tailCB,
                                                   hidden: scratch.hidden,
                                                   delta: scratch.h1,
                                                   count: t * D)
                    }
                    try elementwise!.encodeResidualAdd(commandBuffer: tailCB,
                                                   hidden: scratch.hidden,
                                                   delta: scratch.h2,
                                                   count: t * D)
                }
                if Self.prefillSharedOverlap {
                    try waitForCompletion(sharedCB)
                    recordKernelGPU(role: "prefill_shared_expert", sharedCB)
                }
                tailCB.commit()
                // Overlap prompt-aware cache seeding (memcpy from staged prefill
                // buffers into cache slots, 0 extra SSD reads) with tailCB on GPU.
                // Always clear the stager's active layer binding once seeding
                // finishes (even if seeding is off or throws) so a subsequent
                // short unstaged chunk cannot match this layer's stale state.
                // Capture any error so `tailCB` is always awaited with
                // `metadata` kept alive before unwinding.
                var seedError: Error?
                do {
                    try seedCacheAfterPrefillLayer(layer: L, tokenCount: t)
                    if prefillStager?.layer == L {
                        try prefillStager?.finishLayer()
                    }
                } catch {
                    seedError = error
                    if prefillStager?.layer == L {
                        try? prefillStager?.finishLayer()
                    }
                }
                withExtendedLifetime(metadata) {
                    do {
                        try waitForCompletion(tailCB)
                        recordKernelGPU(role: "prefill_moe_reduce", tailCB)
                    } catch {
                        // Rethrown after `metadata` is released.
                        tailError = error
                    }
                }
                if let error = tailError ?? seedError {
                    tailError = nil
                    throw error
                }
                if activationDumpActive(position: startPosition), L <= dumpLayerLimit {
                    dumpActivationPrivate("L\(L)_shared_out", scratch.h1, count: t * D, position: startPosition)
                    dumpActivationPrivate("L\(L)_routed_out", scratch.h2, count: t * D, position: startPosition)
                    dumpActivationPrivate("L\(L)_route_partials", scratch.routePartials, count: t * cfg.topKExperts * D, position: startPosition)
                    dumpActivationPrivate("L\(L)_gate_up_act", scratch.routedGateUpActScratch, count: scratch.layout.routedGateUpActElements, position: startPosition)
                }
                if L + 1 < cfg.numLayers || cfg.family == .inkling2 {
                    guard let nextCB = ctx.queue.makeCommandBuffer() else {
                        throw ModelError.residentBufferWrapFailed
                    }
                    cb = nextCB
                }
                prefillTailNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - prefillTileEnd
    }

    /// Seeds the layer's expert cache from `PrefillExpertStager` buffers (when
    /// staging ran) or applies recency-weighted counts (on short prefills),
    /// using the exact prompt routing already read back in `routeIDScratch`.
    /// Runs while `tailCB` executes on the GPU; issues zero additional SSD reads.
    func seedCacheAfterPrefillLayer(layer L: Int, tokenCount t: Int) throws {
        guard TempoTuning.prefillSeed, t > 0, cfg.numExperts > 0 else { return }
        let k = cfg.topKExperts
        guard routeIDScratch.count >= t * k else { return }
        let invT = 1.0 / Double(max(1, t))
        var scores = [Double](repeating: 0, count: cfg.numExperts)
        var sumRecency = 0.0
        for pos in 0..<t {
            let rec = exp(-3.0 * Double(t - 1 - pos) * invT)
            sumRecency += rec
            let base = pos * k
            for r in 0..<k {
                let e = Int(routeIDScratch[base + r])
                if e >= 0 && e < scores.count {
                    scores[e] += rec * Double(TempoTuning.rankWeight(r))
                }
            }
        }
        if let stager = prefillStager, stager.layer == L {
            let stagedPointers = try stager.completedPointers(forLayer: L)
            _ = try model.seedRoutedExpertsFromPrefill(
                layer: L, scores: scores, sumRecency: sumRecency,
                stagedPointers: stagedPointers)
        } else if t >= 1 {
            try model.boostRoutedExpertsFromShortPrefill(
                layer: L, scores: scores, sumRecency: sumRecency, tokenCount: t)
        }
    }

    /// Picks the top prompt-selected experts to shield in L1 during an
    /// unstaged short-prompt prefill (`t < minimumChunkTokens`). Leaves
    /// headroom (`min(tileExpertCount, max(1, activeSlots / 4))`) when the
    /// prompt touches more distinct experts than fit in L1 so later tail tiles
    /// churn only inside unshielded slots instead of evicting hot prompt
    /// experts before Decode Token 1.
    static func shortPrefillShieldSet(routeIDs: [UInt32],
                                      tokenCount t: Int,
                                      topK k: Int,
                                      numExperts: Int,
                                      activeSlots: Int,
                                      tileExpertCount: Int) -> Set<Int> {
        guard t > 0, k > 0, numExperts > 0, activeSlots > 0,
              routeIDs.count >= t * k else { return [] }
        let invT = 1.0 / Double(max(1, t))
        var scores = [Double](repeating: 0, count: numExperts)
        for pos in 0..<t {
            let rec = exp(-3.0 * Double(t - 1 - pos) * invT)
            let base = pos * k
            for r in 0..<k {
                let e = Int(routeIDs[base + r])
                if e >= 0 && e < numExperts {
                    scores[e] += rec * Double(TempoTuning.rankWeight(r))
                }
            }
        }
        var active: [(id: Int, score: Double)] = []
        active.reserveCapacity(min(numExperts, t * k))
        for e in 0..<numExperts where scores[e] > 0 {
            active.append((e, scores[e]))
        }
        guard !active.isEmpty else { return [] }
        let cap: Int
        if active.count <= activeSlots {
            cap = active.count
        } else {
            let reserve = min(max(1, tileExpertCount), max(1, activeSlots / 4))
            cap = max(0, activeSlots - reserve)
        }
        guard cap > 0 else { return [] }
        active.sort { a, b in
            a.score != b.score ? a.score > b.score : a.id < b.id
        }
        return Set(active.prefix(cap).map(\.id))
    }

    /// Issues this layer's staged reads: the experts not resident in its
    /// cache, in the order the resident-first tiles will consume them. Only
    /// for chunks long enough to route nearly every expert; shorter chunks
    /// clear any leftover layer binding so they never read stale staging state.
    func beginPrefillStaging(layer L: Int, tokenCount t: Int) throws {
        guard let stager = prefillStager, cfg.numExperts > 0 else { return }
        guard t >= PrefillExpertStager.minimumChunkTokens(for: cfg.family) else {
            if stager.layer != -1 {
                try stager.finishLayer()
            }
            return
        }
        let resident = Set(try model.routedExpertResidentIDs(layer: L))
        let offsets = model.routedExpertPhysicalOffsets(layer: L)
        let order = (0..<cfg.numExperts)
            .filter { !resident.contains($0) }
            .sorted { offsets[$0] < offsets[$1] }
        try stager.begin(model: model, device: ctx.device, layer: L, experts: order)
    }

    /// STOWAWAY_SEQUENTIAL_PREFILL=1: every family prefills one token at a
    /// time through the decode step -- the oracle a batched path is checked
    /// against, far too slow to ship.
    static let sequentialPrefill =
        ProcessInfo.processInfo.environment["STOWAWAY_SEQUENTIAL_PREFILL"] == "1"

    /// One LFM2 short-convolution block over a prefill chunk: in_proj into
    /// `q` (`[t, 3D]`), the gated causal conv into `normed` (free once in_proj
    /// has read it), out_proj into `h1`, where the attention output goes.
    func encodeShortConvPrefill(cb: MTLCommandBuffer, layer L: Int,
                                scratch: PrefillChunkScratchBuffers,
                                tokenCount t: Int, hiddenSize D: Int, slot: Int) throws {
        guard let shortConv, let shortConvState else {
            throw ModelError.internalInconsistency(
                detail: "layer \(L) is a short convolution but the runner built none")
        }
        try encodeAffineProjection(commandBuffer: cb, family: .q,
                                   weightBits: model.shortConvWeightBits,
                                   weights: try model.shortConvInProj(layer: L),
                                   x: scratch.normed, y: scratch.q,
                                   rows: 3 * D, columns: D, tokenCount: t,
                                   xStrideElements: D, yStrideElements: 3 * D,
                                   useTwoRowProjection: false)
        try shortConv.encodePrefill(commandBuffer: cb, bcx: scratch.q,
                                    kernel: try model.shortConvKernel(layer: L),
                                    state: shortConvState.state(layer: L, slot: slot),
                                    out: scratch.normed, outStride: D,
                                    d: D, kernelSize: cfg.shortConvKernelSize, tokens: t)
        try encodeAffineProjection(commandBuffer: cb, family: .o,
                                   weightBits: model.shortConvWeightBits,
                                   weights: try model.shortConvOutProj(layer: L),
                                   x: scratch.normed, y: scratch.h1,
                                   rows: D, columns: D, tokenCount: t,
                                   xStrideElements: D, yStrideElements: D,
                                   useTwoRowProjection: false)
    }

    /// STOWAWAY_PREFILL_SHARED_OVERLAP=0 waits for the shared expert before
    /// the routed tiles start reading experts, for an A/B on one build.
    static let prefillSharedOverlap =
        ProcessInfo.processInfo.environment["STOWAWAY_PREFILL_SHARED_OVERLAP"] != "0"

    /// STOWAWAY_PREFILL_RESIDENT_FIRST=0 visits a chunk's routed experts in
    /// plain file order instead of resident-first, for an A/B on one build.
    static let prefillResidentFirst =
        ProcessInfo.processInfo.environment["STOWAWAY_PREFILL_RESIDENT_FIRST"] != "0"

    /// STOWAWAY_PREFILL_DEMAND_PREFETCH=1 (default 0): after router readback
    /// on short/medium chunks where pre-router staging was skipped, kick off
    /// exact non-resident miss prefetches in tile order before `sharedCB`
    /// commits so SSD fetches overlap `sharedCB` and resident tiles.
    static let prefillDemandPrefetchEnvironmentKey = "STOWAWAY_PREFILL_DEMAND_PREFETCH"
    static let prefillDemandPrefetchEnabled =
        prefillDemandPrefetchFlag(environment: ProcessInfo.processInfo.environment)
    static let prefillDemandPrefetchMinTokens: Int = {
        guard let raw = ProcessInfo.processInfo.environment["STOWAWAY_PREFILL_DEMAND_PREFETCH_MIN"],
              let value = Int(raw) else { return 16 }
        return max(1, value)
    }()

    static func prefillDemandPrefetchFlag(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        environment[prefillDemandPrefetchEnvironmentKey] == "1"
    }

    /// Returns the non-resident experts in `routes` in exact tile consumption
    /// order so `PrefillExpertStager` issues zero speculative/wasted reads.
    static func demandPrefetchMissOrder(routes: PrefillMoEGroupedRoutes,
                                        resident: Set<Int>) -> [Int] {
        routes.groups.compactMap { group in
            let id = Int(group.expert)
            return resident.contains(id) ? nil : id
        }
    }

    /// One layer's prefill pass over one chunk.
    ///
    /// Extracted verbatim from the layer loop so the loops can be inverted:
    /// layer-major prefill runs this for every chunk of a band before moving
    /// to the next layer, which is what makes each layer's experts stream once
    /// instead of once per chunk. Everything here is per (layer, chunk) except
    /// `scratch.hidden`, which is the residual and therefore the one buffer the
    /// caller must supply per chunk rather than per pass.
    private func runPrefillLayer(
        _ L: Int,
        cb: inout MTLCommandBuffer,
        scratch: PrefillChunkScratchBuffers,
        layerViews: [LayerPrefillQKVViews],
        tokens: ArraySlice<Int32>,
        startPosition: Int,
        t: Int,
        D: Int,
        eps: Float,
        useTwoRowProjection: Bool,
        snapshotGDNAfterFirstToken: Bool,
        aneChunk: ANEPrefillAttention?,
        pairRoutedMoE: Bool,
        prefillRouteNanos: inout UInt64,
        prefillTileNanos: inout UInt64,
        prefillTailNanos: inout UInt64,
        prefillActiveExperts: inout UInt64,
        slot: Int = 0
    ) async throws {
        try Task.checkCancellation()
        let prefillLayerStart = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        model.beginOpeningRoutedExpertStreamer(layer: L)
        let views = layerViews[L]
        let isLinear = cfg.layerIsLinear(L)
        let isFull = cfg.fullAttentionLayerMask[L] == 1
        let headDim = isFull ? cfg.fullHeadDim : cfg.headDim
        let numKVHeads = isFull ? cfg.numFullKVHeads : cfg.numKVHeads
        let qDim = cfg.numHeads * headDim
        let kvDim = numKVHeads * headDim

        if cfg.ple.layerIndices.contains(L) {
            try encodePLEPrefill(commandBuffer: cb,
                                 hidden: scratch.hidden,
                                 layer: L, tokens: t, eps: eps)
        }
        try encodeResidualEntryPrefill(commandBuffer: cb,
                                       hidden: scratch.hidden,
                                       norm: views.inputNorm,
                                       out: scratch.normed,
                                       sublayer: .attention, layer: L,
                                       tokens: t, eps: eps)
        if slot == 0, let shadow = dflashShadow, let tap = shadow.drafter.tapIndex(forTargetLayer: L) {
            try shadow.drafter.encodeTapCopy(cb, tap: tap, src: scratch.normed, rows: t, start: startPosition)
        }
        // The indexer caches a key for every prefilled token, in or out
        // of the dense-exact window: decode crossing the boundary later
        // must not find holes behind it.
        let qsaSelection = try encodeQSAPrefill(
            cb: &cb, blockInput: scratch.normed,
            layer: L, startPosition: startPosition,
            tokens: t, slot: slot,
            hostReadsSelection: aneChunk?.coveredLayers.contains(L) == true,
            eps: eps)
        if cfg.layerIsShortConv(L) {
            try encodeShortConvPrefill(cb: cb, layer: L, scratch: scratch,
                                       tokenCount: t, hiddenSize: D, slot: slot)
        } else if isLinear {
            try encodeLinearAttentionPrefill(
                cb: cb, layer: L, views: views, scratch: scratch,
                tokenCount: t, hiddenSize: D,
                snapshotGDNAfterFirstToken: snapshotGDNAfterFirstToken,
                useTwoRowProjection: useTwoRowProjection,
                slot: slot)
        } else if let ane = aneChunk, ane.coveredLayers.contains(L) {
            // The indexer's selection is computed above for this layer whether
            // it runs here or on the GPU; the ANE has to be fed the same
            // choice, or it attends to keys the model drops.
            try await runANEFullAttentionPrefill(
                ane: ane, cb: &cb, layer: L, scratch: scratch,
                tokenCount: t, hiddenSize: D,
                startPosition: startPosition, kvDim: kvDim,
                selection: qsaSelection)
        } else {
            try encodeFullAttentionPrefill(
                cb: cb, layer: L, views: views, scratch: scratch,
                tokenCount: t, hiddenSize: D, startPosition: startPosition,
                isFull: isFull, headDim: headDim, numKVHeads: numKVHeads,
                qDim: qDim, kvDim: kvDim, rmsEps: eps,
                useTwoRowProjection: useTwoRowProjection,
                keepMask: qsaSelection,
                slot: slot)
        }
        try encodePostAttentionPrefill(cb: cb, layer: L, views: views,
                                       scratch: scratch, tokens: t,
                                       hiddenSize: D, eps: eps)
        if activationDumpActive(position: startPosition), L <= dumpLayerLimit {
            dumpActivationDeferred("L\(L)_attn_out", scratch.attentionOutput,
                                   count: t * qDim, position: startPosition)
            dumpActivationDeferred("L\(L)_after_o", scratch.h1,
                                   count: t * D, position: startPosition)
            dumpActivationDeferred("L\(L)_after_attn", scratch.hidden,
                                   count: t * D, position: startPosition)
        }
        if activationDumpActive(position: startPosition), L <= dumpLayerLimit {
            dumpActivationDeferred("L\(L)_routedX", scratch.routedX,
                                   count: t * D, position: startPosition)
        }
        if pairRoutedMoE, t == 2 {
            try await encodeRoutedMoEVerifyPair(
                cb: &cb, layer: L, views: views, scratch: scratch,
                hiddenSize: D)
        } else {
            try await encodeRoutedMoEPrefill(
                cb: &cb, layer: L, views: views, scratch: scratch,
                tokenCount: t, startPosition: startPosition, hiddenSize: D,
                layerStart: prefillLayerStart,
                routeNanos: &prefillRouteNanos,
                tileNanos: &prefillTileNanos,
                tailNanos: &prefillTailNanos,
                activeExperts: &prefillActiveExperts)
        }
        // The stage above awaits its own command buffers, so the layer's output
        // hidden is complete here. This is the number a reference dump compares
        // against (`layerN`), which is what localizes a wrong stage to a layer.
        if activationDumpActive(position: startPosition), L <= dumpLayerLimit {
            dumpActivationPrivate("L\(L)_after", scratch.hidden,
                                  count: t * D, position: startPosition)
            flushDeferredDumps()
        }
    }
}

extension RealForwardRunner {
    /// The step between attention and the MLP for one prefill chunk: Gemma's
    /// sandwich-norm setup (hidden += norm(attention), then the dense,
    /// routed and router inputs), or the plain residual exit and MLP entry.
    /// The attention output sits in `scratch.h1`.
    func encodePostAttentionPrefill(cb: MTLCommandBuffer,
                                    layer L: Int,
                                    views: LayerPrefillQKVViews,
                                    scratch: PrefillChunkScratchBuffers,
                                    tokens t: Int,
                                    hiddenSize D: Int,
                                    eps: Float) throws {
        if cfg.ffnSandwichNorms, let prefillPostAttentionSetup {
            // Gemma: hidden += norm(attention) per row, then the dense,
            // routed and router inputs. The attention output sits in h1.
            let preFFN = try model.preFFN(layer: L)
            let preFFN2 = try model.preFFN2(layer: L)
            let d32 = UInt32(D)
            try prefillPostAttentionSetup.encode(
                commandBuffer: cb, hidden: scratch.hidden, attn: scratch.h1,
                denseX: scratch.denseX, routedX: scratch.routedX, routerX: scratch.routerX,
                postAttentionWeight: views.postAttention.buffer,
                postAttentionWeightOffset: Int(views.postAttention.offset),
                preFFNWeight: preFFN.buffer, preFFNWeightOffset: Int(preFFN.offset),
                preFFN2Weight: preFFN2.buffer, preFFN2WeightOffset: Int(preFFN2.offset),
                queryCount: UInt32(t), d: d32,
                hiddenStrideElements: d32, attnStrideElements: d32,
                denseStrideElements: d32, routedStrideElements: d32,
                routerStrideElements: d32, eps: eps)
        } else {
        // Plain pre-norm residual block: hidden += attention branch,
        // then one post-attention norm feeds router, shared expert,
        // and routed phase 1 (routedX doubles as moeX).
        try encodeResidualExitPrefill(commandBuffer: cb,
                                      hidden: scratch.hidden,
                                      delta: scratch.h1,
                                      sublayer: .attention, layer: L,
                                      tokens: t)
        try encodeResidualEntryPrefill(commandBuffer: cb,
                                       hidden: scratch.hidden,
                                       norm: views.postAttention,
                                       out: scratch.routedX,
                                       sublayer: .mlp, layer: L,
                                       tokens: t, eps: eps)
        }
    }
}

/// STOWAWAY_PROJ_TRACE=1: log, once per shape, which kernel a prefill
/// projection took, so a per-row fallback on a hot path is visible.
private let prefillProjectionTraceEnabled =
    ProcessInfo.processInfo.environment["STOWAWAY_PROJ_TRACE"] == "1"
private let prefillProjectionTraceLock = NSLock()
nonisolated(unsafe) private var prefillProjectionTraceSeen = Set<String>()

func tracePrefillProjection(_ path: String, family: PrefillProjectionFamily,
                            bits: Int, dtype: Int, rows: Int, columns: Int, tokens: Int) {
    guard prefillProjectionTraceEnabled, tokens > 2 else { return }
    let key = "\(path) \(family) bits=\(bits) dtype=\(dtype) \(rows)x\(columns)"
    prefillProjectionTraceLock.lock()
    let isNew = prefillProjectionTraceSeen.insert(key).inserted
    prefillProjectionTraceLock.unlock()
    if isNew {
        StandardError.write(Data("Stowaway proj-trace \(key) tokens=\(tokens)\n".utf8))
    }
}
