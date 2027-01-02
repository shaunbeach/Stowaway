import Foundation
import StowawayFormat
import Metal
import QuartzCore

/// Single-token decode: the layer loop, both attention encoders, and the hit/fixup routed-MoE stage.
extension RealForwardRunner {
    public func produce(token: Int32, position: Int, into logits: MTLBuffer) async throws {
        try await produce(token: token, position: position, slot: 0, into: logits)
    }

    /// Decode one token for sequence `slot`. Slot 0 is the single-sequence path
    /// every existing caller takes; another slot reads and writes that slot's
    /// own KV region and GDN state, so a batched step can advance several
    /// sequences through one runner without aliasing.
    public func produce(token: Int32, position: Int, slot: Int,
                        into logits: MTLBuffer) async throws {
        try await forwardStepGate.acquire()
        do {
            // Checked under the gate: the commit state is runner-wide, so
            // another slot's in-flight prefill is only visible here, not before
            // the gate.
            try prefillChunkState.requireClean(operation: "produce")
            // Images enter through the chunked prefill only; a token-at-a-time
            // prefill would silently drop them.
            if slot == 0, pendingVision != nil {
                throw VisionError.unsupportedPrefill("images need the chunked prefill")
            }
            try await produceToken(token: token,
                                   position: position,
                                   slot: slot,
                                   into: logits,
                                   emitHead: true,
                                   outputMode: .greedyIfAvailable)
        } catch {
            await forwardStepGate.release()
            throw error
        }
        await forwardStepGate.release()
    }

    /// lint:allow-long the orchestrator for one decode step, in the same
    /// shape as executePrefillChunk: embed, the per-layer dispatch, the head.
    func produceToken(token: Int32,
                              position: Int,
                              slot: Int,
                              into logits: MTLBuffer,
                              emitHead: Bool,
                              outputMode: PrefillOutputMode,
                              forceExact: Bool = false) async throws {
        resetLastTokenTempoState()
        let captureRollbackCheckpoint = isTempoRollbackActive
            && !forceExact
            && slot == 0
            && !dflashVerifying
        AppleSiliconThreading.pinCurrentThreadToPCore(
            affinityTag: AppleSiliconThreading.decodeAffinityTag)
        CausalProfiler.recordGlobal(.tokenStart,
                                    layer: CausalProfiler.globalLayerSentinel,
                                    aux0: UInt32(max(0, position)))
        defer {
            CausalProfiler.recordGlobal(.tokenEnd,
                                        layer: CausalProfiler.globalLayerSentinel,
                                        aux0: UInt32(max(0, position)))
        }
        let tPreamble = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        let kvPosition = kv?.position(slot: slot) ?? 0
        guard kvPosition == position else {
            throw PrefillError.prefillCursorMismatch(
                "produce cursor \(kvPosition) != position \(position) for slot \(slot)")
        }
        // Decode must not share RAM with an idle ANE context (Track A):
        // prompts that end exactly on a chunk boundary reach here with the
        // last model still resident. No-op when ANE prefill is off or empty.
        let handoverStart = PreadExpertStreamer.wireTraceEnabled
            ? clock_gettime_nsec_np(CLOCK_UPTIME_RAW) : 0
        let tRelease = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        anePrefill?.releaseModels()
        totalPreambleReleaseNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tRelease
        if PreadExpertStreamer.wireTraceEnabled, handoverStart != 0 {
            let ms = Double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
                            - handoverStart) / 1e6
            if ms > 1 {
                StandardError.write(Data(
                    "[wire] releaseModels \(String(format: "%.1f", ms)) ms\n".utf8))
            }
        }
        // Snapshot expert I/O at the handover so decode's share can be
        // separated from prefill's. The two phases stream through the same
        // cache, so a whole-request total cannot answer whether ANE prefill
        // leaves decode re-reading experts -- which is the standing claim
        // ("94% more expert I/O after ANE prefill") that has never been
        // tested directly.
        if Self.decodeIOTraceEnabled, decodeIOBaseline == nil {
            decodeIOBaseline = model.routedExpertStatistics()
        }
        // Wire the slot cache for decode. Unwired, unrelated memory churn can
        // reclaim the budget and decode then re-reads routed experts from SSD
        // for the rest of the request -- measured at 94% more expert I/O after
        // ANE prefill.
        //
        // This is the only place the cache is ever wired: the release at
        // prefill start is a no-op (see there). Wiring costs ~136 ms for
        // 4.2 GiB across 40 layers, so it is not itself a decode cost --
        // wiring at allocation instead measured identically (-28.5% against
        // -27.9% for 4-bit ANE decode), which is why no wiring policy ships.
        let tPin = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        // Wire once per generation, retrying only while a wire was partial.
        // Calling into the model every token measured 21-125 ms per token
        // on Qwen3.8 4-bit under memory pressure (pre_pin_ms), with no
        // mlock and no queue wait inside it.
        // The model returns early once every opened layer is wired; the walk
        // only runs after an unpin, a partial wire, or a newly opened layer.
        model.setExpertCachePinned(true)
        let tReserve = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        totalPreamblePinNanos &+= tReserve - tPin
        totalPreambleReleaseNanos = model.expertCachePinQueueWaitNanos
        try reserveStores(tokens: position + 1, slot: slot)
        totalPreambleReserveNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tReserve
        guard position < maxContext else {
            throw PrefillError.prefillCursorMismatch(
                "produce position \(position) exceeds maxContext \(maxContext)")
        }
        if cfg.family == .inkling2 {
            if decodeIOBaseline == nil {
                decodeIOBaseline = model.routedExpertStatistics()
            }
            if captureRollbackCheckpoint {
                try saveTempoRollbackCheckpoint()
            }
            try await produceTokenInkling2(token: token, position: position, slot: slot, into: logits, emitHead: emitHead, outputMode: outputMode, forceExact: forceExact)
            return
        }
        // A decode step at `position` makes position + 1 keys visible.
        try requireQSAExact(visibleKeys: position + 1)
        let shadowDraft = slot == 0
            ? try dflashShadow?.begin(token: token, position: position, draft: emitHead) : nil
        let D    = UInt32(cfg.hiddenSize)
        let eps = Float(cfg.rmsNormEps)
        let embedOutScale = cfg.embeddingScaledBySqrtHidden
            ? Float(cfg.hiddenSize).squareRoot()
            : 1.0
        var pendingRoutedCommand: PendingRoutedCommand?
        defer {
            if let pending = pendingRoutedCommand {
                try? finishPendingRoutedCommand(pending, waitIfNeeded: true)
            }
        }

        /// Drain a routed layer's command buffers, surfacing any `.error`
        /// (R1/R2): the routed-CB failure must fail the generation rather than
        /// print-and-continue into silently corrupt output. The per-layer call
        /// (waitIfNeeded: false) runs right after the next layer's tailCB
        /// wait, so the routed CBs have completed on the GPU and their spans
        /// are valid — recording them here (not only in the waitIfNeeded
        /// drain) makes STOWAWAY_KERNEL_STATS cover every layer instead of just
        /// the final layer of each token.

        totalPreambleNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tPreamble
        // Tempo Phase 3B: commit pre-token GDN/ShortConv/PLE checkpoint before
        // embedding lookup and PLE gather so the async GPU blit overlaps host
        // I/O and `pleContext` is captured before `beginPLEGather` mutates it.
        if captureRollbackCheckpoint {
            try saveTempoRollbackCheckpoint()
        }
        // Phase 3.3 (STOWAWAY_PLE_LRU, default 1): kick off the async n-gram
        // gather before embedding lookup + embedCB so PLE misses overlap embed.
        let earlyPLEGather = NgramTableReader.lruEnabled()
            && Self.pleGatherAsync
            && !activationDumpActive(position: position)
        if earlyPLEGather {
            let tGatherEarly = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            try beginPLEGather(token: token)
            totalGatherNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tGatherEarly
        }
        let tEmbed = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        let probeL0Prefetch = TempoTuning.l0Prefetch
            && predictivePrefetch != nil
            && !cfg.layerHasDenseFFN(0)
            && !cfg.ffnSandwichNorms
            && !activationDumpActive(position: position)
            && (prefetchGate?.shouldPrefetch(layer: 0) ?? true)
        // Embed lookup + sqrt(H) fused.
        let rows = try model.embeddingRows(for: [token])
        let emb = rows.view
        let embedCB = try runSync { cb in
            if let affineEmbed {
                try affineEmbed.encode(commandBuffer: cb,
                             table: emb.buffer, tableOffset: Int(emb.offset),
                             scales: emb.buffer, scalesOffset: Int(emb.scaleOffset),
                             biases: emb.buffer, biasesOffset: Int(emb.biasOffset),
                             out: hidden, tokenId: rows.ids[0],
                             d: D, outScale: embedOutScale,
                             vocab: rows.rowCount)
            } else {
                try embedInt4.encode(commandBuffer: cb,
                             table:  emb.buffer, tableOffset:  Int(emb.offset),
                             scales: emb.buffer, scalesOffset: Int(emb.scaleOffset),
                             biases: emb.buffer, biasesOffset: Int(emb.biasOffset),
                             out: hidden,
                             tokenId: rows.ids[0],
                             d: D,
                             outScale: embedOutScale,
                             vocab: rows.rowCount)
            }
            // Entry to a hyper-connection stack: every stream starts from the
            // token embedding. The embed kernel wrote stream 0; replicate it
            // in the same command buffer (it was a second synchronous one).
            if cfg.hyperConnections.enabled {
                try elementwise!.encodeHCBroadcast(
                    commandBuffer: cb, streams: hidden,
                    dim: cfg.hiddenSize,
                    streamCount: cfg.hyperConnections.count)
            }
            if probeL0Prefetch {
                try encodeL0PrefetchProbe(commandBuffer: cb, eps: eps)
            }
        }
        guard embedCB != nil else {
            throw ModelError.residentBufferWrapFailed
        }
        if let embedCB { recordKernelGPU(role: "embed", embedCB) }
        totalEmbedNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tEmbed
        // The n-gram rows depend only on this token and its predecessors, so
        // the gather can run here, before any layer needs it.
        predictivePrefetch?.beginToken()
        if probeL0Prefetch {
            let ptr = prefetchPredictionIndices.contents()
                .bindMemory(to: UInt32.self, capacity: cfg.topKExperts)
            let pred0 = (0..<cfg.topKExperts).map { min(Int(ptr[$0]), cfg.numExperts - 1) }
            try beginPredictivePrefetch(targetLayer: 0, targetStep: 0,
                                        currentLayer: -1, currentStep: -1,
                                        predicted: pred0, checkGate: false)
        }
        if !earlyPLEGather {
            let tGather = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            if Self.pleGatherAsync && !activationDumpActive(position: position) {
                try beginPLEGather(token: token)
            } else {
                try gatherPLERows(token: token)
            }
            totalGatherNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tGather
        }
        if activationDumpActive(position: position) {
            dumpActivationToken(token, position: position)
            dumpActivation("embed", hidden, count: residualWidth, position: position)
            if let ple = pleBlock {
                dumpActivation("ple_embedding", ple.embedding,
                               count: cfg.ple.embedDim, position: position)
            }
        }

        // Each visit sets the core-loop pass its state accesses use.
        defer { coreLoopPass = 0 }
        let singleCBCtrl: SingleCBMoEController? = {
            guard let ctrl = singleCBController,
                  !splitKernelTiming,
                  !activationDumpActive(position: position),
                  !qsaSelectVerify,
                  !(qsaIndexer != nil && !qsaGPUSelectEnabled),
                  prefetchTraceFD < 0 else { return nil }
            return ctrl
        }()
        var singleCBActive = false
        var tSingleCBLayersStart: UInt64 = 0
        if let ctrl = singleCBCtrl {
            ctrl.beginToken(forceExact: forceExact)
            singleCBActive = true
            tSingleCBLayersStart = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        }
        defer {
            if singleCBActive {
                singleCBCtrl?.abortAndCleanup()
            }
        }
        for visit in cfg.executionVisits {
            let L = visit.layer
            coreLoopPass = visit.pass
            if let ctrl = singleCBCtrl, !cfg.layerHasDenseFFN(L) {
                try runCoreLoopPrologueDecode(visit: visit, position: position)
                try encodeSingleCBLayer(controller: ctrl,
                                        layer: L,
                                        position: position,
                                        slot: slot,
                                        isLinear: cfg.layerIsLinear(L),
                                        eps: eps,
                                        forceExact: forceExact)
                continue
            }
            if singleCBActive, let ctrl = singleCBCtrl {
                // Drain prior routed layers before a dense layer executes on
                // the legacy path (e.g. mixed dense/MoE models).
                try ctrl.drainWorker()
                try ctrl.settleAllOccupied(waitForGPU: true)
            }
            // Dumping drains the previous layer's routed command first. The
            // residual is only settled once that has landed, and a dump taken
            // at encode time would read whatever the buffer held before the
            // GPU ran -- which reads exactly like a wrong answer.
            if activationDumpActive(position: position) {
                if let pending = pendingRoutedCommand {
                    try finishPendingRoutedCommand(pending, waitIfNeeded: true)
                    pendingRoutedCommand = nil
                    if L <= dumpLayerLimit {
                        dumpActivation("L\(L - 1)_mlp_out", h2Buf,
                                       count: cfg.hiddenSize, position: position)
                        dumpActivation("L\(L - 1)_moe_acts", moeActs,
                                       count: cfg.topKExperts
                                           * cfg.moeIntermediateSize,
                                       position: position)
                    }
                }
                dumpActivation("L\(L)_entry", hidden, count: residualWidth, position: position)
            }
            try runCoreLoopPrologueDecode(visit: visit, position: position)
            let tBodyStart = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            let isLinear = cfg.layerIsLinear(L)
            // A dense model has no routed mixture at all: its FFN is the
            // shared-expert stage (whose projections the dense schema points at
            // `mlp.*`), so there is no router to read, no expert to fetch and
            // nothing to classify. Every MoE-only binding and stage below is
            // skipped rather than fed a zero-expert placeholder -- the router
            // role resolves to a name that cannot exist for this family, and
            // reading it would fail the layer.
            // Per layer: LFM2's two leading layers are dense inside a routed
            // model, so "dense" is a property of the layer, not the model.
            let denseFFN = cfg.layerHasDenseFFN(L)

            let inNorm   = try model.inputNorm(layer: L)
            let postAttn = try model.postAttnNorm(layer: L)
            let nextRouterW: TensorView?
            if !denseFFN, nextLayerPredictionEnabled, L + 1 < cfg.numLayers,
               !cfg.layerHasDenseFFN(L + 1) {
                nextRouterW = try model.router(layer: L + 1)
            } else {
                nextRouterW = nil
            }
            let next2RouterW: TensorView? =
                (!denseFFN && Self.probe2TraceEnabled && L + 2 < cfg.numLayers
                 && !cfg.layerHasDenseFFN(L + 2))
                ? try model.router(layer: L + 2) : nil
            let residencyResources = (!denseFFN && decodeExpertExecution == .gpuResidency)
                ? try model.routedExpertResidency(layer: L) : nil
            // Gemma scales each expert's routing weight; Qwen routes with ones.
            let sandwich = cfg.ffnSandwichNorms
            let perExpertScale: (buffer: any MTLBuffer, offset: Int)
            if sandwich, !denseFFN {
                let view = try model.routerPerExpertScale(layer: L)
                perExpertScale = (view.buffer, Int(view.offset))
            } else {
                perExpertScale = (onesPerExpertScale!, 0)
            }
            // The router's input: its own unweighted norm of the residual
            // under sandwich norms, the MLP input otherwise.
            let routerHidden = sandwich ? routerInput : routedX

            let tCb1Start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            // Attention+router split into measured sub-command-buffers
            // (STOWAWAY_KERNEL_STATS): attnCB = input norm + QKV + epilogue
            // (or the linear/gated attention), softmaxCB = the softmax
            // attention pass on full layers, tailCB = O-proj + residual +
            // post-norm + router. Same queue, same order, one wait on the
            // last CB; only the router readback forces the barrier.
            guard var attnCB = ctx.queue.makeCommandBuffer() else {
                throw ModelError.residentBufferWrapFailed
            }
            // The PLE block rewrites the wide residual before the attention
            // read gate sees it, so it is encoded ahead of the entry.
            try encodePLEDecode(commandBuffer: attnCB, layer: L,
                                position: position, eps: eps)
            // Full-attention layers of a sparse-attention family run their
            // entry ahead of the rest, because the indexer's key cache and
            // its selection both hang off the block input.
            //
            // That entry can run on its own command buffer, committed before
            // this one, so a PLE block encoded here would rewrite the
            // residual *after* the entry had already read it. The two never
            // coincide in this architecture -- the n-gram layer is a linear
            // one -- and the guard is here so that stays a fact rather than
            // an assumption.
            precondition(!(qsaIndexer != nil
                           && cfg.fullAttentionLayerMask[L] == 1
                           && cfg.ple.layerIndices.contains(L)),
                         "layer \(L) is both a PLE layer and a sparse-attention "
                             + "layer; the residual entry would be reordered "
                             + "around the n-gram block")
            var keepMask: MTLBuffer?
            if qsaIndexer != nil, cfg.fullAttentionLayerMask[L] == 1 {
                keepMask = try encodeQSAEntryAndSelect(
                    passthrough: &attnCB,
                    hidden: hidden, norm: inNorm, out: normed,
                    layer: L, position: position, slot: slot, eps: eps)
            } else {
                try encodeResidualEntryDecode(commandBuffer: attnCB,
                                              hidden: hidden, norm: inNorm,
                                              out: normed, sublayer: .attention,
                                              layer: L, eps: eps)
            try rotate(&attnCB, role: "glue.entry_attn")
            }
            // DFlash taps: this layer's block input, for the drafter's context.
            if slot == 0, let shadow = dflashShadow, let tap = shadow.drafter.tapIndex(forTargetLayer: L) {
                try shadow.drafter.encodeTapCopy(attnCB, tap: tap, src: normed, rows: 1, start: position)
            }
            var softmaxCB: MTLCommandBuffer?
            guard var tailCB = ctx.queue.makeCommandBuffer() else {
                throw ModelError.residentBufferWrapFailed
            }

            try encodeDecodeAttention(attnCB: &attnCB, tailCB: tailCB,
                                      softmaxCB: &softmaxCB,
                                      layer: L, position: position,
                                      slot: slot,
                                      isLinear: isLinear, rmsEps: eps,
                                      keepMask: keepMask)
            if sandwich, let fusedPostAttentionSetup {
                // Gemma: hidden += norm(attention), then the dense-branch,
                // routed-branch and router inputs in one kernel.
                let preFFN = try model.preFFN(layer: L)
                let preFFN2 = try model.preFFN2(layer: L)
                try fusedPostAttentionSetup.encode(
                    commandBuffer: tailCB, hidden: hidden, attn: oOut,
                    denseX: denseX, routedX: routedX, routerX: routerInput,
                    postAttentionWeight: postAttn.buffer,
                    postAttentionWeightOffset: Int(postAttn.offset),
                    preFFNWeight: preFFN.buffer, preFFNWeightOffset: Int(preFFN.offset),
                    preFFN2Weight: preFFN2.buffer, preFFN2WeightOffset: Int(preFFN2.offset),
                    d: D, eps: eps)
                try rotate(&tailCB, role: "glue.post_attn_setup")
            } else {
            try encodeResidualExitDecode(commandBuffer: tailCB,
                                         hidden: hidden, delta: oOut,
                                         sublayer: .attention, layer: L)
            try rotate(&tailCB, role: "glue.exit_attn")
            try encodeResidualEntryDecode(commandBuffer: tailCB,
                                          hidden: hidden, norm: postAttn,
                                          out: routedX, sublayer: .mlp,
                                          layer: L, eps: eps)
            try rotate(&tailCB, role: "glue.entry_mlp")
            }

            if !denseFFN {
            let routerW = try model.router(layer: L)
            let selectionBias = cfg.routerSigmoidBias
                ? try model.routerExpertBias(layer: L) : nil
            try moe.encodeRouter(commandBuffer: tailCB,
                weights: routerW.buffer, weightsOffset: Int(routerW.offset),
                scales:  routerW.buffer, scalesOffset:  Int(routerW.scaleOffset),
                biases:  routerW.buffer, biasesOffset:  Int(routerW.biasOffset),
                hidden: routerHidden,
                effectiveScale: effectiveScaleBuffers[L],
                perExpertScale: perExpertScale.buffer,
                perExpertScaleOffset: perExpertScale.offset,
                outIndices: outIndices, outWeights: outWeights,
                numExperts: UInt32(cfg.numExperts), d: D, topK: UInt32(cfg.topKExperts),
                selectionBias: selectionBias.map { ($0.buffer, Int($0.offset)) })
            try rotate(&tailCB, role: "glue.router")
            if let nextRouterW {
                // Probe only: score the next router against the current
                // post-attention normalized residual. The exact router above
                // remains authoritative; this result never selects experts for
                // this layer. It drives STOWAWAY_PREFETCH_TRACE and, when
                // STOWAWAY_PREDICTIVE_PREFETCH is set, the speculative ring.
                let nextPerExpertScale: (buffer: any MTLBuffer, offset: Int)
                if sandwich {
                    let view = try model.routerPerExpertScale(layer: L + 1)
                    nextPerExpertScale = (view.buffer, Int(view.offset))
                } else {
                    nextPerExpertScale = perExpertScale
                }
                try moe.encodeRouter(commandBuffer: tailCB,
                    weights: nextRouterW.buffer, weightsOffset: Int(nextRouterW.offset),
                    scales: nextRouterW.buffer, scalesOffset: Int(nextRouterW.scaleOffset),
                    biases: nextRouterW.buffer, biasesOffset: Int(nextRouterW.biasOffset),
                    hidden: routerHidden,
                    effectiveScale: effectiveScaleBuffers[L + 1],
                    perExpertScale: nextPerExpertScale.buffer,
                    perExpertScaleOffset: nextPerExpertScale.offset,
                    outIndices: prefetchPredictionIndices,
                    outWeights: prefetchPredictionWeights,
                    numExperts: UInt32(cfg.numExperts), d: D,
                    topK: UInt32(cfg.topKExperts),
                    selectionBias: try cfg.routerSigmoidBias
                        ? model.routerExpertBias(layer: L + 1).asBufferOffset : nil,
                    logits: moe.predictionLogits)
            }
            if let next2RouterW {
                // Trace-only: layer L+2's router on layer L's residual.
                let next2PerExpertScale: (buffer: any MTLBuffer, offset: Int)
                if sandwich {
                    let view = try model.routerPerExpertScale(layer: L + 2)
                    next2PerExpertScale = (view.buffer, Int(view.offset))
                } else {
                    next2PerExpertScale = perExpertScale
                }
                try moe.encodeRouter(commandBuffer: tailCB,
                    weights: next2RouterW.buffer, weightsOffset: Int(next2RouterW.offset),
                    scales: next2RouterW.buffer, scalesOffset: Int(next2RouterW.scaleOffset),
                    biases: next2RouterW.buffer, biasesOffset: Int(next2RouterW.biasOffset),
                    hidden: routerHidden,
                    effectiveScale: effectiveScaleBuffers[L + 2],
                    perExpertScale: next2PerExpertScale.buffer,
                    perExpertScaleOffset: next2PerExpertScale.offset,
                    outIndices: prefetchPrediction2Indices,
                    outWeights: prefetchPrediction2Weights,
                    numExperts: UInt32(cfg.numExperts), d: D,
                    topK: UInt32(cfg.topKExperts),
                    selectionBias: try cfg.routerSigmoidBias
                        ? model.routerExpertBias(layer: L + 2).asBufferOffset : nil,
                    logits: moe.predictionLogits)
            }
            if let residencyResources {
                try moe.encodeResidencyClassification(
                    commandBuffer: tailCB,
                    topKIndices: outIndices,
                    residencyTable: residencyResources.table,
                    hitCount: residencyHitCount,
                    hitPositions: residencyHitPositions,
                    missCount: residencyMissCount,
                    missPositions: residencyMissPositions,
                    missExperts: residencyMissExperts,
                    resolvedSlots: residencyResolvedSlots,
                    resolvedGenerations: residencyResolvedGenerations,
                    topK: UInt32(cfg.topKExperts),
                    numExperts: UInt32(cfg.numExperts))
            }
            }
            attnCB.commit()
            if let attentionCB = softmaxCB {
                attentionCB.commit()
            }
            let spinner = splitKernelTiming ? nil : decodeSpinner
            let tailTicket = spinner?.arm(tailCB)
            tailCB.commit()
            let tailCommittedAt = CACurrentMediaTime()
            // Queued before the wait below, not after: the GPU runs the shared
            // MLP while the CPU blocks on tailCB for the routing.
            let overlapCompletionClock = runnerStatsEnabled ? CommandCompletionClock() : nil
            // LFM2's routed layers have no shared expert, so no stage runs.
            let sharedCB: MTLCommandBuffer? = cfg.layerRunsSharedStage(L)
                ? try encodeAndCommitSharedExpert(layer: L,
                                                  completionClock: overlapCompletionClock)
                : nil
            // STOWAWAY_DECODE_AWAKE: a buffer waiting on the router's signal
            // keeps the GPU's clocks up through the round trip; orders nothing.
            if let spinner, let tailTicket {
                spinner.commitAwakeBuffer(on: ctx.queue, after: tailTicket)
            }
            let tWait = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            if let spinner, let tailTicket {
                try spinner.wait(for: tailTicket, of: tailCB, key: L,
                                 committedAt: tailCommittedAt)
            } else {
                try waitForCompletion(tailCB)
            }
            // After the tail wait every attention-side buffer is settled and
            // nothing overwrites them until the next layer, so the dumps cost
            // no extra synchronization.
            if activationDumpActive(position: position) && L <= dumpLayerLimit {
                if let ple = pleBlock, cfg.ple.layerIndices.contains(L) {
                    let wide = residualWidth
                    dumpActivation("ple_key", ple.keyBuf, count: wide, position: position)
                    dumpActivation("ple_value", ple.valueBuf, count: cfg.hiddenSize, position: position)
                    dumpActivation("ple_key_normed", ple.keyNormed, count: wide, position: position)
                    dumpActivation("ple_query", ple.queryNormed, count: wide, position: position)
                    dumpActivation("ple_score", ple.scoreBuf,
                                   count: cfg.hyperConnections.count, position: position)
                    dumpActivation("ple_gate", ple.gateBuf,
                                   count: cfg.hyperConnections.count, position: position)
                    dumpActivation("ple_gated", ple.gatedBuf, count: wide, position: position)
                    dumpActivation("ple_conv", ple.convOut, count: wide, position: position)
                }
                dumpActivationPrivate("L\(L)_attn_in", normed, count: cfg.hiddenSize, position: position)
                dumpActivation("L\(L)_attn_out", oOut, count: cfg.hiddenSize, position: position)
                dumpActivation("L\(L)_mlp_in", routedX, count: cfg.hiddenSize, position: position)
                dumpActivation("L\(L)_hidden_post_attn", hidden,
                               count: residualWidth, position: position)
            }
            if spinner != nil {
                // A signalled buffer has executed but may not report its
                // timestamps or error state yet. The previous layer's
                // buffers certainly do by now; this layer's are settled at
                // the next wait.
                try settleDecodeSpunBuffers()
                decodeSpunBuffers.append(contentsOf: splitTimedBuffers)
                splitTimedBuffers.removeAll(keepingCapacity: true)
                decodeSpunBuffers.append((role: "attn_norm_qkv", cb: attnCB))
                if let attentionCB = softmaxCB {
                    decodeSpunBuffers.append((role: "attn_softmax", cb: attentionCB))
                }
                decodeSpunBuffers.append((role: "attn_tail_router", cb: tailCB))
            } else {
                recordKernelGPU(role: "attn_norm_qkv", attnCB)
                CausalProfiler.recordGlobalGPU(role: .attn, layer: UInt32(L),
                                               position: UInt32(max(0, position)),
                                               commandBuffer: attnCB)
                // Staged pieces were committed ahead of attnCB on the same
                // queue, so they completed before the tail wait above.
                try settleSplitTimedBuffers()
                if let attentionCB = softmaxCB {
                    recordKernelGPU(role: "attn_softmax", attentionCB)
                }
                recordKernelGPU(role: "attn_tail_router", tailCB)
                CausalProfiler.recordGlobalGPU(role: .tailRouter, layer: UInt32(L),
                                               position: UInt32(max(0, position)),
                                               commandBuffer: tailCB)
            }
            let waitNanos = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tWait
            totalWaitNanos &+= waitNanos
            var prevRoutedUs: Double = 0
            if let pending = pendingRoutedCommand {
                // The previous layer's routed command ran ahead of this
                // layer's buffers. After a blocking tail wait it reports
                // completion; after a spun one it is waited for, which
                // returns at once.
                try finishPendingRoutedCommand(pending, waitIfNeeded: spinner != nil)
                prevRoutedUs = (pending.cb.gpuEndTime - pending.cb.gpuStartTime) * 1_000_000
                pendingRoutedCommand = nil
            }
            totalCb1Nanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tCb1Start - waitNanos
            let predictedNextLayer: [Int]
            var predictedNextLayerWeights: [Float] = []
            if nextLayerPredictionEnabled, L + 1 < cfg.numLayers {
                let ptr = prefetchPredictionIndices.contents().bindMemory(
                    to: UInt32.self, capacity: cfg.topKExperts)
                predictedNextLayer = (0..<cfg.topKExperts).map {
                    min(Int(ptr[$0]), cfg.numExperts - 1)
                }
                if prefetchTraceFD >= 0 {
                    // The probe's routing weights, for the trace only: the
                    // prefetch gate that used them (STOWAWAY_PREFETCH_MIN_MARGIN)
                    // measured -4.2% and is gone. Width follows the buffer:
                    // fp32 at 4 bytes per entry, fp16 otherwise.
                    let k = cfg.topKExperts
                    if prefetchPredictionWeights.length >= k * MemoryLayout<Float>.stride {
                        let w = prefetchPredictionWeights.contents().bindMemory(to: Float.self, capacity: k)
                        predictedNextLayerWeights = (0..<k).map { w[$0] }
                    } else {
                        let w = prefetchPredictionWeights.contents().bindMemory(to: Float16.self, capacity: k)
                        predictedNextLayerWeights = (0..<k).map { Float(w[$0]) }
                    }
                }
            } else {
                predictedNextLayer = []
            }
            let predictedNext2Layer: [Int]
            if Self.probe2TraceEnabled, L + 2 < cfg.numLayers {
                let ptr = prefetchPrediction2Indices.contents().bindMemory(
                    to: UInt32.self, capacity: cfg.topKExperts)
                predictedNext2Layer = (0..<cfg.topKExperts).map {
                    min(Int(ptr[$0]), cfg.numExperts - 1)
                }
            } else {
                predictedNext2Layer = []
            }
            self.lastPredictedNext2Layer = predictedNext2Layer

            // CPU readback to fetch routed-expert blobs from disk. The expert
            // id list is reused host scratch (R16); the runner is single-flight
            // per generation, so it never aliases concurrent decode work.
            if denseFFN {
                // The shared-expert stage *is* this family's FFN: its output is
                // the layer's MLP contribution, added to the residual exactly
                // as the routed stage's phase-2 reduce adds a mixture's. The
                // buffer is submitted after `sharedCB` on the same queue, so the
                // read of `h1Buf` is ordered behind its write.
                guard let denseCB = ctx.queue.makeCommandBuffer() else {
                    throw ModelError.residentBufferWrapFailed
                }
                try encodeResidualExitDecode(commandBuffer: denseCB,
                                             hidden: hidden, delta: h1Buf,
                                             sublayer: .mlp, layer: L)
                recordKernelGPU(role: "dense_ffn_exit", denseCB)
                denseCB.commit()
                // A dump reads the residual at the next layer's entry; the add
                // above must have landed first or the dump shows a stale value.
                if activationDumpActive(position: position) { try waitForCompletion(denseCB) }
            } else {
            try await encodeDecodeRoutedMoE(
                layer: L, position: position,
                attnCB: attnCB, tailCB: tailCB,
                sharedCB: sharedCB,
                overlapCompletionClock: overlapCompletionClock,
                pending: &pendingRoutedCommand,
                bodyStart: tBodyStart, cb1Start: tCb1Start,
                waitMark: tWait, waitNanos: waitNanos,
                previousRoutedMicros: prevRoutedUs,
                predictedNextLayer: predictedNextLayer,
                predictedNextLayerWeights: predictedNextLayerWeights,
                forceExact: forceExact)
            }
        }
        // Under the spinner the head is queued behind the last layer's routed
        // command rather than after the CPU has seen that command finish: one
        // wake-up a token instead of two. The routed command is settled once
        // the head has signalled, by when it has long completed.
        let headFirst = decodeSpinner != nil && emitHead && !splitKernelTiming
            && !activationDumpActive(position: position)
        if !headFirst, let pending = pendingRoutedCommand {
            try finishPendingRoutedCommand(pending, waitIfNeeded: true)
            pendingRoutedCommand = nil
        }

        // The fused head skips the vocab buffer and leaves a greedy token in
        // greedyTokenBuf; the logits path writes the complete vector.
        let fNorm = try model.finalNorm()
        let lm    = try model.lmHead()
        let gFinalNorm: (MTLCommandBuffer) throws -> Void = { cb in
            if self.cfg.family == .maxwell, let mhc = self.mhcKernels, let hPre = self.mhcHPre, let agg = self.mhcAggregated {
                let headFn = try self.model.mhcHeadFn()
                let headBase = try self.model.mhcHeadBase()
                let headScale = try self.model.mhcHeadScale()
                try mhc.encodeHCHeadWeights(
                    commandBuffer: cb,
                    x: self.hidden,
                    headFn: headFn.buffer, headFnOffset: Int(headFn.offset),
                    isBF16: headFn.dtype == 1,
                    headBase: headBase.buffer, headBaseOffset: Int(headBase.offset),
                    headScale: headScale,
                    outWeights: hPre,
                    tokens: 1,
                    eps: eps)
                try mhc.encodeAggregate(
                    commandBuffer: cb,
                    x: self.hidden,
                    hPre: hPre,
                    out: agg,
                    tokens: 1)
                try self.rms.encodeBF16W(
                    commandBuffer: cb,
                    x: agg,
                    weight: fNorm.buffer, weightOffset: Int(fNorm.offset),
                    out: self.normed, d: D, eps: eps)
            } else if let hc = self.hyperConnection {
                // The stack ends by collapsing the streams through the
                // model-level mixer: the same gated read a sublayer uses, with
                // no inject, and its hc_norm serving as the final norm.
                try hc.encodeRead(commandBuffer: cb,
                                  streamsBuffer: self.hidden,
                                  hcNorm: fNorm.buffer,
                                  hcNormOffset: Int(fNorm.offset),
                                  down: self.gateWeightsPublic(try self.model.hcMixerDown()),
                                  up: self.gateWeightsPublic(try self.model.hcMixerUp()),
                                  blockInput: self.normed, eps: eps)
            } else {
                try self.rms.encodeBF16W(commandBuffer: cb, x: self.hidden,
                                     weight: fNorm.buffer, weightOffset: Int(fNorm.offset),
                                     out: self.normed, d: D, eps: eps)
            }
        }
        let gLmHead: (MTLCommandBuffer) throws -> Void = { cb in
            try self.encodeHeadGEMV(commandBuffer: cb,
                             weights: lm.buffer, weightsOffset: Int(lm.offset),
                             scales:  lm.buffer, scalesOffset:  Int(lm.scaleOffset),
                             biases:  lm.buffer, biasesOffset:  Int(lm.biasOffset),
                             x: self.normed, y: logits, m: UInt32(self.cfg.vocabSize), n: D)
        }
        let gFusionHead: (MTLCommandBuffer) throws -> Void = { cb in
            try self.fusionHead.encodeGreedyDecode(
                commandBuffer: cb,
                hidden: self.hidden,
                normWeight: fNorm.buffer, normOffset: Int(fNorm.offset),
                weights: lm.buffer, weightsOffset: Int(lm.offset),
                scales: lm.buffer, scalesOffset: Int(lm.scaleOffset),
                biases: lm.buffer, biasesOffset: Int(lm.biasOffset),
                outToken: self.greedyTokenBuf,
                d: D, vocab: UInt32(self.cfg.vocabSize),
                rmsEps: eps)
        }
        if activationDumpActive(position: position) {
            if let pending = pendingRoutedCommand {
                try finishPendingRoutedCommand(pending, waitIfNeeded: true)
                pendingRoutedCommand = nil
            }
            dumpActivation("stack_out", hidden, count: residualWidth, position: position)
        }
        if emitHead {
            let useFusedHeadForThisToken = useFusedGreedyHead && outputMode == .greedyIfAvailable
            if singleCBActive, let ctrl = singleCBCtrl {
                if useFusedHeadForThisToken {
                    let headNanos = try runHeadWithSingleCB(
                        gFusionHead, role: "head_fused",
                        controller: ctrl, position: position,
                        layersStart: tSingleCBLayersStart)
                    totalHeadFusedNanos &+= headNanos
                    lastGreedyToken = greedyTokenBuf.contents().load(as: UInt32.self)
                } else {
                    let headNanos = try runHeadWithSingleCB(
                        { cb in
                            try gFinalNorm(cb)
                            try gLmHead(cb)
                        }, role: "head_logits",
                        controller: ctrl, position: position,
                        layersStart: tSingleCBLayersStart)
                    totalHeadNanos &+= headNanos
                }
                singleCBActive = false
            } else {
                let tHead = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
                if useFusedHeadForThisToken {
                    try runHead(gFusionHead, role: "head_fused")
                    totalHeadFusedNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tHead
                    lastGreedyToken = greedyTokenBuf.contents().load(as: UInt32.self)
                } else {
                    try runHead({ cb in
                        try gFinalNorm(cb)
                        try gLmHead(cb)
                    }, role: "head_logits")
                    if activationDumpActive(position: position) {
                        dumpActivation("mixer_out", normed, count: cfg.hiddenSize,
                                       position: position)
                        dumpActivation("logits", logits, count: cfg.vocabSize,
                                       position: position)
                    }
                    // The last prompt position's logits, however prefill produced
                    // them: the one place a batched path and the sequential
                    // oracle can be compared as numbers rather than as text.
                    if activationDumpDirectory != nil, emitHead {
                        dumpActivation("prefill_logits", logits,
                                       count: cfg.vocabSize, position: 0)
                    }
                    totalHeadNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tHead
                }
            }
        } else if singleCBActive, let ctrl = singleCBCtrl {
            try ctrl.drainWorker()
            try ctrl.settleAllOccupied(waitForGPU: true)
            totalBodyNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tSingleCBLayersStart
            singleCBActive = false
        }
        if let pending = pendingRoutedCommand {
            try finishPendingRoutedCommand(pending, waitIfNeeded: true)
            pendingRoutedCommand = nil
        }
        // Normally finished by the n-gram layer already; a no-op then.
        totalGatherNanos &+= try finishPLEGather()
        if slot == 0 { try dflashShadow?.end(shadowDraft, position: position) }

        kv?.advance(slot: slot, by: 1)
    }

    /// Encodes and commits the head command buffer right behind the last
    /// single-CB layer, drains the worker while GPU finishes, then waits on
    /// `headCB` and settles all single-CB slots. Returns head wait nanos.
    private func runHeadWithSingleCB(
        _ body: (MTLCommandBuffer) throws -> Void,
        role: String,
        controller: SingleCBMoEController,
        position: Int,
        layersStart: UInt64
    ) throws -> UInt64 {
        guard let headCB = ctx.queue.makeCommandBuffer() else {
            throw ModelError.residentBufferWrapFailed
        }
        try body(headCB)
        headCB.commit()
        try controller.drainWorker()
        let afterWorker = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        totalBodyNanos &+= afterWorker - layersStart
        try waitForCompletion(headCB)
        let headNanos = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - afterWorker
        recordKernelGPU(role: role, headCB)
        CausalProfiler.recordGlobalGPU(role: .head,
                                       layer: CausalProfiler.globalLayerSentinel,
                                       position: UInt32(max(0, position)),
                                       commandBuffer: headCB)
        try controller.settleAllOccupied(waitForGPU: false)
        return headNanos
    }

    /// Encodes one routed MoE layer (attention + router + tagged atomic
    /// publish + shared expert + `encodeWaitForEvent` + pre-encoded routed MoE
    /// + residual tail) into a single command buffer and enqueues it to the
    /// dedicated `USER_INTERACTIVE` pthread worker.
    /// lint:allow-long single-CB layer pipeline sharing the layer's command buffer and slot reservation.
    private func encodeSingleCBLayer(
        controller: SingleCBMoEController,
        layer L: Int,
        position: Int,
        slot: Int,
        isLinear: Bool,
        eps: Float,
        forceExact: Bool = false
    ) throws {
        try model.ensureRoutedLayerOpened(L)
        let D = UInt32(cfg.hiddenSize)
        let FmoE = UInt32(cfg.moeIntermediateSize)
        let topK = UInt32(cfg.topKExperts)
        let sandwich = cfg.ffnSandwichNorms
        let inNorm = try model.inputNorm(layer: L)
        let postAttn = try model.postAttnNorm(layer: L)
        let nextRouterW: TensorView? =
            (nextLayerPredictionEnabled && L + 1 < cfg.numLayers && !cfg.layerHasDenseFFN(L + 1))
            ? try model.router(layer: L + 1) : nil
        let publishPred = nextRouterW != nil
        let publishTempo = tempoMode && !forceExact
        let recordWaitReached = CausalProfiler.isEnabled

        let reservation = try controller.reserveSlot(
            layer: L,
            position: position,
            publishPrediction: publishPred,
            publishTempo: publishTempo,
            targetLayer: L + 1,
            recordWaitReached: recordWaitReached)
        let tEncodeStart = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)

        let perExpertScale: (buffer: any MTLBuffer, offset: Int)
        if sandwich {
            let view = try model.routerPerExpertScale(layer: L)
            perExpertScale = (view.buffer, Int(view.offset))
        } else {
            perExpertScale = (onesPerExpertScale!, 0)
        }
        let routerHidden = sandwich ? routerInput : routedX
        let routedOffsets = try model.routedExpertOffsets(layer: L)
        let layerNVFP4 = routedExpertNVFP4.indices.contains(L) && routedExpertNVFP4[L]
        let layerGGUF = routedExpertGGUF.indices.contains(L) ? routedExpertGGUF[L] : nil

        // Keep `attnCB` staged commits (`rotate()`) active so the M4 Metal
        // DVFS governor stays in its high performance state, while keeping
        // router -> tagged atomic publish -> sharedExpert -> encodeWaitForEvent
        // -> routedMoE -> tail inside ONE single `tailCB`.
        guard var attnCB = ctx.queue.makeCommandBuffer(),
              let tailCB = ctx.queue.makeCommandBuffer() else {
            throw ModelError.residentBufferWrapFailed
        }

        var softmaxCB: MTLCommandBuffer?

        try encodePLEDecode(commandBuffer: attnCB, layer: L, position: position, eps: eps)
        var keepMask: MTLBuffer?
        if qsaIndexer != nil, cfg.fullAttentionLayerMask[L] == 1 {
            keepMask = try encodeQSAEntryAndSelect(
                passthrough: &attnCB, hidden: hidden, norm: inNorm, out: normed,
                layer: L, position: position, slot: slot, eps: eps)
        } else {
            try encodeResidualEntryDecode(commandBuffer: attnCB, hidden: hidden,
                                          norm: inNorm, out: normed,
                                          sublayer: .attention, layer: L, eps: eps)
            try rotate(&attnCB, role: "glue.entry_attn")
        }
        if slot == 0, let shadow = dflashShadow, let tap = shadow.drafter.tapIndex(forTargetLayer: L) {
            try shadow.drafter.encodeTapCopy(attnCB, tap: tap, src: normed, rows: 1, start: position)
        }
        try encodeDecodeAttention(attnCB: &attnCB, tailCB: tailCB, softmaxCB: &softmaxCB,
                                  layer: L, position: position, slot: slot,
                                  isLinear: isLinear, rmsEps: eps, keepMask: keepMask)

        // Commit attnCB (and softmaxCB if any) before encoding tailCB so the
        // GPU runs attention while tailCB is encoded.
        attnCB.commit()
        var auxCBs: [(role: String, cb: MTLCommandBuffer)] = splitTimedBuffers
        splitTimedBuffers.removeAll(keepingCapacity: true)
        auxCBs.append(("attn_norm_qkv", attnCB))
        if let attentionCB = softmaxCB {
            attentionCB.commit()
            auxCBs.append(("attn_softmax", attentionCB))
        }

        if sandwich, let fusedPostAttentionSetup {
            let preFFN = try model.preFFN(layer: L)
            let preFFN2 = try model.preFFN2(layer: L)
            try fusedPostAttentionSetup.encode(
                commandBuffer: tailCB, hidden: hidden, attn: oOut,
                denseX: denseX, routedX: routedX, routerX: routerInput,
                postAttentionWeight: postAttn.buffer,
                postAttentionWeightOffset: Int(postAttn.offset),
                preFFNWeight: preFFN.buffer, preFFNWeightOffset: Int(preFFN.offset),
                preFFN2Weight: preFFN2.buffer, preFFN2WeightOffset: Int(preFFN2.offset),
                d: D, eps: eps)
        } else {
            try encodeResidualExitDecode(commandBuffer: tailCB, hidden: hidden,
                                         delta: oOut, sublayer: .attention, layer: L)
            try encodeResidualEntryDecode(commandBuffer: tailCB, hidden: hidden,
                                          norm: postAttn, out: routedX,
                                          sublayer: .mlp, layer: L, eps: eps)
        }

        let routerW = try model.router(layer: L)
        let selectionBias = cfg.routerSigmoidBias
            ? try model.routerExpertBias(layer: L) : nil
        try moe.encodeRouter(commandBuffer: tailCB,
            weights: routerW.buffer, weightsOffset: Int(routerW.offset),
            scales: routerW.buffer, scalesOffset: Int(routerW.scaleOffset),
            biases: routerW.buffer, biasesOffset: Int(routerW.biasOffset),
            hidden: routerHidden,
            effectiveScale: effectiveScaleBuffers[L],
            perExpertScale: perExpertScale.buffer,
            perExpertScaleOffset: perExpertScale.offset,
            outIndices: outIndices, outWeights: outWeights,
            numExperts: UInt32(cfg.numExperts), d: D, topK: topK,
            selectionBias: selectionBias.map { ($0.buffer, Int($0.offset)) })

        if let nextRouterW {
            let nextPerExpertScale: (buffer: any MTLBuffer, offset: Int)
            if sandwich {
                let view = try model.routerPerExpertScale(layer: L + 1)
                nextPerExpertScale = (view.buffer, Int(view.offset))
            } else {
                nextPerExpertScale = perExpertScale
            }
            try moe.encodeRouter(commandBuffer: tailCB,
                weights: nextRouterW.buffer, weightsOffset: Int(nextRouterW.offset),
                scales: nextRouterW.buffer, scalesOffset: Int(nextRouterW.scaleOffset),
                biases: nextRouterW.buffer, biasesOffset: Int(nextRouterW.biasOffset),
                hidden: routerHidden,
                effectiveScale: effectiveScaleBuffers[L + 1],
                perExpertScale: nextPerExpertScale.buffer,
                perExpertScaleOffset: nextPerExpertScale.offset,
                outIndices: prefetchPredictionIndices,
                outWeights: prefetchPredictionWeights,
                numExperts: UInt32(cfg.numExperts), d: D, topK: topK,
                selectionBias: try cfg.routerSigmoidBias
                    ? model.routerExpertBias(layer: L + 1).asBufferOffset : nil,
                logits: moe.predictionLogits)
        }

        // GPU -> CPU self-tagged atomic publish (tag + payload in every word).
        try moe.encodeTaggedRouterPublish(
            commandBuffer: tailCB,
            topKIndices: outIndices,
            topKWeights: outWeights,
            routerLogits: moe.routerLogits,
            predictionIndices: prefetchPredictionIndices,
            mailbox: reservation.mailbox,
            tag: reservation.tag,
            topK: topK,
            numExperts: UInt32(cfg.numExperts),
            publishPrediction: publishPred,
            publishTempo: publishTempo)

        // Shared expert runs in the same CB while the CPU worker resolves slots.
        if cfg.layerRunsSharedStage(L) {
            try encodeSharedExpertInto(tailCB, layer: L)
        }
        if recordWaitReached {
            try moe.encodeMarkWaitReached(commandBuffer: tailCB,
                                          waitReachedBuffer: reservation.waitReachedBuffer,
                                          sequence: UInt32(reservation.tag))
        }

        // CPU -> GPU synchronization: pre-satisfied wait when CPU finishes first.
        tailCB.encodeWaitForEvent(controller.slotEvent, value: reservation.waitValue)

        // Pre-encoded argument-buffer-driven routed MoE + residual exit.
        // Under Tempo, read routing weights from this slot's private buffer
        // (populated atomically by the worker before signaling `slotEvent`)
        // rather than shared `outWeights`.
        try moe.encodeRoutedGPUFastPath(
            commandBuffer: tailCB,
            routedArgBuffer: reservation.routedArgBuffer,
            routedOffsets: routedOffsets,
            x: routedX,
            acts: moeActs,
            routingWeights: publishTempo ? reservation.routedWeightsBuffer : outWeights,
            residual: (sandwich || !cfg.layerRunsSharedStage(L)) ? zeroResidual : h1Buf,
            y: h2Buf,
            d: D,
            f: FmoE,
            topK: topK,
            ioStatus: reservation.ioStatusBuffer,
            nvfp4: layerNVFP4,
            gguf: layerGGUF)

        if sandwich, let fusedLayerTail {
            let postFFN2 = try model.postFFN2(layer: L)
            let postFFN = try model.postFFN(layer: L)
            try fusedLayerTail.encode(
                commandBuffer: tailCB, h2: h2Buf, h1: h1Buf, hidden: hidden,
                postFFN2Weight: postFFN2.buffer, postFFN2WeightOffset: Int(postFFN2.offset),
                postFFNWeight: postFFN.buffer, postFFNWeightOffset: Int(postFFN.offset),
                d: D, eps: 1e-6, layerScalar: sandwichLayerScalars[L])
        } else {
            try encodeResidualExitDecode(commandBuffer: tailCB, hidden: hidden,
                                         delta: h2Buf, sublayer: .mlp, layer: L)
        }

        let wordCount = TaggedRouterWord.wordCount(
            topK: cfg.topKExperts,
            numExperts: cfg.numExperts,
            publishPrediction: publishPred,
            publishTempo: publishTempo)
        try controller.enqueue(reservation: reservation,
                               commandBuffer: tailCB,
                               auxiliaryCBs: auxCBs,
                               wordCount: wordCount)
        tailCB.commit()
        totalCb1Nanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tEncodeStart
    }

    /// Runs the head's command buffer to completion: through `decodeSpinner`
    /// when there is one (settled at the next wait), else blocking.
    func runHead(_ body: (MTLCommandBuffer) throws -> Void, role: String) throws {
        guard let spinner = splitKernelTiming ? nil : decodeSpinner else {
            guard let headCB = try runSync(body) else {
                throw ModelError.residentBufferWrapFailed
            }
            recordKernelGPU(role: role, headCB)
            return
        }
        guard let headCB = ctx.queue.makeCommandBuffer() else {
            throw ModelError.residentBufferWrapFailed
        }
        try body(headCB)
        let ticket = spinner.arm(headCB)
        headCB.commit()
        try spinner.wait(for: ticket, of: headCB, key: cfg.numLayers,
                         committedAt: CACurrentMediaTime())
        decodeSpunBuffers.append((role: role, cb: headCB))
    }

    /// Checks the error state of the buffers `decodeSpinner` waited on and
    /// records their time; call once a later buffer has signalled, so these
    /// have completed.
    func settleDecodeSpunBuffers() throws {
        guard !decodeSpunBuffers.isEmpty else { return }
        defer { decodeSpunBuffers.removeAll(keepingCapacity: true) }
        for (role, cb) in decodeSpunBuffers {
            try waitForCompletion(cb)
            recordKernelGPU(role: role, cb)
        }
    }

    /// Gated-DeltaNet linear attention (layer mask 2), one decode step.
    /// Reads `normed`, updates the layer's recurrent state + conv tail in
    /// place, and leaves the attention-branch output in `oOut`.
    /// Attribution only. STOWAWAY_ABLATE=<name> skips one kernel of the GDN
    /// decode chain so the attention command buffer's GPU time can be
    /// differenced per kernel. Output is wrong while it is set; the timing is
    /// not, because none of these kernels' cost depends on the data.
    /// Environment flags are read once per process. Reading
    /// `ProcessInfo.processInfo.environment` rebuilds a dictionary from
    /// environ every time; at ~20 kernels per layer that was ~800 rebuilds a
    /// token, and on the 35B family's 65 ms token it showed up as the
    /// hottest CPU frames in a decode sample (Swift String indexing).
    static let ablationTarget = ProcessInfo.processInfo.environment["STOWAWAY_ABLATE"]
    func ablated(_ name: String) -> Bool { Self.ablationTarget == name }
    /// `STOWAWAY_LAYER_TRACE`: one line a layer.
    static let layerTrace = ProcessInfo.processInfo.environment["STOWAWAY_LAYER_TRACE"] != nil

    /// Per-kernel GPU attribution for the GDN decode chain.
    ///
    /// STOWAWAY_KERNEL_SPLIT=1 gives every kernel of this chain its own command
    /// buffer, committed in order on the same queue, so `recordKernelGPU` can
    /// time each one rather than the chain as a whole. Data stays valid --
    /// unlike ablation, which feeds garbage downstream and measures NaN
    /// slow-paths and shortened generations instead of the kernel. The split
    /// buffers are collected here and recorded after the layer's tail wait,
    /// where their GPU timestamps exist.
    static let splitKernelTimingFlag = ProcessInfo.processInfo.environment["STOWAWAY_KERNEL_SPLIT"] == "1"
    var splitKernelTiming: Bool { Self.splitKernelTimingFlag }

    /// `STOWAWAY_DECODE_STAGED_COMMITS=0` keeps each decode stage group in
    /// one command buffer, as before.
    static let decodeStagedCommitsFlag =
        ProcessInfo.processInfo.environment["STOWAWAY_DECODE_STAGED_COMMITS"] != "0"

    /// Whether `rotate` commits at its stage boundaries. Committed in pieces,
    /// the GPU starts while the rest of the layer is still being encoded:
    /// Ornith 1.5 4-bit decodes +18-43% faster with Tempo off (cold cache)
    /// and +26-30% over 512 tokens, output identical. With Tempo on, where
    /// decode is GPU-bound rather than waiting on the SSD, it measured -1 to
    /// -4%, so it stays off there. The timed split always commits.
    ///
    /// A hyper-connection family keeps the pieces under Tempo too. Its layer
    /// encodes 10-15 ms of CPU work per token (four residual streams, the
    /// gates, the sparse indexer), and in one buffer the GPU idles until all
    /// of it is encoded: Qwen4 35B-A3B with Tempo measured 9.96 / 11.38
    /// tok/s (document / code prompt) in one buffer against 14.52 / 14.71
    /// staged, the GPU wait falling from 60-66 to 43 ms a token (2026-12-04).
    /// The `rotate` boundaries that commit under Tempo on a
    /// hyper-connection family (Qwen4): the layer's first piece, the
    /// attention core, the attention output, and the routed phase 1, instead
    /// of every kernel group. Qwen4 GGUF at budget 0.05, server, 4 runs over
    /// 2 interleaved batches (2026-12-04), against every boundary: warm
    /// 1.8k-token document 14.83 -> 15.72 tok/s, cold 13.50 -> 13.91, code
    /// prompt ~12.95 -> 13.34 (Tempo text differs run to run there, +-5%),
    /// the GPU wait ~49 -> ~46 ms a token. Without the attention output
    /// boundary: 15.70 / 13.76 / 13.00; with the tail's boundaries as well:
    /// 14.97 / 13.28 / 13.20. With Tempo off every coarse set measured
    /// slower, output identical (code prompt 8.19 tok/s at every boundary,
    /// 6.91 with this set, 7.56 with the tail's added), so every boundary
    /// commits there.
    ///
    /// The tail's boundaries (`glue.*`) commit pieces of `tailCB` before
    /// `attnCB`'s own final commit, so they are safe only when the attention
    /// output boundary has already committed `attnCB`'s last work: a set
    /// with a tail boundary but without `gdn.outproj` / `qsa.oproj` lets the
    /// GPU read the attention output before it is written (measured: wrong
    /// text). Hence presets, not free-form lists.
    static let tempoCoarseStageRoles: Set<String> = [
        "glue.entry_attn", "qsa.select", "gdn.delta", "qsa.attention",
        "gdn.outproj", "qsa.oproj", "moe_phase1", "attn_norm_qkv", "shortconv",
    ]

    /// The boundaries that commit, nil for all of them.
    enum DecodeStages: String {
        case all, coarse

        var roles: Set<String>? { self == .coarse ? RealForwardRunner.tempoCoarseStageRoles : nil }

        /// Coarse under Tempo on a hyper-connection family, else all.
        static func defaultFor(tempo: Bool, hyperConnections: Bool) -> DecodeStages {
            tempo && hyperConnections ? .coarse : .all
        }
    }

    /// `STOWAWAY_DECODE_STAGES=all|coarse` overrides the default, for A/B
    /// runs. Splitting a buffer at these boundaries never changes what runs
    /// or in which order.
    static let decodeStagesOverride = ProcessInfo.processInfo
        .environment["STOWAWAY_DECODE_STAGES"].flatMap(DecodeStages.init(rawValue:))

    /// The boundaries that commit in this runner, nil for all of them.
    var activeStageRoles: Set<String>? {
        (Self.decodeStagesOverride
            ?? DecodeStages.defaultFor(tempo: tempoMode,
                                       hyperConnections: cfg.hyperConnections.enabled)).roles
    }

    var stagedCommitsActive: Bool {
        splitKernelTiming
            || (Self.decodeStagedCommitsFlag && (!tempoMode || cfg.hyperConnections.enabled))
    }

    /// Commits the buffer at a stage boundary and continues in a new one when
    /// `stagedCommitsActive`; the committed piece is kept in
    /// `splitTimedBuffers`, whose error state is checked (and, under
    /// KERNEL_STATS, its time recorded) after the layer's wait
    /// (`settleSplitTimedBuffers`).
    func rotate(_ cb: inout MTLCommandBuffer, role: String) throws {
        guard stagedCommitsActive else { return }
        if !splitKernelTiming, let roles = activeStageRoles, !roles.contains(role) {
            return
        }
        cb.commit()
        splitTimedBuffers.append((role, cb))
        guard let next = ctx.queue.makeCommandBuffer() else {
            throw ModelError.residentBufferWrapFailed
        }
        cb = next
    }


    /// Checks the error state of the pieces `rotate` committed and records
    /// their time; call once a later buffer on the queue has completed, so
    /// every piece has too.
    func settleSplitTimedBuffers() throws {
        guard !splitTimedBuffers.isEmpty else { return }
        for (role, cb) in splitTimedBuffers {
            if let err = cb.error {
                splitTimedBuffers.removeAll(keepingCapacity: true)
                throw ModelError.commandBufferFailed(detail: "\(role) command buffer: \(err)")
            }
            recordKernelGPU(role: role, cb)
        }
        splitTimedBuffers.removeAll(keepingCapacity: true)
    }

    /// The quantized GEMV for a projection at the width its *role* declares.
    ///
    /// The runner holds one affine dispatcher per width it needs, chosen from
    /// the roles the manifest distinguishes; this picks the right one. A bf16
    /// tensor -- the dense installs' GDN `a`/`b`, or a promoted projection --
    /// takes the bf16 kernel regardless of the role's width, because it carries
    /// no scales or biases to read.
    func encodeRoleGEMV(commandBuffer cb: MTLCommandBuffer,
                        projection p: TensorView,
                        weightBits: Int,
                        x: MTLBuffer, xOffset: Int = 0,
                        y: MTLBuffer, yOffset: Int = 0,
                        m: UInt32, n: UInt32) throws {
        if p.dtype == 1 {
            try bf16Projection.encode(commandBuffer: cb,
                                      weights: p.buffer,
                                      weightsOffset: Int(p.offset),
                                      x: x, xOffset: xOffset,
                                      y: y, yOffset: yOffset,
                                      m: m, n: n)
            return
        }
        // Four-bit weights are always executable (`int4` is unconditional);
        // anything wider needs the affine dispatcher for that width -- the KV
        // role's own when the install declares it differently from the
        // attention slot's, else the attention one.
        if weightBits == 4 {
            try int4.encode(commandBuffer: cb,
                            weights: p.buffer, weightsOffset: Int(p.offset),
                            scales: p.buffer, scalesOffset: Int(p.scaleOffset),
                            biases: p.buffer, biasesOffset: Int(p.biasOffset),
                            x: x, xOffset: xOffset, y: y, yOffset: yOffset,
                            m: m, n: n)
            return
        }
        guard let dispatcher = affineByWidth[weightBits] else {
            throw ModelError.unsupportedArchitecture(
                detail: "no \(weightBits)-bit GEMV is built for a \(m)x\(n) projection")
        }
        try dispatcher.encode(commandBuffer: cb,
                              weights: p.buffer, weightsOffset: Int(p.offset),
                              scales: p.buffer, scalesOffset: Int(p.scaleOffset),
                              biases: p.buffer, biasesOffset: Int(p.biasOffset),
                              x: x, xOffset: xOffset, y: y, yOffset: yOffset,
                              m: m, n: n)
    }

    func encodePrimaryGEMV(commandBuffer cb: MTLCommandBuffer,
                                   projection p: TensorView,
                                   x: MTLBuffer, xOffset: Int = 0,
                                   y: MTLBuffer, yOffset: Int = 0,
                                   m: UInt32, n: UInt32) throws {
        // A promoted tensor carries no scales or biases, so it cannot go
        // through the quantized GEMV -- that would read the companions from
        // offset zero, which is the file header, and produce NaN. Decided from
        // the tensor's dtype because promotion is per tensor, not per slot.
        if p.dtype == 1 {
            try bf16Projection.encode(commandBuffer: cb,
                                      weights: p.buffer,
                                      weightsOffset: Int(p.offset),
                                      x: x, xOffset: xOffset,
                                      y: y, yOffset: yOffset,
                                      m: m, n: n)
            return
        }
        try encodePrimaryGEMV(commandBuffer: cb,
                          weights: p.buffer, weightsOffset: Int(p.offset),
                          scales: p.buffer, scalesOffset: Int(p.scaleOffset),
                          biases: p.buffer, biasesOffset: Int(p.biasOffset),
                          x: x, xOffset: xOffset, y: y, yOffset: yOffset,
                          m: m, n: n)
    }

    func encodePrimaryGEMV(commandBuffer cb: MTLCommandBuffer,
                                   weights: MTLBuffer, weightsOffset: Int,
                                   scales: MTLBuffer, scalesOffset: Int,
                                   biases: MTLBuffer, biasesOffset: Int,
                                   x: MTLBuffer, xOffset: Int = 0,
                                   y: MTLBuffer, yOffset: Int = 0,
                                   m: UInt32, n: UInt32) throws {
        if let affine {
            try affine.encode(commandBuffer: cb,
                          weights: weights, weightsOffset: weightsOffset,
                          scales: scales, scalesOffset: scalesOffset,
                          biases: biases, biasesOffset: biasesOffset,
                          x: x, xOffset: xOffset, y: y, yOffset: yOffset,
                          m: m, n: n)
        } else {
            try int4.encode(commandBuffer: cb,
                        weights: weights, weightsOffset: weightsOffset,
                        scales: scales, scalesOffset: scalesOffset,
                        biases: biases, biasesOffset: biasesOffset,
                        x: x, xOffset: xOffset, y: y, yOffset: yOffset,
                        m: m, n: n)
        }
    }

    /// Vocabulary head GEMV. Same shape as `encodePrimaryGEMV` but keyed off
    /// the head's own quantization, which a model may set independently of
    /// the attention slot.
    func encodeHeadGEMV(commandBuffer cb: MTLCommandBuffer,
                        weights: MTLBuffer, weightsOffset: Int,
                        scales: MTLBuffer, scalesOffset: Int,
                        biases: MTLBuffer, biasesOffset: Int,
                        x: MTLBuffer, xOffset: Int = 0,
                        y: MTLBuffer, yOffset: Int = 0,
                        m: UInt32, n: UInt32) throws {
        if let affineHead {
            try affineHead.encode(commandBuffer: cb,
                                  weights: weights, weightsOffset: weightsOffset,
                                  scales: scales, scalesOffset: scalesOffset,
                                  biases: biases, biasesOffset: biasesOffset,
                                  x: x, xOffset: xOffset, y: y, yOffset: yOffset,
                                  m: m, n: n)
        } else {
            try int4.encode(commandBuffer: cb,
                            weights: weights, weightsOffset: weightsOffset,
                            scales: scales, scalesOffset: scalesOffset,
                            biases: biases, biasesOffset: biasesOffset,
                            x: x, xOffset: xOffset, y: y, yOffset: yOffset,
                            m: m, n: n)
        }
    }

    func runSync(_ body: (MTLCommandBuffer) throws -> Void) throws -> MTLCommandBuffer? {
        guard let cb = ctx.queue.makeCommandBuffer() else { return nil }
        try body(cb)
        cb.commit()
        cb.waitUntilCompleted()
        if let err = cb.error {
            throw ModelError.commandBufferFailed(detail: String(describing: err))
        }
        return cb
    }

    /// Attention stage of one decode layer: the gated-DeltaNet branch or the
    /// softmax branch, both writing into `oOut` for the residual add.
    ///
    /// lint:allow-long the two branches are alternatives over the same set of
    /// scratch buffers; splitting them apart again would only re-create the
    /// dispatch this method exists to hold.
    func encodeDecodeAttention(
        attnCB: inout MTLCommandBuffer,
        tailCB: MTLCommandBuffer,
        softmaxCB: inout MTLCommandBuffer?,
        layer L: Int,
        kvLayer: Int? = nil,
        position: Int,
        slot: Int = 0,
        isLinear: Bool,
        rmsEps eps: Float,
        keepMask: MTLBuffer? = nil,
        qIn: MTLBuffer? = nil,
        kIn: MTLBuffer? = nil,
        vIn: MTLBuffer? = nil
    ) throws {
        let D = UInt32(cfg.hiddenSize)
        let kLayer = kvLayer ?? stateLayer(L)
        let isFull = cfg.layerIsFull(kLayer)
        let headDimL = isFull ? cfg.fullHeadDim : cfg.headDim
        let numKVL   = isFull ? cfg.numFullKVHeads : cfg.numKVHeads
        let qDim     = UInt32(cfg.numHeads * headDimL)
        let kvDim    = UInt32(numKVL * headDimL)
        let seqLen   = UInt32(position + 1)
        if cfg.layerIsShortConv(L) {
            // LFM2 short convolution: in_proj -> gated causal conv ->
            // out_proj, with a fixed-size per-slot state. No KV, no RoPE.
            try encodeShortConvDecode(attnCB, layer: L, slot: slot)
            // The layer's tail reads oOut; see the end of the ungated branch.
            try rotate(&attnCB, role: "shortconv")
        } else if isLinear {
            // Gated-DeltaNet linear attention: no KV slots, no RoPE — a
            // fixed-size recurrent state updated in place, one per slot.
            try encodeLinearAttentionDecode(&attnCB, layer: L, slot: slot)
        } else if cfg.attnOutputGate {
            // Qwen full attention: packed [query ; gate] q_proj, real
            // v_proj, no V norm, NeoX sub-dim RoPE, sigmoid output gate.
            try encodeGatedFullAttentionDecode(&attnCB, layer: L,
                                               position: position,
                                               slot: slot,
                                               seqLen: seqLen,
                                               keepMask: keepMask)
        } else {
            let kSlot = kv?.kSlot(layer: kLayer, position: position, slot: slot)
                ?? (buffer: kStage, offset: 0)
            let vSlot = kv?.vSlot(layer: kLayer, position: position, slot: slot)
                ?? (buffer: vStage, offset: 0)
            let kQuantized = kv?.keyPrecision.isQuantized == true
            let vQuantized = kv?.valuePrecision.isQuantized == true
            let kWrite = kQuantized ? (buffer: kStage, offset: 0) : kSlot
            let vWrite = vQuantized ? (buffer: vStage, offset: 0) : vSlot
            let q     = try model.qProj(layer: L)
            let k     = try model.kProj(layer: L)
            // Under the K=V quirk full layers reuse k_proj; otherwise
            // v_proj is a real tensor.
            let vProj = (isFull && cfg.attentionKEqV) ? k : (try model.vProj(layer: L))
            let o     = try model.oProj(layer: L)
            let qNorm = try model.qNorm(layer: L)
            let kNorm = try model.kNorm(layer: L)

            let qInBuf = qIn ?? normed
            let kInBuf = kIn ?? normed
            let vInBuf = vIn ?? normed

            // Width-aware, like the gated branch above: the fused kernel is
            // int4-only, so an 8-bit attention install would have had its q/k/v
            // read as packed nibbles. It is also all-or-nothing -- one dispatch
            // reads q, k and v at one width -- so it is usable only while both
            // roles are 4-bit; `encodeRoleGEMV` below routes each projection at
            // its own width, including 8-bit and a promoted bf16.
            if model.qoProjectionWeightBits == 4 && model.kvProjectionWeightBits == 4
                && qInBuf === normed && kInBuf === normed && vInBuf === normed {
                try fusedQKVGEMV.encode(commandBuffer: attnCB,
                                    qWeights: q.buffer, qWeightsOffset: Int(q.offset),
                                    qScales: q.buffer, qScalesOffset: Int(q.scaleOffset),
                                    qBiases: q.buffer, qBiasesOffset: Int(q.biasOffset),
                                    kWeights: k.buffer, kWeightsOffset: Int(k.offset),
                                    kScales: k.buffer, kScalesOffset: Int(k.scaleOffset),
                                    kBiases: k.buffer, kBiasesOffset: Int(k.biasOffset),
                                    vWeights: vProj.buffer, vWeightsOffset: Int(vProj.offset),
                                    vScales: vProj.buffer, vScalesOffset: Int(vProj.scaleOffset),
                                    vBiases: vProj.buffer, vBiasesOffset: Int(vProj.biasOffset),
                                    x: normed,
                                    qOut: qScratch,
                                    kOut: kWrite.buffer, kOutOffset: kWrite.offset,
                                    vOut: vWrite.buffer, vOutOffset: vWrite.offset,
                                    qRows: qDim,
                                    kvRows: kvDim,
                                    n: D)
            } else {
                // Each projection at its own role's width: the dense Qwen 3.5
                // installs keep k/v at 8 bits with q/o at 4, and reading an
                // 8-bit tensor through the 4-bit kernel is nonsense rather than
                // an error.
                try encodeRoleGEMV(commandBuffer: attnCB, projection: q,
                                   weightBits: model.qoProjectionWeightBits,
                                   x: qInBuf, y: qScratch, m: qDim, n: D)
                try encodeRoleGEMV(commandBuffer: attnCB, projection: k,
                                   weightBits: model.kvProjectionWeightBits,
                                   x: kInBuf, y: kWrite.buffer,
                                   yOffset: kWrite.offset, m: kvDim, n: D)
                if isFull && cfg.attentionKEqV && kInBuf === vInBuf {
                    // Full layers with K == V reuse k_proj: copy the freshly
                    // projected FP16 K rows into V instead of running the
                    // identical k_proj GEMV a second time (bit-identical).
                    let copyBytes = Int(kvDim) * MemoryLayout<Float16>.stride
                    guard let blit = attnCB.makeBlitCommandEncoder() else {
                        throw ModelError.residentBufferWrapFailed
                    }
                    blit.copy(from: kWrite.buffer, sourceOffset: kWrite.offset,
                              to: vWrite.buffer, destinationOffset: vWrite.offset,
                              size: copyBytes)
                    blit.endEncoding()
                } else {
                    try encodeRoleGEMV(commandBuffer: attnCB, projection: vProj,
                                       weightBits: model.kvProjectionWeightBits,
                                       x: vInBuf, y: vWrite.buffer,
                                       yOffset: vWrite.offset, m: kvDim, n: D)
                }
            }

            let rotated = cfg.family == .inkling2 ? 0 : (isFull
                ? UInt32(Double(cfg.fullHeadDim) * cfg.partialRotaryFactor / 2.0)
                : UInt32(headDimL / 2))
            try fusedQKVEpilogue.encode(commandBuffer: attnCB,
                                    q: qScratch,
                                    k: kWrite.buffer,
                                    kOffset: kWrite.offset,
                                    v: vWrite.buffer,
                                    vOffset: vWrite.offset,
                                    qWeight: qNorm.buffer,
                                    qWeightOffset: Int(qNorm.offset),
                                    kWeight: kNorm.buffer,
                                    kWeightOffset: Int(kNorm.offset),
                                    headDim: UInt32(headDimL),
                                    numQHeads: UInt32(cfg.numHeads),
                                    numKVHeads: UInt32(numKVL),
                                    position: UInt32(ropePosition(position, slot: slot)),
                                    theta: isFull ? Float(cfg.fullRopeTheta) : Float(cfg.ropeTheta),
                                    rotatedPairs: rotated,
                                    eps: eps,
                                    normalizeV: !Self.attentionLeavesVUnnormalized(cfg))

            guard let kv else {
                throw ModelError.internalInconsistency(
                    detail: "attention requires a KV cache")
            }
            if kv.isQuantized {
                try encodeQuantizedKV(commandBuffer: attnCB, kv: kv, layer: kLayer,
                                      position: position, slot: slot, keySource: kStage,
                                      valueSource: vStage, elementCount: Int(kvDim))
            }
            let keyView = kv.keyView(layer: kLayer, slot: slot, validTokenCount: Int(seqLen))
            let valueView = kv.valueView(layer: kLayer, slot: slot, validTokenCount: Int(seqLen))
            guard let attentionCB = ctx.queue.makeCommandBuffer() else {
                throw ModelError.residentBufferWrapFailed
            }
            softmaxCB = attentionCB
            if isFull {
                try attention.encodeFull(commandBuffer: attentionCB,
                                     q: qScratch,
                                     k: keyView.buffer, kOffset: keyView.offset,
                                     v: valueView.buffer, vOffset: valueView.offset,
                                     out: attnOut,
                                     headDim: UInt32(headDimL),
                                     numQHeads: UInt32(cfg.numHeads),
                                     numKVHeads: UInt32(numKVL),
                                     seqLen: seqLen,
                                     scale: Float(cfg.attentionScale),
                                     kvFormat: keyView,
                                     vFormat: valueView,
                                     softmaxOffset: layerSoftmaxOffsets[L])
            } else {
                let ringCapacity = kv.ringCapacity(layer: kLayer)
                let activeRingCapacity = ringCapacity > 0 && Int(seqLen) > ringCapacity
                    ? UInt32(ringCapacity)
                    : 0
                try attention.encodeSWA(commandBuffer: attentionCB,
                                    q: qScratch,
                                    k: kSlot.buffer, kOffset: keyView.offset,
                                    v: vSlot.buffer, vOffset: valueView.offset,
                                    out: attnOut,
                                    headDim: UInt32(headDimL),
                                    numQHeads: UInt32(cfg.numHeads),
                                    numKVHeads: UInt32(numKVL),
                                    seqLen: seqLen,
                                    window: UInt32(cfg.slidingWindow),
                                    scale: Float(cfg.attentionScale),
                                    ringCapacity: activeRingCapacity,
                                    kvFormat: keyView,
                                    vFormat: valueView,
                                    softmaxOffset: layerSoftmaxOffsets[L])
            }
            if cfg.family == .inkling2, let attnGateScratch, let elementwise {
                let gateAttn = try model.attnGate(layer: L)
                try encodeRoleGEMV(commandBuffer: tailCB, projection: gateAttn,
                                   weightBits: model.qoProjectionWeightBits,
                                   x: qInBuf, y: attnGateScratch, m: qDim, n: D)
                try elementwise.encodeSigmoidGateMul(commandBuffer: tailCB,
                                                    out: attnOut,
                                                    gate: attnGateScratch,
                                                    count: Int(qDim))
            }
            // Same width-awareness as the projections above; `int4` here was the
            // last int4-only call on this branch.
            try encodeRoleGEMV(commandBuffer: tailCB, projection: o,
                               weightBits: model.qoProjectionWeightBits,
                               x: attnOut, y: oOut, m: D, n: qDim)
            // Staged commits put tailCB on the queue at its first stage
            // boundary, which comes before the layer loop commits attnCB and
            // softmaxCB. So enqueue the projections and the softmax here,
            // ahead of it: left in place, the O-projection ran before the
            // attention it reads, and Gemma 4 (the family on this branch
            // that is installed) produced word salad from 5326b74d on. The
            // gated and linear branches end in a rotate for the same reason.
            if stagedCommitsActive {
                try rotate(&attnCB, role: "attn_norm_qkv")
                attentionCB.commit()
                splitTimedBuffers.append((isFull ? "attn_softmax_full" : "attn_softmax_swa",
                                          attentionCB))
                softmaxCB = nil
            }
        }

        // Plain pre-norm residual block: hidden += attention branch,
        // then one post-attention norm feeds router, shared expert,
        // and routed phase 1 (routedX doubles as moeX).
    }

    /// Gemma 4 normalizes V (no-scale RMSNorm) in the ungated branch; LFM2,
    /// Flint, and Maxwell use V as projected.
    static func attentionLeavesVUnnormalized(_ config: ArchConfig) -> Bool {
        config.family == .lfm2moe || config.family == .flint || config.family == .maxwell
    }

    /// One LFM2 short-convolution block for one token: `normed` in, `oOut`
    /// out, the slot's conv state advanced.
    func encodeShortConvDecode(_ cb: MTLCommandBuffer, layer L: Int, slot: Int) throws {
        guard let shortConv, let shortConvState, let bcx = shortConvBCX,
              let gated = shortConvY else {
            throw ModelError.internalInconsistency(
                detail: "layer \(L) is a short convolution but the runner built none")
        }
        let D = cfg.hiddenSize
        try encodeRoleGEMV(commandBuffer: cb, projection: try model.shortConvInProj(layer: L),
                           weightBits: model.shortConvWeightBits,
                           x: normed, y: bcx, m: UInt32(3 * D), n: UInt32(D))
        try shortConv.encodeDecode(commandBuffer: cb, bcx: bcx,
                                   kernel: try model.shortConvKernel(layer: L),
                                   state: shortConvState.state(layer: L, slot: slot),
                                   out: gated, d: D, kernelSize: cfg.shortConvKernelSize)
        try encodeRoleGEMV(commandBuffer: cb, projection: try model.shortConvOutProj(layer: L),
                           weightBits: model.shortConvWeightBits,
                           x: gated, y: oOut, m: UInt32(D), n: UInt32(D))
    }

    func finishPendingRoutedCommand(_ pending: PendingRoutedCommand,
                                    waitIfNeeded: Bool) throws {
        defer { pending.expertLease?.release() }
        // A staged Metal-I/O batch owns its source buffers until the compute
        // command has completed. If any command/error path exits early, leave
        // the cache entries empty rather than retaining a LOADING slot.
        var finalizedStagingTransfer = false
        defer {
            if let operation = pending.storageOperation {
                if operation.storage.requiresGPUFinalization,
                   !finalizedStagingTransfer {
                    model.failRoutedExpertStagingTransfer(plan: operation.plan)
                }
                operation.storage.releaseStagingTransfer()
            }
        }
        if waitIfNeeded {
            if let sharedCB = pending.sharedCB {
                try waitForCompletion(sharedCB)
            }
            if let phase1HitCB = pending.phase1HitCB {
                try waitForCompletion(phase1HitCB)
            }
            try waitForCompletion(pending.cb)
        } else if let err = pending.cb.error {
            throw ModelError.commandBufferFailed(
                detail: "routed layer command buffer: \(err)")
        }
        if let operation = pending.storageOperation {
            // Event-gated commands cannot complete before this operation is
            // terminal, so this is an error check, not a successful-I/O host
            // wait. A failed read is surfaced after safe no-op kernels have
            // prevented incomplete slot bytes from being dereferenced.
            try operation.storage.wait()
            if operation.storage.requiresGPUFinalization {
                try model.finalizeRoutedExpertStagingTransfer(plan: operation.plan)
                finalizedStagingTransfer = true
            }
            totalIOQueueNanos &+= operation.storage.submissionToStartNanos
            totalIoNanos &+= operation.storage.loadNanos
            totalMissIoNanos &+= operation.storage.loadNanos
            if let latest = pending.overlapCompletionClock?.latest(
                expected: pending.expectedOverlapCompletions) {
                let completed = operation.storage.completedNanos
                if completed > latest {
                    totalExposedIoNanos &+= completed - latest
                }
            }
        }
        if let sharedCB = pending.sharedCB, let err = sharedCB.error {
            throw ModelError.commandBufferFailed(
                detail: "shared-expert command buffer: \(err)")
        }
        if let phase1HitCB = pending.phase1HitCB, let err = phase1HitCB.error {
            throw ModelError.commandBufferFailed(
                detail: "routed phase-1 hit command buffer: \(err)")
        }
        if let sharedCB = pending.sharedCB {
            recordKernelGPU(role: "shared_expert", sharedCB)
        }
        if let phase1HitCB = pending.phase1HitCB {
            recordKernelGPU(role: "moe_phase1_hit", phase1HitCB)
        }
        try settleSplitTimedBuffers()
        recordKernelGPU(role: pending.kernelRole, pending.cb)
        totalCb2Nanos &+= pending.encodeAndCommitNanos
    }

    func writeActiveSlots(_ slots: [UInt32], into buffer: MTLBuffer) {
        let ptr = buffer.contents().assumingMemoryBound(to: UInt32.self)
        for i in 0..<slots.count { ptr[i] = slots[i] }
    }

    /// Encodes the shared dense MLP into an existing command buffer.
    func encodeSharedExpertInto(
        _ commandBuffer: MTLCommandBuffer,
        layer L: Int,
        rowX: MTLBuffer? = nil,
        rowY: MTLBuffer? = nil
    ) throws {
        let routedX = rowX ?? self.routedX
        let h1Buf = rowY ?? self.h1Buf
        let sharedProj = try sharedProjections(layer: L)
        let D = UInt32(cfg.hiddenSize)
        try shared.encode(commandBuffer: commandBuffer,
                          x: cfg.ffnSandwichNorms ? denseX : routedX,
                          gate: sharedProj.gate,
                          up: sharedProj.up,
                          down: sharedProj.down,
                          y: h1Buf,
                          scratchGate: denseScratchGate,
                          scratchUp: denseScratchUp,
                          scratchAct: denseScratchAct)
        if cfg.ffnSandwichNorms {
            let postFFN1 = try model.postFFN1(layer: L)
            try rms.encodeBF16W(commandBuffer: commandBuffer, x: h1Buf,
                                weight: postFFN1.buffer, weightOffset: Int(postFFN1.offset),
                                out: h1Buf, d: D, eps: 1e-6)
        }
        if cfg.sharedExpertGated {
            let gateView = sharedProj.scalarGate!
            try encodeScalarGate(commandBuffer: commandBuffer,
                                 view: gateView,
                                 x: routedX,
                                 y: sharedScalarGateBuf!,
                                 n: D)
            try elementwise!.encodeSigmoidScalarMul(commandBuffer: commandBuffer,
                                                    y: h1Buf,
                                                    gate: sharedScalarGateBuf!,
                                                    count: cfg.hiddenSize)
        }
    }

    /// Encodes the shared dense MLP and commits it immediately.
    ///
    /// It depends only on `routedX`, which `tailCB` produces, so it can be
    /// queued the moment `tailCB` is committed -- before the router readback,
    /// not after it. Both sit on the same queue, so the GPU runs this while the
    /// CPU is blocked waiting for `tailCB` to report the routing.
    ///
    /// That ordering is the whole point. Encoding it after the readback left a
    /// measured 7.88 ms/token of GPU idle in the
    /// `attn_tail_router -> shared_expert` transition -- 0.197 ms per layer of
    /// command-buffer round trip during which the GPU had nothing queued, and
    /// the largest single component of decode's idle time.
    func encodeAndCommitSharedExpert(
        layer L: Int,
        completionClock: CommandCompletionClock?,
        x rowX: MTLBuffer? = nil,
        y rowY: MTLBuffer? = nil
    ) throws -> MTLCommandBuffer {
        guard let sharedCB = ctx.queue.makeCommandBuffer() else {
            throw ModelError.residentBufferWrapFailed
        }
        try encodeSharedExpertInto(sharedCB, layer: L, rowX: rowX, rowY: rowY)
        completionClock?.track(sharedCB)
        sharedCB.commit()
        return sharedCB
    }

    /// Scores layer 0's router against the token embedding inside `embedCB` so
    /// layer 0 can speculatively prefetch while PLE and attention run.
    private func encodeL0PrefetchProbe(commandBuffer cb: MTLCommandBuffer, eps: Float) throws {
        let postAttn0 = try model.postAttnNorm(layer: 0)
        try encodeResidualEntryDecode(commandBuffer: cb,
                                      hidden: hidden, norm: postAttn0,
                                      out: routedX, sublayer: .mlp,
                                      layer: 0, eps: eps)
        let router0 = try model.router(layer: 0)
        let selectionBias = cfg.routerSigmoidBias
            ? try model.routerExpertBias(layer: 0).asBufferOffset : nil
        try moe.encodeRouter(commandBuffer: cb,
                             weights: router0.buffer, weightsOffset: Int(router0.offset),
                             scales: router0.buffer, scalesOffset: Int(router0.scaleOffset),
                             biases: router0.buffer, biasesOffset: Int(router0.biasOffset),
                             hidden: routedX,
                             effectiveScale: effectiveScaleBuffers[0],
                             perExpertScale: onesPerExpertScale!,
                             perExpertScaleOffset: 0,
                             outIndices: prefetchPredictionIndices,
                             outWeights: prefetchPredictionWeights,
                             numExperts: UInt32(cfg.numExperts),
                             d: UInt32(cfg.hiddenSize),
                             topK: UInt32(cfg.topKExperts),
                             selectionBias: selectionBias,
                             logits: moe.predictionLogits)
    }

    /// Launches next-layer speculative prefetch using the dense resident mask
    /// and the optional self-tuning adoption gate.
    func beginPredictivePrefetch(
        targetLayer target: Int,
        targetStep tStep: Int,
        currentLayer L: Int,
        currentStep cStep: Int,
        predicted: [Int],
        checkGate: Bool = true
    ) throws {
        guard let predictivePrefetch, target >= 0, target < cfg.numLayers, !predicted.isEmpty else {
            return
        }
        if checkGate, let gate = prefetchGate, !gate.shouldPrefetch(layer: target) {
            return
        }
        try model.copyRoutedExpertResidentMask(layer: target, into: &decodeResidentMaskScratch)
        let mask = decodeResidentMaskScratch
        try predictivePrefetch.begin(
            model: model, layer: target, targetStep: tStep,
            experts: predicted,
            isResident: { e in e >= 0 && e < mask.count && mask[e] },
            currentLayer: L, currentStep: cStep)
    }

    /// Rescales Gemma 4 stand-in routing weights by
    /// `per_expert_scale[standIn] / per_expert_scale[orig]` on CPU so each
    /// substituted expert uses its own learned per-expert scale.
    func rescaleGemmaStandInWeights(layer: Int,
                                    original: [Int],
                                    replaced: [Int],
                                    weightsBuffer: MTLBuffer) throws {
        guard cfg.ffnSandwichNorms, TempoTuning.gemmaScale else { return }
        let scaleView = try model.routerPerExpertScale(layer: layer)
        let scalePtr = scaleView.buffer.contents()
            .advanced(by: Int(scaleView.offset))
            .assumingMemoryBound(to: UInt16.self)
        let k = cfg.topKExperts
        let isFloat = weightsBuffer.length >= k * MemoryLayout<Float>.stride
        for i in original.indices where original[i] != replaced[i] {
            let origS = Quantization.bf16ToFloat(scalePtr[original[i]])
            let candS = Quantization.bf16ToFloat(scalePtr[replaced[i]])
            guard origS > 1e-6, candS > 1e-6 else { continue }
            let ratio = min(2.0, max(0.5, candS / origS))
            if isFloat {
                let p = weightsBuffer.contents().bindMemory(to: Float.self, capacity: k)
                p[i] *= ratio
            } else {
                let p = weightsBuffer.contents().bindMemory(to: Float16.self, capacity: k)
                p[i] = Float16(Float(p[i]) * ratio)
            }
        }
    }

    /// Shared Tempo stand-in selector used by both single-token decode and
    /// multi-row DFlash verification passes so both apply the exact same
    /// knapsack, byte-scale, and ghost-regret rules.
    func chooseTempoStandIns(
        layer: Int,
        experts: [Int],
        weight: (Int) -> Float,
        routerLogitsBuffer: MTLBuffer,
        availableMask: [Bool]
    ) throws -> (experts: [Int], substitutions: Int, totalRegret: Float) {
        let logits = routerLogitsBuffer.contents()
            .bindMemory(to: Float.self, capacity: Int(cfg.numExperts))
        return try chooseTempoStandInsWithReader(
            layer: layer, experts: experts, weight: weight,
            logit: { logits[$0] }, availableMask: availableMask)
    }

    func chooseTempoStandInsWithArray(
        layer: Int,
        experts: [Int],
        weight: (Int) -> Float,
        logits: [Float],
        availableMask: [Bool]
    ) throws -> (experts: [Int], substitutions: Int, totalRegret: Float) {
        try chooseTempoStandInsWithReader(
            layer: layer, experts: experts, weight: weight,
            logit: { logits[$0] }, availableMask: availableMask)
    }

    private func chooseTempoStandInsWithReader(
        layer: Int,
        experts: [Int],
        weight: (Int) -> Float,
        logit: (Int) -> Float,
        availableMask: [Bool]
    ) throws -> (experts: [Int], substitutions: Int, totalRegret: Float) {
        let selectionBiasFn: ((Int) -> Float)?
        let costUsesSelectionBias: Bool
        let sbMode = TempoTuning.sigmoidBiasMode(for: cfg.family)
        if cfg.routerSigmoidBias, sbMode != .off {
            let biasView = try model.routerExpertBias(layer: layer)
            let biasPtr = biasView.buffer.contents()
                .advanced(by: Int(biasView.offset))
                .assumingMemoryBound(to: Float.self)
            selectionBiasFn = { biasPtr[$0] }
            costUsesSelectionBias = sbMode == .both
        } else {
            selectionBiasFn = nil
            costUsesSelectionBias = false
        }
        let useKnapsackDecision = TempoTuning.knapsack || TempoTuning.regretPromote
            || TempoTuning.byteScale
        if useKnapsackDecision {
            let byteScale = (TempoTuning.byteScale && layer < layerTempoBudgetScales.count)
                ? layerTempoBudgetScales[layer] : 1.0
            let effectiveBudget = tempoBudget * byteScale
            var layerRegret: [Float]? = nil
            let sharedRegretBase: UnsafeMutablePointer<Float>?
            if TempoTuning.regretPromote, let buf = inklingGhostRegretBuffer,
               cfg.family == .inkling2, TempoTuning.inklingGPUSelect,
               layer < cfg.numLayers {
                let ptr = buf.contents().bindMemory(
                    to: Float.self, capacity: cfg.numLayers * cfg.numExperts)
                    .advanced(by: layer * cfg.numExperts)
                var snapshot = [Float](repeating: 0, count: cfg.numExperts)
                for e in 0..<cfg.numExperts {
                    if availableMask[e] {
                        ptr[e] = 0
                    } else if ptr[e] > 0 {
                        ptr[e] *= 0.985
                    }
                    snapshot[e] = ptr[e]
                }
                layerRegret = snapshot
                sharedRegretBase = ptr
            } else if TempoTuning.regretPromote, layer < tempoGhostRegret.count {
                // Decay accumulated regret (`*= 0.985`) and clear any expert now available.
                for e in tempoGhostRegret[layer].indices {
                    if availableMask[e] {
                        tempoGhostRegret[layer][e] = 0
                    } else if tempoGhostRegret[layer][e] > 0 {
                        tempoGhostRegret[layer][e] *= 0.985
                    }
                }
                layerRegret = tempoGhostRegret[layer]
                sharedRegretBase = nil
            } else {
                sharedRegretBase = nil
            }
            let knapConfig = TempoPlan.KnapsackConfig(
                knapsackEnabled: TempoTuning.knapsack,
                regretPromoteEnabled: TempoTuning.regretPromote)
            let decision = TempoPlan.applyStandInsKnapsack(
                experts: experts, weight: weight, logit: logit,
                isAvailable: { e in availableMask[e] },
                expertCount: cfg.numExperts,
                minRank: tempoMinRank, budget: effectiveBudget,
                ghostRegret: layerRegret,
                config: knapConfig,
                selectionBias: selectionBiasFn,
                costUsesSelectionBias: costUsesSelectionBias)
            if TempoTuning.regretPromote, let ptr = sharedRegretBase {
                for item in decision.substitutedRegrets
                    where item.origExpert >= 0 && item.origExpert < cfg.numExperts {
                    ptr[item.origExpert] += item.regret
                }
                for kept in decision.keptMissExperts
                    where kept >= 0 && kept < cfg.numExperts {
                    ptr[kept] = 0
                }
            } else if TempoTuning.regretPromote, layer < tempoGhostRegret.count {
                for item in decision.substitutedRegrets
                    where item.origExpert >= 0 && item.origExpert < tempoGhostRegret[layer].count {
                    tempoGhostRegret[layer][item.origExpert] += item.regret
                }
                for kept in decision.keptMissExperts
                    where kept >= 0 && kept < tempoGhostRegret[layer].count {
                    tempoGhostRegret[layer][kept] = 0
                }
            }
            return (decision.experts, decision.substitutions, decision.totalRegret)
        }
        return TempoPlan.applyStandInsWithRegret(
            experts: experts, weight: weight, logit: logit,
            isAvailable: { e in availableMask[e] },
            expertCount: cfg.numExperts,
            minRank: tempoMinRank, budget: tempoBudget,
            selectionBias: selectionBiasFn,
            costUsesSelectionBias: costUsesSelectionBias)
    }

    func resetLastTokenTempoState() {
        lastTokenTempoSubstitutions = 0
        lastTokenTempoTotalRegret = 0
        lastTokenTempoMaxLayerRegret = 0
    }

    func recordTokenTempoStep(substitutions: Int, layerRegret: Float) {
        guard substitutions > 0 else { return }
        lastTokenTempoSubstitutions &+= substitutions
        lastTokenTempoTotalRegret += layerRegret
        if layerRegret > lastTokenTempoMaxLayerRegret {
            lastTokenTempoMaxLayerRegret = layerRegret
        }
    }

    /// Saves pre-token recurrent state and Tempo accounting snapshots so an
    /// uncertain Tempo-substituted token (`p_top1 < tempoRollbackP`) can be
    /// rolled back cleanly and replayed with exact experts.
    func saveTempoRollbackCheckpoint() throws {
        tempoRollbackSavedPLEContext = pleContext
        tempoRollbackSavedTotalSubstitutions = totalTempoSubstitutions
        tempoRollbackSavedSubstitutionsByRank = tempoSubstitutionsByRank
        if !tempoGhostRegret.isEmpty {
            tempoRollbackSavedGhostRegret = tempoGhostRegret
        }
        if let regretBuf = inklingGhostRegretBuffer {
            let count = regretBuf.length / MemoryLayout<Float>.stride
            if tempoRollbackSavedInklingGhostRegret.count != count {
                tempoRollbackSavedInklingGhostRegret = [Float](repeating: 0, count: count)
            }
            tempoRollbackSavedInklingGhostRegret.withUnsafeMutableBytes { dst in
                _ = memcpy(dst.baseAddress!, regretBuf.contents(), count * MemoryLayout<Float>.stride)
            }
        }
        let needsGPUCapture = gdnState != nil || shortConvState != nil || pleBlock != nil
            || (inklingSConvState != nil && inklingSConvSpeculativeState != nil)
        guard needsGPUCapture else { return }
        guard let cb = ctx.queue.makeCommandBuffer() else {
            throw ModelError.residentBufferWrapFailed
        }
        cb.label = "tempo.rollback.checkpoint"
        try gdnState?.encodeSpeculativeCapture(commandBuffer: cb)
        try shortConvState?.encodeSpeculativeCapture(commandBuffer: cb)
        try pleBlock?.encodeSaveWindow(commandBuffer: cb, slot: 0)
        if let src = inklingSConvState, let dst = inklingSConvSpeculativeState {
            guard let blit = cb.makeBlitCommandEncoder() else {
                throw ModelError.residentBufferWrapFailed
            }
            blit.copy(from: src, sourceOffset: 0, to: dst, destinationOffset: 0, size: src.length)
            blit.endEncoding()
        }
        cb.commit()
    }

    /// Returns whether the most recent decode step should be rolled back and
    /// replayed with exact experts given its post-softmax top-1 probability.
    public func shouldRollbackLastTempoToken(top1Prob: Float) -> Bool {
        guard isTempoRollbackActive,
              !dflashVerifying,
              lastTokenTempoSubstitutions > 0 else {
            return false
        }
        totalTempoRollbackCandidates &+= 1
        guard top1Prob.isFinite, top1Prob < tempoRollbackP else {
            return false
        }
        if tempoRollbackMinRegret > 0 {
            return lastTokenTempoTotalRegret >= tempoRollbackMinRegret
        }
        return true
    }

    /// Rolls back the previous speculative Tempo step at `position` on `slot`
    /// and re-runs it with `forceExact: true`, writing exact logits into `logits`.
    public func rollbackAndReproduceExact(token: Int32,
                                          position: Int,
                                          slot: Int = 0,
                                          into logits: MTLBuffer) async throws {
        try await forwardStepGate.acquire()
        do {
            try prefillChunkState.requireClean(operation: "rollbackAndReproduceExact")
            guard slot == 0 else {
                throw GeneratorError.invalidGenerationConfig(
                    "Tempo rollback is single-sequence; slot \(slot) is not supported")
            }
            let needsGPURestore = gdnState != nil || shortConvState != nil || pleBlock != nil
                || (inklingSConvState != nil && inklingSConvSpeculativeState != nil)
            if needsGPURestore {
                guard let cb = ctx.queue.makeCommandBuffer() else {
                    throw ModelError.residentBufferWrapFailed
                }
                cb.label = "tempo.rollback.restore"
                try gdnState?.encodeSpeculativeRestore(commandBuffer: cb)
                try shortConvState?.encodeSpeculativeRestore(commandBuffer: cb)
                try pleBlock?.encodeRestoreWindow(commandBuffer: cb, slot: 0)
                if let dst = inklingSConvState, let src = inklingSConvSpeculativeState {
                    guard let blit = cb.makeBlitCommandEncoder() else {
                        throw ModelError.residentBufferWrapFailed
                    }
                    blit.copy(from: src, sourceOffset: 0, to: dst, destinationOffset: 0, size: dst.length)
                    blit.endEncoding()
                }
                cb.commit()
                try waitForCompletion(cb)
            }
            if pleBlock != nil {
                pleContext = tempoRollbackSavedPLEContext
            }
            if !tempoRollbackSavedGhostRegret.isEmpty,
               tempoRollbackSavedGhostRegret.count == tempoGhostRegret.count {
                tempoGhostRegret = tempoRollbackSavedGhostRegret
            }
            if let regretBuf = inklingGhostRegretBuffer,
               tempoRollbackSavedInklingGhostRegret.count * MemoryLayout<Float>.stride == regretBuf.length {
                tempoRollbackSavedInklingGhostRegret.withUnsafeBytes { src in
                    _ = memcpy(regretBuf.contents(), src.baseAddress!, regretBuf.length)
                }
            }
            totalTempoSubstitutions = tempoRollbackSavedTotalSubstitutions
            tempoSubstitutionsByRank = tempoRollbackSavedSubstitutionsByRank
            try kv?.rewind(slot: slot, to: position)
            resetTransientState()
            totalTempoRollbacks &+= 1
            try await produceToken(token: token,
                                   position: position,
                                   slot: slot,
                                   into: logits,
                                   emitHead: true,
                                   outputMode: .logits,
                                   forceExact: true)
        } catch {
            await forwardStepGate.release()
            throw error
        }
        await forwardStepGate.release()
    }

    /// Replaces non-resident expert picks with the closest resident stand-in
    /// in the same layer when Tempo mode is enabled, avoiding SSD stalls.
    /// The rule itself is `TempoPlan`.
    private func applyTempoStandIns(
        layer: Int,
        experts: inout [Int],
        readyPrefetches: [Int: MTLBuffer]
    ) throws {
        guard tempoMode else { return }
        try model.copyRoutedExpertResidentMask(layer: layer, into: &decodeResidentMaskScratch)
        for prefetchedExpert in readyPrefetches.keys
            where prefetchedExpert >= 0 && prefetchedExpert < decodeResidentMaskScratch.count {
            decodeResidentMaskScratch[prefetchedExpert] = true
        }
        let plan = try chooseTempoStandIns(
            layer: layer, experts: experts,
            weight: routingWeightReader(outWeights),
            routerLogitsBuffer: moe.routerLogits,
            availableMask: decodeResidentMaskScratch)
        if plan.substitutions > 0 {
            if tempoSubstitutionsByRank.count < experts.count {
                tempoSubstitutionsByRank += [UInt64](
                    repeating: 0, count: experts.count - tempoSubstitutionsByRank.count)
            }
            for i in experts.indices where experts[i] != plan.experts[i] {
                tempoSubstitutionsByRank[i] &+= 1
            }
            try rescaleGemmaStandInWeights(layer: layer, original: experts,
                                           replaced: plan.experts, weightsBuffer: outWeights)
        }
        experts = plan.experts
        totalTempoSubstitutions &+= UInt64(plan.substitutions)
        recordTokenTempoStep(substitutions: plan.substitutions, layerRegret: plan.totalRegret)
        model.telemetry.layers[layer].noteStandIns(plan.substitutions)
    }

    /// Reads rank `i`'s routing weight from a router output buffer, which
    /// holds fp32 weights or, when too small for those, fp16.
    func routingWeightReader(_ buffer: MTLBuffer) -> (Int) -> Float {
        let k = cfg.topKExperts
        if buffer.length >= k * MemoryLayout<Float>.stride {
            let p = buffer.contents().bindMemory(to: Float.self, capacity: k)
            return { p[$0] }
        }
        let p = buffer.contents().bindMemory(to: Float16.self, capacity: k)
        return { Float(p[$0]) }
    }

    /// Routed-expert stage of one decode layer: top-k readback, expert fetch,
    /// phase-1/phase-2 encode, and the deferred completion hand-off.
    ///
    /// lint:allow-long one pipeline whose phases share the fetch plan, the
    /// argument buffer and the slot scratch; the layer trace at the end reports
    /// timings from every phase, so splitting it would mean threading those
    /// back out purely to shorten a function.
    func encodeDecodeRoutedMoE(
        layer L: Int,
        position: Int,
        attnCB: MTLCommandBuffer,
        tailCB: MTLCommandBuffer,
        sharedCB: MTLCommandBuffer?,
        overlapCompletionClock: CommandCompletionClock?,
        pending pendingRoutedCommand: inout PendingRoutedCommand?,
        bodyStart tBodyStart: UInt64,
        cb1Start tCb1Start: UInt64,
        waitMark tWait: UInt64,
        waitNanos: UInt64,
        previousRoutedMicros prevRoutedUs: Double,
        predictedNextLayer: [Int],
        predictedNextLayerWeights: [Float] = [],
        targetLayer: Int? = nil,
        step: Int? = nil,
        targetStep: Int? = nil,
        forceExact: Bool = false
    ) async throws {
        let D    = UInt32(cfg.hiddenSize)
        let FmoE = UInt32(cfg.moeIntermediateSize)
        CausalProfiler.recordGlobal(.routerPublishObserved,
                                    layer: UInt32(L),
                                    aux0: UInt32(max(0, position)),
                                    aux1: 0)
        CausalProfiler.recordGlobal(.slotResolveStart,
                                    layer: UInt32(L),
                                    aux0: UInt32(max(0, position)),
                                    aux1: 0)
        let readbackStarted = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        let idxPtr = outIndices.contents().bindMemory(to: UInt32.self,
                                                      capacity: cfg.topKExperts)
        decodeExpertsScratch.removeAll(keepingCapacity: true)
        decodeExpertsScratch.reserveCapacity(cfg.topKExperts)
        for i in 0..<cfg.topKExperts {
            decodeExpertsScratch.append(min(Int(idxPtr[i]), cfg.numExperts - 1))
        }
        totalRouterReadbackNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - readbackStarted
        var experts = decodeExpertsScratch
        decodeOriginalExpertsScratch = experts
        let originalExperts = decodeOriginalExpertsScratch
        recordRouteTrace(layer: L, position: position, experts: experts)
        routeUsage.note(layer: L, position: position, experts: experts)

        let routedOffsets = try model.routedExpertOffsets(layer: L)
        let topK = UInt32(cfg.topKExperts)
        let canUsePlannedFetch = cfg.topKExperts <= moe.maxStreamedExperts
        let residentBeforePlan = prefetchTraceFD >= 0
            ? try model.routedExpertResidentIDs(layer: L) : []
        var readyPrefetches: [Int: MTLBuffer]
        let prefetchWrongCount: Int
        if let predictivePrefetch {
            let awaitMinRank = (tempoMode && !forceExact) ? tempoMinRank : Int.max
            if TempoTuning.decouplePrefetch {
                let inspection = predictivePrefetch.inspectLayer(
                    layer: L, experts: experts, awaitMinRank: awaitMinRank)
                readyPrefetches = inspection.completed
                for item in inspection.urgentPending {
                    do {
                        try await item.op.completion()
                        readyPrefetches[item.expert] = item.buffer
                    } catch {
                        // Fall back to demand fetch if the speculative read failed.
                    }
                }
                if !forceExact {
                    try applyTempoStandIns(layer: L, experts: &experts, readyPrefetches: readyPrefetches)
                }
                if !inspection.deferredPending.isEmpty {
                    let resolved = await predictivePrefetch.resolveDeferred(
                        inspection.deferredPending, keptExperts: experts)
                    for (expert, buffer) in resolved {
                        readyPrefetches[expert] = buffer
                    }
                }
                prefetchWrongCount = inspection.wrongCount
            } else {
                let wrongBefore = predictivePrefetch.matchedWrong
                readyPrefetches = try await predictivePrefetch.readyBuffers(
                    layer: L, experts: experts, awaitMinRank: awaitMinRank)
                prefetchWrongCount = predictivePrefetch.matchedWrong - wrongBefore
                if !forceExact {
                    try applyTempoStandIns(layer: L, experts: &experts, readyPrefetches: readyPrefetches)
                }
            }
        } else {
            readyPrefetches = [:]
            prefetchWrongCount = 0
            if !forceExact {
                try applyTempoStandIns(layer: L, experts: &experts, readyPrefetches: readyPrefetches)
            }
        }
        decodeExpertsScratch = experts
        let adoptedPrefetches: [Int: MTLBuffer] = readyPrefetches.isEmpty
            ? [:] : readyPrefetches.filter { experts.contains($0.key) }
        if let gate = prefetchGate, !forceExact {
            let adoptedCount = adoptedPrefetches.count
            // A non-top-k completed prefetch adopted as a stand-in was useful;
            // only count un-adopted wrong prefetches against the layer's EMA.
            let standInAdopted = adoptedPrefetches.keys.count(where: { !originalExperts.contains($0) })
            let unusedWrong = max(0, prefetchWrongCount - standInAdopted)
            gate.recordOutcome(layer: L, adopted: adoptedCount, wrong: unusedWrong)
        }
        let cachePlanStarted = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        let plannedFetch = canUsePlannedFetch
            ? try model.planRoutedExperts(
                layer: L, experts: experts, prefetched: adoptedPrefetches,
                accountingExperts: originalExperts, isDecodeStep: true,
                skipDecodeAccounting: forceExact)
            : nil
        totalCachePlanNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - cachePlanStarted
        if !adoptedPrefetches.isEmpty {
            predictivePrefetch?.consume(layer: L, experts: Set(adoptedPrefetches.keys))
            totalPrefetchAdopted &+= UInt64(adoptedPrefetches.count)
        }
        let missesForTrace = plannedFetch.map { plan in
            plan.misses.map { experts[$0] }
        } ?? experts
        recordPrefetchTrace(layer: L, position: position, experts: experts,
                            misses: missesForTrace, resident: residentBeforePlan,
                            nextLayerPrediction: predictedNextLayer,
                            next2LayerPrediction: lastPredictedNext2Layer,
                            nextLayerWeights: predictedNextLayerWeights)
        let expertLease = try plannedFetch.map { try model.pinRoutedExperts(for: $0) }
        // v4.2 Phase B: once slots and generations are reserved and pinned,
        // submit real storage immediately. Hit partitioning, argument binding,
        // and command encoding below now overlap the reader queue.
        let shouldSubmitImmediately = expertIOSubmission == .immediate
            || expertIOSynchronization == .event
        let plannedLoad = shouldSubmitImmediately
            ? try plannedFetch.map {
                try model.beginFetchRoutedExperts(
                    plan: $0,
                    eventDriven: expertIOSynchronization == .event && !$0.misses.isEmpty)
            }
            : nil
        var transferredExpertLease = false
        var phase1HitCB: MTLCommandBuffer?
        defer {
            if !transferredExpertLease {
                // A thrown fetch/encode must not make a hit slot evictable
                // while its already-committed phase-1 command is still reading.
                if let phase1HitCB, let expertLease {
                    try? waitForCompletion(phase1HitCB)
                    expertLease.release()
                } else {
                    expertLease?.release()
                }
            }
        }
        var phase1HitSplitArgBuf: MTLBuffer?
        decodeHitSplitRoutedBufsScratch.removeAll(keepingCapacity: true)
        decodeHitSplitRoutedOffsetsScratch.removeAll(keepingCapacity: true)
        decodeHitSlotsScratch.removeAll(keepingCapacity: true)
        decodeMissSlotsScratch.removeAll(keepingCapacity: true)

        if let plan = plannedFetch,
           (decodeExpertExecution == .hitFixup
                || decodeExpertExecution == .gpuResidency) {
            if decodeExpertExecution == .gpuResidency {
                let hitCount = min(
                    Int(residencyHitCount.contents().load(as: UInt32.self)),
                    cfg.topKExperts)
                let missCount = min(
                    Int(residencyMissCount.contents().load(as: UInt32.self)),
                    cfg.topKExperts)
                let hitPointer = residencyHitPositions.contents()
                    .bindMemory(to: UInt32.self, capacity: cfg.topKExperts)
                let missPointer = residencyMissPositions.contents()
                    .bindMemory(to: UInt32.self, capacity: cfg.topKExperts)
                for index in 0..<hitCount {
                    decodeHitSlotsScratch.append(hitPointer[index])
                }
                for index in 0..<missCount {
                    decodeMissSlotsScratch.append(missPointer[index])
                }
                // The GPU appends through an atomic counter, so its ordering
                // is the order threads finished -- not the ascending order
                // `DecodeExpertPartition.populate` produces on the CPU. Sort
                // before both the comparison and the use: the encoders below
                // consume these in the CPU path's order, so an unsorted GPU
                // partition would execute a different assignment even when it
                // classified every expert correctly.
                decodeHitSlotsScratch.sort()
                decodeMissSlotsScratch.sort()
                // The GPU classifies against the residency table as it stood
                // when the kernel ran, which is *before* the cache plan adopts
                // prefetched experts. Adoption memcpys a prefetched expert into
                // its slot and drops it from `plan.misses`, so the GPU's list is
                // legitimately the CPU's plus the adoptions -- one per layer at
                // the shipped prefetch depth of 1. Requiring equality made the
                // mode unusable on any build with prefetch enabled.
                //
                // A miss the CPU sees and the GPU does not is the real error:
                // that direction means the table claimed residency for
                // something the eviction authority had already reclaimed.
                let gpuMisses = decodeMissSlotsScratch.map(Int.init)
                let planMisses = plan.misses.sorted()
                guard Set(gpuMisses).isSuperset(of: planMisses) else {
                    throw ModelError.internalInconsistency(
                        detail: "GPU residency classification disagrees with cache "
                            + "plan: gpu=\(gpuMisses) plan=\(planMisses)")
                }
                totalGPUClassifiedHits &+= UInt64(hitCount)
                totalGPUClassifiedMisses &+= UInt64(missCount)
                if missCount == 0 { totalGPUResidencyAllHitLayers &+= 1 }
                // Execute the CPU partition regardless. It is the authority,
                // and it is the only one that reflects adoption; running the
                // GPU's partition would re-fetch an expert already resident.
                DecodeExpertPartition.populate(
                    topK: cfg.topKExperts,
                    missIndices: plan.misses,
                    hits: &decodeHitSlotsScratch,
                    misses: &decodeMissSlotsScratch)
            } else {
                DecodeExpertPartition.populate(
                    topK: cfg.topKExperts,
                    missIndices: plan.misses,
                    hits: &decodeHitSlotsScratch,
                    misses: &decodeMissSlotsScratch)
            }
        }
        // Capture the populated arrays. Capturing them before `populate` made
        // empty value-semantic snapshots and silently disabled hit/fixup.
        let phase1HitSlots = decodeHitSlotsScratch
        let phase1MissSlots = decodeMissSlotsScratch
        let layerNVFP4 = routedExpertNVFP4.indices.contains(L) && routedExpertNVFP4[L]
        let layerGGUF = routedExpertGGUF.indices.contains(L) ? routedExpertGGUF[L] : nil
        func encodeRoutedPhase1Full(
            _ cb: MTLCommandBuffer,
            argBuf: MTLBuffer,
            routedBufs: [MTLBuffer],
            ioStatus: MTLBuffer? = nil,
            ioStatusOffset: Int = 0
        ) throws {
            try moe.encodeRoutedPersistentPhase1U16Load(commandBuffer: cb,
                                                    routedArgBuffer: argBuf,
                                                    routedBlobs: routedBufs,
                                                    routedOffsets: routedOffsets,
                                                    x: routedX,
                                                    acts: moeActs,
                                                    d: D,
                                                    f: FmoE,
                                                    topK: topK,
                                                    ioStatus: ioStatus,
                                                    ioStatusOffset: ioStatusOffset,
                                                    nvfp4: layerNVFP4,
                                                    gguf: layerGGUF)
        }

        func encodeRoutedPhase1Subset(
            _ cb: MTLCommandBuffer,
            argBuf: MTLBuffer,
            routedBufs: [MTLBuffer],
            activeSlots: MTLBuffer,
            activeSlotIndices: [UInt32],
            activeCount: UInt32,
            ioStatus: MTLBuffer? = nil,
            ioStatusOffset: Int = 0
        ) throws {
            try moe.encodeRoutedPersistentPhase1SubsetU16Load(
                commandBuffer: cb,
                routedArgBuffer: argBuf,
                routedBlobs: routedBufs,
                routedOffsets: routedOffsets,
                x: routedX,
                acts: moeActs,
                activeSlots: activeSlots,
                activeSlotIndices: activeSlotIndices,
                activeCount: activeCount,
                d: D,
                f: FmoE,
                topK: topK,
                ioStatus: ioStatus,
                ioStatusOffset: ioStatusOffset,
                nvfp4: layerNVFP4,
                gguf: layerGGUF)
        }

        if let plan = plannedFetch,
           plan.hits > 0,
           !plan.misses.isEmpty,
           !phase1HitSlots.isEmpty {
            let plannedBlobs = try model.routedExpertBuffers(for: plan)
            for blob in plannedBlobs {
                decodeHitSplitRoutedBufsScratch.append(blob.buffer)
                decodeHitSplitRoutedOffsetsScratch.append(Int(blob.offset))
            }
            phase1HitSplitArgBuf = moe.makeRoutedArgumentBuffer(
                routedBlobs: decodeHitSplitRoutedBufsScratch,
                topK: topK,
                routedBufferOffsets: decodeHitSplitRoutedOffsetsScratch)
            if let argBuf = phase1HitSplitArgBuf, plan.hits > 0, !plan.misses.isEmpty {
                writeActiveSlots(phase1HitSlots, into: moeHitActiveSlots)
                guard let cb = ctx.queue.makeCommandBuffer() else {
                    throw ModelError.residentBufferWrapFailed
                }
                try encodeRoutedPhase1Subset(
                    cb,
                    argBuf: argBuf,
                    routedBufs: decodeHitSplitRoutedBufsScratch,
                    activeSlots: moeHitActiveSlots,
                    activeSlotIndices: phase1HitSlots,
                    activeCount: UInt32(phase1HitSlots.count))
                phase1HitCB = cb
            }
        }

        if let cb = phase1HitCB {
            overlapCompletionClock?.track(cb)
            cb.commit()
        }
        let missCount = plannedFetch?.misses.count ?? experts.count
        let completionClock = missCount > 0 ? overlapCompletionClock : nil
        let expectedOverlapCompletions = phase1HitCB == nil ? 1 : 2
        if plannedLoad == nil && rdadviseEnabled && rdadvisePolicyMode != .off {
            let requestedMisses = missCount
            let estimatedAdviceBytes = try model.routedExpertAdviceByteEstimate(
                layer: L,
                missCount: requestedMisses)
            if let skipped = shouldSkipRDAdvice(position: position,
                                                requestedMisses: requestedMisses,
                                                estimatedBytes: estimatedAdviceBytes,
                                                canOverlapUsefulGPUWork: true) {
                recordRDAdvice(skipped, wallNanos: 0)
            } else {
                let tAdvice = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
                let result: ExpertIOAdviceResult
                if let plannedFetch {
                    result = try model.adviseRoutedExperts(plan: plannedFetch)
                } else {
                    result = try model.adviseRoutedExperts(layer: L, experts: experts)
                }
                let wallNanos = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tAdvice
                recordRDAdvice(result, wallNanos: wallNanos)
                updateRDAdvicePolicy(after: result, position: position)
            }
        }

        // Routed-expert pread — overlaps the shared MLP GPU work above.
        let tIoStart = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        let blobs: [TensorView]
        var completedStorageNanos: UInt64?
        let eventLoad = plannedLoad.flatMap { operation -> RoutedExpertLoadOperation? in
            operation.storage.completionToken == nil ? nil : operation
        }
        if let eventLoad {
            // Slot resources and offsets are known from the reservation. Their
            // bytes are consumed only after the shared-event wait encoded
            // below, so no successful completion has to resume this task.
            blobs = try model.routedExpertBuffers(for: eventLoad.plan)
            totalExpertIOHostWaitsAvoided &+= 1
        } else if let plannedFetch, plannedFetch.misses.isEmpty {
            // An all-hit layer has already pinned its current slot generations.
            // Do not manufacture a completed storage operation and an async
            // continuation only to retrieve the same cache views.
            blobs = try model.routedExpertBuffers(for: plannedFetch)
            totalExpertIOHostWaitsAvoided &+= 1
        } else if let plannedLoad {
            totalExpertIOHostWaits &+= plannedLoad.plan.misses.isEmpty ? 0 : 1
            blobs = try await plannedLoad.completion()
            totalIOQueueNanos &+= plannedLoad.storage.submissionToStartNanos
            completedStorageNanos = plannedLoad.storage.completedNanos
        } else if let plannedFetch {
            // The production deferred schedule still uses the split operation
            // so queueing and completion remain observable. It deliberately
            // begins here, after the independent hit work is committed.
            let deferredLoad = try model.beginFetchRoutedExperts(plan: plannedFetch)
            totalExpertIOHostWaits &+= plannedFetch.misses.isEmpty ? 0 : 1
            blobs = try await deferredLoad.completion()
            totalIOQueueNanos &+= deferredLoad.storage.submissionToStartNanos
            completedStorageNanos = deferredLoad.storage.completedNanos
        } else {
            blobs = try await model.fetchRoutedExperts(layer: L, experts: experts)
        }
        let layerIo = eventLoad == nil
            ? clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tIoStart : 0
        if eventLoad == nil { totalIoNanos &+= layerIo }
        if missCount > 0 && eventLoad == nil {
            totalMissIoNanos &+= layerIo
            if let latest = completionClock?.latest(expected: expectedOverlapCompletions) {
                let overlapEnd = max(tIoStart, latest)
                if overlapEnd < tIoStart + layerIo {
                    totalExposedIoNanos &+= tIoStart + layerIo - overlapEnd
                }
            }
        }
        let target = targetLayer ?? (L + 1)
        let tStep = targetStep ?? target
        let cStep = step ?? L
        if !TempoTuning.decouplePrefetch {
            try beginPredictivePrefetch(targetLayer: target, targetStep: tStep,
                                        currentLayer: L, currentStep: cStep,
                                        predicted: predictedNextLayer)
        }
        decodeRoutedBufsScratch.removeAll(keepingCapacity: true)
        decodeRoutedOffsetsScratch.removeAll(keepingCapacity: true)
        for blob in blobs {
            decodeRoutedBufsScratch.append(blob.buffer)
            decodeRoutedOffsetsScratch.append(Int(blob.offset))
        }
        let routedBufs = decodeRoutedBufsScratch
        let tCb2Start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        // The phase-2 reduce already folded the shared branch (h1Buf
        // as its residual); the tail is a plain residual add. Under sandwich
        // norms the branches are normed apart, so the reduce starts from zero
        // and the fused tail combines them.
        let sandwich = cfg.ffnSandwichNorms
        let gTail: (MTLCommandBuffer) throws -> Void = { [self] cb in
            if cfg.family == .inkling2 { return }
            if sandwich, let fusedLayerTail {
                let postFFN2 = try model.postFFN2(layer: L)
                let postFFN = try model.postFFN(layer: L)
                try fusedLayerTail.encode(
                    commandBuffer: cb, h2: h2Buf, h1: h1Buf, hidden: hidden,
                    postFFN2Weight: postFFN2.buffer, postFFN2WeightOffset: Int(postFFN2.offset),
                    postFFNWeight: postFFN.buffer, postFFNWeightOffset: Int(postFFN.offset),
                    d: D, eps: 1e-6, layerScalar: sandwichLayerScalars[L])
                return
            }
            try encodeResidualExitDecode(commandBuffer: cb,
                                         hidden: hidden, delta: h2Buf,
                                         sublayer: .mlp, layer: L)
        }
        guard var routedCB = ctx.queue.makeCommandBuffer() else {
            throw ModelError.residentBufferWrapFailed
        }
        let ioToken = eventLoad?.storage.completionToken
        let ioStatus = ioToken.map { ($0.status, $0.statusOffset) }
        if let token = ioToken {
            routedCB.encodeWaitForEvent(token.event, value: token.value)
        }
        if let stagingTransfer = eventLoad?.storage.metalStagingTransfer {
            // The compute command references cache slots only after it has
            // waited for the MTLIO staging event. This is deliberately a GPU
            // blit, not a CPU memcpy or a completion-handler submission.
            try stagingTransfer.encodeCopy(commandBuffer: routedCB)
        }
        let splitArgBuf = phase1HitCB != nil && !phase1MissSlots.isEmpty
            ? phase1HitSplitArgBuf
            : nil
        let argBuf = splitArgBuf ?? moe.makeReusedRoutedArgumentBuffer(
            routedBlobs: routedBufs,
            topK: topK,
            routedBufferOffsets: decodeRoutedOffsetsScratch)
        if splitArgBuf != nil {
            totalHitFixupLayers &+= 1
            writeActiveSlots(phase1MissSlots, into: moeMissActiveSlots)
            try encodeRoutedPhase1Subset(
                routedCB,
                argBuf: argBuf,
                routedBufs: routedBufs,
                activeSlots: moeMissActiveSlots,
                activeSlotIndices: phase1MissSlots,
                activeCount: UInt32(phase1MissSlots.count),
                ioStatus: ioStatus?.0,
                ioStatusOffset: ioStatus?.1 ?? 0)
        } else {
            try encodeRoutedPhase1Full(routedCB,
                                       argBuf: argBuf,
                                       routedBufs: routedBufs,
                                       ioStatus: ioStatus?.0,
                                       ioStatusOffset: ioStatus?.1 ?? 0)
        }
        if splitKernelTiming {
            try rotate(&routedCB, role: "moe_phase1")
        }
        try moe.encodeRoutedPersistentPhase2Reduce(commandBuffer: routedCB,
                                               routedArgBuffer: argBuf,
                                               routedBlobs: routedBufs,
                                               routedOffsets: routedOffsets,
                                               acts: moeActs,
                                               routingWeights: outWeights,
                                               // No shared stage (LFM2's routed
                                               // layers): the reduce starts at zero.
                                               residual: (sandwich || !cfg.layerRunsSharedStage(L))
                                                   ? zeroResidual : h1Buf,
                                               y: h2Buf,
                                               d: D,
                                               f: FmoE,
                                               topK: topK,
                                               ioStatus: ioStatus?.0,
                                               ioStatusOffset: ioStatus?.1 ?? 0,
                                               nvfp4: layerNVFP4,
                                               gguf: layerGGUF)
        try gTail(routedCB)
        CausalProfiler.recordGlobal(.slotResolveEnd,
                                    layer: UInt32(L),
                                    aux0: UInt32(max(0, position)),
                                    aux1: UInt32(missCount))
        CausalProfiler.recordGlobal(.sharedEventSignal,
                                    layer: UInt32(L),
                                    aux0: CausalProfiler.packSignalAux(
                                        preSatisfied: false,
                                        missCount: missCount,
                                        measured: false),
                                    aux1: 0)
        routedCB.commit()
        if TempoTuning.decouplePrefetch {
            try beginPredictivePrefetch(targetLayer: target, targetStep: tStep,
                                        currentLayer: L, currentStep: cStep,
                                        predicted: predictedNextLayer)
        }
        if missCount > 0, let completed = completedStorageNanos, completed > 0 {
            let submitted = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            if submitted >= completed {
                totalIOCompletionToFixupSubmitNanos &+= submitted - completed
            }
        }
        guard pendingRoutedCommand == nil else {
            // The pipeline drains the previous layer's routed CB before
            // queuing the next, so this is a logic error, not a user
            // condition — but it must fail the generation, not trap.
            throw ModelError.internalInconsistency(
                detail: "routed command-buffer pipeline not drained before queuing the next layer")
        }
        pendingRoutedCommand = PendingRoutedCommand(
            cb: routedCB,
            sharedCB: sharedCB,
            phase1HitCB: phase1HitCB,
            expertLease: expertLease,
            storageOperation: eventLoad,
            overlapCompletionClock: eventLoad == nil ? nil : overlapCompletionClock,
            expectedOverlapCompletions: expectedOverlapCompletions,
            kernelRole: splitKernelTiming
                ? "moe_phase2"
                : (splitArgBuf == nil ? "moe_phase1_2_routed" : "moe_phase1_miss_fixup_phase2"),
            encodeAndCommitNanos: clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tCb2Start)
        transferredExpertLease = true
        totalBodyNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tBodyStart
        if Self.layerTrace,
           position < 3 || position % 16 == 0 {
            let now = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            let attnUs = (attnCB.gpuEndTime - attnCB.gpuStartTime) * 1_000_000
            let tailUs = (tailCB.gpuEndTime - tailCB.gpuStartTime) * 1_000_000
            print("Stowaway layer pos=\(position) L=\(L) "
                + "body_us=\((now - tBodyStart) / 1000) "
                + "wait_us=\(waitNanos / 1000) io_us=\(layerIo / 1000) "
                + "cb1_us=\((tWait - tCb1Start) / 1000) "
                + "cb2_us=\((now - tCb2Start) / 1000) "
                + "gpu_attn_us=\(Int(attnUs)) gpu_tail_us=\(Int(tailUs)) "
                + "gpu_routed_us=\(Int(prevRoutedUs))")
        }
    }
}
