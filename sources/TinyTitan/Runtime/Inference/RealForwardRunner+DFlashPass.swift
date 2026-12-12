import Foundation
import Metal

/// DFlash phase 5, step 1 (docs/plan-dflash.md): a block's rows run layer by
/// layer instead of token by token, still on decode's own kernels, so each
/// row's arithmetic is a decode step's by construction.
///
/// What changes is the schedule. Per layer, every row's attention, router and
/// shared expert are encoded and the CPU waits once; it then reads all rows'
/// routes, plans and loads the union of their experts once, and encodes each
/// row's routed experts against its own picks. A decode step pays that wait
/// and that I/O per token.
///
/// Buffers decode shares between stages become per row: the residual
/// streams, the MLP input, the shared expert's output, the router's picks
/// and weights, the hyper-connection read's `normed` (its write reads it),
/// and the n-gram rows. Scratch used inside one stage stays shared, as the
/// queue runs the rows' stages in order.
///
/// Rollback, as the pass does not know the kept count until its end:
/// - GDN: the state and tails are copied aside before the pass, and every
///   row's pre-convolution inputs per linear layer are saved. A partial
///   accept restores the copy and replays conv, q/k norm and the delta step
///   for the kept rows with the same kernels: ~16 KiB a row a layer saved
///   instead of a 60 MiB state copy a row.
/// - The n-gram window is saved after every row, its hashed context too.
/// - K/V and the sparse indexer as in phase 4: the cursor moves past the
///   kept rows only, and nothing past it is read before it is rewritten.
extension RealForwardRunner {
    /// Per-row buffers of a multi-row pass, grown to the widest pass seen.
    final class DFlashPassRows {
        var hidden: [MTLBuffer] = []
        var routedX: [MTLBuffer] = []
        var h1: [MTLBuffer] = []
        var indices: [MTLBuffer] = []
        var weights: [MTLBuffer] = []
        var hcNormed: [MTLBuffer] = []
        var ple: [MTLBuffer] = []
        var args: [MTLBuffer] = []
        /// [stateLayer][row]: in_proj qkv, a and b, before the convolution.
        var gdnQKV: [Int: [MTLBuffer]] = [:]
        var gdnA: [Int: [MTLBuffer]] = [:]
        var gdnB: [Int: [MTLBuffer]] = [:]
        /// Where the passes' wall time went, nanoseconds: the setup (gather,
        /// embed), encoding the attention side, waiting for it, expert I/O,
        /// encoding the routed side, the heads, the rollback.
        var nanos: [String: UInt64] = [:]
        var passes = 0
        var rowsRun = 0
        var unionExperts = 0
        var layerVisits = 0
        /// GPU-busy time of the pass's attention-side and routed buffers.
        var gpuAttn: Double = 0
        var gpuRouted: Double = 0
        var gpuShared: Double = 0

        func add(_ key: String, since start: UInt64) -> UInt64 {
            let now = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            nanos[key, default: 0] &+= now - start
            return now
        }
    }

    /// One line on where the passes' time went, or nil before any pass.
    public func dflashPassSummary() -> String? {
        guard let rows = dflashPassRows, rows.passes > 0 else { return nil }
        let order = ["setup", "encode_attn", "wait_attn", "io", "encode_routed", "wait_routed", "head", "rollback"]
        var parts = order.map { key in
            String(format: "%@ %.1f", key, Double(rows.nanos[key] ?? 0) / 1e6 / Double(rows.passes))
        }
        let k = 1e3 / Double(rows.passes)
        parts.append(String(format: "GPU busy: attn %.1f, shared %.1f, routed %.1f",
                            rows.gpuAttn * k, rows.gpuShared * k, rows.gpuRouted * k))
        return String(format: "[dflash-pass] %d passes, %.2f rows a pass, %.1f experts a layer (union); ms a pass: ",
                      rows.passes, Double(rows.rowsRun) / Double(rows.passes),
                      Double(rows.unionExperts) / Double(max(1, rows.layerVisits)))
            + parts.joined(separator: ", ")
    }

    /// Whether this runner can take the multi-row pass: the Qwen4 decode
    /// path it mirrors, nothing that path skips. Otherwise blocks verify
    /// row by row (`verifyRows`).
    var dflashPassSupported: Bool { dflashPassUnsupportedReason == nil }

    /// Why the pass cannot run here, or nil.
    var dflashPassUnsupportedReason: String? {
        if cfg.family != .qwen38flash { return "family \(cfg.family.rawValue)" }
        if hyperConnection == nil || mhcKernels != nil { return "no hyper-connections" }
        if coreLoopKernels != nil || cfg.executionVisits.map(\.layer) != Array(0..<cfg.numLayers) {
            return "a core-loop adapter"
        }
        if cfg.ffnSandwichNorms { return "sandwich norms" }
        if hotrodMode { return "HotRod" }
        if decodeExpertExecution == .gpuResidency { return "GPU residency classification" }
        if activationDumpDirectory != nil || splitKernelTiming { return "activation dumps or split kernel timing" }
        if !(0..<cfg.numLayers).allSatisfy({ !cfg.layerHasDenseFFN($0) && cfg.layerRunsSharedStage($0) }) {
            return "a layer without a routed mixture and shared expert"
        }
        return nil
    }

    private func passBuffer(_ length: Int, _ label: String) throws -> MTLBuffer {
        guard let b = ctx.device.makeBuffer(length: max(length, 16), options: .storageModeShared) else {
            throw ModelError.residentBufferWrapFailed
        }
        b.label = label
        return b
    }

    private func ensurePassRows(_ n: Int) throws -> DFlashPassRows {
        let rows = dflashPassRows ?? DFlashPassRows()
        dflashPassRows = rows
        while rows.hidden.count < n {
            let r = rows.hidden.count
            rows.hidden.append(try passBuffer(hidden.length, "dflash.pass.hidden.\(r)"))
            rows.routedX.append(try passBuffer(routedX.length, "dflash.pass.routedX.\(r)"))
            rows.h1.append(try passBuffer(h1Buf.length, "dflash.pass.h1.\(r)"))
            rows.indices.append(try passBuffer(outIndices.length, "dflash.pass.indices.\(r)"))
            rows.weights.append(try passBuffer(outWeights.length, "dflash.pass.weights.\(r)"))
            rows.hcNormed.append(try passBuffer(hyperConnection?.normed.length ?? 16, "dflash.pass.hcnormed.\(r)"))
            rows.ple.append(try passBuffer(pleBlock?.embedding.length ?? 16, "dflash.pass.ple.\(r)"))
            guard let arg = moe.makeEmptyRoutedArgumentBuffer(device: ctx.device) else {
                throw ModelError.residentBufferWrapFailed
            }
            arg.label = "dflash.pass.args.\(r)"
            rows.args.append(arg)
            if let qkv = gdnQKVRaw, let a = gdnA, let b = gdnB {
                for L in 0..<cfg.numLayers where cfg.layerIsLinear(L) {
                    let S = stateLayer(L)
                    rows.gdnQKV[S, default: []].append(try passBuffer(qkv.length, "dflash.pass.gdnqkv.\(S).\(r)"))
                    rows.gdnA[S, default: []].append(try passBuffer(a.length, "dflash.pass.gdna.\(S).\(r)"))
                    rows.gdnB[S, default: []].append(try passBuffer(b.length, "dflash.pass.gdnb.\(S).\(r)"))
                }
            }
        }
        return rows
    }

    private func blit(_ cb: MTLCommandBuffer, _ copies: [(MTLBuffer, MTLBuffer)]) throws {
        guard let enc = cb.makeBlitCommandEncoder() else { throw ModelError.residentBufferWrapFailed }
        for (from, to) in copies {
            enc.copy(from: from, sourceOffset: 0, to: to, destinationOffset: 0, size: min(from.length, to.length))
        }
        enc.endEncoding()
    }

    /// The multi-row counterpart of `verifyRows`: the same contract (every
    /// row's target token, and the kept count, with the state rolled back
    /// to just after the last kept row), the rows run layer-major.
    /// Called with the step gate held.
    /// lint:allow-long one pass over the layers, in decode's own stage order;
    /// split, each piece would thread the per-row buffers and the pass's
    /// pending routed command through parameters.
    func verifyRowsPass(_ tokens: [Int32], position p: Int, into logits: MTLBuffer,
                        keep: (Int, Int32) -> Bool,
                        target: (Int) throws -> Int32) async throws -> (targets: [Int32], kept: Int) {
        let N = tokens.count
        precondition(N >= 1, "a block has at least its anchor row")
        guard let kv else { throw InferenceStateSnapshotError.invalidLayout }
        guard kv.position(slot: 0) == p else {
            throw PrefillError.prefillCursorMismatch(
                "verify pass cursor \(kv.position(slot: 0)) != position \(p)")
        }
        guard p + N <= maxContext else {
            throw PrefillError.prefillCursorMismatch("verify pass end \(p + N) exceeds maxContext \(maxContext)")
        }
        dflashShadow?.deferCommit = true
        defer { dflashShadow?.deferCommit = false }
        anePrefill?.releaseModels()
        if Self.decodeIOTraceEnabled, decodeIOBaseline == nil {
            decodeIOBaseline = model.routedExpertStatistics()
        }
        // The pass reads its experts on demand, as a union per layer; the
        // decode step's one-read prefetch ring is left idle (it predicts one
        // row's next layer). Anything it still holds is reclaimed here.
        predictivePrefetch?.beginToken()
        model.setExpertCachePinned(true)
        try kv.reserve(tokens: p + N, slot: 0)
        try qsaIndexer?.reserve(tokens: p + N)
        adjustElasticExpertSlots()
        let rows = try ensurePassRows(N)
        rows.passes += 1
        rows.rowsRun += N
        var mark = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        let D = UInt32(cfg.hiddenSize)
        let FmoE = UInt32(cfg.moeIntermediateSize)
        let topK = UInt32(cfg.topKExperts)
        let eps = Float(cfg.rmsNormEps)
        let embedOutScale = cfg.embeddingScaledBySqrtHidden ? Float(cfg.hiddenSize).squareRoot() : 1.0

        // n-gram rows: each token's hash reads the context its predecessors
        // left, so they are gathered in order, and each row's context kept.
        var pleContexts: [[Int32]] = []
        if pleBlock != nil, let hash = pleHash, let table = ngramTable {
            _ = try finishPLEGather()
            for (r, token) in tokens.enumerated() {
                pleContext.insert(token, at: 0)
                if pleContext.count > hash.ngramSize {
                    pleContext.removeLast(pleContext.count - hash.ngramSize)
                }
                try table.gather(rows: hash.rows(context: pleContext), into: rows.ple[r].contents())
                pleContexts.append(pleContext)
            }
        }

        // Embed every row, and copy the GDN state aside for a replay.
        let emb = try model.embedding()
        guard let embedCB = ctx.queue.makeCommandBuffer() else { throw ModelError.residentBufferWrapFailed }
        embedCB.label = "dflash.pass.embed"
        for (r, token) in tokens.enumerated() {
            if let affineEmbed {
                try affineEmbed.encode(commandBuffer: embedCB,
                                       table: emb.buffer, tableOffset: Int(emb.offset),
                                       scales: emb.buffer, scalesOffset: Int(emb.scaleOffset),
                                       biases: emb.buffer, biasesOffset: Int(emb.biasOffset),
                                       out: rows.hidden[r], tokenId: UInt32(bitPattern: token),
                                       d: D, outScale: embedOutScale, vocab: UInt32(cfg.vocabSize))
            } else {
                try embedInt4.encode(commandBuffer: embedCB,
                                     table: emb.buffer, tableOffset: Int(emb.offset),
                                     scales: emb.buffer, scalesOffset: Int(emb.scaleOffset),
                                     biases: emb.buffer, biasesOffset: Int(emb.biasOffset),
                                     out: rows.hidden[r], tokenId: UInt32(bitPattern: token),
                                     d: D, outScale: embedOutScale, vocab: UInt32(cfg.vocabSize))
            }
            try elementwise!.encodeHCBroadcast(commandBuffer: embedCB, streams: rows.hidden[r],
                                               dim: cfg.hiddenSize,
                                               streamCount: cfg.hyperConnections.count)
        }
        if N > 1 { try gdnState?.encodeSpeculativeCapture(commandBuffer: embedCB) }
        embedCB.commit()
        mark = rows.add("setup", since: mark)

        var pendingRouted: MTLCommandBuffer?
        var pendingLease: RoutedExpertLease?
        defer { pendingLease?.release() }
        for L in 0..<cfg.numLayers {
            let isLinear = cfg.layerIsLinear(L)
            let isQSA = qsaIndexer != nil && cfg.fullAttentionLayerMask[L] == 1
            let inNorm = try model.inputNorm(layer: L)
            let postAttn = try model.postAttnNorm(layer: L)
            let routerW = try model.router(layer: L)
            let selectionBias = cfg.routerSigmoidBias ? try model.routerExpertBias(layer: L) : nil
            var tails: [MTLCommandBuffer] = []
            var attnSide: [MTLCommandBuffer] = []
            var sharedSide: [MTLCommandBuffer] = []
            for r in 0..<N {
                let position = p + r
                try requireQSAExact(visibleKeys: position + 1)
                guard var attnCB = ctx.queue.makeCommandBuffer(),
                      let tailCB = ctx.queue.makeCommandBuffer() else {
                    throw ModelError.residentBufferWrapFailed
                }
                if let ple = pleBlock, cfg.ple.layerIndices.contains(L) {
                    try blit(attnCB, [(rows.ple[r], ple.embedding)])
                    try encodePLEDecode(commandBuffer: attnCB, layer: L, position: position,
                                        eps: eps, streams: rows.hidden[r])
                    try ple.encodeSaveWindow(commandBuffer: attnCB, slot: r)
                }
                var keepMask: MTLBuffer?
                if isQSA {
                    keepMask = try encodeQSAEntryAndSelect(passthrough: &attnCB, hidden: rows.hidden[r],
                                                           norm: inNorm, out: normed, layer: L,
                                                           position: position, slot: 0, eps: eps)
                } else {
                    try encodeResidualEntryDecode(commandBuffer: attnCB, hidden: rows.hidden[r],
                                                  norm: inNorm, out: normed, sublayer: .attention,
                                                  layer: L, eps: eps)
                }
                if let shadow = dflashShadow, let tap = shadow.drafter.tapIndex(forTargetLayer: L) {
                    try shadow.drafter.encodeTapCopy(attnCB, tap: tap, src: normed, rows: 1, start: position)
                }
                var softmaxCB: MTLCommandBuffer?
                try encodeDecodeAttention(attnCB: &attnCB, tailCB: tailCB, softmaxCB: &softmaxCB,
                                          layer: L, position: position, slot: 0,
                                          isLinear: isLinear, rmsEps: eps, keepMask: keepMask)
                if isLinear, let qkv = gdnQKVRaw, let a = gdnA, let b = gdnB {
                    let S = stateLayer(L)
                    try blit(attnCB, [(qkv, rows.gdnQKV[S]![r]), (a, rows.gdnA[S]![r]), (b, rows.gdnB[S]![r])])
                }
                try encodeResidualExitDecode(commandBuffer: tailCB, hidden: rows.hidden[r], delta: oOut,
                                             sublayer: .attention, layer: L)
                try encodeResidualEntryDecode(commandBuffer: tailCB, hidden: rows.hidden[r], norm: postAttn,
                                              out: rows.routedX[r], sublayer: .mlp, layer: L, eps: eps)
                // The MLP exit's write gate reads what this read left.
                try blit(tailCB, [(hyperConnection!.normed, rows.hcNormed[r])])
                try moe.encodeRouter(commandBuffer: tailCB,
                    weights: routerW.buffer, weightsOffset: Int(routerW.offset),
                    scales: routerW.buffer, scalesOffset: Int(routerW.scaleOffset),
                    biases: routerW.buffer, biasesOffset: Int(routerW.biasOffset),
                    hidden: rows.routedX[r],
                    effectiveScale: effectiveScaleBuffers[L],
                    perExpertScale: onesPerExpertScale!, perExpertScaleOffset: 0,
                    outIndices: rows.indices[r], outWeights: rows.weights[r],
                    numExperts: UInt32(cfg.numExperts), d: D, topK: topK,
                    selectionBias: selectionBias.map { ($0.buffer, Int($0.offset)) })
                attnCB.commit()
                softmaxCB?.commit()
                tailCB.commit()
                tails.append(tailCB)
                attnSide.append(attnCB)
                if let softmaxCB { attnSide.append(softmaxCB) }
                attnSide.append(tailCB)
                sharedSide.append(try encodeAndCommitSharedExpert(layer: L, completionClock: nil,
                                                                  x: rows.routedX[r], y: rows.h1[r]))
            }
            mark = rows.add("encode_attn", since: mark)
            let tWait = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            for cb in tails { try waitForCompletion(cb) }
            totalWaitNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tWait
            mark = rows.add("wait_attn", since: mark)
            for cb in attnSide where cb.status == .completed { rows.gpuAttn += cb.gpuEndTime - cb.gpuStartTime }
            for cb in sharedSide {
                try waitForCompletion(cb)
                rows.gpuShared += cb.gpuEndTime - cb.gpuStartTime
            }
            // The previous layer's routed command ran ahead of these tails.
            if let pendingRouted {
                try waitForCompletion(pendingRouted)
                rows.gpuRouted += pendingRouted.gpuEndTime - pendingRouted.gpuStartTime
            }
            pendingRouted = nil
            pendingLease?.release()
            pendingLease = nil

            // Every row's picks; rows in order, grouped so a group's union
            // fits the layer's cache, each union loaded once.
            var rowExperts: [[Int]] = []
            for r in 0..<N {
                let ptr = rows.indices[r].contents().bindMemory(to: UInt32.self, capacity: cfg.topKExperts)
                rowExperts.append((0..<cfg.topKExperts).map { min(Int(ptr[$0]), cfg.numExperts - 1) })
            }
            let slots = model.routedExpertCacheSlotCount(layer: L) ?? Int.max
            var groups: [Range<Int>] = []
            var start = 0
            var seen = Set<Int>()
            for r in 0..<N {
                let grown = seen.union(rowExperts[r])
                if grown.count > slots, r > start {
                    groups.append(start..<r)
                    start = r
                    seen = Set(rowExperts[r])
                } else {
                    seen = grown
                }
            }
            groups.append(start..<N)
            let routedOffsets = try model.routedExpertOffsets(layer: L)
            let nvfp4 = routedExpertNVFP4.indices.contains(L) && routedExpertNVFP4[L]
            let gguf = routedExpertGGUF.indices.contains(L) ? routedExpertGGUF[L] : nil
            for group in groups {
                if let pendingRouted {
                    // An earlier group's experts must stay put until its
                    // command has run.
                    try waitForCompletion(pendingRouted)
                    rows.gpuRouted += pendingRouted.gpuEndTime - pendingRouted.gpuStartTime
                    pendingLease?.release()
                    pendingLease = nil
                    mark = rows.add("wait_routed", since: mark)
                }
                var union: [Int] = []
                var unionIndex: [Int: Int] = [:]
                for r in group {
                    for e in rowExperts[r] where unionIndex[e] == nil {
                        unionIndex[e] = union.count
                        union.append(e)
                    }
                }
                rows.unionExperts += union.count
                rows.layerVisits += 1
                let tIO = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
                let blobs: [TensorView]
                if let plan = try model.planRoutedExperts(layer: L, experts: union) {
                    pendingLease = try model.pinRoutedExperts(for: plan)
                    blobs = plan.misses.isEmpty
                        ? try model.routedExpertBuffers(for: plan)
                        : try await model.beginFetchRoutedExperts(plan: plan).completion()
                } else {
                    blobs = try await model.fetchRoutedExperts(layer: L, experts: union)
                }
                totalIoNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tIO
                mark = rows.add("io", since: mark)
                guard let routedCB = ctx.queue.makeCommandBuffer() else { throw ModelError.residentBufferWrapFailed }
                routedCB.label = "dflash.pass.routed.L\(L)"
                for r in group {
                let views = rowExperts[r].map { blobs[unionIndex[$0]!] }
                let bufs = views.map(\.buffer)
                let offsets = views.map { Int($0.offset) }
                moe.writeRoutedArgumentBuffer(rows.args[r], routedBlobs: bufs, topK: topK,
                                              routedBufferOffsets: offsets)
                try moe.encodeRoutedPersistentPhase1U16Load(
                    commandBuffer: routedCB, routedArgBuffer: rows.args[r], routedBlobs: bufs,
                    routedOffsets: routedOffsets, x: rows.routedX[r], acts: moeActs,
                    d: D, f: FmoE, topK: topK, nvfp4: nvfp4, gguf: gguf)
                try moe.encodeRoutedPersistentPhase2Reduce(
                    commandBuffer: routedCB, routedArgBuffer: rows.args[r], routedBlobs: bufs,
                    routedOffsets: routedOffsets, acts: moeActs, routingWeights: rows.weights[r],
                    residual: rows.h1[r], y: h2Buf, d: D, f: FmoE, topK: topK,
                    nvfp4: nvfp4, gguf: gguf)
                try blit(routedCB, [(rows.hcNormed[r], hyperConnection!.normed)])
                try encodeResidualExitDecode(commandBuffer: routedCB, hidden: rows.hidden[r], delta: h2Buf,
                                             sublayer: .mlp, layer: L)
                }
                routedCB.commit()
                pendingRouted = routedCB
                mark = rows.add("encode_routed", since: mark)
            }
        }
        if let pendingRouted {
            try waitForCompletion(pendingRouted)
            rows.gpuRouted += pendingRouted.gpuEndTime - pendingRouted.gpuStartTime
        }
        mark = rows.add("wait_routed", since: mark)
        pendingLease?.release()
        pendingLease = nil

        // Each row's head, then its target token.
        let fNorm = try model.finalNorm()
        let lm = try model.lmHead()
        var targets: [Int32] = []
        var kept: Int?
        for r in 0..<N {
            if useFusedGreedyHead {
                try runHead({ cb in
                    try self.fusionHead.encodeGreedyDecode(
                        commandBuffer: cb, hidden: rows.hidden[r],
                        normWeight: fNorm.buffer, normOffset: Int(fNorm.offset),
                        weights: lm.buffer, weightsOffset: Int(lm.offset),
                        scales: lm.buffer, scalesOffset: Int(lm.scaleOffset),
                        biases: lm.buffer, biasesOffset: Int(lm.biasOffset),
                        outToken: self.greedyTokenBuf,
                        d: D, vocab: UInt32(self.cfg.vocabSize), rmsEps: eps)
                }, role: "head_fused")
                lastGreedyToken = greedyTokenBuf.contents().load(as: UInt32.self)
            } else {
                try runHead({ cb in
                    try self.hyperConnection!.encodeRead(
                        commandBuffer: cb, streamsBuffer: rows.hidden[r],
                        hcNorm: fNorm.buffer, hcNormOffset: Int(fNorm.offset),
                        down: self.gateWeightsPublic(try self.model.hcMixerDown()),
                        up: self.gateWeightsPublic(try self.model.hcMixerUp()),
                        blockInput: self.normed, eps: eps)
                    try self.encodeHeadGEMV(commandBuffer: cb,
                                            weights: lm.buffer, weightsOffset: Int(lm.offset),
                                            scales: lm.buffer, scalesOffset: Int(lm.scaleOffset),
                                            biases: lm.buffer, biasesOffset: Int(lm.biasOffset),
                                            x: self.normed, y: logits, m: UInt32(self.cfg.vocabSize), n: D)
                }, role: "head_logits")
            }
            let out = try target(r)
            targets.append(out)
            if kept == nil, !keep(r, out) { kept = r }
        }
        if decodeSpinner != nil { try settleDecodeSpunBuffers() }
        mark = rows.add("head", since: mark)
        let n = kept ?? N - 1

        // Roll back to just after row n.
        guard let cb = ctx.queue.makeCommandBuffer() else { throw ModelError.residentBufferWrapFailed }
        cb.label = "dflash.pass.rollback"
        if n < N - 1 { try encodeGDNReplay(cb, rows: rows, through: n) }
        if let ple = pleBlock {
            try ple.encodeRestoreWindow(commandBuffer: cb, slot: n)
            pleContext = pleContexts[n]
        }
        cb.commit()
        try waitForCompletion(cb)
        kv.advance(slot: 0, by: n + 1)
        resetTransientState()
        _ = rows.add("rollback", since: mark)
        return (targets, n)
    }

    /// Restores the GDN state copied before the pass, then replays rows
    /// `0...n`: conv, q/k norm and the delta step, the calls
    /// `encodeLinearAttentionDecode` makes, on each row's saved inputs.
    private func encodeGDNReplay(_ cb: MTLCommandBuffer, rows: DFlashPassRows, through n: Int) throws {
        guard let gdn, let gdnState, let gdnQKVRaw, let gdnConvOut, let gdnA, let gdnB, let gdnY else { return }
        try gdnState.encodeSpeculativeRestore(commandBuffer: cb)
        for L in 0..<cfg.numLayers where cfg.layerIsLinear(L) {
            let S = stateLayer(L)
            let convW = try model.linearConv1d(layer: L)
            let aLog = try model.linearALog(layer: L)
            let dtBias = try model.linearDtBias(layer: L)
            let tail = gdnState.convTailSlot(layer: S, slot: 0)
            let state = gdnState.stateSlot(layer: S, slot: 0)
            for r in 0...n {
                try blit(cb, [(rows.gdnQKV[S]![r], gdnQKVRaw), (rows.gdnA[S]![r], gdnA), (rows.gdnB[S]![r], gdnB)])
                try gdn.encodeConvDecode(commandBuffer: cb, tail: tail.buffer, tailOffset: tail.offset,
                                         qkv: gdnQKVRaw, convWeight: convW.buffer,
                                         convWeightOffset: Int(convW.offset), out: gdnConvOut)
                try gdn.encodeQKNorm(commandBuffer: cb, convOut: gdnConvOut)
                try gdn.encodeDeltaStepDecode(commandBuffer: cb, convOut: gdnConvOut, aProj: gdnA, bProj: gdnB,
                                              aLog: aLog.buffer, aLogOffset: Int(aLog.offset),
                                              dtBias: dtBias.buffer, dtBiasOffset: Int(dtBias.offset),
                                              state: state.buffer, stateOffset: state.offset, y: gdnY)
            }
        }
    }
}
