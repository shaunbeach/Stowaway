import Foundation
import Metal
import QuartzCore

/// DFlash phase 5, step 1 (docs/studies/qwen4-dflash.md): a block's rows run layer by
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
        /// Each row's raw router logits, which HotRod's stand-in rule reads.
        var routerLogits: [MTLBuffer] = []
        var hcNormed: [MTLBuffer] = []
        var ple: [MTLBuffer] = []
        var args: [MTLBuffer] = []
        /// [stateLayer][row]: in_proj qkv, a and b, before the convolution.
        var gdnQKV: [Int: [MTLBuffer]] = [:]
        var gdnA: [Int: [MTLBuffer]] = [:]
        var gdnB: [Int: [MTLBuffer]] = [:]
        /// `verify_copy_u16`, for the saves and restores.
        var copy: MTLComputePipelineState?
        /// N-row 8-bit GEMVs (`verify_int8_gemv*`), by row count.
        var verifyGEMV: [Int: MTLComputePipelineState] = [:]
        /// Signalled by the CPU when a layer's reads are in (`commitIOWakeBuffer`).
        var ioEvent: MTLSharedEvent?
        var ioValue: UInt64 = 0
        var ioScratch: MTLBuffer?
        /// A staged GDN layer's rows (`encodeGDNLayerRows`): the block
        /// inputs [8][D], the input projections' outputs, the gated norm's
        /// output [8][valueDim] and the out projection's [8][D].
        var gdnX: MTLBuffer?
        var gdnQKVRows: MTLBuffer?
        var gdnZRows: MTLBuffer?
        var gdnARows: MTLBuffer?
        var gdnBRows: MTLBuffer?
        var gdnORows: MTLBuffer?
        var gdnYRows: MTLBuffer?
        /// The head's inputs and outputs for every row: [N][D], [N][vocab].
        var headX: MTLBuffer?
        var headLogits: MTLBuffer?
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
        /// `TINYTITAN_DFLASH_PASS_TRACE=<pass>`: that pass's buffers, printed
        /// as a GPU timeline (diagnosis only).
        var trace: [(String, MTLCommandBuffer)] = []
        static let tracePass = Int(ProcessInfo.processInfo.environment["TINYTITAN_DFLASH_PASS_TRACE"] ?? "") ?? -1
        var tracing: Bool { passes == Self.tracePass }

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

    /// Whether linear layer `L` can run staged over the rows: its input and
    /// output projections are the 8-bit vectorized GEMVs decode runs (the
    /// fused `gdn_in_proj_gemv_i8` has the same row body and operand order as
    /// `dequant_int8_gemv_vec`, so `verify_int8_gemv` reproduces both), and
    /// the residual is the hyper-connection one whose `normed` the pass
    /// saves per row. Only when `dflashPassStagedGDN` is set.
    func dflashPassStagesGDN(layer L: Int) throws -> Bool {
        guard dflashPassStagedGDN, cfg.layerIsLinear(L), hyperConnection != nil,
              mhcKernels == nil, Self.ablationTarget == nil,
              affine?.weightBits == 8, Self.int8VectorizedGEMV,
              try gdnFusedInputBits(layer: L) == 8,
              try model.linearOutProj(layer: L).dtype == 0 else { return false }
        return true
    }

    /// The attention half of linear layer `L` for every row, in one command
    /// buffer (pieces of it may be committed at `rotate`'s stage
    /// boundaries): each row's entry, then the input projections over all
    /// rows, each row's recurrence in order on decode's own buffers, and the
    /// out projection over all rows. Leaves row r's block output at row r of
    /// `gdnYRows` and its entry's `normed` in `hcNormed[r]`, which the row's
    /// exit must restore.
    func encodeGDNLayerRows(layer L: Int, rows: DFlashPassRows, count N: Int, position p: Int,
                            inNorm: TensorView, eps: Float) throws -> MTLCommandBuffer {
        guard let hc = hyperConnection, let gdnQKVRaw, let gdnZ, let gdnA, let gdnB, let gdnOut,
              var cb = ctx.queue.makeCommandBuffer() else {
            throw ModelError.residentBufferWrapFailed
        }
        let la = cfg.linearAttention
        let D = cfg.hiddenSize
        let half = MemoryLayout<Float16>.stride
        if rows.gdnX == nil {
            rows.gdnX = try passBuffer(8 * D * half, "dflash.pass.gdn.x")
            rows.gdnQKVRows = try passBuffer(8 * la.qkvDim * half, "dflash.pass.gdn.qkv")
            rows.gdnZRows = try passBuffer(8 * la.valueDim * half, "dflash.pass.gdn.z")
            rows.gdnARows = try passBuffer(8 * la.numVHeads * half, "dflash.pass.gdn.a")
            rows.gdnBRows = try passBuffer(8 * la.numVHeads * half, "dflash.pass.gdn.b")
            rows.gdnORows = try passBuffer(8 * la.valueDim * half, "dflash.pass.gdn.o")
            rows.gdnYRows = try passBuffer(8 * D * half, "dflash.pass.gdn.y")
        }
        guard let X = rows.gdnX, let QKV = rows.gdnQKVRows, let Z = rows.gdnZRows,
              let A = rows.gdnARows, let B = rows.gdnBRows, let O = rows.gdnORows,
              let Y = rows.gdnYRows else { throw ModelError.residentBufferWrapFailed }
        let hcBytes = rows.hcNormed[0].length
        let S = stateLayer(L)

        // Each row's entry.
        for r in 0..<N {
            let position = p + r
            if let ple = pleBlock, cfg.ple.layerIndices.contains(L) {
                try blit(cb, [(rows.ple[r], ple.embedding)])
                try encodePLEDecode(commandBuffer: cb, layer: L, position: position,
                                    eps: eps, streams: rows.hidden[r])
                try ple.encodeSaveWindow(commandBuffer: cb, slot: r)
            }
            try encodeResidualEntryDecode(commandBuffer: cb, hidden: rows.hidden[r], norm: inNorm,
                                          out: normed, sublayer: .attention, layer: L, eps: eps)
            if let shadow = dflashShadow, let tap = shadow.drafter.tapIndex(forTargetLayer: L) {
                try shadow.drafter.encodeTapCopy(cb, tap: tap, src: normed, rows: 1, start: position)
            }
            try copyRanges(cb, [(hc.normed, 0, rows.hcNormed[r], 0, hcBytes),
                                (normed, 0, X, r * D * half, D * half)])
        }

        // The input projections over every row.
        let qkvW = try model.linearInProjQKV(layer: L)
        let zW = try model.linearInProjZ(layer: L)
        let aW = try model.linearInProjA(layer: L)
        let bW = try model.linearInProjB(layer: L)
        try encodeVerifyGEMV(cb, qkvW, x: X, xStride: D, y: QKV, yStride: la.qkvDim,
                             m: la.qkvDim, n: D, rows: N)
        try encodeVerifyGEMV(cb, zW, x: X, xStride: D, y: Z, yStride: la.valueDim,
                             m: la.valueDim, n: D, rows: N)
        if aW.dtype == 1 {
            // bf16 a/b (a GGUF import's ssm_alpha / ssm_beta): the fused
            // kernel runs `bf16_gemv_simd`'s row body for them, so each row
            // runs that GEMV.
            for r in 0..<N {
                try bf16Projection.encode(commandBuffer: cb, weights: aW.buffer, weightsOffset: Int(aW.offset),
                                          x: X, xOffset: r * D * half, y: A, yOffset: r * la.numVHeads * half,
                                          m: UInt32(la.numVHeads), n: UInt32(D))
                try bf16Projection.encode(commandBuffer: cb, weights: bW.buffer, weightsOffset: Int(bW.offset),
                                          x: X, xOffset: r * D * half, y: B, yOffset: r * la.numVHeads * half,
                                          m: UInt32(la.numVHeads), n: UInt32(D))
            }
        } else {
            try encodeVerifyGEMV(cb, aW, x: X, xStride: D, y: A, yStride: la.numVHeads,
                                 m: la.numVHeads, n: D, rows: N)
            try encodeVerifyGEMV(cb, bW, x: X, xStride: D, y: B, yStride: la.numVHeads,
                                 m: la.numVHeads, n: D, rows: N)
        }
        try rotate(&cb, role: "gdn.inproj")

        // Each row's recurrence, in order, on decode's buffers; the inputs are
        // also kept for a rollback's replay.
        let qkvBytes = la.qkvDim * half, zBytes = la.valueDim * half, abBytes = la.numVHeads * half
        for r in 0..<N {
            try copyRanges(cb, [
                (QKV, r * qkvBytes, gdnQKVRaw, 0, qkvBytes), (Z, r * zBytes, gdnZ, 0, zBytes),
                (A, r * abBytes, gdnA, 0, abBytes), (B, r * abBytes, gdnB, 0, abBytes),
                (QKV, r * qkvBytes, rows.gdnQKV[S]![r], 0, qkvBytes),
                (A, r * abBytes, rows.gdnA[S]![r], 0, abBytes), (B, r * abBytes, rows.gdnB[S]![r], 0, abBytes)])
            try encodeGDNRecurrenceDecode(&cb, layer: L, slot: 0)
            try copyRanges(cb, [(gdnOut, 0, O, r * zBytes, zBytes)])
        }

        // The out projection over every row.
        try encodeVerifyGEMV(cb, try model.linearOutProj(layer: L), x: O, xStride: la.valueDim,
                             y: Y, yStride: D, m: D, n: la.valueDim, rows: N)
        try rotate(&cb, role: "gdn.outproj")
        cb.commit()
        return cb
    }

    /// Commits a one-thread buffer that waits for the next value of the
    /// pass's I/O event, and returns that value; the caller signals it from
    /// the CPU once the layer's reads have completed. Nothing waits for this
    /// buffer and its kernel writes a scratch word nothing reads.
    func commitIOWakeBuffer(_ rows: DFlashPassRows) throws -> UInt64 {
        if rows.ioEvent == nil { rows.ioEvent = ctx.device.makeSharedEvent() }
        guard let event = rows.ioEvent, let cb = ctx.queue.makeCommandBufferWithUnretainedReferences() else {
            throw ModelError.residentBufferWrapFailed
        }
        rows.ioValue &+= 1
        cb.label = "dflash.pass.iowake"
        cb.encodeWaitForEvent(event, value: rows.ioValue)
        if rows.ioScratch == nil { rows.ioScratch = try passBuffer(16, "dflash.pass.iowake.scratch") }
        try copyRanges(cb, [(rows.ioScratch!, 0, rows.ioScratch!, 8, 2)])
        cb.commit()
        return rows.ioValue
    }

    /// One layer's expert reads, started row by row (`startRowFetch`).
    struct EarlyFetch {
        var seen = Set<Int>()
        var parts: [(experts: [Int], plan: RoutedExpertFetchPlan?, load: RoutedExpertLoadOperation?)] = []
    }

    /// Plans and pins row `row`'s experts not already started this layer and
    /// starts their reads. Pinned and loading slots are never chosen for
    /// eviction, so a later row's plan cannot take an earlier row's slot.
    private func startRowFetch(_ early: inout EarlyFetch, row: Int, layer L: Int,
                               rows: DFlashPassRows, leases: inout [RoutedExpertLease]) throws {
        let ptr = rows.indices[row].contents().bindMemory(to: UInt32.self, capacity: cfg.topKExperts)
        let originalExperts = (0..<cfg.topKExperts).map { min(Int(ptr[$0]), cfg.numExperts - 1) }
        try applyPassStandIns(row: row, layer: L, rows: rows, alsoAvailable: early.seen)
        var executedExperts: [Int] = []
        executedExperts.reserveCapacity(cfg.topKExperts)
        var fresh: [Int] = []
        for k in 0..<cfg.topKExperts {
            let e = min(Int(ptr[k]), cfg.numExperts - 1)
            executedExperts.append(e)
            if early.seen.insert(e).inserted { fresh.append(e) }
        }
        guard !fresh.isEmpty else {
            try model.recordRoutedDecodeRouteUsage(
                layer: L, experts: originalExperts, executedExperts: executedExperts)
            return
        }
        if let plan = try model.planRoutedExperts(
            layer: L, experts: fresh,
            accountingExperts: originalExperts, isDecodeStep: true) {
            leases.append(try model.pinRoutedExperts(for: plan))
            let load = plan.misses.isEmpty ? nil : try model.beginFetchRoutedExperts(plan: plan)
            early.parts.append((fresh, plan, load))
        } else {
            early.parts.append((fresh, nil, nil))
        }
    }

    /// HotRod's stand-ins for one row, written back into its picks: decode's
    /// rule (`HotRodPlan`) on the row's own router logits and weights. What
    /// is available is what decode would find after the rows before it: the
    /// layer's resident experts, plus `alsoAvailable`, the experts the earlier
    /// rows of this pass started reading (they are in before this row's
    /// routed MLP runs). Under HotRod output depends on what is resident, so
    /// a pass matches decode's rule, not decode's bytes.
    private func applyPassStandIns(row r: Int, layer L: Int, rows: DFlashPassRows,
                                   alsoAvailable: Set<Int>) throws {
        guard hotrodMode else { return }
        let k = cfg.topKExperts
        let ptr = rows.indices[r].contents().bindMemory(to: UInt32.self, capacity: k)
        let experts = (0..<k).map { min(Int(ptr[$0]), cfg.numExperts - 1) }
        try model.copyRoutedExpertResidentMask(layer: L, into: &decodeResidentMaskScratch)
        for e in alsoAvailable where e >= 0 && e < decodeResidentMaskScratch.count {
            decodeResidentMaskScratch[e] = true
        }
        let plan = try chooseHotRodStandIns(
            layer: L, experts: experts,
            weight: routingWeightReader(rows.weights[r]),
            routerLogitsBuffer: rows.routerLogits[r],
            availableMask: decodeResidentMaskScratch)
        guard plan.substitutions > 0 else { return }
        if hotRodSubstitutionsByRank.count < k {
            hotRodSubstitutionsByRank += [UInt64](repeating: 0, count: k - hotRodSubstitutionsByRank.count)
        }
        for i in 0..<k where experts[i] != plan.experts[i] {
            hotRodSubstitutionsByRank[i] &+= 1
            ptr[i] = UInt32(plan.experts[i])
        }
        try rescaleGemmaStandInWeights(layer: L, original: experts,
                                       replaced: plan.experts, weightsBuffer: rows.weights[r])
        totalHotRodSubstitutions &+= UInt64(plan.substitutions)
        model.telemetry.layers[L].noteStandIns(plan.substitutions)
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
            rows.routerLogits.append(try passBuffer(moe.routerLogits.length, "dflash.pass.routerLogits.\(r)"))
            // One decode row each: the runner's `normed` and PLE `embedding`
            // are sized for a prefill chunk, and every copy moves the shorter
            // buffer's length, so a chunk-sized row buffer would copy ~64 MB.
            let half = MemoryLayout<Float16>.stride
            rows.hcNormed.append(try passBuffer((hyperConnection.map { $0.dim * $0.streams } ?? 8) * half,
                                                "dflash.pass.hcnormed.\(r)"))
            rows.ple.append(try passBuffer((pleBlock?.embedDim ?? 8) * half, "dflash.pass.ple.\(r)"))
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

    /// `y[t] = W x[t]` for `rows` input rows in one dispatch, reading each
    /// weight block once: `verify_int8_gemv`, whose every output row is
    /// bit-identical to decode's `dequant_int8_gemv_vec` on that row (checked
    /// over a token's 412 resident matrices, docs/studies/qwen4-dflash.md). R = 2 up to
    /// 7 rows, the two-simdgroup split at 8, the faster layout measured.
    func encodeVerifyGEMV(_ cb: MTLCommandBuffer, _ w: TensorView,
                          x: MTLBuffer, xStride: Int, y: MTLBuffer, yStride: Int,
                          m: Int, n: Int, rows: Int) throws {
        guard let passRows = dflashPassRows, (1...8).contains(rows) else {
            throw ModelError.residentBufferWrapFailed
        }
        let split = rows == 8 ? 2 : 1
        if passRows.verifyGEMV[rows] == nil {
            let name = split > 1 ? "verify_int8_gemv_split_t\((rows + 1) / 2)_r2_s2" : "verify_int8_gemv_t\(rows)_r2"
            let library = try MetalContext.moduleLibrary(device: ctx.device, module: "verify")
            guard let f = library.makeFunction(name: name) else { throw MetalError.missingShaderResource(name) }
            passRows.verifyGEMV[rows] = try ctx.device.makeComputePipelineState(function: f)
        }
        guard let pso = passRows.verifyGEMV[rows], let enc = cb.makeComputeCommandEncoder() else {
            throw ModelError.residentBufferWrapFailed
        }
        enc.label = "dflash.pass.gemv"
        enc.setComputePipelineState(pso)
        enc.setBuffer(w.buffer, offset: Int(w.offset), index: 0)
        enc.setBuffer(w.buffer, offset: Int(w.scaleOffset), index: 1)
        enc.setBuffer(w.buffer, offset: Int(w.biasOffset), index: 2)
        enc.setBuffer(x, offset: 0, index: 3)
        enc.setBuffer(y, offset: 0, index: 4)
        var mm = UInt32(m), nn = UInt32(n), xs = UInt32(xStride), ys = UInt32(yStride), total = UInt32(rows)
        enc.setBytes(&mm, length: 4, index: 5)
        enc.setBytes(&nn, length: 4, index: 6)
        enc.setBytes(&xs, length: 4, index: 7)
        enc.setBytes(&ys, length: 4, index: 8)
        if split > 1 { enc.setBytes(&total, length: 4, index: 9) }
        let perGroup = 8 / split * 2
        enc.dispatchThreadgroups(MTLSize(width: (m + perGroup - 1) / perGroup, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.endEncoding()
    }

    /// Copies each pair whole (the shorter length), as compute dispatches.
    private func blit(_ cb: MTLCommandBuffer, _ copies: [(MTLBuffer, MTLBuffer)]) throws {
        try copyRanges(cb, copies.map { ($0.0, 0, $0.1, 0, min($0.0.length, $0.1.length)) })
    }

    /// Copies `bytes` (even) from each source offset to each destination
    /// offset, as compute dispatches.
    private func copyRanges(_ cb: MTLCommandBuffer, _ copies: [(MTLBuffer, Int, MTLBuffer, Int, Int)]) throws {
        guard let rows = dflashPassRows else { throw ModelError.residentBufferWrapFailed }
        if rows.copy == nil {
            let library = try MetalContext.moduleLibrary(device: ctx.device, module: "verify")
            guard let f = library.makeFunction(name: "verify_copy_u16") else {
                throw MetalError.missingShaderResource("verify_copy_u16")
            }
            rows.copy = try ctx.device.makeComputePipelineState(function: f)
        }
        guard let pso = rows.copy, let enc = cb.makeComputeCommandEncoder() else {
            throw ModelError.residentBufferWrapFailed
        }
        enc.label = "dflash.pass.copy"
        enc.setComputePipelineState(pso)
        for (from, fromOffset, to, toOffset, bytes) in copies {
            var count = UInt32(bytes / 2)
            enc.setBuffer(from, offset: fromOffset, index: 0)
            enc.setBuffer(to, offset: toOffset, index: 1)
            enc.setBytes(&count, length: 4, index: 2)
            enc.dispatchThreads(MTLSize(width: Int(count), height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: min(256, Int(count)), height: 1, depth: 1))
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
        noteStoresReserved()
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
        let embRows = try model.embeddingRows(for: tokens)
        let emb = embRows.view
        guard let embedCB = ctx.queue.makeCommandBuffer() else { throw ModelError.residentBufferWrapFailed }
        embedCB.label = "dflash.pass.embed"
        for r in tokens.indices {
            if let affineEmbed {
                try affineEmbed.encode(commandBuffer: embedCB,
                                       table: emb.buffer, tableOffset: Int(emb.offset),
                                       scales: emb.buffer, scalesOffset: Int(emb.scaleOffset),
                                       biases: emb.buffer, biasesOffset: Int(emb.biasOffset),
                                       out: rows.hidden[r], tokenId: embRows.ids[r],
                                       d: D, outScale: embedOutScale, vocab: embRows.rowCount)
            } else {
                try embedInt4.encode(commandBuffer: embedCB,
                                     table: emb.buffer, tableOffset: Int(emb.offset),
                                     scales: emb.buffer, scalesOffset: Int(emb.scaleOffset),
                                     biases: emb.buffer, biasesOffset: Int(emb.biasOffset),
                                     out: rows.hidden[r], tokenId: embRows.ids[r],
                                     d: D, outScale: embedOutScale, vocab: embRows.rowCount)
            }
            try elementwise!.encodeHCBroadcast(commandBuffer: embedCB, streams: rows.hidden[r],
                                               dim: cfg.hiddenSize,
                                               streamCount: cfg.hyperConnections.count)
        }
        if N > 1 { try gdnState?.encodeSpeculativeCapture(commandBuffer: embedCB) }
        embedCB.commit()
        mark = rows.add("setup", since: mark)

        let spinner = decodeSpinner
        var lastTicket: UInt64?
        var pendingRouted: MTLCommandBuffer?
        /// Earlier rows' routed buffers of the same layer: they ran before
        /// `pendingRouted`, and are settled with it.
        var pendingRowRouted: [MTLCommandBuffer] = []
        var pendingLeases: [RoutedExpertLease] = []
        defer {
            pendingLeases.forEach { $0.release() }
        }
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
            let staged = try dflashPassStagesGDN(layer: L)
            if staged {
                attnSide.append(try encodeGDNLayerRows(layer: L, rows: rows, count: N, position: p,
                                                       inNorm: inNorm, eps: eps))
            }
            for r in 0..<N {
                let position = p + r
                try requireQSAExact(visibleKeys: position + 1)
                guard let tailCB = ctx.queue.makeCommandBuffer() else {
                    throw ModelError.residentBufferWrapFailed
                }
                var softmaxCB: MTLCommandBuffer?
                if staged {
                    // Row r's block output, and its entry's `normed` for the
                    // exit's write gate.
                    let half = MemoryLayout<Float16>.stride
                    try copyRanges(tailCB, [(rows.gdnYRows!, r * Int(D) * half, oOut, 0, Int(D) * half),
                                            (rows.hcNormed[r], 0, hyperConnection!.normed, 0,
                                             rows.hcNormed[r].length)])
                } else {
                guard var attnCB = ctx.queue.makeCommandBuffer() else {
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
                try encodeDecodeAttention(attnCB: &attnCB, tailCB: tailCB, softmaxCB: &softmaxCB,
                                          layer: L, position: position, slot: 0,
                                          isLinear: isLinear, rmsEps: eps, keepMask: keepMask)
                if isLinear, let qkv = gdnQKVRaw, let a = gdnA, let b = gdnB {
                    let S = stateLayer(L)
                    try blit(attnCB, [(qkv, rows.gdnQKV[S]![r]), (a, rows.gdnA[S]![r]), (b, rows.gdnB[S]![r])])
                }
                attnCB.commit()
                attnSide.append(attnCB)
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
                    selectionBias: selectionBias.map { ($0.buffer, Int($0.offset)) },
                    logits: rows.routerLogits[r])
                softmaxCB?.commit()
                // The last row's tail is the one the CPU waits for: as in
                // decode, it signals the spinner, and an awake buffer queued
                // behind it keeps the GPU's clocks up through the wait.
                let lastRow = r == N - 1
                if lastRow, let spinner { lastTicket = spinner.arm(tailCB) }
                tailCB.commit()
                tails.append(tailCB)
                if let softmaxCB { attnSide.append(softmaxCB) }
                attnSide.append(tailCB)
                sharedSide.append(try encodeAndCommitSharedExpert(layer: L, completionClock: nil,
                                                                  x: rows.routedX[r], y: rows.h1[r]))
                if lastRow, let spinner, let lastTicket {
                    _ = spinner.commitAwakeBuffer(on: ctx.queue, after: lastTicket)
                }
            }
            mark = rows.add("encode_attn", since: mark)
            // When every row's picks fit the layer's cache together, each
            // row's new experts are planned, pinned and their reads started
            // as soon as its router has run, so the SSD works while the GPU
            // runs the later rows' attention. Otherwise the rows are split
            // into groups below and each group's union is read in turn.
            let activeSlots = model.routedExpertActiveSlotCount(layer: L) ?? Int.max
            let earlyFetch = N * cfg.topKExperts <= activeSlots
            var early = EarlyFetch()
            let tWait = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            let previousLeases = pendingLeases
            pendingLeases.removeAll()
            defer { previousLeases.forEach { $0.release() } }
            if earlyFetch {
                for r in 0..<(N - 1) {
                    try waitForCompletion(tails[r])
                    try startRowFetch(&early, row: r, layer: L, rows: rows, leases: &pendingLeases)
                }
            }
            if let spinner, let lastTicket, let last = tails.last {
                // Every earlier buffer ran before the signalled one; their
                // errors and times are settled at the end of the pass.
                try spinner.wait(for: lastTicket, of: last, key: L, committedAt: CACurrentMediaTime())
                try settleDecodeSpunBuffers()
                if rows.tracing {
                    rows.trace += splitTimedBuffers.map { ("L\(L) \($0.role)", $0.cb) }
                    rows.trace += attnSide.enumerated().map { ("L\(L) attnside#\($0.offset)", $0.element) }
                    rows.trace += sharedSide.enumerated().map { ("L\(L) shared r\($0.offset)", $0.element) }
                }
                decodeSpunBuffers.append(contentsOf: splitTimedBuffers)
                splitTimedBuffers.removeAll(keepingCapacity: true)
                decodeSpunBuffers.append(contentsOf: attnSide.map { (role: "dflash_pass_attn", cb: $0) })
                decodeSpunBuffers.append(contentsOf: sharedSide.map { (role: "shared_expert", cb: $0) })
            } else {
                for cb in tails { try waitForCompletion(cb) }
                // Pieces `rotate` committed at stage boundaries.
                try settleSplitTimedBuffers()
            }
            lastTicket = nil
            totalWaitNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tWait
            mark = rows.add("wait_attn", since: mark)
            for cb in attnSide where cb.status == .completed { rows.gpuAttn += cb.gpuEndTime - cb.gpuStartTime }
            for cb in sharedSide where cb.status == .completed { rows.gpuShared += cb.gpuEndTime - cb.gpuStartTime }
            // The previous layer's routed command ran ahead of these tails,
            // so it has executed; its lease can go.
            if let pendingRouted {
                if spinner == nil { try waitForCompletion(pendingRouted) }
                if pendingRouted.status == .completed {
                    rows.gpuRouted += pendingRouted.gpuEndTime - pendingRouted.gpuStartTime
                } else {
                    decodeSpunBuffers.append((role: "dflash_pass_routed", cb: pendingRouted))
                }
            }
            for cb in pendingRowRouted {
                try waitForCompletion(cb)
                rows.gpuRouted += cb.gpuEndTime - cb.gpuStartTime
            }
            pendingRowRouted.removeAll()
            pendingRouted = nil
            if earlyFetch {
                try startRowFetch(&early, row: N - 1, layer: L, rows: rows, leases: &pendingLeases)
            }

            // Every row's picks; rows in order, grouped so a group's union
            // fits the layer's cache, each union loaded once.
            var rowOriginalExperts: [[Int]] = []
            var rowExperts: [[Int]] = []
            var earlier = Set<Int>()
            for r in 0..<N {
                let ptr = rows.indices[r].contents().bindMemory(to: UInt32.self, capacity: cfg.topKExperts)
                if !earlyFetch {
                    rowOriginalExperts.append(
                        (0..<cfg.topKExperts).map { min(Int(ptr[$0]), cfg.numExperts - 1) })
                    // (Early fetches applied them as each row's reads began.)
                    try applyPassStandIns(row: r, layer: L, rows: rows, alsoAvailable: earlier)
                }
                rowExperts.append((0..<cfg.topKExperts).map { min(Int(ptr[$0]), cfg.numExperts - 1) })
                earlier.formUnion(rowExperts[r])
            }
            let slots = activeSlots
            var groups: [Range<Int>] = []
            var start = 0
            var seen = Set<Int>()
            for r in 0..<N where !earlyFetch {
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
            if earlyFetch { groups = [0..<N] }
            let routedOffsets = try model.routedExpertOffsets(layer: L)
            let nvfp4 = routedExpertNVFP4.indices.contains(L) && routedExpertNVFP4[L]
            let gguf = routedExpertGGUF.indices.contains(L) ? routedExpertGGUF[L] : nil
            for group in groups {
                if let pendingRouted {
                    // An earlier group's experts must stay put until its
                    // command has run.
                    try waitForCompletion(pendingRouted)
                    rows.gpuRouted += pendingRouted.gpuEndTime - pendingRouted.gpuStartTime
                    pendingLeases.forEach { $0.release() }
                    pendingLeases.removeAll()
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
                // Row r's routed MLP, into its own residual.
                func encodeRowRouted(_ cb: MTLCommandBuffer, row r: Int, views: [TensorView]) throws {
                    let bufs = views.map(\.buffer)
                    let offsets = views.map { Int($0.offset) }
                    moe.writeRoutedArgumentBuffer(rows.args[r], routedBlobs: bufs, topK: topK,
                                                  routedBufferOffsets: offsets)
                    try moe.encodeRoutedPersistentPhase1U16Load(
                        commandBuffer: cb, routedArgBuffer: rows.args[r], routedBlobs: bufs,
                        routedOffsets: routedOffsets, x: rows.routedX[r], acts: moeActs,
                        d: D, f: FmoE, topK: topK, nvfp4: nvfp4, gguf: gguf)
                    try moe.encodeRoutedPersistentPhase2Reduce(
                        commandBuffer: cb, routedArgBuffer: rows.args[r], routedBlobs: bufs,
                        routedOffsets: routedOffsets, acts: moeActs, routingWeights: rows.weights[r],
                        residual: rows.h1[r], y: h2Buf, d: D, f: FmoE, topK: topK,
                        nvfp4: nvfp4, gguf: gguf)
                    try blit(cb, [(rows.hcNormed[r], hyperConnection!.normed)])
                    try encodeResidualExitDecode(commandBuffer: cb, hidden: rows.hidden[r], delta: h2Buf,
                                                 sublayer: .mlp, layer: L)
                }
                let tIO = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
                let routedCB: MTLCommandBuffer
                if earlyFetch {
                    // Row r needs only the parts started for rows 0...r, so
                    // its routed MLP is committed as soon as those are in,
                    // and runs under the later rows' reads.
                    var views: [Int: TensorView] = [:]
                    var nextPart = 0
                    var rowCB: MTLCommandBuffer?
                    // `TINYTITAN_DFLASH_PASS_ROW_ROUTED=0`: every read first,
                    // then one buffer for all rows.
                    let perRow = Self.dflashPassRowRouted
                    let sharedCB = perRow ? nil : ctx.queue.makeCommandBuffer()
                    for r in group {
                        do {
                            // While the CPU waits on reads the GPU may have
                            // nothing queued and drop its clocks; a buffer
                            // waiting on an event the CPU signals once the
                            // bytes are in keeps them up. It must be
                            // signalled before this row's buffer is queued
                            // behind it.
                            var ioWake: UInt64?
                            defer { if let ioWake { rows.ioEvent?.signaledValue = ioWake } }
                            while !perRow || rowExperts[r].contains(where: { views[$0] == nil }),
                                  nextPart < early.parts.count {
                                let part = early.parts[nextPart]
                                nextPart += 1
                                if ioWake == nil, Self.dflashPassIOWake, part.load != nil || part.plan == nil {
                                    ioWake = try commitIOWakeBuffer(rows)
                                }
                                let partViews: [TensorView]
                                if let plan = part.plan {
                                    partViews = try await part.load?.completion() ?? model.routedExpertBuffers(for: plan)
                                } else {
                                    partViews = try await model.fetchRoutedExperts(layer: L, experts: part.experts)
                                }
                                for (e, v) in zip(part.experts, partViews) { views[e] = v }
                            }
                        }
                        let rowViews = try rowExperts[r].map { e in
                            guard let v = views[e] else { throw ModelError.residentBufferWrapFailed }
                            return v
                        }
                        guard let cb = sharedCB ?? ctx.queue.makeCommandBuffer() else {
                            throw ModelError.residentBufferWrapFailed
                        }
                        cb.label = "dflash.pass.routed.L\(L).r\(r)"
                        try encodeRowRouted(cb, row: r, views: rowViews)
                        if r == group.last {
                            rowCB = cb   // committed below, armed for the spinner
                        } else if perRow {
                            cb.commit()
                            pendingRowRouted.append(cb)
                            if rows.tracing { rows.trace.append(("L\(L) routed r\(r)", cb)) }
                        }
                    }
                    guard let last = rowCB else { throw ModelError.residentBufferWrapFailed }
                    routedCB = last
                } else {
                    let blobs: [TensorView]
                    let firstOriginals = group.first.map { rowOriginalExperts[$0] }
                    if let plan = try model.planRoutedExperts(
                        layer: L, experts: union,
                        accountingExperts: firstOriginals, isDecodeStep: true) {
                        for r in group.dropFirst() {
                            try model.recordRoutedDecodeRouteUsage(
                                layer: L, experts: rowOriginalExperts[r],
                                executedExperts: rowExperts[r])
                        }
                        pendingLeases.append(try model.pinRoutedExperts(for: plan))
                        blobs = plan.misses.isEmpty
                            ? try model.routedExpertBuffers(for: plan)
                            : try await model.beginFetchRoutedExperts(plan: plan).completion()
                    } else {
                        blobs = try await model.fetchRoutedExperts(layer: L, experts: union)
                    }
                    guard let cb = ctx.queue.makeCommandBuffer() else { throw ModelError.residentBufferWrapFailed }
                    cb.label = "dflash.pass.routed.L\(L)"
                    for r in group {
                        try encodeRowRouted(cb, row: r, views: rowExperts[r].map { blobs[unionIndex[$0]!] })
                    }
                    routedCB = cb
                }
                totalIoNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tIO
                mark = rows.add("io", since: mark)
                let routedTicket = spinner?.arm(routedCB)
                routedCB.commit()
                if let spinner, let routedTicket {
                    _ = spinner.commitAwakeBuffer(on: ctx.queue, after: routedTicket)
                }
                pendingRouted = routedCB
                if rows.tracing { rows.trace.append(("L\(L) routed", routedCB)) }
                mark = rows.add("encode_routed", since: mark)
            }
        }
        if let pendingRouted {
            try waitForCompletion(pendingRouted)
            rows.gpuRouted += pendingRouted.gpuEndTime - pendingRouted.gpuStartTime
        }
        for cb in pendingRowRouted {
            try waitForCompletion(cb)
            rows.gpuRouted += cb.gpuEndTime - cb.gpuStartTime
        }
        pendingRowRouted.removeAll()
        mark = rows.add("wait_routed", since: mark)
        pendingLeases.forEach { $0.release() }
        pendingLeases.removeAll()

        // Each row's head, then its target token.
        let fNorm = try model.finalNorm()
        let lm = try model.lmHead()
        var targets: [Int32] = []
        var kept: Int?
        // The logits head over every row at once, when the head is the 8-bit
        // affine one decode runs through `dequant_int8_gemv_vec` and the
        // caller's logits are CPU-visible: each row's logits are then copied
        // into `logits` before its target is taken.
        let vocab = cfg.vocabSize
        let half = MemoryLayout<Float16>.stride
        let rowHead = Self.dflashPassRowHead && !useFusedGreedyHead && lm.dtype != 1
            && affineHead?.weightBits == 8 && logits.storageMode == .shared
            && logits.length >= vocab * half && hyperConnection != nil
        if rowHead {
            if (rows.headX?.length ?? 0) < N * Int(D) * half {
                rows.headX = try passBuffer(8 * Int(D) * half, "dflash.pass.headX")
                rows.headLogits = try passBuffer(8 * vocab * half, "dflash.pass.headLogits")
            }
            guard let headX = rows.headX, let headLogits = rows.headLogits else {
                throw ModelError.residentBufferWrapFailed
            }
            try runHead({ cb in
                for r in 0..<N {
                    try self.hyperConnection!.encodeRead(
                        commandBuffer: cb, streamsBuffer: rows.hidden[r],
                        hcNorm: fNorm.buffer, hcNormOffset: Int(fNorm.offset),
                        down: self.gateWeightsPublic(try self.model.hcMixerDown()),
                        up: self.gateWeightsPublic(try self.model.hcMixerUp()),
                        blockInput: headX, blockInputOffset: r * Int(D) * half, eps: eps)
                }
                try self.encodeVerifyGEMV(cb, lm, x: headX, xStride: Int(D), y: headLogits, yStride: vocab,
                                          m: vocab, n: Int(D), rows: N)
            }, role: "head_logits_rows")
            for r in 0..<N {
                memcpy(logits.contents(), headLogits.contents() + r * vocab * half, vocab * half)
                let out = try target(r)
                targets.append(out)
                if kept == nil, !keep(r, out) { kept = r }
            }
        }
        for r in 0..<N where !rowHead {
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
        if rows.tracing {
            for (_, cb) in rows.trace { try waitForCompletion(cb) }
            let sorted = rows.trace.sorted { $0.1.gpuStartTime < $1.1.gpuStartTime }
            var lastEnd = sorted.first?.1.gpuStartTime ?? 0
            let t0 = lastEnd
            var lines = ["[dflash-pass trace] pass \(rows.passes) rows \(N): start_ms dur_ms gap_ms label"]
            for (label, cb) in sorted {
                lines.append(String(format: "%8.3f %7.3f %7.3f %@", (cb.gpuStartTime - t0) * 1e3,
                                    (cb.gpuEndTime - cb.gpuStartTime) * 1e3,
                                    (cb.gpuStartTime - lastEnd) * 1e3, label))
                lastEnd = max(lastEnd, cb.gpuEndTime)
            }
            StandardError.write(Data((lines.joined(separator: "\n") + "\n").utf8))
            rows.trace.removeAll()
        }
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
