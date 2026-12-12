import Foundation
import Metal

/// How a family moves data between the residual stream and a sublayer.
///
/// The Qwen3.5-MoE families use plain pre-norm: normalize the residual into a
/// block's input, add the block's output back. Every layer does this twice,
/// once around attention and once around the MLP.
///
/// Qwen3.8-Flash-Next replaces both halves. Its residual is four parallel
/// 2560-wide streams, read through a learned gate that collapses them to one
/// vector and written through another that injects the block's output into
/// every stream with its own weight (`HyperConnection`). The shape of the
/// layer loop is unchanged — still normalize-in, combine-out — so the
/// difference belongs at this seam rather than branching the loop.
///
/// These four call sites are the entire coupling. Keeping them in one file
/// means adding the new family's behaviour touches this file and not the
/// decode or prefill bodies, matching how `TensorSchema` isolates naming.
/// Which sublayer a residual entry/exit pair brackets. A hyper-connection
/// family has separate gate weights for each; a pre-norm family ignores it.
enum ResidualSublayer {
    case attention
    case mlp
}

extension RealForwardRunner {
    /// Residual streams this model carries. One for pre-norm families; the
    /// hyper-connection families carry `hc_count`.
    var residualStreamCount: Int {
        cfg.hyperConnections.enabled ? cfg.hyperConnections.count : 1
    }

    /// Width of the residual buffer in elements.
    var residualWidth: Int { cfg.hiddenSize * residualStreamCount }

    func gateWeightsPublic(_ view: TensorView) -> HyperConnection.Weights {
        gateWeights(view)
    }

    private func gateWeights(_ view: TensorView) -> HyperConnection.Weights {
        HyperConnection.Weights(weights: view.buffer,
                                weightsOffset: Int(view.offset),
                                scales: view.buffer,
                                scalesOffset: Int(view.scaleOffset),
                                biases: view.buffer,
                                biasesOffset: Int(view.biasOffset),
                                // dtype 1 is BF16; a promoted tensor carries no
                                // scales or biases and must not be unpacked.
                                isBF16: view.dtype == 1)
    }

    /// Fused hyper-connection gates. Default off until the golden has proven
    /// the fused kernels bit-identical; TINYTITAN_HC_FUSED=1 turns them on.
    var hcFusedEnabled: Bool { profile.hcFused }

    /// Residual -> block input, for one decode token.
    func encodeResidualEntryDecode(commandBuffer: MTLCommandBuffer,
                                   hidden: MTLBuffer,
                                   norm: TensorView,
                                   out: MTLBuffer,
                                   sublayer: ResidualSublayer,
                                   layer: Int,
                                   eps: Float) throws {
        if let mhc = mhcKernels, let hPre = mhcHPre, let hPost = mhcHPost, let hRes = mhcHRes, let agg = mhcAggregated {
            let mapping = sublayer == .attention
                ? try model.mhcAttnMapping(layer: layer)
                : try model.mhcMlpMapping(layer: layer)
            let alpha = sublayer == .attention
                ? try model.mhcAttnAlpha(layer: layer)
                : try model.mhcMlpAlpha(layer: layer)
            let bias = sublayer == .attention
                ? try model.mhcAttnBias(layer: layer)
                : try model.mhcMlpBias(layer: layer)
            try mhc.encodeComputeMappings(
                commandBuffer: commandBuffer,
                x: hidden,
                mappingProj: mapping.buffer, mappingProjOffset: Int(mapping.offset),
                isBF16: mapping.dtype == 1,
                alpha: alpha.buffer, alphaOffset: Int(alpha.offset),
                bias: bias.buffer, biasOffset: Int(bias.offset),
                outHPre: hPre, outHPost: hPost, outHRes: hRes,
                tokens: 1,
                sinkhornIterations: cfg.hyperConnections.sinkhornIterations,
                eps: eps)
            try mhc.encodeAggregate(
                commandBuffer: commandBuffer,
                x: hidden,
                hPre: hPre,
                out: agg,
                tokens: 1)
            try rms.encodeBF16W(
                commandBuffer: commandBuffer,
                x: agg,
                weight: norm.buffer, weightOffset: Int(norm.offset),
                out: out,
                d: UInt32(cfg.hiddenSize), eps: eps)
            return
        }
        if let hc = hyperConnection {
            let down = sublayer == .attention
                ? try model.hcAttnMixDown(layer: layer)
                : try model.hcMlpMixDown(layer: layer)
            let up = sublayer == .attention
                ? try model.hcAttnMixUp(layer: layer)
                : try model.hcMlpMixUp(layer: layer)
            if !ablated("hcread") {
            let dw = gateWeights(down), uw = gateWeights(up)
            if hcFusedEnabled, hc.canFuseRead(down: dw, up: uw) {
                try hc.encodeReadFused(commandBuffer: commandBuffer,
                                       streamsBuffer: hidden,
                                       hcNorm: norm.buffer,
                                       hcNormOffset: Int(norm.offset),
                                       down: dw, up: uw,
                                       blockInput: out, eps: eps)
            } else {
                try hc.encodeRead(commandBuffer: commandBuffer,
                                  streamsBuffer: hidden,
                                  hcNorm: norm.buffer,
                                  hcNormOffset: Int(norm.offset),
                                  down: dw, up: uw,
                                  blockInput: out, eps: eps)
            }
            }
            return
        }
        if !ablated("norm") {
            try rms.encodeBF16W(commandBuffer: commandBuffer,
                                x: hidden,
                                weight: norm.buffer, weightOffset: Int(norm.offset),
                                out: out,
                                d: UInt32(cfg.hiddenSize), eps: eps)
            }
    }

    /// Block output -> residual, for one decode token.
    ///
    /// Consumes the `normed` the matching entry left inside the
    /// `HyperConnection`, so the two must bracket exactly one block on the
    /// same command buffer.
    func encodeResidualExitDecode(commandBuffer: MTLCommandBuffer,
                                  hidden: MTLBuffer,
                                  delta: MTLBuffer,
                                  sublayer: ResidualSublayer,
                                  layer: Int) throws {
        if let mhc = mhcKernels, let hPost = mhcHPost, let hRes = mhcHRes {
            try mhc.encodeExpandAndMix(
                commandBuffer: commandBuffer,
                layerOut: delta,
                residualIn: hidden,
                hPost: hPost,
                hRes: hRes,
                residualOut: hidden,
                tokens: 1)
            return
        }
        if let hc = hyperConnection {
            let inject = sublayer == .attention
                ? try model.hcAttnInject(layer: layer)
                : try model.hcMlpInject(layer: layer)
            let iw = gateWeights(inject)
            if hcFusedEnabled, hc.canFuseWrite(inject: iw) {
                try hc.encodeWriteFused(commandBuffer: commandBuffer,
                                        streamsBuffer: hidden,
                                        inject: iw,
                                        blockOut: delta)
            } else {
                try hc.encodeWrite(commandBuffer: commandBuffer,
                                   streamsBuffer: hidden,
                                   inject: iw,
                                   blockOut: delta)
            }
            return
        }
        try elementwise!.encodeResidualAdd(commandBuffer: commandBuffer,
                                           hidden: hidden,
                                           delta: delta,
                                           count: cfg.hiddenSize)
    }

    /// The batched projection the hyper-connection gates hand their GEMMs to.
    /// Routing them through the runner's own prefill dispatch keeps one
    /// policy for which kernel serves which shape.
    var prefillGateProjection: HyperConnection.BatchedProjection {
        { [self] commandBuffer, weights, x, y, rows, columns, tokens in
            // A promoted gate has no scales or biases, so the batched QMM
            // cannot read it. One GEMV per row instead; block_inject is four
            // rows, so there is little batching to lose.
            if weights.isBF16 {
                // Same arithmetic per row as `encode`, in one dispatch.
                try bf16Projection.encodeTokens(
                    commandBuffer: commandBuffer,
                    weights: weights.weights,
                    weightsOffset: weights.weightsOffset,
                    x: x, y: y,
                    m: UInt32(rows), n: UInt32(columns),
                    tokenCount: tokens)
                return
            }
            try encodeGatePrefillGEMM(commandBuffer: commandBuffer,
                                      weights: weights.weights,
                                      weightsOffset: weights.weightsOffset,
                                      scales: weights.scales,
                                      scalesOffset: weights.scalesOffset,
                                      biases: weights.biases,
                                      biasesOffset: weights.biasesOffset,
                                      x: x, y: y,
                                      t: tokens, n: rows, k: columns)
        }
    }

    /// `TINYTITAN_PREFILL_GATES_MPP=1` sends the hyper-connection gates' and
    /// the n-gram block's affine prefill GEMMs to the MPP tensor kernel the
    /// attention projections already use (same width: these weights are the
    /// attention slot's). The tensor kernel sums in its own order, so the
    /// output is not bit-identical to the simdgroup QMM: opt-in until its
    /// quality has been compared and the user has agreed.
    static let prefillGatesMPP =
        ProcessInfo.processInfo.environment["TINYTITAN_PREFILL_GATES_MPP"] == "1"

    func encodeGatePrefillGEMM(commandBuffer: MTLCommandBuffer,
                               weights: MTLBuffer, weightsOffset: Int,
                               scales: MTLBuffer, scalesOffset: Int,
                               biases: MTLBuffer, biasesOffset: Int,
                               x: MTLBuffer, y: MTLBuffer,
                               t: Int, n: Int, k: Int) throws {
        if Self.prefillGatesMPP, t >= 32, let mpp = prefillMPPAffineInt4 {
            let path = try mpp.encode(commandBuffer: commandBuffer,
                                      weights: weights, weightsOffset: weightsOffset,
                                      scales: scales, scalesOffset: scalesOffset,
                                      biases: biases, biasesOffset: biasesOffset,
                                      x: x, y: y, m: t, n: n, k: k)
            if path == .affineThreadgroupF16 { return }
        }
        try prefillQMM.encode(commandBuffer: commandBuffer,
                              weights: weights, weightsOffset: weightsOffset,
                              scales: scales, scalesOffset: scalesOffset,
                              biases: biases, biasesOffset: biasesOffset,
                              x: x, y: y, t: t, n: n, k: k)
    }

    /// Residual -> block input, for a prefill chunk of `tokens` rows.
    func encodeResidualEntryPrefill(commandBuffer: MTLCommandBuffer,
                                    hidden: MTLBuffer,
                                    norm: TensorView,
                                    out: MTLBuffer,
                                    sublayer: ResidualSublayer,
                                    layer: Int,
                                    tokens: Int,
                                    eps: Float) throws {
        if let mhc = mhcKernels, let hPre = mhcPrefillHPre, let hPost = mhcPrefillHPost, let hRes = mhcPrefillHRes, let agg = mhcPrefillAggregated {
            let mapping = sublayer == .attention
                ? try model.mhcAttnMapping(layer: layer)
                : try model.mhcMlpMapping(layer: layer)
            let alpha = sublayer == .attention
                ? try model.mhcAttnAlpha(layer: layer)
                : try model.mhcMlpAlpha(layer: layer)
            let bias = sublayer == .attention
                ? try model.mhcAttnBias(layer: layer)
                : try model.mhcMlpBias(layer: layer)
            try mhc.encodeComputeMappings(
                commandBuffer: commandBuffer,
                x: hidden,
                mappingProj: mapping.buffer, mappingProjOffset: Int(mapping.offset),
                isBF16: mapping.dtype == 1,
                alpha: alpha.buffer, alphaOffset: Int(alpha.offset),
                bias: bias.buffer, biasOffset: Int(bias.offset),
                outHPre: hPre, outHPost: hPost, outHRes: hRes,
                tokens: tokens,
                sinkhornIterations: cfg.hyperConnections.sinkhornIterations,
                eps: eps)
            try mhc.encodeAggregate(
                commandBuffer: commandBuffer,
                x: hidden,
                hPre: hPre,
                out: agg,
                tokens: tokens)
            try prefillRMS.encodeBF16W(
                commandBuffer: commandBuffer,
                x: agg,
                weight: norm.buffer, weightOffset: Int(norm.offset),
                out: out,
                t: UInt32(tokens),
                d: UInt32(cfg.hiddenSize), eps: eps)
            return
        }
        if let hc = hyperConnection {
            let down = sublayer == .attention
                ? try model.hcAttnMixDown(layer: layer)
                : try model.hcMlpMixDown(layer: layer)
            let up = sublayer == .attention
                ? try model.hcAttnMixUp(layer: layer)
                : try model.hcMlpMixUp(layer: layer)
            try hc.encodeReadRows(commandBuffer: commandBuffer,
                                  streamsBuffer: hidden,
                                  hcNorm: norm.buffer,
                                  hcNormOffset: Int(norm.offset),
                                  down: gateWeightsPublic(down),
                                  up: gateWeightsPublic(up),
                                  blockInput: out,
                                  tokens: tokens, eps: eps,
                                  project: prefillGateProjection)
            return
        }
        try prefillRMS.encodeBF16W(commandBuffer: commandBuffer,
                                   x: hidden,
                                   weight: norm.buffer,
                                   weightOffset: Int(norm.offset),
                                   out: out,
                                   t: UInt32(tokens),
                                   d: UInt32(cfg.hiddenSize),
                                   eps: eps)
    }

    /// Block output -> residual, for a prefill chunk of `tokens` rows.
    func encodeResidualExitPrefill(commandBuffer: MTLCommandBuffer,
                                   hidden: MTLBuffer,
                                   delta: MTLBuffer,
                                   sublayer: ResidualSublayer,
                                   layer: Int,
                                   tokens: Int) throws {
        if let mhc = mhcKernels, let hPost = mhcPrefillHPost, let hRes = mhcPrefillHRes {
            try mhc.encodeExpandAndMix(
                commandBuffer: commandBuffer,
                layerOut: delta,
                residualIn: hidden,
                hPost: hPost,
                hRes: hRes,
                residualOut: hidden,
                tokens: tokens)
            return
        }
        if let hc = hyperConnection {
            let inject = sublayer == .attention
                ? try model.hcAttnInject(layer: layer)
                : try model.hcMlpInject(layer: layer)
            try hc.encodeWriteRows(commandBuffer: commandBuffer,
                                   streamsBuffer: hidden,
                                   inject: gateWeightsPublic(inject),
                                   blockOut: delta,
                                   tokens: tokens,
                                   project: prefillGateProjection)
            return
        }
        try elementwise!.encodeResidualAdd(commandBuffer: commandBuffer,
                                           hidden: hidden,
                                           delta: delta,
                                           count: tokens * cfg.hiddenSize)
    }
}

// MARK: - QSA sparse attention

extension RealForwardRunner {
    /// The indexer's weights for one full-attention layer.
    func indexerWeights(layer: Int) throws -> QSAIndexer.Weights {
        QSAIndexer.Weights(
            queryProjection: try model.indexerQProj(layer: layer),
            keyProjection: try model.indexerKProj(layer: layer),
            queryNorm: try model.indexerQNorm(layer: layer),
            keyNorm: try model.indexerKNorm(layer: layer))
    }

    /// Whether this layer needs the indexer to choose keys for this query.
    /// Below the dense-exact window every visible key is kept anyway, so the
    /// selection is skipped rather than computed and thrown away.
    func qsaSelectionNeeded(layer: Int, position: Int) -> Bool {
        guard qsaIndexer != nil, cfg.fullAttentionLayerMask[layer] == 1,
              let exactness = qsaExactness else { return false }
        return !exactness.isDenseExact(visibleKeys: position + 1)
    }

    /// Runs the residual entry and the indexer for one full-attention layer,
    /// returning the selection the attention should honour.
    ///
    /// This is synchronous, and deliberately so: turning block scores into a
    /// per-key selection reproduces an ordering (score descending, index
    /// ascending, with the cell budget able to cut a block in half) that is
    /// clear on the host and fiddly on the GPU. The sync costs one barrier on
    /// the twelve full-attention layers, against a decode step that is bound
    /// by expert I/O; doing the selection on the GPU is the optimization, and
    /// it should be made against this as the reference.
    /// Decode key selection on the GPU (qsa_select_decode) instead of a
    /// CPU sort behind a command-buffer round trip per full-attention layer.
    /// On per model in the profile table (Qwen4 since 2026-12-05, after
    /// =verify matched on a 9k-token prompt): TINYTITAN_QSA_GPU_SELECT=1 or 0
    /// overrides it, =verify runs both and reports any mask difference.
    var qsaGPUSelectEnabled: Bool { profile.qsaGPUSelect }
    static let qsaSelectVerifyFlag = ProcessInfo.processInfo.environment["TINYTITAN_QSA_GPU_SELECT"] == "verify"
    var qsaSelectVerify: Bool { Self.qsaSelectVerifyFlag }

    func encodeQSAEntryAndSelect(passthrough: inout MTLCommandBuffer,
                                 hidden: MTLBuffer,
                                 norm: TensorView,
                                 out: MTLBuffer,
                                 layer: Int,
                                 position: Int,
                                 slot: Int = 0,
                                 eps: Float) throws -> MTLBuffer? {
        guard let indexer = qsaIndexer else { return nil }
        let ropeOffset = ropePositionOffset(slot: slot)
        let weights = try indexerWeights(layer: layer)
        let selecting = qsaSelectionNeeded(layer: layer, position: position)
        guard selecting else {
            // Inside the window nothing is selected, so there is nothing to
            // read back and no reason to break the pipeline: the entry and
            // the key append ride the layer's own command buffer.
            try encodeResidualEntryDecode(commandBuffer: passthrough,
                                          hidden: hidden, norm: norm, out: out,
                                          sublayer: .attention, layer: layer,
                                          eps: eps)
            try indexer.encodeAppendKey(commandBuffer: passthrough, hidden: out,
                                        weights: weights, layer: stateLayer(layer),
                                        position: position, ropeOffset: ropeOffset, eps: eps)
            return nil
        }
        let gpuSelect = qsaGPUSelectEnabled && indexer.canSelectOnGPU
            && activationDumpDirectory == nil
        if gpuSelect && !qsaSelectVerify {
            // Everything rides the layer's own command buffer: entry, key
            // append, scores, and the selection itself. No readback.
            try encodeResidualEntryDecode(commandBuffer: passthrough, hidden: hidden,
                                          norm: norm, out: out,
                                          sublayer: .attention, layer: layer,
                                          eps: eps)
            try indexer.encodeAppendKey(commandBuffer: passthrough, hidden: out,
                                        weights: weights, layer: stateLayer(layer),
                                        position: position, ropeOffset: ropeOffset, eps: eps)
            try rotate(&passthrough, role: "qsa.entry_append")
            try indexer.encodeScores(commandBuffer: passthrough, hidden: out,
                                     weights: weights, layer: stateLayer(layer),
                                     position: position, ropeOffset: ropeOffset, eps: eps)
            try rotate(&passthrough, role: "qsa.scores")
            let mask = try indexer.encodeSelectKeys(commandBuffer: passthrough,
                                                    visibleKeys: position + 1)
            try rotate(&passthrough, role: "qsa.select")
            return mask
        }
        guard try runSync({ cb in
            try encodeResidualEntryDecode(commandBuffer: cb, hidden: hidden,
                                          norm: norm, out: out,
                                          sublayer: .attention, layer: layer,
                                          eps: eps)
            // The key is cached at every position, in or out of the window:
            // crossing the boundary later must not find holes behind it.
            try indexer.encodeAppendKey(commandBuffer: cb, hidden: out,
                                        weights: weights, layer: stateLayer(layer),
                                        position: position, ropeOffset: ropeOffset, eps: eps)
            try indexer.encodeScores(commandBuffer: cb, hidden: out,
                                     weights: weights, layer: stateLayer(layer),
                                     position: position, ropeOffset: ropeOffset, eps: eps)
            if gpuSelect {
                _ = try indexer.encodeSelectKeys(commandBuffer: cb,
                                                 visibleKeys: position + 1)
            }
        }) != nil else {
            throw ModelError.residentBufferWrapFailed
        }
        if gpuSelect {
            // Verify mode: the GPU mask is captured, the CPU reference then
            // overwrites the buffer and decides the attention; any difference
            // is reported per (layer, position).
            let gpuMask = indexer.keepMaskBytes(count: position + 1)
            let mask = indexer.selectKeys(visibleKeys: position + 1)
            let cpuMask = indexer.keepMaskBytes(count: position + 1)
            if gpuMask != cpuMask {
                let diff = zip(gpuMask, cpuMask).enumerated().filter { $0.element.0 != $0.element.1 }
                FileHandle.standardError.write(
                    "Stowaway qsa_select_verify MISMATCH layer=\(layer) position=\(position) cells=\(diff.count) first=\(diff.prefix(4).map { $0.offset })\n".data(using: .utf8)!)
            } else if position % 64 == 0 {
                FileHandle.standardError.write(
                    "Stowaway qsa_select_verify ok layer=\(layer) position=\(position)\n".data(using: .utf8)!)
            }
            return mask
        }
        let mask = indexer.selectKeys(visibleKeys: position + 1)
        if layer == Self.qsaSnapshotLayer {
            dumpQSASnapshot(layer: layer, visibleKeys: position + 1)
        }
        return mask
    }

    /// The same snapshot from the chunked path, taken from its last row.
    func dumpQSAChunkSnapshot(selection: QSASelection,
                              lastVisible: Int, rows: Int) {
        guard let directory = activationDumpDirectory,
              let indexer = qsaIndexer, let mask = selection.mask else { return }
        let base = (rows - 1) * selection.maskStride
        let keep = mask.contents()
            .bindMemory(to: UInt8.self, capacity: base + lastVisible)
        let bytes = (0..<lastVisible).map { keep[base + $0] }
        try? Data(bytes).write(
            to: directory.appendingPathComponent("qsa_keep.bin"))
        let blocks = (lastVisible - 1) / indexer.compressRatio + 1
        let scores = indexer.debugSnapshot(
            cells: 1, blocks: indexer.scoredBlocksPerRow * rows).scores
        let row = Array(scores[(rows - 1) * indexer.scoredBlocksPerRow ..<
                               (rows - 1) * indexer.scoredBlocksPerRow + blocks])
        row.withUnsafeBufferPointer {
            try? Data(buffer: $0).write(
                to: directory.appendingPathComponent("qsa_scores.f32"))
        }
        writeQSACaches(directory: directory, indexer: indexer,
                       visibleKeys: lastVisible, blocks: blocks)
    }

    /// Writes the indexer's scores and selection for the newest query, so the
    /// decode and prefill paths can be compared as numbers.
    ///
    /// Only the first full-attention layer is snapshotted, and that is the
    /// point: later layers see inputs that have already drifted, so a
    /// disagreement there says nothing about whether the two paths select the
    /// same way. At the first one they have the same input, and any
    /// difference is the selection's own.
    func dumpQSASnapshot(layer: Int, visibleKeys: Int) {
        guard let directory = activationDumpDirectory,
              let indexer = qsaIndexer else { return }
        let blocks = (visibleKeys - 1) / indexer.compressRatio + 1
        let snapshot = indexer.debugSnapshot(cells: visibleKeys, blocks: blocks)
        try? Data(snapshot.keep).write(
            to: directory.appendingPathComponent("qsa_keep.bin"))
        snapshot.scores.withUnsafeBufferPointer {
            try? Data(buffer: $0).write(
                to: directory.appendingPathComponent("qsa_scores.f32"))
        }
        writeQSACaches(directory: directory, indexer: indexer,
                       visibleKeys: visibleKeys, blocks: blocks)
    }

    private func writeQSACaches(directory: URL, indexer: QSAIndexer,
                                visibleKeys: Int, blocks: Int) {
        if let pooled = indexer.debugPooled(layer: Self.qsaSnapshotLayer,
                                            blocks: blocks) {
            pooled.withUnsafeBufferPointer {
                try? Data(buffer: $0).write(
                    to: directory.appendingPathComponent("qsa_pooled.f32"))
            }
        }
        if let raw = indexer.debugRawKeys(layer: Self.qsaSnapshotLayer,
                                          count: visibleKeys) {
            raw.withUnsafeBufferPointer {
                try? Data(buffer: $0).write(
                    to: directory.appendingPathComponent("qsa_raw.f32"))
            }
        }
    }
}

/// Fills the indexer's caches for a prefill chunk, so decode can cross the
/// dense-exact boundary later without finding holes behind it.
extension RealForwardRunner {
    /// One indexer projection over a prefill chunk's contiguous rows.
    ///
    /// A promoted (bf16) projection has no scales or biases, and the
    /// quantized QMM cannot read one: it would take the first k bytes of each
    /// 2k-byte bf16 row as 8-bit codes and multiply by scales read from
    /// offset 0. `prepare_qwen38.py` promotes index_q_proj and index_k_proj
    /// exactly that way for an 8-bit build, and decode already branches on
    /// dtype. bf16 rows take one batched dispatch, bit-identical per token to
    /// the per-row GEMV that `TINYTITAN_BF16_PREFILL_ROWS=1` restores.
    func encodeIndexerProjection(commandBuffer: MTLCommandBuffer, view: TensorView,
                                 x: MTLBuffer, y: MTLBuffer, yOffset: Int = 0,
                                 rows: Int, columns: Int, count: Int) throws {
        if view.dtype == 1, !Self.bf16PrefillPerRow {
            try bf16Projection.encodeTokens(
                commandBuffer: commandBuffer,
                weights: view.buffer, weightsOffset: Int(view.offset),
                x: x, y: y, yOffset: yOffset,
                m: UInt32(rows), n: UInt32(columns), tokenCount: count)
        } else if view.dtype == 1 {
            let half = MemoryLayout<Float16>.stride
            for row in 0..<count {
                try bf16Projection.encode(
                    commandBuffer: commandBuffer,
                    weights: view.buffer, weightsOffset: Int(view.offset),
                    x: x, xOffset: row * columns * half,
                    y: y, yOffset: yOffset + row * rows * half,
                    m: UInt32(rows), n: UInt32(columns))
            }
        } else {
            try prefillQMM.encode(commandBuffer: commandBuffer,
                                  weights: view.buffer, weightsOffset: Int(view.offset),
                                  scales: view.buffer, scalesOffset: Int(view.scaleOffset),
                                  biases: view.buffer, biasesOffset: Int(view.biasOffset),
                                  x: x, y: y, yOffset: yOffset,
                                  t: count, n: rows, k: columns)
        }
    }

    /// `TINYTITAN_QSA_PREFILL_SELECT`: `gpu` (the default) selects a prefill
    /// chunk's keys on the GPU in the chunk's command buffer; `cpu` waits for
    /// the scores and selects on the host, as before; `verify` does both and
    /// logs whether every row agrees. The selection is the same either way.
    static let qsaPrefillSelectMode =
        ProcessInfo.processInfo.environment["TINYTITAN_QSA_PREFILL_SELECT"] ?? "gpu"

    /// `hostReadsSelection`: the caller reads the selection on the CPU (the
    /// ANE path), so it is made there.
    func encodeQSAPrefill(cb: inout MTLCommandBuffer,
                          blockInput: MTLBuffer,
                          layer: Int, startPosition: Int, tokens: Int,
                          slot: Int = 0,
                          hostReadsSelection: Bool = false,
                          eps: Float) throws -> QSASelection? {
        guard let indexer = qsaIndexer,
              cfg.fullAttentionLayerMask[layer] == 1 else { return nil }
        let commandBuffer = cb
        let weights = try indexerWeights(layer: layer)
        let destination = try indexer.rawKeyDestination(
            layer: stateLayer(layer), startPosition: startPosition, tokens: tokens)
        let key = weights.keyProjection
        // Promoted (bf16) or quantized: `encodeIndexerProjection` says why
        // the two cannot share the QMM.
        try encodeIndexerProjection(commandBuffer: commandBuffer, view: key,
                                    x: blockInput, y: destination.buffer,
                                    yOffset: destination.offset,
                                    rows: indexer.headDim, columns: Int(key.shape.1),
                                    count: tokens)
        let ropePositions = qsaRopePositions(slot: slot)
        try indexer.encodePoolPrefill(commandBuffer: commandBuffer,
                                      weights: weights, layer: stateLayer(layer),
                                      startPosition: startPosition,
                                      tokens: tokens, eps: eps, rope: ropePositions)

        // Nothing to choose while the chunk's longest query still sees
        // everything, so no scoring pass and no barrier.
        guard let exactness = qsaExactness,
              !exactness.isDenseExact(visibleKeys: startPosition + tokens)
        else { return nil }

        // The host path is kept for the activation dump (it reads the mask),
        // the mask-scanning kernel (TINYTITAN_QSA_COMPACT=0), a host reader
        // and the A/B switch.
        let mode = Self.qsaPrefillSelectMode
        if mode != "cpu", indexer.canSelectPrefillOnGPU, !hostReadsSelection,
           activationDumpDirectory == nil, PrefillAttention.compactionAllowed {
            try indexer.encodeQueriesPrefill(
                commandBuffer: commandBuffer, blockInput: blockInput,
                weights: weights, startPosition: startPosition, tokens: tokens,
                eps: eps, rope: ropePositions,
                project: { cb, view, x, y, rows, columns, count in
                    try self.encodeIndexerProjection(commandBuffer: cb, view: view, x: x, y: y,
                                                     rows: rows, columns: columns, count: count)
                })
            let selection = try indexer.encodeSelectKeysPrefill(
                commandBuffer: commandBuffer, layer: stateLayer(layer),
                startPosition: startPosition, tokens: tokens)
            if mode == "verify", selection != nil {
                try verifyQSAPrefillSelection(cb: &cb, indexer: indexer, weights: weights,
                                              blockInput: blockInput, layer: layer,
                                              startPosition: startPosition, tokens: tokens,
                                              rope: ropePositions, eps: eps)
            }
            return selection
        }

        try indexer.encodeScoresPrefill(
            commandBuffer: commandBuffer, blockInput: blockInput,
            weights: weights, layer: stateLayer(layer),
            startPosition: startPosition, tokens: tokens, eps: eps,
            rope: ropePositions,
            project: { cb, view, x, y, rows, columns, count in
                // Same promoted-projection branch as the key path above.
                try self.encodeIndexerProjection(commandBuffer: cb, view: view, x: x, y: y,
                                                 rows: rows, columns: columns, count: count)
            })
        // The selection is a host computation over the scores, so the chunk's
        // command buffer has to land first. The same barrier the routed MoE
        // already takes for its route readback, one layer earlier.
        commandBuffer.commit()
        try waitForCompletion(commandBuffer)
        recordKernelGPU(role: "prefill_qsa_index", commandBuffer)
        guard let next = ctx.queue.makeCommandBuffer() else {
            throw ModelError.residentBufferWrapFailed
        }
        cb = next
        let selection = indexer.selectKeysPrefill(startPosition: startPosition,
                                                  tokens: tokens,
                                                  layer: layer)
        // The chunk's last row is the one a sequential run's final decode
        // step also produces, so it is the comparable one.
        if activationDumpDirectory != nil, layer == Self.qsaSnapshotLayer,
           let selection {
            dumpQSAChunkSnapshot(selection: selection,
                                 lastVisible: startPosition + tokens,
                                 rows: tokens)
        }
        return selection
    }

    /// The verify mode: lands the GPU selection, recomputes it on the host
    /// and logs whether every row agrees. The host result is what the
    /// attention then reads (it is the same when the check passes).
    private func verifyQSAPrefillSelection(cb: inout MTLCommandBuffer, indexer: QSAIndexer,
                                           weights: QSAIndexer.Weights,
                                           blockInput: MTLBuffer, layer: Int,
                                           startPosition: Int, tokens: Int,
                                           rope: QSAIndexer.RopePositions,
                                           eps: Float) throws {
        cb.commit()
        try waitForCompletion(cb)
        let gpu = indexer.compactedSelection(rows: tokens)
        guard let scoring = ctx.queue.makeCommandBuffer() else {
            throw ModelError.residentBufferWrapFailed
        }
        try indexer.encodeScoresPrefill(
            commandBuffer: scoring, blockInput: blockInput,
            weights: weights, layer: stateLayer(layer),
            startPosition: startPosition, tokens: tokens, eps: eps, rope: rope,
            project: { cb, view, x, y, rows, columns, count in
                try self.encodeIndexerProjection(commandBuffer: cb, view: view, x: x, y: y,
                                                 rows: rows, columns: columns, count: count)
            })
        scoring.commit()
        try waitForCompletion(scoring)
        _ = indexer.selectKeysPrefill(startPosition: startPosition, tokens: tokens, layer: layer)
        let host = indexer.compactedSelection(rows: tokens)
        let bad = (0..<tokens).first { gpu[$0] != host[$0] }
        FileHandle.standardError.write(Data((bad.map {
            "Stowaway qsa_prefill_select_verify MISMATCH layer=\(layer) start=\(startPosition) "
                + "row=\($0) gpu_count=\(gpu[$0].count) host_count=\(host[$0].count)\n"
        } ?? "Stowaway qsa_prefill_select_verify ok layer=\(layer) start=\(startPosition) rows=\(tokens)\n").utf8))
        guard let next = ctx.queue.makeCommandBuffer() else {
            throw ModelError.residentBufferWrapFailed
        }
        cb = next
    }
}

// MARK: - PLE n-gram block

extension RealForwardRunner {
    /// Reads this token's n-gram rows off storage into the block's input.
    ///
    /// A no-op for families without PLE. The gather is 16 rows of 320 bytes —
    /// 5 KiB — which is three orders of magnitude under one token's routed
    /// expert traffic, so it is done inline rather than scheduled.
    func gatherPLERows(token: Int32) throws {
        guard let ple = pleBlock, let hash = pleHash, let table = ngramTable
        else { return }
        pleContext.insert(token, at: 0)
        if pleContext.count > hash.ngramSize {
            pleContext.removeLast(pleContext.count - hash.ngramSize)
        }
        let rows = hash.rows(context: pleContext)
        try table.gather(rows: rows, into: ple.embedding.contents())
    }

    /// `TINYTITAN_BF16_PREFILL_ROWS=1` encodes the bf16 indexer and n-gram
    /// projections of a prefill chunk one row at a time, as before, for an
    /// A/B: on Qwen4's GGUF install `index_k_proj`, `index_q_proj` and
    /// `ple.key_proj` are bf16, one dispatch per prompt token each. The
    /// batched kernel's per-token arithmetic is the single-row kernel's.
    static let bf16PrefillPerRow =
        ProcessInfo.processInfo.environment["TINYTITAN_BF16_PREFILL_ROWS"] == "1"

    /// `TINYTITAN_PLE_PREFILL_GATHER=per-token` gathers a prefill chunk one
    /// token at a time, as before; `=sync` batched but before the layers;
    /// unset, batched and overlapping the layers ahead of the n-gram layer.
    /// The bytes are the same every way.
    static let plePrefillGatherMode =
        ProcessInfo.processInfo.environment["TINYTITAN_PLE_PREFILL_GATHER"] ?? "async"
    static var plePrefillGatherBatched: Bool { plePrefillGatherMode != "per-token" }
    static var plePrefillGatherAsync: Bool { plePrefillGatherMode == "async" }

    /// `TINYTITAN_PLE_GATHER=inline` keeps the decode gather on the decode
    /// thread, as before; the rows and their bytes are the same either way.
    static let pleGatherAsync =
        ProcessInfo.processInfo.environment["TINYTITAN_PLE_GATHER"] != "inline"

    /// Starts this token's n-gram gather on `pleGatherQueue` and returns at
    /// once. The rows depend only on token ids, so they are known before any
    /// layer runs, and nothing reads them until the n-gram layer (layer 2 on
    /// Qwen4): the reads (~0.5 ms of SSD latency a token, done inline) then
    /// overlap layers 0 and 1. `finishPLEGather` waits for them before that
    /// layer's block is encoded, so the GPU never sees a half-written row.
    func beginPLEGather(token: Int32) throws {
        guard let ple = pleBlock, let hash = pleHash, let table = ngramTable
        else { return }
        // A gather left by a failed step must land before this one starts
        // writing the same buffer; its error belonged to that step.
        _ = try? finishPLEGather()
        pleContext.insert(token, at: 0)
        if pleContext.count > hash.ngramSize {
            pleContext.removeLast(pleContext.count - hash.ngramSize)
        }
        let rows = hash.rows(context: pleContext)
        // The block's input buffer outlives the gather: the runner owns it
        // and waits on the ticket before reusing or reading it.
        nonisolated(unsafe) let destination = ple.embedding.contents()
        startPLEGather { try table.gather(rows: rows, into: destination) }
    }

    /// Waits for the gather `beginPLEGather` (or a prefill chunk's) started,
    /// if any, and rethrows its failure. Returns how long it waited, for the
    /// caller's counter.
    @discardableResult
    func finishPLEGather() throws -> UInt64 {
        guard let ticket = pendingPLEGather else { return 0 }
        pendingPLEGather = nil
        let t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        try ticket.wait()
        return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0
    }

    /// Runs `body` on `pleGatherQueue` behind a ticket `finishPLEGather`
    /// waits on.
    func startPLEGather(_ body: @escaping @Sendable () throws -> Void) {
        let ticket = PLEGatherTicket()
        pleGatherQueue.async {
            do {
                try body()
                ticket.finish(nil)
            } catch {
                ticket.finish(error)
            }
        }
        pendingPLEGather = ticket
    }

    /// Rewinds the n-gram block's carried state after a speculative pass whose
    /// rows were not all accepted.
    func rewindPLE(acceptedRows: Int, passRows: Int) {
        guard pleBlock != nil, acceptedRows < passRows else { return }
        pleBlock?.rewindWindow(acceptedRows: acceptedRows, passRows: passRows)
        // The hashed context must drop the same rows, or every later token's
        // n-gram ids are computed one position out.
        let discard = min(passRows - acceptedRows, pleContext.count)
        pleContext.removeFirst(discard)
    }

    /// Clears the state that spans a completion: the convolution history and
    /// the token context it hashes. Leaving either in place would let one
    /// prompt's trailing n-grams open the next one.
    func resetPLEState() {
        _ = try? finishPLEGather()
        pleContext.removeAll(keepingCapacity: true)
        pleBlock?.resetState()
    }

    /// Encodes the n-gram block on the layers that carry one.
    func encodePLEDecode(commandBuffer: MTLCommandBuffer,
                         layer: Int, position: Int, eps: Float,
                         streams: MTLBuffer? = nil) throws {
        let hidden = streams ?? self.hidden
        guard let ple = pleBlock,
              cfg.ple.layerIndices.contains(layer) else { return }
        totalGatherNanos &+= try finishPLEGather()
        if activationDumpActive(position: position) {
            dumpActivation("L\(layer)_ple_pre", hidden, count: residualWidth, position: position)
        }
        let weights = PLEBlock.Weights(
            keyProj: projection(try model.pleKeyProj(layer: layer)),
            valueProj: projection(try model.pleValueProj(layer: layer)),
            normKey: vector(try model.pleNormKey(layer: layer)),
            normQuery: vector(try model.pleNormQuery(layer: layer)),
            normConv: vector(try model.pleNormConv(layer: layer)),
            conv1d: vector(try model.pleConv(layer: layer)))
        try ple.encodeDecode(commandBuffer: commandBuffer,
                             streamsBuffer: hidden,
                             weights: weights, eps: eps)
    }

    /// Gathers a whole prefill chunk's n-gram rows.
    ///
    /// Unlike decode, the context for row `i` is the chunk's own tokens plus
    /// whatever preceded the chunk, so this walks the chunk in order and
    /// leaves `pleContext` positioned for the next one.
    func gatherPLERowsPrefill(tokens: ArraySlice<Int32>) throws {
        guard let ple = pleBlock, let hash = pleHash, let table = ngramTable
        else { return }
        // The gathered (fp16) width, not the table's on-disk row: an IQ4_NL
        // row is 72 bytes on disk and 256 once decoded.
        let rowBytes = hash.headCount * table.gatheredRowBytes
        if Self.plePrefillGatherBatched {
            // Every row of the chunk first (the context walk is the same),
            // then one gather: the rows land where the loop below puts them.
            var rows: [UInt32] = []
            rows.reserveCapacity(tokens.count * hash.headCount)
            for token in tokens {
                pleContext.insert(token, at: 0)
                if pleContext.count > hash.ngramSize {
                    pleContext.removeLast(pleContext.count - hash.ngramSize)
                }
                rows.append(contentsOf: hash.rows(context: pleContext))
            }
            if Self.plePrefillGatherAsync, activationDumpDirectory == nil {
                // Nothing reads the rows before the n-gram layer (layer 2 on
                // Qwen4), so the reads overlap layers 0 and 1 the way the
                // decode gather does; `encodePLEPrefill` waits for them.
                _ = try? finishPLEGather()
                nonisolated(unsafe) let destination = ple.embedding.contents()
                let chunkRows = rows
                startPLEGather { try table.gatherMany(rows: chunkRows, into: destination) }
                return
            }
            try table.gatherMany(rows: rows, into: ple.embedding.contents())
            return
        }
        for (index, token) in tokens.enumerated() {
            pleContext.insert(token, at: 0)
            if pleContext.count > hash.ngramSize {
                pleContext.removeLast(pleContext.count - hash.ngramSize)
            }
            try table.gather(rows: hash.rows(context: pleContext),
                             into: ple.embedding.contents()
                                .advanced(by: index * rowBytes))
        }
    }

    /// Encodes the n-gram block over a whole prefill chunk.
    func encodePLEPrefill(commandBuffer: MTLCommandBuffer,
                          hidden: MTLBuffer,
                          layer: Int, tokens: Int, eps: Float) throws {
        guard let ple = pleBlock,
              cfg.ple.layerIndices.contains(layer) else { return }
        plePrefillWaitNanos &+= try finishPLEGather()
        let weights = PLEBlock.Weights(
            keyProj: projection(try model.pleKeyProj(layer: layer)),
            valueProj: projection(try model.pleValueProj(layer: layer)),
            normKey: vector(try model.pleNormKey(layer: layer)),
            normQuery: vector(try model.pleNormQuery(layer: layer)),
            normConv: vector(try model.pleNormConv(layer: layer)),
            conv1d: vector(try model.pleConv(layer: layer)))
        try ple.encodeRows(commandBuffer: commandBuffer,
                           streamsBuffer: hidden, weights: weights,
                           tokens: tokens, eps: eps) {
            [self] cb, proj, x, y, rows, columns, count in
            // Same reason as the hyper-connection gate: a promoted projection
            // has no scales or biases for the batched QMM to read.
            if proj.isBF16, !Self.bf16PrefillPerRow {
                try bf16Projection.encodeTokens(
                    commandBuffer: cb,
                    weights: proj.weights, weightsOffset: proj.weightsOffset,
                    x: x, y: y, m: UInt32(rows), n: UInt32(columns), tokenCount: count)
                return
            }
            if proj.isBF16 {
                let halfBytes = MemoryLayout<Float16>.stride
                for row in 0..<count {
                    try bf16Projection.encode(
                        commandBuffer: cb,
                        weights: proj.weights,
                        weightsOffset: proj.weightsOffset,
                        x: x, xOffset: row * columns * halfBytes,
                        y: y, yOffset: row * rows * halfBytes,
                        m: UInt32(rows), n: UInt32(columns))
                }
                return
            }
            try encodeGatePrefillGEMM(commandBuffer: cb,
                                      weights: proj.weights,
                                      weightsOffset: proj.weightsOffset,
                                      scales: proj.scales,
                                      scalesOffset: proj.scalesOffset,
                                      biases: proj.biases,
                                      biasesOffset: proj.biasesOffset,
                                      x: x, y: y,
                                      t: count, n: rows, k: columns)
        }
    }

    private func projection(_ view: TensorView) -> PLEBlock.Projection {
        PLEBlock.Projection(weights: view.buffer,
                            weightsOffset: Int(view.offset),
                            scales: view.buffer,
                            scalesOffset: Int(view.scaleOffset),
                            biases: view.buffer,
                            biasesOffset: Int(view.biasOffset),
                            isBF16: view.dtype == 1)
    }

    private func vector(_ view: TensorView) -> PLEBlock.Vector {
        PLEBlock.Vector(buffer: view.buffer, offset: Int(view.offset))
    }
}

extension RealForwardRunner {
    /// The shared expert's scalar gate, whichever way it is stored.
    ///
    /// The gate is one row of D and its error does not average over anything,
    /// which is why the 8-bit build promotes it to the checkpoint's bf16. The
    /// dtype travels on the tensor, not the slot, so the choice is made here
    /// rather than when the kernels are built.
    func encodeScalarGate(commandBuffer: MTLCommandBuffer,
                          view: TensorView,
                          x: MTLBuffer, xOffset: Int = 0,
                          y: MTLBuffer, yOffset: Int = 0,
                          n: UInt32) throws {
        if view.dtype == 1 {
            try bf16ScalarGate!.encode(commandBuffer: commandBuffer,
                                       weights: view.buffer,
                                       weightsOffset: Int(view.offset),
                                       x: x, xOffset: xOffset,
                                       y: y, yOffset: yOffset,
                                       m: 1, n: n)
        } else {
            try int8ScalarGate!.encode(commandBuffer: commandBuffer,
                                       weights: view.buffer,
                                       weightsOffset: Int(view.offset),
                                       scales: view.buffer,
                                       scalesOffset: Int(view.scaleOffset),
                                       biases: view.buffer,
                                       biasesOffset: Int(view.biasOffset),
                                       x: x, xOffset: xOffset,
                                       y: y, yOffset: yOffset,
                                       m: 1, n: n)
        }
    }

    /// `y[r] *= sigmoid(gate . x[r])` for `rows` contiguous rows of width `n`
    /// in one dispatch; bit-identical to `encodeScalarGate` plus
    /// `encodeSigmoidScalarMul` per row. TINYTITAN_BATCHED_SCALAR_GATE=0 keeps
    /// the per-row form.
    func encodeScalarGateRows(commandBuffer: MTLCommandBuffer,
                              view: TensorView,
                              x: MTLBuffer,
                              y: MTLBuffer,
                              gateScratch: MTLBuffer,
                              rows: Int,
                              n: Int) throws {
        let halfBytes = MemoryLayout<Float16>.stride
        if ProcessInfo.processInfo.environment["TINYTITAN_BATCHED_SCALAR_GATE"] == "0" {
            for row in 0..<rows {
                try encodeScalarGate(commandBuffer: commandBuffer, view: view,
                                     x: x, xOffset: row * n * halfBytes,
                                     y: gateScratch, yOffset: row * halfBytes,
                                     n: UInt32(n))
            }
            for row in 0..<rows {
                try elementwise!.encodeSigmoidScalarMul(
                    commandBuffer: commandBuffer,
                    y: y, yOffset: row * n * halfBytes,
                    gate: gateScratch, gateOffset: row * halfBytes,
                    count: n)
            }
            return
        }
        precondition(n % Quantization.groupSize == 0,
                     "N must be a multiple of \(Quantization.groupSize)")
        let pso = try ctx.pipeline("shared_scalar_gate_rows")
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        enc.setComputePipelineState(pso)
        let isInt8 = view.dtype != 1
        enc.setBuffer(view.buffer, offset: Int(view.offset), index: 0)
        enc.setBuffer(view.buffer, offset: isInt8 ? Int(view.scaleOffset) : 0, index: 1)
        enc.setBuffer(view.buffer, offset: isInt8 ? Int(view.biasOffset) : 0, index: 2)
        enc.setBuffer(x, offset: 0, index: 3)
        enc.setBuffer(y, offset: 0, index: 4)
        var rowCount = UInt32(rows)
        var width = UInt32(n)
        var int8Flag: UInt32 = isInt8 ? 1 : 0
        enc.setBytes(&rowCount, length: 4, index: 5)
        enc.setBytes(&width, length: 4, index: 6)
        enc.setBytes(&int8Flag, length: 4, index: 7)
        enc.dispatchThreadgroups(MTLSize(width: (rows + 7) / 8, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.endEncoding()
    }
}
