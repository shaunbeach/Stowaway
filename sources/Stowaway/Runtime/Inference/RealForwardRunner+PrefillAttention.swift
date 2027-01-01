import Foundation
import Metal
/// Chunked-prefill attention encoding, split out of `RealForwardRunner+Prefill.swift`.
///
/// The Gated-DeltaNet branch and the full-attention branch of one chunk, each a
/// single ordered pipeline over shared scratch. Pure code motion: the encoder
/// bodies are unchanged, moved so the chunk executor and the KV/head stages each
/// have their own file.

extension RealForwardRunner {
    /// Gated-DeltaNet (linear attention) branch of one chunked-prefill layer.
    ///
    /// lint:allow-long one layer's linear-attention pipeline is a single
    /// ordered sequence -- in-projection, causal conv, QK norm, delta step,
    /// gated norm, out-projection -- sharing scratch buffers at every step.
    /// Splitting it would thread a dozen buffers through sub-functions to make
    /// a line count smaller while making the data flow harder to follow.
    func encodeLinearAttentionPrefill(
        cb: MTLCommandBuffer, layer L: Int,
        views: LayerPrefillQKVViews, scratch: PrefillChunkScratchBuffers,
        tokenCount t: Int, hiddenSize D: Int,
        snapshotGDNAfterFirstToken: Bool, useTwoRowProjection: Bool,
        slot: Int = 0
    ) throws {
        // Gated-DeltaNet linear attention over the chunk: batched
        // projections, causal conv (+ tail carry), delta-rule
        // recurrence, gated norm, out_proj. No KV writes, no
        // attention, no blit.
        guard let gdn, let gdnState else {
            throw ModelError.internalInconsistency(
                detail: "linear-attention layer \(L) without GDN kernels (arch mask misconfiguration)")
        }
        // `LayerPrefillQKVViews` fills the linear_attn slots exactly
        // when `layerIsLinear(L)`, so these are provably non-nil; the
        // guard turns a future arch/view regression into a thrown
        // error instead of a force-unwrap trap.
        guard let linQKV = views.linQKV,
              let linZ = views.linZ,
              let linA = views.linA,
              let linB = views.linB,
              let linConv = views.linConv,
              let linALog = views.linALog,
              let linDtBias = views.linDtBias,
              let linNorm = views.linNorm,
              let linOut = views.linOut else {
            throw ModelError.internalInconsistency(
                detail: "linear-attention layer \(L) is missing a required linear_attn tensor view")
        }
        let la = cfg.linearAttention
        try encodeAffineProjection(commandBuffer: cb,
                             family: .q,
                             weightBits: model.gdnProjectionWeightBits,
                             weights: linQKV,
                             x: scratch.normed,
                             y: scratch.q,
                             rows: la.qkvDim,
                             columns: D,
                             tokenCount: t,
                             xStrideElements: D,
                             yStrideElements: la.qkvDim,
                             useTwoRowProjection: useTwoRowProjection)
        try encodeAffineProjection(commandBuffer: cb,
                             family: .kv,
                             weightBits: model.gdnProjectionWeightBits,
                             weights: linZ,
                             x: scratch.normed,
                             y: scratch.gdnZ,
                             rows: la.valueDim,
                             columns: D,
                             tokenCount: t,
                             xStrideElements: D,
                             yStrideElements: la.valueDim,
                             useTwoRowProjection: useTwoRowProjection)
        try encodeAffineProjection(commandBuffer: cb,
                             family: .kv,
                             weightBits: model.gdnProjectionWeightBits,
                             weights: linA,
                             x: scratch.normed,
                             y: scratch.gdnA,
                             rows: la.numVHeads,
                             columns: D,
                             tokenCount: t,
                             xStrideElements: D,
                             yStrideElements: la.numVHeads,
                             useTwoRowProjection: useTwoRowProjection)
        try encodeAffineProjection(commandBuffer: cb,
                             family: .kv,
                             weightBits: model.gdnProjectionWeightBits,
                             weights: linB,
                             x: scratch.normed,
                             y: scratch.gdnB,
                             rows: la.numVHeads,
                             columns: D,
                             tokenCount: t,
                             xStrideElements: D,
                             yStrideElements: la.numVHeads,
                             useTwoRowProjection: useTwoRowProjection)
        let convW = linConv
        let tail = gdnState.convTailSlot(layer: stateLayer(L), slot: slot)
        try gdn.encodeConvPrefill(commandBuffer: cb,
                              tail: tail.buffer, tailOffset: tail.offset,
                              qkvRows: scratch.q,
                              convWeight: convW.buffer,
                              convWeightOffset: Int(convW.offset),
                              out: scratch.gdnConvOut,
                              rows: t)
        if snapshotGDNAfterFirstToken {
            try gdn.encodeConvTailCheckpoint(
                commandBuffer: cb,
                tail: tail.buffer, tailOffset: tail.offset,
                qkvRows: scratch.q,
                checkpoint: gdnState.speculativeConvTailBuffer(layer: stateLayer(L)))
        }
        try gdn.encodeConvTailUpdate(commandBuffer: cb,
                                 tail: tail.buffer, tailOffset: tail.offset,
                                 qkvRows: scratch.q,
                                 rows: t)
        try gdn.encodeQKNorm(commandBuffer: cb,
                         convOut: scratch.gdnConvOut,
                         rows: t)
        let aLog = linALog
        let dtBias = linDtBias
        let state = gdnState.stateSlot(layer: stateLayer(L), slot: slot)
        try gdn.encodeDeltaStepPrefill(commandBuffer: cb,
                                   convOut: scratch.gdnConvOut,
                                   aProj: scratch.gdnA,
                                   bProj: scratch.gdnB,
                                   aLog: aLog.buffer,
                                   aLogOffset: Int(aLog.offset),
                                   dtBias: dtBias.buffer,
                                   dtBiasOffset: Int(dtBias.offset),
                                   state: state.buffer, stateOffset: state.offset,
                                   checkpointState: snapshotGDNAfterFirstToken
                                    ? gdnState.speculativeStateBuffer(layer: stateLayer(L)) : nil,
                                   y: scratch.gdnY,
                                   rows: t)
        let gatedNormW = linNorm
        try gdn.encodeGatedNorm(commandBuffer: cb,
                            y: scratch.gdnY,
                            z: scratch.gdnZ,
                            weight: gatedNormW.buffer,
                            weightOffset: Int(gatedNormW.offset),
                            out: scratch.attentionOutput,
                            rows: t)
        try encodeAffineProjection(commandBuffer: cb,
                             family: .o,
                             weightBits: model.gdnProjectionWeightBits,
                             weights: linOut,
                             x: scratch.attentionOutput,
                             y: scratch.h1,
                             rows: D,
                             columns: la.valueDim,
                             tokenCount: t,
                             xStrideElements: la.valueDim,
                             yStrideElements: D,
                             useTwoRowProjection: useTwoRowProjection)
    }

    /// Softmax-attention branch of one chunked-prefill layer.
    ///
    /// lint:allow-long same shape as the linear branch: QKV projection, RoPE,
    /// KV-cache write and attention are one ordered pipeline over shared
    /// scratch, and the intermediate buffers have no meaning outside it.
    func encodeFullAttentionPrefill(
        cb: MTLCommandBuffer, layer L: Int,
        views: LayerPrefillQKVViews, scratch: PrefillChunkScratchBuffers,
        tokenCount t: Int, hiddenSize D: Int, startPosition: Int,
        isFull: Bool, headDim: Int, numKVHeads: Int,
        qDim: Int, kvDim: Int, rmsEps eps: Float,
        useTwoRowProjection: Bool,
        keepMask: QSASelection? = nil,
        slot: Int = 0
    ) throws {
        // The K/V rows this pass of the layer owns (its own index outside a
        // core loop).
        let S = stateLayer(L)
        let qProjRows = cfg.attnOutputGate ? 2 * qDim : qDim
        try encodeAffineProjection(commandBuffer: cb,
                             family: .q,
                             weightBits: model.qoProjectionWeightBits,
                             weights: views.q!,
                             x: scratch.normed,
                             y: scratch.q,
                             rows: qProjRows,
                             columns: D,
                             tokenCount: t,
                             xStrideElements: D,
                             yStrideElements: qProjRows,
                             useTwoRowProjection: useTwoRowProjection)
        try encodeAffineProjection(commandBuffer: cb,
                             family: .kv,
                             weightBits: model.kvProjectionWeightBits,
                             weights: views.k!,
                             x: scratch.normed,
                             y: scratch.kStage,
                             rows: kvDim,
                             columns: D,
                             tokenCount: t,
                             xStrideElements: D,
                             yStrideElements: kvDim,
                             useTwoRowProjection: useTwoRowProjection)
        if isFull && cfg.attentionKEqV {
            // Full layers with K == V reuse k_proj: copy kStage -> vStage
            // rather than running the identical k_proj matmul twice.
            let copyBytes = t * kvDim * MemoryLayout<Float16>.stride
            guard let blit = cb.makeBlitCommandEncoder() else {
                throw ModelError.residentBufferWrapFailed
            }
            blit.copy(from: scratch.kStage, sourceOffset: 0,
                      to: scratch.vStage, destinationOffset: 0,
                      size: copyBytes)
            blit.endEncoding()
        } else {
            try encodeAffineProjection(commandBuffer: cb,
                                 family: .kv,
                                 weightBits: model.kvProjectionWeightBits,
                                 weights: views.v!,
                                 x: scratch.normed,
                                 y: scratch.vStage,
                                 rows: kvDim,
                                 columns: D,
                                 tokenCount: t,
                                 xStrideElements: D,
                                 yStrideElements: kvDim,
                                 useTwoRowProjection: useTwoRowProjection)
        }
        if activationDumpActive(position: startPosition) {
            dumpActivationDeferred("L\(L)_in", scratch.normed,
                                   count: t * D, position: startPosition)
            dumpActivationDeferred("L\(L)_qpacked", scratch.q,
                                   count: t * qProjRows, position: startPosition)
            dumpActivationDeferred("L\(L)_kraw", scratch.kStage,
                                   count: t * kvDim, position: startPosition)
            dumpActivationDeferred("L\(L)_vraw", scratch.vStage,
                                   count: t * kvDim, position: startPosition)
        }

        // The attention input Q: the packed q_proj output is split
        // into per-head query/gate halves for gated architectures.
        let attnQ: MTLBuffer
        if cfg.attnOutputGate {
            try elementwise!.encodeSplitQGate(commandBuffer: cb,
                                          packed: scratch.q,
                                          q: scratch.attnQ,
                                          gate: scratch.attnGate,
                                          heads: cfg.numHeads,
                                          dim: headDim,
                                          rows: t)
            attnQ = scratch.attnQ
        } else {
            attnQ = scratch.q
        }

        if cfg.ropeNeoxSubdim {
            let rotaryDim = UInt32(Double(headDim) * cfg.partialRotaryFactor)
            try prefillQKVEpilogue.encodeNeoxSubdimNoVNorm(
                commandBuffer: cb,
                q: attnQ,
                k: scratch.kStage,
                qWeight: views.qNorm!.buffer,
                qWeightOffset: Int(views.qNorm!.offset),
                kWeight: views.kNorm!.buffer,
                kWeightOffset: Int(views.kNorm!.offset),
                startPosition: UInt32(ropePosition(startPosition, slot: slot)),
                queryCount: UInt32(t),
                headDim: UInt32(headDim),
                numQHeads: UInt32(cfg.numHeads),
                numKVHeads: UInt32(numKVHeads),
                qTokenStrideElements: UInt32(qDim),
                kvTokenStrideElements: UInt32(kvDim),
                theta: Float(cfg.fullRopeTheta),
                rotaryDim: rotaryDim,
                eps: eps,
                mrope: prefillMRoPEChunk)
        } else {
            let rotatedPairs = cfg.family == .inkling2 ? 0 : (isFull
                ? UInt32(Double(cfg.fullHeadDim) * cfg.partialRotaryFactor / 2.0)
                : UInt32(headDim / 2))
            try prefillQKVEpilogue.encode(commandBuffer: cb,
                                       q: attnQ,
                                       k: scratch.kStage,
                                       v: scratch.vStage,
                                       qWeight: views.qNorm!.buffer,
                                       qWeightOffset: Int(views.qNorm!.offset),
                                       kWeight: views.kNorm!.buffer,
                                       kWeightOffset: Int(views.kNorm!.offset),
                                       startPosition: UInt32(ropePosition(startPosition, slot: slot)),
                                       queryCount: UInt32(t),
                                       headDim: UInt32(headDim),
                                       numQHeads: UInt32(cfg.numHeads),
                                       numKVHeads: UInt32(numKVHeads),
                                       qTokenStrideElements: UInt32(qDim),
                                       kvTokenStrideElements: UInt32(kvDim),
                                       theta: isFull ? Float(cfg.fullRopeTheta) : Float(cfg.ropeTheta),
                                       rotatedPairs: rotatedPairs,
                                       eps: eps,
                                       normalizeV: !Self.attentionLeavesVUnnormalized(cfg))
        }

        // Compact rings: a sliding layer keeps only its window between chunks,
        // so the chunk is written to and read against the shared
        // prompt-reading ring, with the window staged in before and the new
        // window copied back after attention. The kernels see the rows where
        // the layer's own ring used to hold them.
        let compactRing = kv.map { $0.usesCompactRings && $0.layerKind(S) == .swa } ?? false
        let ringWindow = kv?.layerSlidingWindowRows ?? 0
        if let kv, compactRing {
            try kv.encodeRingTransfer(commandBuffer: cb, layer: S, slot: slot,
                                      keys: max(0, startPosition - ringWindow)..<startPosition,
                                      toPrefillRing: true)
        }
        if let kv {
            let bytes = t * kvDim * MemoryLayout<Float16>.stride
            try copyPrefillKVToCache(commandBuffer: cb,
                                     kv: kv,
                                     layer: S,
                                     startPosition: startPosition,
                                     tokenCount: t,
                                     slot: slot,
                                     keySource: scratch.kStage,
                                     valueSource: scratch.vStage,
                                     bytesPerToken: bytes / t,
                                     intoPrefillRing: compactRing)
        }
        if let kv {
                let keyView: KVView
                let valueView: KVView
                if compactRing {
                    (keyView, valueView) = kv.prefillRingViews(layer: S, slot: slot,
                                                               validTokenCount: startPosition + t)
                } else {
                    keyView = kv.keyView(layer: S, slot: slot, validTokenCount: startPosition + t)
                    valueView = kv.valueView(layer: S, slot: slot,
                                             validTokenCount: startPosition + t)
                }
                let params = PrefillAttentionParams(
                    startPosition: UInt32(startPosition),
                    queryCount: UInt32(t),
                    headDim: UInt32(headDim),
                    numQHeads: UInt32(cfg.numHeads),
                    numKVHeads: UInt32(numKVHeads),
                    kvValidCount: UInt32(startPosition + t),
                    slidingWindow: isFull ? UInt32(startPosition + t) : UInt32(cfg.slidingWindow),
                    kvTokenStrideElements: UInt32(kvDim),
                    qTokenStrideElements: UInt32(qDim),
                    oTokenStrideElements: UInt32(qDim),
                    scale: Float(cfg.attentionScale),
                    kvBits: UInt32(keyView.precision.rawValue),
                    kvTokenStrideBytes: UInt32(keyView.stride),
                    kvValueBytes: UInt32(keyView.valueBytes),
                    kvGroupSize: UInt32(keyView.groupSize),
                    bidirectionalBlock: isFull ? nil : prefillBidirectionalBlock.map {
                        UInt32($0.lowerBound)..<UInt32($0.upperBound)
                    },
                    vBits: UInt32(valueView.precision.rawValue),
                    vTokenStrideBytes: UInt32(valueView.stride),
                    vValueBytes: UInt32(valueView.valueBytes))
                let ringCapacity = compactRing ? kv.prefillRingCapacity : kv.ringCapacity(layer: S)
                let activeRingCapacity = ringCapacity > 0 && startPosition + t > ringCapacity
                    ? UInt32(ringCapacity)
                    : 0
                try prefillAttention.encodeCausal(commandBuffer: cb,
                                              q: attnQ,
                                              k: keyView.buffer, kOffset: keyView.offset,
                                              v: valueView.buffer, vOffset: valueView.offset,
                                              out: scratch.attentionOutput,
                                              params: params,
                                              kvRingCapacity: activeRingCapacity,
                                              keepMask: keepMask?.mask,
                                              keepStride: keepMask?.maskStride ?? 0,
                                              keepIndices: keepMask?.indices,
                                              keepIndexStride: keepMask?.indexStride ?? 0,
                                              keepCounts: keepMask?.counts,
                                              path: keepMask == nil
                                                  ? prefillAttentionPath
                                                  // Only the tiled kernel
                                                  // honours a selection.
                                                  : .causalTiled,
                                              softmaxOffset: layerSoftmaxOffsets[L])
                if compactRing {
                    // The window this chunk leaves behind goes back to the ring.
                    let end = startPosition + t
                    try kv.encodeRingTransfer(commandBuffer: cb, layer: S, slot: slot,
                                              keys: max(0, end - ringWindow)..<end,
                                              toPrefillRing: false)
                }
        } else {
            throw PrefillError.chunkedUnsupported(
                "chunked prefill attention requires a KV cache")
        }
        if cfg.attnOutputGate {
            try elementwise!.encodeSigmoidGateMul(commandBuffer: cb,
                                              out: scratch.attentionOutput,
                                              gate: scratch.attnGate,
                                              count: t * qDim)
        }
        try encodeAffineProjection(commandBuffer: cb,
                                 family: .o,
                                 weightBits: model.qoProjectionWeightBits,
                                 weights: views.o!,
                                 x: scratch.attentionOutput,
                                 y: scratch.h1,
                                 rows: D,
                                 columns: qDim,
                                 tokenCount: t,
                                 xStrideElements: qDim,
                                 yStrideElements: D,
                                 useTwoRowProjection: useTwoRowProjection)
    }
}
