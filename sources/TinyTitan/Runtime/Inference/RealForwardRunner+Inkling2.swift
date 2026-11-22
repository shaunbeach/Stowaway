import Metal
import Foundation
import TinyTitanFormat

extension RealForwardRunner {
    /// Copies bytes between two MTLBuffers asynchronously using a blit command encoder.
    private func blitCopy(commandBuffer cb: MTLCommandBuffer, from: MTLBuffer, fromOffset: Int = 0, to: MTLBuffer, toOffset: Int = 0, byteCount: Int) {
        guard let blit = cb.makeBlitCommandEncoder() else { return }
        blit.copy(from: from, sourceOffset: fromOffset, to: to, destinationOffset: toOffset, size: byteCount)
        blit.endEncoding()
    }

    /// Single layer execution for Inkling 2 Mini decode.
    ///
    /// - Parameters:
    ///   - L: Physical layer index (0..<24).
    ///   - kvLayer: KV cache slot layer index (0..<48).
    ///   - messagesBuf: Message vectors [4 * D] from previous loop pass, if pass > 0.
    ///   - position: Current token position in context.
    ///   - slot: Batch slot.
    ///   - eps: RMSNorm epsilon.
    ///   - numBlocks: Inout count of active residual blocks in `inklingBlocksBuffer`.
    ///   - pending: Inout pending routed MoE command.
    ///
    /// lint:allow-long inkling2 physical layer decode with attention, AttnRes depth routing, gating, and MoE
    private func runInkling2Layer(
        layer L: Int,
        kvLayer: Int,
        step: Int,
        nextLayer: Int?,
        nextStep: Int?,
        messagesBuf: MTLBuffer?,
        position: Int,
        slot: Int,
        eps: Float,
        numBlocks: inout UInt32,
        pending: inout PendingRoutedCommand?
    ) async throws {
        let D = UInt32(cfg.hiddenSize)
        let isFull = cfg.layerIsFull(kvLayer)
        let inNorm = try model.inputNorm(layer: L)
        let postAttn = try model.postAttnNorm(layer: L)
        let dBytes = Int(D) * MemoryLayout<Float16>.stride

        guard let attnRes = inklingAttnRes,
              let controller = inklingController,
              let inklingAttn,
              let inklingSConv,
              let inklingR,
              let inklingSinks,
              let inklingGate,
              let inklingSConvState,
              let blocksBuf = inklingBlocksBuffer,
              let mixOut = inklingMixOut,
              let qIn = inklingQIn,
              let kIn = inklingKIn,
              let vIn = inklingVIn,
              let gateIn = inklingCtrlGateIn,
              let gateOut = inklingCtrlGateOut,
              let gainOut = inklingCtrlGainOut,
              let forgetOut = inklingCtrlForgetOut,
              let elementwise,
              let kv else {
            throw ModelError.residentBufferWrapFailed
        }

        let layerStateOffset = kvLayer * 19968 * MemoryLayout<Float>.stride
        let kStateOffset = layerStateOffset
        let vStateOffset = layerStateOffset + 3 * 1024 * 4
        let attnStateOffset = layerStateOffset + 6 * 1024 * 4
        let mlpStateOffset = layerStateOffset + (6 * 1024 + 3 * 2304) * 4

        // 1. Attention + Router pipeline in a single command buffer
        guard var cb = ctx.queue.makeCommandBuffer() else {
            throw ModelError.residentBufferWrapFailed
        }

        if L == 0 {
            try rms.encodeBF16W(commandBuffer: cb, x: hidden,
                                weight: inNorm.buffer, weightOffset: Int(inNorm.offset),
                                out: normed, d: D, eps: eps)
        } else if isFull {
            let qry = try model.attnResAttnQuery(layer: L)
            try attnRes.encode(commandBuffer: cb, cur: hidden, blocks: blocksBuf,
                               queries: qry.buffer, queriesOffset: Int(qry.offset),
                               out: mixOut, numBlocks: numBlocks, numQueries: 3, d: D)
            if let msg = messagesBuf {
                let roles = [(0, "attn"), (1, "k"), (2, "v")]
                for (idx, role) in roles {
                    let off = idx * dBytes
                    let down = try model.controllerDown(layer: L, role: role)
                    let gain = try model.controllerGain(layer: L, role: role)
                    let forget = try model.controllerForget(layer: L, role: role)
                    try controller.encodePrep(commandBuffer: cb, cur: mixOut, curOffset: off,
                                              message: msg, messageOffset: off, gateIn: gateIn, d: D)
                    try controller.encodeDown(commandBuffer: cb, downWeight: down.buffer,
                                              downWeightOffset: Int(down.offset), gateIn: gateIn,
                                              gateOut: gateOut, d: D)
                    try controller.encodeGain(commandBuffer: cb, gainWeight: gain.buffer,
                                              gainWeightOffset: Int(gain.offset), gateOut: gateOut,
                                              gainRaw: gainOut, d: D)
                    try controller.encodeForget(commandBuffer: cb, forgetWeight: forget.buffer,
                                                forgetWeightOffset: Int(forget.offset), gateOut: gateOut,
                                                forgetRaw: forgetOut, d: D)
                    try controller.encodeBlend(commandBuffer: cb, cur: mixOut, curOffset: off,
                                               message: msg, messageOffset: off,
                                               gainRaw: gainOut, forgetRaw: forgetOut, d: D)
                }
            }
            let kNormW = try model.kInputNorm(layer: L)
            let vNormW = try model.vInputNorm(layer: L)
            try rms.encodeBF16W(commandBuffer: cb, x: mixOut, xOffset: 0,
                                weight: inNorm.buffer, weightOffset: Int(inNorm.offset),
                                out: qIn, d: D, eps: eps)
            try rms.encodeBF16W(commandBuffer: cb, x: mixOut, xOffset: dBytes,
                                weight: kNormW.buffer, weightOffset: Int(kNormW.offset),
                                out: kIn, d: D, eps: eps)
            try rms.encodeBF16W(commandBuffer: cb, x: mixOut, xOffset: 2 * dBytes,
                                weight: vNormW.buffer, weightOffset: Int(vNormW.offset),
                                out: vIn, d: D, eps: eps)
        } else {
            let qry = try model.attnResAttnQuery(layer: L)
            try attnRes.encode(commandBuffer: cb, cur: hidden, blocks: blocksBuf,
                               queries: qry.buffer, queriesOffset: Int(qry.offset),
                               out: mixOut, numBlocks: numBlocks, numQueries: 1, d: D)
            if let msg = messagesBuf {
                let targets = [(0, "attn", qIn), (1, "k", kIn), (2, "v", vIn)]
                for (idx, role, targetBuf) in targets {
                    let off = idx * dBytes
                    let down = try model.controllerDown(layer: L, role: role)
                    let gain = try model.controllerGain(layer: L, role: role)
                    let forget = try model.controllerForget(layer: L, role: role)
                    blitCopy(commandBuffer: cb, from: mixOut, fromOffset: 0, to: targetBuf, toOffset: 0, byteCount: dBytes)
                    try controller.encodePrep(commandBuffer: cb, cur: targetBuf, curOffset: 0,
                                              message: msg, messageOffset: off, gateIn: gateIn, d: D)
                    try controller.encodeDown(commandBuffer: cb, downWeight: down.buffer,
                                              downWeightOffset: Int(down.offset), gateIn: gateIn,
                                              gateOut: gateOut, d: D)
                    try controller.encodeGain(commandBuffer: cb, gainWeight: gain.buffer,
                                              gainWeightOffset: Int(gain.offset), gateOut: gateOut,
                                              gainRaw: gainOut, d: D)
                    try controller.encodeForget(commandBuffer: cb, forgetWeight: forget.buffer,
                                                forgetWeightOffset: Int(forget.offset), gateOut: gateOut,
                                                forgetRaw: forgetOut, d: D)
                    try controller.encodeBlend(commandBuffer: cb, cur: targetBuf, curOffset: 0,
                                               message: msg, messageOffset: off,
                                               gainRaw: gainOut, forgetRaw: forgetOut, d: D)
                    try rms.encodeBF16W(commandBuffer: cb, x: targetBuf,
                                        weight: inNorm.buffer, weightOffset: Int(inNorm.offset),
                                        out: targetBuf, d: D, eps: eps)
                }
            } else {
                try rms.encodeBF16W(commandBuffer: cb, x: mixOut,
                                    weight: inNorm.buffer, weightOffset: Int(inNorm.offset),
                                    out: normed, d: D, eps: eps)
            }
        }
        try rotate(&cb, role: "inkling_ctrl_attn")

        let qInBuf = (isFull || messagesBuf != nil) ? qIn : normed
        let kInBuf = (isFull || messagesBuf != nil) ? kIn : normed
        let vInBuf = (isFull || messagesBuf != nil) ? vIn : normed

        // 2. Projections, SConv & Clipping
        let q = try model.qProj(layer: L)
        let r = try model.rProj(layer: L)
        let gateAttn = try model.attnGate(layer: L)
        let sinkW = try model.attnSinkProj(layer: L)
        let k = try model.kProj(layer: L)
        let v = try model.vProj(layer: L)
        let qClipW = try model.qL2Clip(layer: L)
        let rClipW = try model.relL2Clip(layer: L)
        let kSConvW = try model.kSConv(layer: L)
        let vSConvW = try model.vSConv(layer: L)

        if model.qoProjectionWeightBits == 4,
           q.dtype != 1, r.dtype != 1, gateAttn.dtype != 1,
           ProcessInfo.processInfo.environment["TINYTITAN_FUSED_QRG"] != "0",
           let fusedQRG = fusedQRGGEMV {
            try fusedQRG.encode(commandBuffer: cb,
                                qWeights: q.buffer, qWeightsOffset: Int(q.offset),
                                qScales: q.buffer, qScalesOffset: Int(q.scaleOffset),
                                qBiases: q.buffer, qBiasesOffset: Int(q.biasOffset),
                                rWeights: r.buffer, rWeightsOffset: Int(r.offset),
                                rScales: r.buffer, rScalesOffset: Int(r.scaleOffset),
                                rBiases: r.buffer, rBiasesOffset: Int(r.biasOffset),
                                gWeights: gateAttn.buffer, gWeightsOffset: Int(gateAttn.offset),
                                gScales: gateAttn.buffer, gScalesOffset: Int(gateAttn.scaleOffset),
                                gBiases: gateAttn.buffer, gBiasesOffset: Int(gateAttn.biasOffset),
                                x: qInBuf,
                                qOut: qScratch,
                                rOut: inklingR,
                                gOut: inklingGate,
                                qRows: 3072,
                                rRows: 384,
                                gRows: 3072,
                                n: UInt32(D))
        } else {
            try encodeRoleGEMV(commandBuffer: cb, projection: q,
                               weightBits: model.qoProjectionWeightBits,
                               x: qInBuf, y: qScratch, m: 3072, n: D)
            try encodeRoleGEMV(commandBuffer: cb, projection: r,
                               weightBits: model.qoProjectionWeightBits,
                               x: qInBuf, y: inklingR, m: 384, n: D)
            try encodeRoleGEMV(commandBuffer: cb, projection: gateAttn,
                               weightBits: model.qoProjectionWeightBits,
                               x: qInBuf, y: inklingGate, m: 3072, n: D)
        }
        try inklingAttn.encodeSinkProj(commandBuffer: cb, x: qInBuf,
                                       weights: sinkW.buffer, weightsOffset: Int(sinkW.offset),
                                       sinks: inklingSinks)
        try inklingAttn.encodeQClip(commandBuffer: cb, q: qScratch,
                                    scale: qClipW.buffer, scaleOffset: Int(qClipW.offset))
        try inklingAttn.encodeRClip(commandBuffer: cb, r: inklingR,
                                    scale: rClipW.buffer, scaleOffset: Int(rClipW.offset))
        try rotate(&cb, role: "inkling_proj_q_r_gate")

        try encodeRoleGEMV(commandBuffer: cb, projection: k,
                           weightBits: model.kvProjectionWeightBits,
                           x: kInBuf, y: kStage, m: 1024, n: D)
        try encodeRoleGEMV(commandBuffer: cb, projection: v,
                           weightBits: model.kvProjectionWeightBits,
                           x: vInBuf, y: vStage, m: 1024, n: D)
        try rotate(&cb, role: "inkling_proj_k_v")

        if isFull, let dynTaps = inklingDynamicTaps {
            let kDynW = try model.kSConvWeightProj(layer: L)
            let vDynW = try model.vSConvWeightProj(layer: L)
            try bf16Projection.encode(commandBuffer: cb, weights: kDynW.buffer,
                                      weightsOffset: Int(kDynW.offset),
                                      x: kInBuf, y: dynTaps, m: 32, n: D)
            try inklingSConv.encodeDynamic(commandBuffer: cb, x: kStage,
                                           staticWeight: kSConvW.buffer, staticWeightOffset: Int(kSConvW.offset),
                                           dynamicTaps: dynTaps,
                                           state: inklingSConvState, stateOffset: kStateOffset, channels: 1024)
            try bf16Projection.encode(commandBuffer: cb, weights: vDynW.buffer,
                                      weightsOffset: Int(vDynW.offset),
                                      x: vInBuf, y: dynTaps, m: 32, n: D)
            try inklingSConv.encodeDynamic(commandBuffer: cb, x: vStage,
                                           staticWeight: vSConvW.buffer, staticWeightOffset: Int(vSConvW.offset),
                                           dynamicTaps: dynTaps,
                                           state: inklingSConvState, stateOffset: vStateOffset, channels: 1024)
        } else {
            try inklingSConv.encode(commandBuffer: cb, x: kStage,
                                    weight: kSConvW.buffer, weightOffset: Int(kSConvW.offset),
                                    state: inklingSConvState, stateOffset: kStateOffset, channels: 1024)
            try inklingSConv.encode(commandBuffer: cb, x: vStage,
                                    weight: vSConvW.buffer, weightOffset: Int(vSConvW.offset),
                                    state: inklingSConvState, stateOffset: vStateOffset, channels: 1024)
        }
        try inklingAttn.encodeKVPrep(commandBuffer: cb, k: kStage, v: vStage)

        let kSlot = kv.kSlot(layer: kvLayer, position: position, slot: slot)
        let vSlot = kv.vSlot(layer: kvLayer, position: position, slot: slot)
        blitCopy(commandBuffer: cb, from: kStage, to: kSlot.buffer, toOffset: kSlot.offset, byteCount: 1024 * 2)
        blitCopy(commandBuffer: cb, from: vStage, to: vSlot.buffer, toOffset: vSlot.offset, byteCount: 1024 * 2)
        try rotate(&cb, role: "inkling_sconv_kv")

        // 3. Attention Execution
        let keyView = kv.keyView(layer: kvLayer, slot: slot, validTokenCount: position + 1)
        let valueView = kv.valueView(layer: kvLayer, slot: slot, validTokenCount: position + 1)
        let relProjW = try model.relLogitsProj(layer: L)
        let window: UInt32 = isFull ? UInt32(position + 1) : 1024
        try inklingAttn.encodeAttn(commandBuffer: cb, q: qScratch,
                                   kCache: keyView.buffer, kOffset: keyView.offset,
                                   vCache: valueView.buffer, vOffset: valueView.offset,
                                   r: inklingR,
                                   relProj: relProjW.buffer, relProjOffset: Int(relProjW.offset),
                                   sinks: inklingSinks,
                                   gate: inklingGate,
                                   out: attnOut,
                                   position: UInt32(position),
                                   window: window)
        try rotate(&cb, role: "inkling_attn_rel_decode")

        // 4. Output projection & Attn SConv
        let o = try model.oProj(layer: L)
        try encodeRoleGEMV(commandBuffer: cb, projection: o,
                           weightBits: model.qoProjectionWeightBits,
                           x: attnOut, y: oOut, m: D, n: 3072)
        try rotate(&cb, role: "inkling_proj_o")

        let attnSConvW = try model.attnSConv(layer: L)
        try inklingSConv.encode(commandBuffer: cb, x: oOut,
                                weight: attnSConvW.buffer, weightOffset: Int(attnSConvW.offset),
                                state: inklingSConvState, stateOffset: attnStateOffset, channels: D)

        // 5. Attention Exit
        if L % 6 == 0 {
            let blockIdx = L / 6
            blitCopy(commandBuffer: cb, from: hidden, fromOffset: 0,
                     to: blocksBuf, toOffset: blockIdx * dBytes, byteCount: dBytes)
            numBlocks = UInt32(blockIdx + 1)
            blitCopy(commandBuffer: cb, from: oOut, fromOffset: 0,
                     to: hidden, toOffset: 0, byteCount: dBytes)
        } else {
            try elementwise.encodeResidualAdd(commandBuffer: cb, hidden: hidden,
                                              delta: oOut, count: Int(D))
        }

        // 6. MLP AttnRes + PostAttn Norm
        let mlpQry = try model.attnResMlpQuery(layer: L)
        try attnRes.encode(commandBuffer: cb, cur: hidden, blocks: blocksBuf,
                           queries: mlpQry.buffer, queriesOffset: Int(mlpQry.offset),
                           out: mixOut, numBlocks: numBlocks, numQueries: 1, d: D)
        if let msg = messagesBuf {
            let downFFN = try model.controllerDown(layer: L, role: "mlp")
            let gainFFN = try model.controllerGain(layer: L, role: "mlp")
            let forgetFFN = try model.controllerForget(layer: L, role: "mlp")
            try controller.encodePrep(commandBuffer: cb, cur: mixOut, curOffset: 0,
                                      message: msg, messageOffset: 3 * dBytes, gateIn: gateIn, d: D)
            try controller.encodeDown(commandBuffer: cb, downWeight: downFFN.buffer,
                                      downWeightOffset: Int(downFFN.offset), gateIn: gateIn,
                                      gateOut: gateOut, d: D)
            try controller.encodeGain(commandBuffer: cb, gainWeight: gainFFN.buffer,
                                      gainWeightOffset: Int(gainFFN.offset), gateOut: gateOut,
                                      gainRaw: gainOut, d: D)
            try controller.encodeForget(commandBuffer: cb, forgetWeight: forgetFFN.buffer,
                                        forgetWeightOffset: Int(forgetFFN.offset), gateOut: gateOut,
                                        forgetRaw: forgetOut, d: D)
            try controller.encodeBlend(commandBuffer: cb, cur: mixOut, curOffset: 0,
                                       message: msg, messageOffset: 3 * dBytes,
                                       gainRaw: gainOut, forgetRaw: forgetOut, d: D)
        }
        try rms.encodeBF16W(commandBuffer: cb, x: mixOut,
                            weight: postAttn.buffer, weightOffset: Int(postAttn.offset),
                            out: routedX, d: D, eps: eps)
        try rotate(&cb, role: "inkling_sconv_attn_res_ctrl_mlp")

        // 7. Router
        let routerW = try model.router(layer: L)
        let selectionBias = try model.routerExpertBias(layer: L)
        try moe.encodeRouter(
            commandBuffer: cb,
            weights: routerW.buffer, weightsOffset: Int(routerW.offset),
            scales: routerW.buffer, scalesOffset: Int(routerW.scaleOffset),
            biases: routerW.buffer, biasesOffset: Int(routerW.biasOffset),
            hidden: routedX,
            effectiveScale: effectiveScaleBuffers[L],
            perExpertScale: onesPerExpertScale!, perExpertScaleOffset: 0,
            outIndices: outIndices, outWeights: outWeights,
            numExperts: UInt32(cfg.numExperts), d: D, topK: UInt32(cfg.topKExperts),
            selectionBias: (selectionBias.buffer, Int(selectionBias.offset)),
            routeScale: 8.0)

        if let nextL = nextLayer, nextLayerPredictionEnabled {
            let nextRouterW = try model.router(layer: nextL)
            let nextSelectionBias = try model.routerExpertBias(layer: nextL)
            try moe.encodeRouter(
                commandBuffer: cb,
                weights: nextRouterW.buffer, weightsOffset: Int(nextRouterW.offset),
                scales: nextRouterW.buffer, scalesOffset: Int(nextRouterW.scaleOffset),
                biases: nextRouterW.buffer, biasesOffset: Int(nextRouterW.biasOffset),
                hidden: routedX,
                effectiveScale: effectiveScaleBuffers[nextL],
                perExpertScale: onesPerExpertScale!, perExpertScaleOffset: 0,
                outIndices: prefetchPredictionIndices,
                outWeights: prefetchPredictionWeights,
                numExperts: UInt32(cfg.numExperts), d: D, topK: UInt32(cfg.topKExperts),
                selectionBias: (nextSelectionBias.buffer, Int(nextSelectionBias.offset)),
                routeScale: 8.0)
        }

        cb.commit()
        let tWait0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        try waitForCompletion(cb)
        totalInklingAttnWaitNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tWait0
        if cb.gpuEndTime > cb.gpuStartTime {
            totalInklingAttnGPUNanos &+= UInt64((cb.gpuEndTime - cb.gpuStartTime) * 1e9)
        }
        if splitKernelTiming {
            for (role, b) in splitTimedBuffers { recordKernelGPU(role: role, b) }
            splitTimedBuffers.removeAll(keepingCapacity: true)
            recordKernelGPU(role: "inkling_router", cb)
        } else {
            recordKernelGPU(role: "inkling_attn_router", cb)
        }

        let predictedNextLayer: [Int]
        if nextLayer != nil, nextLayerPredictionEnabled {
            let ptr = prefetchPredictionIndices.contents().bindMemory(
                to: UInt32.self, capacity: cfg.topKExperts)
            predictedNextLayer = (0..<cfg.topKExperts).map {
                min(Int(ptr[$0]), cfg.numExperts - 1)
            }
        } else {
            predictedNextLayer = []
        }

        // Drain any pending MoE from the previous layer now that this layer's attention is complete
        if let p = pending {
            if p.cb.gpuEndTime > p.cb.gpuStartTime {
                totalInklingMoEGPUNanos &+= UInt64((p.cb.gpuEndTime - p.cb.gpuStartTime) * 1e9)
            }
            try finishPendingRoutedCommand(p, waitIfNeeded: false)
            pending = nil
        }

        // 8. Routed Experts MoE
        let tMark = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        try await encodeDecodeRoutedMoE(
            layer: L, position: position,
            attnCB: cb, tailCB: cb,
            sharedCB: nil, overlapCompletionClock: nil,
            pending: &pending,
            bodyStart: tMark, cb1Start: tMark,
            waitMark: tMark, waitNanos: 0,
            previousRoutedMicros: 0,
            predictedNextLayer: predictedNextLayer,
            predictedNextLayerWeights: [],
            targetLayer: nextLayer,
            step: step,
            targetStep: nextStep)

        // 9. MLP Short Conv & Add MoE output to hidden (committed asynchronously)
        let mlpSConvW = try model.mlpSConv(layer: L)
        guard let mlpCB = ctx.queue.makeCommandBuffer() else {
            throw ModelError.residentBufferWrapFailed
        }
        try inklingSConv.encode(commandBuffer: mlpCB, x: self.h2Buf,
                                weight: mlpSConvW.buffer, weightOffset: Int(mlpSConvW.offset),
                                state: inklingSConvState, stateOffset: mlpStateOffset, channels: D)
        try elementwise.encodeResidualAdd(commandBuffer: mlpCB, hidden: self.hidden,
                                          delta: self.h2Buf, count: Int(D))
        mlpCB.commit()
    }

    /// Complete decode pass for Inkling 2 Mini: embedding, prelude, looped core (3 passes), coda, and output AttnRes.
    ///
    /// lint:allow-long multi-pass looped core graph execution for Inkling 2 Mini
    func produceTokenInkling2(
        token: Int32,
        position: Int,
        slot: Int,
        into logits: MTLBuffer,
        emitHead: Bool,
        outputMode: PrefillOutputMode
    ) async throws {
        let D = UInt32(cfg.hiddenSize)
        let eps = Float(cfg.rmsNormEps)
        let dBytes = Int(D) * MemoryLayout<Float16>.stride

        guard let blocksBuf = inklingBlocksBuffer,
              let preludeBuf = inklingPrelude,
              let bankBuf = inklingBank,
              let bankOutBuf = inklingBankOut,
              let messagesBuf = inklingMessages,
              let attnRes = inklingAttnRes else {
            throw ModelError.residentBufferWrapFailed
        }

        if position == 0, let sconvState = inklingSConvState {
            memset(sconvState.contents(), 0, 48 * 19968 * MemoryLayout<Float>.stride)
        }
        try kv?.reserve(tokens: position + 1, slot: slot)
        predictivePrefetch?.beginToken()

        // 1. Embedding lookup + embedNorm (asynchronous)
        let emb = try model.embedding()
        let embNorm = try model.embedNorm()
        guard let embedCB = ctx.queue.makeCommandBuffer() else {
            throw ModelError.residentBufferWrapFailed
        }
        try self.embedInt4.encode(commandBuffer: embedCB,
                                  table: emb.buffer, tableOffset: Int(emb.offset),
                                  scales: emb.buffer, scalesOffset: Int(emb.scaleOffset),
                                  biases: emb.buffer, biasesOffset: Int(emb.biasOffset),
                                  out: self.hidden, tokenId: UInt32(bitPattern: token),
                                  d: D, outScale: 1.0, vocab: UInt32(self.cfg.vocabSize))
        try self.rms.encodeBF16W(commandBuffer: embedCB, x: self.hidden,
                                 weight: embNorm.buffer, weightOffset: Int(embNorm.offset),
                                 out: self.hidden, d: D, eps: eps)
        embedCB.commit()

        var pending: PendingRoutedCommand?
        var numBlocks: UInt32 = 0
        var step = 0

        // 2. Prelude: layers 0..<6
        for L in 0..<6 {
            let nextL = (L < 5) ? (L + 1) : 6
            let nextS = step + 1
            try await runInkling2Layer(layer: L, kvLayer: L, step: step, nextLayer: nextL, nextStep: nextS, messagesBuf: nil,
                                       position: position, slot: slot, eps: eps,
                                       numBlocks: &numBlocks, pending: &pending)
            step += 1
        }

        // Save prelude state: copy hidden -> preludeBuf (asynchronous)
        guard let preludeCB = ctx.queue.makeCommandBuffer() else {
            throw ModelError.residentBufferWrapFailed
        }
        self.blitCopy(commandBuffer: preludeCB, from: self.hidden, to: preludeBuf, byteCount: dBytes)
        preludeCB.commit()

        // 3. Looped Core: 3 passes over layers 6..<18
        for pass in 0..<3 {
            if pass > 0 {
                // bank = blocksBuf[2] (layer 11 out from previous pass)
                // bank_out = hidden (layer 17 out from previous pass)
                guard let passCB = ctx.queue.makeCommandBuffer() else {
                    throw ModelError.residentBufferWrapFailed
                }
                self.blitCopy(commandBuffer: passCB, from: blocksBuf, fromOffset: 2 * dBytes,
                              to: bankBuf, toOffset: 0, byteCount: dBytes)
                self.blitCopy(commandBuffer: passCB, from: self.hidden, to: bankOutBuf, byteCount: dBytes)
                self.blitCopy(commandBuffer: passCB, from: preludeBuf, to: self.hidden, byteCount: dBytes)
                passCB.commit()
                numBlocks = 1
            }

            for ip in 6..<18 {
                let loopI = ip - 6
                let slotLayer = pass == 0 ? ip : 24 + (pass - 1) * 12 + loopI
                var msgBuf: MTLBuffer? = nil
                if pass > 0 {
                    guard let msgCB = ctx.queue.makeCommandBuffer() else {
                        throw ModelError.residentBufferWrapFailed
                    }
                    try attnRes.encode(commandBuffer: msgCB, cur: bankOutBuf, blocks: bankBuf,
                                       queries: self.inklingMsgQueries[loopI],
                                       out: messagesBuf, numBlocks: 1, numQueries: 4, d: D)
                    msgCB.commit()
                    msgBuf = messagesBuf
                }
                let nextL: Int?
                let nextS: Int?
                if ip < 17 {
                    nextL = ip + 1
                    nextS = step + 1
                } else if pass < 2 {
                    nextL = 6
                    nextS = step + 1
                } else {
                    nextL = 18
                    nextS = step + 1
                }
                try await runInkling2Layer(layer: ip, kvLayer: slotLayer, step: step, nextLayer: nextL, nextStep: nextS, messagesBuf: msgBuf,
                                           position: position, slot: slot, eps: eps,
                                           numBlocks: &numBlocks, pending: &pending)
                step += 1
            }
        }

        // 4. Coda: layers 18..<24
        for ip in 18..<24 {
            let nextL: Int? = (ip < 23) ? (ip + 1) : nil
            let nextS: Int? = (ip < 23) ? (step + 1) : nil
            try await runInkling2Layer(layer: ip, kvLayer: ip, step: step, nextLayer: nextL, nextStep: nextS, messagesBuf: nil,
                                       position: position, slot: slot, eps: eps,
                                       numBlocks: &numBlocks, pending: &pending)
            step += 1
        }

        // Final drain of any in-flight routed MoE before output AttnRes
        if let p = pending {
            let tMoEWait0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            try finishPendingRoutedCommand(p, waitIfNeeded: true)
            totalInklingMoEWaitNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tMoEWait0
            if p.cb.gpuEndTime > p.cb.gpuStartTime {
                totalInklingMoEGPUNanos &+= UInt64((p.cb.gpuEndTime - p.cb.gpuStartTime) * 1e9)
            }
            pending = nil
        }

        // 5. Output AttnRes mix (4 blocks + hidden with output_query) (asynchronous)
        let outQry = try model.attnResOutputQuery()
        guard let outCB = ctx.queue.makeCommandBuffer() else {
            throw ModelError.residentBufferWrapFailed
        }
        try attnRes.encode(commandBuffer: outCB, cur: self.hidden, blocks: blocksBuf,
                           queries: outQry.buffer, queriesOffset: Int(outQry.offset),
                           out: self.hidden, numBlocks: 4, numQueries: 1, d: D)
        outCB.commit()

        // 6. Final RMSNorm + LM Head Projection
        if emitHead {
            let useFusedHeadForThisToken = useFusedGreedyHead && outputMode == .greedyIfAvailable
            let fNorm = try model.finalNorm()
            let lm = try model.lmHead()
            let vocabUnpadded: UInt32 = 200_058
            guard let headCB = ctx.queue.makeCommandBuffer() else {
                throw ModelError.residentBufferWrapFailed
            }
            let tHead0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            if useFusedHeadForThisToken {
                try self.fusionHead.encodeGreedyDecode(
                    commandBuffer: headCB,
                    hidden: self.hidden,
                    normWeight: fNorm.buffer, normOffset: Int(fNorm.offset),
                    weights: lm.buffer, weightsOffset: Int(lm.offset),
                    scales: lm.buffer, scalesOffset: Int(lm.scaleOffset),
                    biases: lm.buffer, biasesOffset: Int(lm.biasOffset),
                    outToken: self.greedyTokenBuf,
                    d: D, vocab: vocabUnpadded,
                    rmsEps: eps)
                headCB.commit()
                try waitForCompletion(headCB)
                self.lastGreedyToken = self.greedyTokenBuf.contents().load(as: UInt32.self)
            } else {
                try self.rms.encodeBF16W(commandBuffer: headCB, x: self.hidden,
                                         weight: fNorm.buffer, weightOffset: Int(fNorm.offset),
                                         out: self.normed, d: D, eps: eps)
                try self.encodeHeadGEMV(commandBuffer: headCB,
                                        weights: lm.buffer, weightsOffset: Int(lm.offset),
                                        scales: lm.buffer, scalesOffset: Int(lm.scaleOffset),
                                        biases: lm.buffer, biasesOffset: Int(lm.biasOffset),
                                        x: self.normed, y: logits,
                                        m: vocabUnpadded, n: D)
                headCB.commit()
                try waitForCompletion(headCB)
            }
            totalInklingHeadWaitNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tHead0
            recordKernelGPU(role: "head_fused", headCB)
        }

        kv?.advance(slot: slot, by: 1)
    }
}
