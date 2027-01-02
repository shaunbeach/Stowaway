import Metal
import Foundation
import QuartzCore
import StowawayFormat

extension RealForwardRunner {
    /// Copies bytes between two MTLBuffers asynchronously using a blit command encoder.
    private func blitCopy(commandBuffer cb: MTLCommandBuffer, from: MTLBuffer, fromOffset: Int = 0, to: MTLBuffer, toOffset: Int = 0, byteCount: Int) {
        guard let blit = cb.makeBlitCommandEncoder() else { return }
        blit.copy(from: from, sourceOffset: fromOffset, to: to, destinationOffset: toOffset, size: byteCount)
        blit.endEncoding()
    }

    /// Reads the timestamps and error state of buffers waited on through
    /// `inklingSpinner`. Every one finished before a later spinner wait
    /// returned, so the blocking wait here returns at once; it is what
    /// surfaces a buffer error.
    func settleInklingSpunBuffers() throws {
        guard !inklingSpunBuffers.isEmpty else { return }
        let settled = inklingSpunBuffers
        inklingSpunBuffers.removeAll(keepingCapacity: true)
        for (role, cb) in settled {
            try waitForCompletion(cb)
            if cb.gpuEndTime > cb.gpuStartTime {
                let nanos = UInt64((cb.gpuEndTime - cb.gpuStartTime) * 1e9)
                if role == "moe_fast_skip" {
                    totalInklingMoEGPUNanos &+= nanos
                } else if role != "head_fused" {
                    totalInklingAttnGPUNanos &+= nanos
                }
            }
            recordKernelGPU(role: role, cb)
        }
    }

    /// Quantizes `tokenCount` staged 16-bit K or V rows (1,024 values each,
    /// starting `sourceOffset` bytes into `source`) into an 8-bit cache view.
    func encodeInklingKVQuantize(commandBuffer: MTLCommandBuffer, source: MTLBuffer,
                                 sourceOffset: Int, destination: KVView,
                                 tokenCount: Int) throws {
        guard let kvQuantizer else {
            throw ModelError.internalInconsistency(detail: "quantized KV cache has no quantizer")
        }
        try kvQuantizer.encode(commandBuffer: commandBuffer, source: source,
                               sourceOffset: sourceOffset, sourceTokenStrideElements: 1024,
                               destination: destination, tokenCount: tokenCount,
                               elementCount: 1024)
    }

    /// `STOWAWAY_INKLING_STAGED_COMMITS=0` encodes each layer's attention
    /// side into one command buffer, as before.
    static let inklingStagedCommits =
        ProcessInfo.processInfo.environment["STOWAWAY_INKLING_STAGED_COMMITS"] != "0"

    /// `STOWAWAY_FUSED_QRG=0` runs the query, relative and gate projections as
    /// three kernels instead of one.
    static let fusedQRGEnabled = ProcessInfo.processInfo.environment["STOWAWAY_FUSED_QRG"] != "0"

    /// Commits a layer's attention-side work at a stage boundary and goes on
    /// in a new buffer. Fed in pieces, the GPU starts while the rest of the
    /// layer is still being encoded, and the same kernels in the same order
    /// ran in about 55 instead of 97 ms of GPU time a token (128 tokens, an
    /// 84-token prompt, mixed build, Tempo on); decode measured +12%
    /// (Tempo off) to +21-27% (Tempo on), output identical. The committed
    /// stages are returned in `staged` so their error state is still checked
    /// (`settleInklingSpunBuffers`). Under STOWAWAY_KERNEL_SPLIT the timed
    /// split does the same and records each stage.
    private func commitInklingStage(_ cb: inout MTLCommandBuffer, role: String,
                                    staged: inout [(role: String, cb: MTLCommandBuffer)]) throws {
        if splitKernelTiming {
            try rotate(&cb, role: role)
            return
        }
        guard Self.inklingStagedCommits else { return }
        cb.commit()
        staged.append((role: role, cb: cb))
        guard let next = ctx.queue.makeCommandBuffer() else {
            throw ModelError.residentBufferWrapFailed
        }
        cb = next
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
        pending: inout PendingRoutedCommand?,
        forceExact: Bool = false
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

        // 1. Attention + Router pipeline, committed stage by stage
        var staged: [(role: String, cb: MTLCommandBuffer)] = []
        guard var cb = ctx.queue.makeCommandBuffer() else {
            throw ModelError.residentBufferWrapFailed
        }

        if L == 0 {
            try rms.encodeBF16W(commandBuffer: cb, x: hidden,
                                weight: inNorm.buffer, weightOffset: Int(inNorm.offset),
                                out: normed, d: D, eps: eps)
        } else if TempoTuning.inklingCtrlBatch, D.isMultiple(of: 64),
                  let ctrlRms = inklingCtrlRms, Inkling2Controller.fusedDecodeDefault {
            try encodeInklingCtrlAttnBatched(
                commandBuffer: cb, layer: L, isFull: isFull,
                messagesBuf: messagesBuf, inNorm: inNorm,
                attnRes: attnRes, controller: controller,
                blocksBuf: blocksBuf, mixOut: mixOut,
                qIn: qIn, kIn: kIn, vIn: vIn,
                ctrlRms: ctrlRms, gateOut: gateOut,
                numBlocks: numBlocks, d: D, eps: eps)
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
                    if Inkling2Controller.fusedDecodeDefault {
                        try controller.encodeFused(commandBuffer: cb, cur: mixOut, curOffset: off,
                                                   message: msg, messageOffset: off,
                                                   downWeight: down.buffer, downWeightOffset: Int(down.offset),
                                                   gainWeight: gain.buffer, gainWeightOffset: Int(gain.offset),
                                                   forgetWeight: forget.buffer, forgetWeightOffset: Int(forget.offset),
                                                   gateOut: gateOut, d: D)
                        continue
                    }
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
                    if Inkling2Controller.fusedDecodeDefault {
                        try controller.encodeFused(commandBuffer: cb, cur: targetBuf, curOffset: 0,
                                                   message: msg, messageOffset: off,
                                                   downWeight: down.buffer, downWeightOffset: Int(down.offset),
                                                   gainWeight: gain.buffer, gainWeightOffset: Int(gain.offset),
                                                   forgetWeight: forget.buffer, forgetWeightOffset: Int(forget.offset),
                                                   gateOut: gateOut, d: D)
                    } else {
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
                    }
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
        try commitInklingStage(&cb, role: "inkling_ctrl_attn", staged: &staged)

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
           Self.fusedQRGEnabled,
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
                                    scale: qClipW.buffer, scaleOffset: Int(qClipW.offset),
                                    position: UInt32(position), isFullAttention: isFull)
        try inklingAttn.encodeRClip(commandBuffer: cb, r: inklingR,
                                    scale: rClipW.buffer, scaleOffset: Int(rClipW.offset),
                                    position: UInt32(position), isFullAttention: isFull)
        try commitInklingStage(&cb, role: "inkling_proj_q_r_gate", staged: &staged)

        try encodeRoleGEMV(commandBuffer: cb, projection: k,
                           weightBits: model.kvProjectionWeightBits,
                           x: kInBuf, y: kStage, m: 1024, n: D)
        try encodeRoleGEMV(commandBuffer: cb, projection: v,
                           weightBits: model.kvProjectionWeightBits,
                           x: vInBuf, y: vStage, m: 1024, n: D)
        try commitInklingStage(&cb, role: "inkling_proj_k_v", staged: &staged)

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

        if kv.keyPrecision.isQuantized {
            try encodeInklingKVQuantize(commandBuffer: cb, source: kStage, sourceOffset: 0,
                                        destination: kv.keyRangeView(layer: kvLayer, start: position,
                                                                     count: 1, slot: slot),
                                        tokenCount: 1)
        } else {
            let kSlot = kv.kSlot(layer: kvLayer, position: position, slot: slot)
            blitCopy(commandBuffer: cb, from: kStage, to: kSlot.buffer, toOffset: kSlot.offset, byteCount: 1024 * 2)
        }
        if kv.valuePrecision.isQuantized {
            try encodeInklingKVQuantize(commandBuffer: cb, source: vStage, sourceOffset: 0,
                                        destination: kv.valueRangeView(layer: kvLayer, start: position,
                                                                       count: 1, slot: slot),
                                        tokenCount: 1)
        } else {
            let vSlot = kv.vSlot(layer: kvLayer, position: position, slot: slot)
            blitCopy(commandBuffer: cb, from: vStage, to: vSlot.buffer, toOffset: vSlot.offset, byteCount: 1024 * 2)
        }
        try commitInklingStage(&cb, role: "inkling_sconv_kv", staged: &staged)

        // 3. Attention Execution
        let keyView = kv.keyView(layer: kvLayer, slot: slot, validTokenCount: position + 1)
        let valueView = kv.valueView(layer: kvLayer, slot: slot, validTokenCount: position + 1)
        let relProjW = try model.relLogitsProj(layer: L)
        let window: UInt32 = isFull ? UInt32(position + 1) : 1024
        let ringCap = kv.ringCapacity(layer: kvLayer)
        try inklingAttn.encodeAttn(commandBuffer: cb, q: qScratch,
                                   kCache: keyView.buffer, kOffset: keyView.offset,
                                   vCache: valueView.buffer, vOffset: valueView.offset,
                                   r: inklingR,
                                   relProj: relProjW.buffer, relProjOffset: Int(relProjW.offset),
                                   sinks: inklingSinks,
                                   gate: inklingGate,
                                   out: attnOut,
                                   position: UInt32(position),
                                   window: window,
                                   ringCap: UInt32(ringCap),
                                   splitPartials: inklingAttnPartials)
        try commitInklingStage(&cb, role: "inkling_attn_rel_decode", staged: &staged)

        // 4. Output projection & Attn SConv
        let o = try model.oProj(layer: L)
        try encodeRoleGEMV(commandBuffer: cb, projection: o,
                           weightBits: model.qoProjectionWeightBits,
                           x: attnOut, y: oOut, m: D, n: 3072)
        try commitInklingStage(&cb, role: "inkling_proj_o", staged: &staged)

        let attnSConvW = try model.attnSConv(layer: L)
        if TempoTuning.inklingCtrlBatch, D.isMultiple(of: 64),
           let ctrlRms = inklingCtrlRms, Inkling2Controller.fusedDecodeDefault {
            try encodeInklingMlpPrepBatched(
                commandBuffer: cb, layer: L, messagesBuf: messagesBuf,
                attnSConvW: attnSConvW, postAttn: postAttn,
                inklingSConv: inklingSConv, inklingSConvState: inklingSConvState,
                attnStateOffset: attnStateOffset,
                attnRes: attnRes, controller: controller,
                blocksBuf: blocksBuf, mixOut: mixOut,
                ctrlRms: ctrlRms, gateOut: gateOut,
                numBlocks: &numBlocks, d: D, eps: eps)
        } else {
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
                if Inkling2Controller.fusedDecodeDefault {
                    try controller.encodeFused(commandBuffer: cb, cur: mixOut, curOffset: 0,
                                               message: msg, messageOffset: 3 * dBytes,
                                               downWeight: downFFN.buffer, downWeightOffset: Int(downFFN.offset),
                                               gainWeight: gainFFN.buffer, gainWeightOffset: Int(gainFFN.offset),
                                               forgetWeight: forgetFFN.buffer, forgetWeightOffset: Int(forgetFFN.offset),
                                               gateOut: gateOut, d: D)
                } else {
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
            }
            try rms.encodeBF16W(commandBuffer: cb, x: mixOut,
                                weight: postAttn.buffer, weightOffset: Int(postAttn.offset),
                                out: routedX, d: D, eps: eps)
        }
        try commitInklingStage(&cb, role: "inkling_sconv_attn_res_ctrl_mlp", staged: &staged)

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
                routeScale: 8.0,
                logits: moe.predictionLogits)
        }

        // 8. Routed Experts MoE (+ optional GPU fast-path / folded MLP Short Conv)
        let mlpSConvW = try model.mlpSConv(layer: L)
        let canUseGPUSelect = TempoTuning.inklingGPUSelect
            && moe.slotResidency != nil
            && !splitKernelTiming
            && inklingGPUSelectArgBufs.count == 2
            && inklingGhostRegretBuffer != nil
            && cfg.numExperts <= 512
            && cfg.topKExperts == moe.maxStreamedExperts
            && !Self.layerTrace
            && routeTraceFD < 0
            && prefetchTraceFD < 0
        let ping = step & 1
        var fastMoECB: MTLCommandBuffer? = nil
        if canUseGPUSelect {
            try encodeInklingGPUSelect(
                commandBuffer: cb, layer: L, ping: ping,
                selectionBias: (selectionBias.buffer, Int(selectionBias.offset)),
                forceExact: forceExact)
        }

        // The CPU needs the router's choice before it can plan this layer's
        // experts, and the GPU idles until it does: wake as soon as the
        // buffer signals rather than when the blocking wait returns.
        let spinner = splitKernelTiming ? nil : inklingSpinner
        let routerRole = Self.inklingStagedCommits ? "inkling_router" : "inkling_attn_router"
        let ticket = spinner?.arm(cb)
        cb.commit()
        let committedAt = CACurrentMediaTime()
        if canUseGPUSelect {
            fastMoECB = try commitInklingGPUFastMoE(
                layer: L, ping: ping, d: D,
                mlpSConvW: mlpSConvW, inklingSConv: inklingSConv,
                inklingSConvState: inklingSConvState, mlpStateOffset: mlpStateOffset)
        }
        let tWait0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        if let spinner, let ticket {
            try spinner.wait(for: ticket, of: cb, key: step, committedAt: committedAt)
            totalInklingAttnWaitNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tWait0
            // The previous layer's buffers, certainly complete by now; this
            // layer's stages are settled at the next wait, off the critical path.
            try settleInklingSpunBuffers()
            inklingSpunBuffers.append(contentsOf: staged)
            inklingSpunBuffers.append((role: routerRole, cb: cb))
        } else {
            try waitForCompletion(cb)
            totalInklingAttnWaitNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tWait0
            try settleInklingSpunBuffers()
            for stage in staged + [(role: routerRole, cb: cb)] {
                try waitForCompletion(stage.cb)
                if stage.cb.gpuEndTime > stage.cb.gpuStartTime {
                    totalInklingAttnGPUNanos &+= UInt64((stage.cb.gpuEndTime - stage.cb.gpuStartTime) * 1e9)
                }
            }
            if !splitKernelTiming {
                for stage in staged { recordKernelGPU(role: stage.role, stage.cb) }
            }
        }
        if splitKernelTiming {
            for (role, b) in splitTimedBuffers { recordKernelGPU(role: role, b) }
            splitTimedBuffers.removeAll(keepingCapacity: true)
            recordKernelGPU(role: "inkling_router", cb)
        } else if spinner == nil {
            recordKernelGPU(role: routerRole, cb)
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
            if p.cb.status != .completed {
                try waitForCompletion(p.cb)
            }
            if p.cb.gpuEndTime > p.cb.gpuStartTime {
                totalInklingMoEGPUNanos &+= UInt64((p.cb.gpuEndTime - p.cb.gpuStartTime) * 1e9)
            }
            try finishPendingRoutedCommand(p, waitIfNeeded: false)
            pending = nil
        }

        if let fastCB = fastMoECB {
            let fastStatus = inklingGPUSelectStatusBufs[ping].contents().load(as: UInt32.self)
            if fastStatus == 1 {
                try completeInklingGPUFastPath(
                    layer: L, step: step, position: position, ping: ping,
                    nextLayer: nextLayer, nextStep: nextStep,
                    predictedNextLayer: predictedNextLayer,
                    fastMoECB: fastCB, pending: &pending,
                    forceExact: forceExact)
                return
            }
            inklingSpunBuffers.append((role: "moe_fast_skip", cb: fastCB))
        }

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
            targetStep: nextStep,
            forceExact: forceExact)

        // 9. MLP Short Conv & Add MoE output to hidden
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

    /// Batched attention-side AttnRes + 3-role controller + 3-way RMSNorm in
    /// one compute encoder (zero `blitCopy` encoders, bit-identical).
    private func encodeInklingCtrlAttnBatched(
        commandBuffer cb: MTLCommandBuffer,
        layer L: Int,
        isFull: Bool,
        messagesBuf: MTLBuffer?,
        inNorm: TensorView,
        attnRes: Inkling2AttnRes,
        controller: Inkling2Controller,
        blocksBuf: MTLBuffer,
        mixOut: MTLBuffer,
        qIn: MTLBuffer,
        kIn: MTLBuffer,
        vIn: MTLBuffer,
        ctrlRms: MTLBuffer,
        gateOut: MTLBuffer,
        numBlocks: UInt32,
        d: UInt32,
        eps: Float
    ) throws {
        let dBytes = Int(d) * MemoryLayout<Float16>.stride
        let qry = try model.attnResAttnQuery(layer: L)
        let kNormW = isFull ? try model.kInputNorm(layer: L) : inNorm
        let vNormW = isFull ? try model.vInputNorm(layer: L) : inNorm
        let ctrlWeights: (
            d0: TensorView, d1: TensorView, d2: TensorView,
            g0: TensorView, g1: TensorView, g2: TensorView,
            f0: TensorView, f1: TensorView, f2: TensorView
        )? = messagesBuf != nil ? (
            try model.controllerDown(layer: L, role: "attn"),
            try model.controllerDown(layer: L, role: "k"),
            try model.controllerDown(layer: L, role: "v"),
            try model.controllerGain(layer: L, role: "attn"),
            try model.controllerGain(layer: L, role: "k"),
            try model.controllerGain(layer: L, role: "v"),
            try model.controllerForget(layer: L, role: "attn"),
            try model.controllerForget(layer: L, role: "k"),
            try model.controllerForget(layer: L, role: "v")
        ) : nil

        guard let enc = cb.makeComputeCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        attnRes.encodeInto(encoder: enc, cur: hidden, blocks: blocksBuf,
                           queries: qry.buffer, queriesOffset: Int(qry.offset),
                           out: mixOut, numBlocks: numBlocks,
                           numQueries: isFull ? 3 : 1, d: d)
        if let msg = messagesBuf, let cw = ctrlWeights {
            controller.encodeBatch3Into(
                encoder: enc, cur: mixOut, message: msg,
                down0: cw.d0.buffer, down0Offset: Int(cw.d0.offset),
                down1: cw.d1.buffer, down1Offset: Int(cw.d1.offset),
                down2: cw.d2.buffer, down2Offset: Int(cw.d2.offset),
                gain0: cw.g0.buffer, gain0Offset: Int(cw.g0.offset),
                gain1: cw.g1.buffer, gain1Offset: Int(cw.g1.offset),
                gain2: cw.g2.buffer, gain2Offset: Int(cw.g2.offset),
                forget0: cw.f0.buffer, forget0Offset: Int(cw.f0.offset),
                forget1: cw.f1.buffer, forget1Offset: Int(cw.f1.offset),
                forget2: cw.f2.buffer, forget2Offset: Int(cw.f2.offset),
                rmsScratch: ctrlRms, gateOut: gateOut,
                out0: qIn, out1: kIn, out2: vIn, d: d, isFull: isFull)
            rms.encodeBF16W3(encoder: enc,
                             x0: qIn, x1: kIn, x2: vIn,
                             w0: inNorm.buffer, w0Offset: Int(inNorm.offset),
                             w1: kNormW.buffer, w1Offset: Int(kNormW.offset),
                             w2: vNormW.buffer, w2Offset: Int(vNormW.offset),
                             out0: qIn, out1: kIn, out2: vIn, d: d, eps: eps)
        } else if isFull {
            rms.encodeBF16W3(encoder: enc,
                             x0: mixOut, x0Offset: 0,
                             x1: mixOut, x1Offset: dBytes,
                             x2: mixOut, x2Offset: 2 * dBytes,
                             w0: inNorm.buffer, w0Offset: Int(inNorm.offset),
                             w1: kNormW.buffer, w1Offset: Int(kNormW.offset),
                             w2: vNormW.buffer, w2Offset: Int(vNormW.offset),
                             out0: qIn, out1: kIn, out2: vIn, d: d, eps: eps)
        } else {
            rms.encodeBF16WInto(encoder: enc, x: mixOut,
                                weight: inNorm.buffer, weightOffset: Int(inNorm.offset),
                                out: normed, d: d, eps: eps)
        }
        enc.endEncoding()
    }

    /// Single-encoder attention exit (SConv + block save / residual add) +
    /// MLP AttnRes + fast high-occupancy MLP controller + postAttn RMSNorm.
    private func encodeInklingMlpPrepBatched(
        commandBuffer cb: MTLCommandBuffer,
        layer L: Int,
        messagesBuf: MTLBuffer?,
        attnSConvW: TensorView,
        postAttn: TensorView,
        inklingSConv: Inkling2SConv,
        inklingSConvState: MTLBuffer,
        attnStateOffset: Int,
        attnRes: Inkling2AttnRes,
        controller: Inkling2Controller,
        blocksBuf: MTLBuffer,
        mixOut: MTLBuffer,
        ctrlRms: MTLBuffer,
        gateOut: MTLBuffer,
        numBlocks: inout UInt32,
        d: UInt32,
        eps: Float
    ) throws {
        let dBytes = Int(d) * MemoryLayout<Float16>.stride
        let saveBlock = (L % 6 == 0)
        let blockIdx = L / 6
        if saveBlock { numBlocks = UInt32(blockIdx + 1) }
        let mlpQry = try model.attnResMlpQuery(layer: L)
        let mlpCtrl: (down: TensorView, gain: TensorView, forget: TensorView)? = messagesBuf != nil ? (
            try model.controllerDown(layer: L, role: "mlp"),
            try model.controllerGain(layer: L, role: "mlp"),
            try model.controllerForget(layer: L, role: "mlp")
        ) : nil

        guard let enc = cb.makeComputeCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        inklingSConv.encodeAttnExitInto(
            encoder: enc, x: oOut,
            weight: attnSConvW.buffer, weightOffset: Int(attnSConvW.offset),
            state: inklingSConvState, stateOffset: attnStateOffset,
            hidden: hidden, blockDst: blocksBuf,
            blockDstOffset: saveBlock ? (blockIdx * dBytes) : 0,
            channels: d, saveBlock: saveBlock)
        attnRes.encodeInto(encoder: enc, cur: hidden, blocks: blocksBuf,
                           queries: mlpQry.buffer, queriesOffset: Int(mlpQry.offset),
                           out: mixOut, numBlocks: numBlocks, numQueries: 1, d: d)
        if let msg = messagesBuf, let mc = mlpCtrl {
            controller.encodeFusedFastInto(
                encoder: enc, cur: mixOut, message: msg, messageOffset: 3 * dBytes,
                downWeight: mc.down.buffer, downWeightOffset: Int(mc.down.offset),
                gainWeight: mc.gain.buffer, gainWeightOffset: Int(mc.gain.offset),
                forgetWeight: mc.forget.buffer, forgetWeightOffset: Int(mc.forget.offset),
                rmsScratch: ctrlRms, gateOut: gateOut, d: d)
        }
        rms.encodeBF16WInto(encoder: enc, x: mixOut,
                            weight: postAttn.buffer, weightOffset: Int(postAttn.offset),
                            out: routedX, d: d, eps: eps)
        enc.endEncoding()
    }

    /// Encodes GPU-side expert slot resolution and Tempo zero-miss cliff
    /// selection into the router command buffer.
    private func encodeInklingGPUSelect(
        commandBuffer cb: MTLCommandBuffer,
        layer L: Int,
        ping: Int,
        selectionBias: (buffer: MTLBuffer, offset: Int),
        forceExact: Bool = false
    ) throws {
        guard let regretBuf = inklingGhostRegretBuffer else { return }
        let residency = try model.routedExpertResidency(layer: L)
        let byteScale = (TempoTuning.byteScale && L < layerTempoBudgetScales.count)
            ? layerTempoBudgetScales[L] : 1.0
        let sbMode: UInt32
        switch TempoTuning.sigmoidBiasMode(for: cfg.family) {
        case .off: sbMode = 0
        case .rank: sbMode = 1
        case .both: sbMode = 2
        }
        let knap = TempoPlan.KnapsackConfig(
            knapsackEnabled: TempoTuning.knapsack,
            regretPromoteEnabled: TempoTuning.regretPromote)
        let params = MoE.GPUSelectParams(
            numExperts: UInt32(cfg.numExperts),
            topK: UInt32(cfg.topKExperts),
            slotCount: UInt32(residency.slotCount),
            minRank: UInt32(tempoMinRank),
            tempoEnabled: (tempoMode && !forceExact) ? 1 : 0,
            sigmoidBiasMode: sbMode,
            knapsackEnabled: knap.knapsackEnabled ? 1 : 0,
            regretPromote: (knap.regretPromoteEnabled && !forceExact) ? 1 : 0,
            budget: tempoBudget * byteScale,
            cliffMultiplier: knap.cliffMultiplier,
            layerCapMultiplier: knap.layerCapMultiplier,
            hardRegretMult: knap.hardRegretMultiplier,
            regretDecay: 0.985)
        try moe.encodeGPUSelectExperts(
            commandBuffer: cb,
            topKIndices: outIndices,
            topKWeights: outWeights,
            routerLogits: moe.routerLogits,
            selectionBias: selectionBias.buffer,
            selectionBiasOffset: selectionBias.offset,
            residencyTable: residency.table,
            slotAddresses: residency.slotAddresses,
            ghostRegret: regretBuf,
            ghostRegretOffset: L * cfg.numExperts * MemoryLayout<Float>.stride,
            routedArgOut: inklingGPUSelectArgBufs[ping],
            ioStatusOut: inklingGPUSelectStatusBufs[ping],
            selectedOut: inklingGPUSelectOutBufs[ping],
            params: params)
    }

    /// Commits the gated phase-1 + phase-2 + fused MLP ShortConv/residual tail
    /// immediately behind the router command buffer so all-hit / all-stand-in
    /// visits run with zero GPU->CPU->GPU bubble.
    private func commitInklingGPUFastMoE(
        layer L: Int,
        ping: Int,
        d: UInt32,
        mlpSConvW: TensorView,
        inklingSConv: Inkling2SConv,
        inklingSConvState: MTLBuffer,
        mlpStateOffset: Int
    ) throws -> MTLCommandBuffer {
        guard let fastCB = ctx.queue.makeCommandBuffer() else {
            throw ModelError.residentBufferWrapFailed
        }
        let routedOffsets = try model.routedExpertOffsets(layer: L)
        let layerNVFP4 = routedExpertNVFP4.indices.contains(L) && routedExpertNVFP4[L]
        let layerGGUF = routedExpertGGUF.indices.contains(L) ? routedExpertGGUF[L] : nil
        let statusBuf = inklingGPUSelectStatusBufs[ping]
        try moe.encodeRoutedGPUFastPath(
            commandBuffer: fastCB,
            routedArgBuffer: inklingGPUSelectArgBufs[ping],
            routedOffsets: routedOffsets,
            x: routedX,
            acts: moeActs,
            routingWeights: outWeights,
            residual: zeroResidual,
            y: h2Buf,
            d: d,
            f: UInt32(cfg.moeIntermediateSize),
            topK: UInt32(cfg.topKExperts),
            ioStatus: statusBuf,
            nvfp4: layerNVFP4,
            gguf: layerGGUF)
        try inklingSConv.encodeStaticAddGated(
            commandBuffer: fastCB,
            x: h2Buf,
            weight: mlpSConvW.buffer, weightOffset: Int(mlpSConvW.offset),
            state: inklingSConvState, stateOffset: mlpStateOffset,
            hidden: hidden,
            ioStatus: statusBuf,
            channels: d)
        fastCB.commit()
        return fastCB
    }

    /// Lightweight CPU bookkeeping after the GPU fast-path succeeded: updates
    /// LFU/Ghost-LFU counts, adopts any completed prefetch into unused slots
    /// for cache warming, records Tempo stats, and starts next-layer prefetch.
    private func completeInklingGPUFastPath(
        layer L: Int,
        step: Int,
        position: Int,
        ping: Int,
        nextLayer: Int?,
        nextStep: Int?,
        predictedNextLayer: [Int],
        fastMoECB: MTLCommandBuffer,
        pending: inout PendingRoutedCommand?,
        forceExact: Bool = false
    ) throws {
        let topK = cfg.topKExperts
        let idxPtr = outIndices.contents().bindMemory(to: UInt32.self, capacity: topK)
        let outPtr = inklingGPUSelectOutBufs[ping].contents()
            .bindMemory(to: UInt32.self, capacity: topK + 1)
        decodeOriginalExpertsScratch.removeAll(keepingCapacity: true)
        decodeExpertsScratch.removeAll(keepingCapacity: true)
        for i in 0..<topK {
            decodeOriginalExpertsScratch.append(min(Int(idxPtr[i]), cfg.numExperts - 1))
            decodeExpertsScratch.append(min(Int(outPtr[i]), cfg.numExperts - 1))
        }
        let originalExperts = decodeOriginalExpertsScratch
        let selectedExperts = decodeExpertsScratch
        let subs = Int(outPtr[topK])
        if subs > 0 {
            if tempoSubstitutionsByRank.count < topK {
                tempoSubstitutionsByRank += [UInt64](
                    repeating: 0, count: topK - tempoSubstitutionsByRank.count)
            }
            for i in 0..<topK where originalExperts[i] != selectedExperts[i] {
                tempoSubstitutionsByRank[i] &+= 1
            }
            totalTempoSubstitutions &+= UInt64(subs)
            recordTokenTempoStep(substitutions: subs, layerRegret: 0)
            model.telemetry.layers[L].noteStandIns(subs)
        }
        routeUsage.note(layer: L, position: position, experts: originalExperts)
        if let predictivePrefetch {
            let inspection = predictivePrefetch.inspectLayer(
                layer: L, experts: originalExperts, awaitMinRank: 0)
            if !inspection.deferredPending.isEmpty {
                predictivePrefetch.skipDeferred(inspection.deferredPending.count)
            }
            let warmMatches = inspection.completed.filter { originalExperts.contains($0.key) }
            var adopted = 0
            if !warmMatches.isEmpty {
                adopted = try model.adoptPrefetchedRoutedExperts(
                    layer: L, prefetched: warmMatches, avoidingExperts: selectedExperts)
                if adopted > 0 {
                    predictivePrefetch.consume(layer: L, experts: Set(warmMatches.keys))
                    totalPrefetchAdopted &+= UInt64(adopted)
                }
            }
            if let gate = prefetchGate, !forceExact {
                gate.recordOutcome(layer: L, adopted: adopted,
                                   wrong: inspection.wrongCount)
            }
        }
        try model.recordRoutedDecodeRouteUsage(
            layer: L, experts: originalExperts,
            executedExperts: selectedExperts, executedCount: topK,
            skipDecodeAccounting: forceExact)
        totalExpertIOHostWaitsAvoided &+= 1
        if let target = nextLayer {
            try beginPredictivePrefetch(
                targetLayer: target, targetStep: nextStep ?? target,
                currentLayer: L, currentStep: step,
                predicted: predictedNextLayer)
        }
        pending = PendingRoutedCommand(
            cb: fastMoECB,
            sharedCB: nil,
            phase1HitCB: nil,
            expertLease: nil,
            storageOperation: nil,
            overlapCompletionClock: nil,
            expectedOverlapCompletions: 0,
            kernelRole: "moe_fast_routed",
            encodeAndCommitNanos: 0)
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
        outputMode: PrefillOutputMode,
        forceExact: Bool = false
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
        try reserveStores(tokens: position + 1, slot: slot)
        predictivePrefetch?.beginToken()

        // 1. Embedding lookup + embedNorm (asynchronous)
        let rows = try model.embeddingRows(for: [token])
        let emb = rows.view
        let embNorm = try model.embedNorm()
        guard let embedCB = ctx.queue.makeCommandBuffer() else {
            throw ModelError.residentBufferWrapFailed
        }
        // The embedding's own width: an 8-bit build read through the 4-bit
        // lookup decoded every token's embedding as garbage.
        if let affineEmbed = self.affineEmbed {
            try affineEmbed.encode(commandBuffer: embedCB,
                                   table: emb.buffer, tableOffset: Int(emb.offset),
                                   scales: emb.buffer, scalesOffset: Int(emb.scaleOffset),
                                   biases: emb.buffer, biasesOffset: Int(emb.biasOffset),
                                   out: self.hidden, tokenId: rows.ids[0],
                                   d: D, outScale: 1.0, vocab: rows.rowCount)
        } else {
            try self.embedInt4.encode(commandBuffer: embedCB,
                                      table: emb.buffer, tableOffset: Int(emb.offset),
                                      scales: emb.buffer, scalesOffset: Int(emb.scaleOffset),
                                      biases: emb.buffer, biasesOffset: Int(emb.biasOffset),
                                      out: self.hidden, tokenId: rows.ids[0],
                                      d: D, outScale: 1.0, vocab: rows.rowCount)
        }
        try self.rms.encodeBF16W(commandBuffer: embedCB, x: self.hidden,
                                 weight: embNorm.buffer, weightOffset: Int(embNorm.offset),
                                 out: self.hidden, d: D, eps: eps)
        embedCB.commit()

        var pending: PendingRoutedCommand?
        defer {
            if let p = pending {
                try? finishPendingRoutedCommand(p, waitIfNeeded: true)
            }
        }
        var numBlocks: UInt32 = 0
        var step = 0

        // 2. Prelude: layers 0..<6
        for L in 0..<6 {
            let nextL = (L < 5) ? (L + 1) : 6
            let nextS = step + 1
            try await runInkling2Layer(layer: L, kvLayer: L, step: step, nextLayer: nextL, nextStep: nextS, messagesBuf: nil,
                                       position: position, slot: slot, eps: eps,
                                       numBlocks: &numBlocks, pending: &pending,
                                       forceExact: forceExact)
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
                                           numBlocks: &numBlocks, pending: &pending,
                                           forceExact: forceExact)
                step += 1
            }
        }

        // 4. Coda: layers 18..<24
        for ip in 18..<24 {
            let nextL: Int? = (ip < 23) ? (ip + 1) : nil
            let nextS: Int? = (ip < 23) ? (step + 1) : nil
            try await runInkling2Layer(layer: ip, kvLayer: ip, step: step, nextLayer: nextL, nextStep: nextS, messagesBuf: nil,
                                       position: position, slot: slot, eps: eps,
                                       numBlocks: &numBlocks, pending: &pending,
                                       forceExact: forceExact)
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
            let vocabUnpadded: UInt32 = UInt32(cfg.unpaddedVocabSize)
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
                let headTicket = inklingSpinner?.arm(headCB)
                headCB.commit()
                if let spinner = inklingSpinner, let headTicket {
                    try spinner.wait(for: headTicket, of: headCB, key: 48,
                                     committedAt: CACurrentMediaTime())
                } else {
                    try waitForCompletion(headCB)
                }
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
                let headTicket = inklingSpinner?.arm(headCB)
                headCB.commit()
                if let spinner = inklingSpinner, let headTicket {
                    try spinner.wait(for: headTicket, of: headCB, key: 48,
                                     committedAt: CACurrentMediaTime())
                } else {
                    try waitForCompletion(headCB)
                }
            }
            totalInklingHeadWaitNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tHead0
            if inklingSpinner != nil {
                inklingSpunBuffers.append((role: "head_fused", cb: headCB))
            } else {
                try settleInklingSpunBuffers()
                recordKernelGPU(role: "head_fused", headCB)
            }
        } else if inklingSpinner == nil {
            try settleInklingSpunBuffers()
        }

        kv?.advance(slot: slot, by: 1)
    }

    /// The core layers run three times a chunk, so a short chunk keeps the
    /// experts it has just used rather than the cache's long-run favourites.
    /// Only below the staging cutoff: staged experts bypass the cache, and at
    /// 1,304 tokens retention cost 0.4 s. Which experts are resident never
    /// changes prefill's output. STOWAWAY_INKLING_CHUNK_RETENTION=0 turns it off.
    static let inklingChunkRetention =
        ProcessInfo.processInfo.environment["STOWAWAY_INKLING_CHUNK_RETENTION"] != "0"

    struct Inkling2PrefillTiming {
        var routeNanos: UInt64 = 0
        var tileNanos: UInt64 = 0
        var tailNanos: UInt64 = 0
        var activeExperts: UInt64 = 0
    }

    /// fp16 elements `ensureInkling2PrefillBuffers` allocates for a chunk
    /// capacity of `cap` tokens: 22 hidden-wide rows a token plus the
    /// controller, router, gate, sink and tap rows. Keep in step with the
    /// buffers below; the `--ram-budget` plan counts it.
    static func inkling2PrefillBufferElements(cap: Int, hidden D: Int) -> Int {
        cap * (22 * D + 64 + 384 + 3_072 + 24 + 32)
    }

    func ensureInkling2PrefillBuffers(chunkTokens: Int) throws {
        if inklingPrefillChunkCapacity >= chunkTokens, inklingPrefillBlocks != nil {
            return
        }
        let D = cfg.hiddenSize
        let cap = max(chunkTokens, 128)
        func makeBuf(_ elements: Int, label: String) throws -> MTLBuffer {
            guard let b = ctx.device.makeBuffer(length: elements * MemoryLayout<Float16>.stride,
                                                options: .storageModeShared) else {
                throw ModelError.residentBufferWrapFailed
            }
            b.label = label
            return b
        }
        self.inklingPrefillBlocks = try makeBuf(4 * cap * D, label: "inkling.prefill.blocks")
        self.inklingPrefillPrelude = try makeBuf(cap * D, label: "inkling.prefill.prelude")
        self.inklingPrefillBank = try makeBuf(cap * D, label: "inkling.prefill.bank")
        self.inklingPrefillBankOut = try makeBuf(cap * D, label: "inkling.prefill.bankOut")
        self.inklingPrefillMessages = try makeBuf(4 * cap * D, label: "inkling.prefill.messages")
        self.inklingPrefillMixOut = try makeBuf(4 * cap * D, label: "inkling.prefill.mixOut")
        self.inklingPrefillQIn = try makeBuf(cap * D, label: "inkling.prefill.qIn")
        self.inklingPrefillKIn = try makeBuf(cap * D, label: "inkling.prefill.kIn")
        self.inklingPrefillVIn = try makeBuf(cap * D, label: "inkling.prefill.vIn")
        self.inklingPrefillCtrlGateIn = try makeBuf(cap * 2 * D, label: "inkling.prefill.ctrlGateIn")
        self.inklingPrefillCtrlGateOut = try makeBuf(cap * 64, label: "inkling.prefill.ctrlGateOut")
        self.inklingPrefillCtrlGainOut = try makeBuf(cap * D, label: "inkling.prefill.ctrlGainOut")
        self.inklingPrefillCtrlForgetOut = try makeBuf(cap * D, label: "inkling.prefill.ctrlForgetOut")
        self.inklingPrefillR = try makeBuf(cap * 384, label: "inkling.prefill.r")
        self.inklingPrefillGate = try makeBuf(cap * 3072, label: "inkling.prefill.gate")
        self.inklingPrefillSinks = try makeBuf(cap * 24, label: "inkling.prefill.sinks")
        self.inklingPrefillDynTaps = try makeBuf(cap * 32, label: "inkling.prefill.dynTaps")
        self.inklingPrefillChunkCapacity = cap
    }

    /// Single layer execution for Inkling 2 Mini chunked prefill.
    ///
    /// lint:allow-long inkling2 prefill physical layer with attention, AttnRes depth routing, and MoE
    private func runInkling2LayerPrefill(
        cb: inout MTLCommandBuffer,
        layer L: Int,
        kvLayer: Int,
        step: Int,
        views: LayerPrefillQKVViews,
        messagesBuf: MTLBuffer?,
        startPosition: Int,
        tokenCount t: Int,
        slot: Int,
        eps: Float,
        numBlocks: inout UInt32,
        scratch: PrefillChunkScratchBuffers,
        timing: inout Inkling2PrefillTiming
    ) async throws {
        let D = UInt32(cfg.hiddenSize)
        let isFull = cfg.layerIsFull(kvLayer)
        let inNorm = views.inputNorm
        let postAttn = views.postAttention
        let dBytes = Int(D) * MemoryLayout<Float16>.stride
        let tDBytes = t * dBytes

        guard let attnRes = inklingAttnRes,
              let controller = inklingController,
              let inklingAttn,
              let inklingSConv,
              let inklingPrefillBlocks,
              let inklingPrefillMixOut,
              let inklingPrefillQIn,
              let inklingPrefillKIn,
              let inklingPrefillVIn,
              let inklingPrefillCtrlGateIn,
              let inklingPrefillCtrlGateOut,
              let inklingPrefillR,
              let inklingPrefillGate,
              let inklingPrefillSinks,
              let inklingSConvState,
              let elementwise,
              let kv else {
            throw ModelError.residentBufferWrapFailed
        }

        let layerStateOffset = kvLayer * 19968 * MemoryLayout<Float>.stride
        let kStateOffset = layerStateOffset
        let vStateOffset = layerStateOffset + 3 * 1024 * 4
        let attnStateOffset = layerStateOffset + 6 * 1024 * 4
        let mlpStateOffset = layerStateOffset + (6 * 1024 + 3 * 2304) * 4

        // 1. Layer input norm / AttnRes
        if L == 0 {
            try prefillRMS.encodeBF16W(commandBuffer: cb, x: scratch.hidden,
                                       weight: inNorm.buffer, weightOffset: Int(inNorm.offset),
                                       out: scratch.normed, t: UInt32(t), d: D, eps: eps)
        } else if isFull {
            let qry = try model.attnResAttnQuery(layer: L)
            try attnRes.encodePrefill(commandBuffer: cb, cur: scratch.hidden, blocks: inklingPrefillBlocks,
                                      queries: qry.buffer, queriesOffset: Int(qry.offset),
                                      out: inklingPrefillMixOut, numBlocks: numBlocks, numQueries: 3, d: D, t: UInt32(t))
            if let msg = messagesBuf {
                let roles = [(0, "attn"), (1, "k"), (2, "v")]
                for (idx, role) in roles {
                    let off = idx * tDBytes
                    let down = try model.controllerDown(layer: L, role: role)
                    let gain = try model.controllerGain(layer: L, role: role)
                    let forget = try model.controllerForget(layer: L, role: role)
                    try controller.encodePrepPrefill(commandBuffer: cb, cur: inklingPrefillMixOut, curOffset: off,
                                                     message: msg, messageOffset: off, gateIn: inklingPrefillCtrlGateIn, d: D, t: UInt32(t))
                    try controller.encodeDownPrefill(commandBuffer: cb, downWeight: down.buffer,
                                                     downWeightOffset: Int(down.offset), gateIn: inklingPrefillCtrlGateIn,
                                                     gateOut: inklingPrefillCtrlGateOut, d: D, t: UInt32(t))
                    try controller.encodeGainForgetBlendPrefill(commandBuffer: cb, cur: inklingPrefillMixOut, curOffset: off,
                                                                    message: msg, messageOffset: off,
                                                                    gateOut: inklingPrefillCtrlGateOut,
                                                                    gainWeight: gain.buffer, gainWeightOffset: Int(gain.offset),
                                                                    forgetWeight: forget.buffer, forgetWeightOffset: Int(forget.offset),
                                                                    d: D, t: UInt32(t))
                }
            }
            let kNormW = try model.kInputNorm(layer: L)
            let vNormW = try model.vInputNorm(layer: L)
            try prefillRMS.encodeBF16W(commandBuffer: cb, x: inklingPrefillMixOut, xOffset: 0,
                                       weight: inNorm.buffer, weightOffset: Int(inNorm.offset),
                                       out: inklingPrefillQIn, t: UInt32(t), d: D, eps: eps)
            try prefillRMS.encodeBF16W(commandBuffer: cb, x: inklingPrefillMixOut, xOffset: tDBytes,
                                       weight: kNormW.buffer, weightOffset: Int(kNormW.offset),
                                       out: inklingPrefillKIn, t: UInt32(t), d: D, eps: eps)
            try prefillRMS.encodeBF16W(commandBuffer: cb, x: inklingPrefillMixOut, xOffset: 2 * tDBytes,
                                       weight: vNormW.buffer, weightOffset: Int(vNormW.offset),
                                       out: inklingPrefillVIn, t: UInt32(t), d: D, eps: eps)
        } else {
            let qry = try model.attnResAttnQuery(layer: L)
            try attnRes.encodePrefill(commandBuffer: cb, cur: scratch.hidden, blocks: inklingPrefillBlocks,
                                      queries: qry.buffer, queriesOffset: Int(qry.offset),
                                      out: inklingPrefillMixOut, numBlocks: numBlocks, numQueries: 1, d: D, t: UInt32(t))
            if let msg = messagesBuf {
                let targets = [(0, "attn", inklingPrefillQIn), (1, "k", inklingPrefillKIn), (2, "v", inklingPrefillVIn)]
                for (idx, role, targetBuf) in targets {
                    let off = idx * tDBytes
                    let down = try model.controllerDown(layer: L, role: role)
                    let gain = try model.controllerGain(layer: L, role: role)
                    let forget = try model.controllerForget(layer: L, role: role)
                    blitCopy(commandBuffer: cb, from: inklingPrefillMixOut, fromOffset: 0, to: targetBuf, toOffset: 0, byteCount: tDBytes)
                    try controller.encodePrepPrefill(commandBuffer: cb, cur: targetBuf, curOffset: 0,
                                                     message: msg, messageOffset: off, gateIn: inklingPrefillCtrlGateIn, d: D, t: UInt32(t))
                    try controller.encodeDownPrefill(commandBuffer: cb, downWeight: down.buffer,
                                                     downWeightOffset: Int(down.offset), gateIn: inklingPrefillCtrlGateIn,
                                                     gateOut: inklingPrefillCtrlGateOut, d: D, t: UInt32(t))
                    try controller.encodeGainForgetBlendPrefill(commandBuffer: cb, cur: targetBuf, curOffset: 0,
                                                                    message: msg, messageOffset: off,
                                                                    gateOut: inklingPrefillCtrlGateOut,
                                                                    gainWeight: gain.buffer, gainWeightOffset: Int(gain.offset),
                                                                    forgetWeight: forget.buffer, forgetWeightOffset: Int(forget.offset),
                                                                    d: D, t: UInt32(t))
                    try prefillRMS.encodeBF16W(commandBuffer: cb, x: targetBuf,
                                               weight: inNorm.buffer, weightOffset: Int(inNorm.offset),
                                               out: targetBuf, t: UInt32(t), d: D, eps: eps)
                }
            } else {
                try prefillRMS.encodeBF16W(commandBuffer: cb, x: inklingPrefillMixOut,
                                           weight: inNorm.buffer, weightOffset: Int(inNorm.offset),
                                           out: scratch.normed, t: UInt32(t), d: D, eps: eps)
            }
        }

        let qInBuf = (isFull || messagesBuf != nil) ? inklingPrefillQIn : scratch.normed
        let kInBuf = (isFull || messagesBuf != nil) ? inklingPrefillKIn : scratch.normed
        let vInBuf = (isFull || messagesBuf != nil) ? inklingPrefillVIn : scratch.normed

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

        try encodeAffineProjection(commandBuffer: cb, family: .q, weightBits: model.qoProjectionWeightBits,
                                   weights: q, x: qInBuf, y: scratch.q, rows: 3072, columns: Int(D),
                                   tokenCount: t, xStrideElements: Int(D), yStrideElements: 3072, useTwoRowProjection: false)
        try encodeAffineProjection(commandBuffer: cb, family: .q, weightBits: model.qoProjectionWeightBits,
                                   weights: r, x: qInBuf, y: inklingPrefillR, rows: 384, columns: Int(D),
                                   tokenCount: t, xStrideElements: Int(D), yStrideElements: 384, useTwoRowProjection: false)
        try encodeAffineProjection(commandBuffer: cb, family: .q, weightBits: model.qoProjectionWeightBits,
                                   weights: gateAttn, x: qInBuf, y: inklingPrefillGate, rows: 3072, columns: Int(D),
                                   tokenCount: t, xStrideElements: Int(D), yStrideElements: 3072, useTwoRowProjection: false)

        try inklingAttn.encodeSinkProjPrefill(commandBuffer: cb, x: qInBuf,
                                              weights: sinkW.buffer, weightsOffset: Int(sinkW.offset),
                                              sinks: inklingPrefillSinks, t: UInt32(t))
        try inklingAttn.encodeQClipPrefill(commandBuffer: cb, q: scratch.q,
                                           scale: qClipW.buffer, scaleOffset: Int(qClipW.offset), t: UInt32(t),
                                           startPosition: UInt32(startPosition), isFullAttention: isFull)
        try inklingAttn.encodeRClipPrefill(commandBuffer: cb, r: inklingPrefillR,
                                           scale: rClipW.buffer, scaleOffset: Int(rClipW.offset), t: UInt32(t),
                                           startPosition: UInt32(startPosition), isFullAttention: isFull)

        try encodeAffineProjection(commandBuffer: cb, family: .kv, weightBits: model.kvProjectionWeightBits,
                                   weights: k, x: kInBuf, y: scratch.kStage, rows: 1024, columns: Int(D),
                                   tokenCount: t, xStrideElements: Int(D), yStrideElements: 1024, useTwoRowProjection: false)
        try encodeAffineProjection(commandBuffer: cb, family: .kv, weightBits: model.kvProjectionWeightBits,
                                   weights: v, x: vInBuf, y: scratch.vStage, rows: 1024, columns: Int(D),
                                   tokenCount: t, xStrideElements: Int(D), yStrideElements: 1024, useTwoRowProjection: false)

        if isFull, let dynTaps = inklingPrefillDynTaps {
            let kDynW = try model.kSConvWeightProj(layer: L)
            let vDynW = try model.vSConvWeightProj(layer: L)
            try bf16Projection.encodeTokens(commandBuffer: cb, weights: kDynW.buffer,
                                            weightsOffset: Int(kDynW.offset),
                                            x: kInBuf, y: dynTaps, m: 32, n: D, tokenCount: t)
            try inklingSConv.encodeDynamicPrefill(commandBuffer: cb, x: scratch.kStage,
                                                 staticWeight: kSConvW.buffer, staticWeightOffset: Int(kSConvW.offset),
                                                 dynamicTaps: dynTaps,
                                                 state: inklingSConvState, stateOffset: kStateOffset, channels: 1024, t: UInt32(t))
            try bf16Projection.encodeTokens(commandBuffer: cb, weights: vDynW.buffer,
                                            weightsOffset: Int(vDynW.offset),
                                            x: vInBuf, y: dynTaps, m: 32, n: D, tokenCount: t)
            try inklingSConv.encodeDynamicPrefill(commandBuffer: cb, x: scratch.vStage,
                                                 staticWeight: vSConvW.buffer, staticWeightOffset: Int(vSConvW.offset),
                                                 dynamicTaps: dynTaps,
                                                 state: inklingSConvState, stateOffset: vStateOffset, channels: 1024, t: UInt32(t))
        } else {
            try inklingSConv.encodePrefill(commandBuffer: cb, x: scratch.kStage,
                                          weight: kSConvW.buffer, weightOffset: Int(kSConvW.offset),
                                          state: inklingSConvState, stateOffset: kStateOffset, channels: 1024, t: UInt32(t))
            try inklingSConv.encodePrefill(commandBuffer: cb, x: scratch.vStage,
                                          weight: vSConvW.buffer, weightOffset: Int(vSConvW.offset),
                                          state: inklingSConvState, stateOffset: vStateOffset, channels: 1024, t: UInt32(t))
        }
        try inklingAttn.encodeKVPrepPrefill(commandBuffer: cb, k: scratch.kStage, v: scratch.vStage, t: UInt32(t))

        // Compact rings: a sliding layer keeps only its window between chunks,
        // so the chunk is read against the shared prompt-reading ring, laid out
        // exactly as this layer's own ring used to be (window + chunk rows,
        // each key at key % capacity). The window is staged in first and copied
        // back after attention; the kernels see the same rows at the same
        // places, so the output is unchanged.
        let compactRing = kv.usesCompactRings && !isFull
        let ringWindow = kv.layerSlidingWindowRows
        if compactRing {
            try kv.encodeRingTransfer(commandBuffer: cb, layer: kvLayer, slot: slot,
                                      keys: max(0, startPosition - ringWindow)..<startPosition,
                                      toPrefillRing: true)
        }
        let capacity = compactRing ? kv.prefillRingCapacity : kv.capacity(layer: kvLayer)
        let ringCap = compactRing ? kv.prefillRingCapacity : kv.ringCapacity(layer: kvLayer)
        let physicalStart = startPosition % capacity
        let firstSpan = min(t, capacity - physicalStart)
        // Where the chunk's rows `start..<start+count` go: this layer's own
        // store, or the shared ring while a compact ring reads the chunk.
        func chunkTarget(start: Int, count: Int) -> (key: KVView, value: KVView) {
            if compactRing {
                return kv.prefillRingRangeViews(layer: kvLayer, start: start, count: count, slot: slot)
            }
            return (kv.keyRangeView(layer: kvLayer, start: start, count: count, slot: slot),
                    kv.valueRangeView(layer: kvLayer, start: start, count: count, slot: slot))
        }
        // Copies (16-bit) or quantizes (8-bit) `count` staged rows from
        // `sourceRow` into `target`.
        func storeChunk(_ target: (key: KVView, value: KVView), sourceRow: Int, count: Int) throws {
            let sourceOffset = sourceRow * 1024 * 2
            if kv.keyPrecision.isQuantized {
                try encodeInklingKVQuantize(commandBuffer: cb, source: scratch.kStage,
                                            sourceOffset: sourceOffset, destination: target.key,
                                            tokenCount: count)
            } else {
                blitCopy(commandBuffer: cb, from: scratch.kStage, fromOffset: sourceOffset,
                         to: target.key.buffer, toOffset: target.key.offset, byteCount: count * 1024 * 2)
            }
            if kv.valuePrecision.isQuantized {
                try encodeInklingKVQuantize(commandBuffer: cb, source: scratch.vStage,
                                            sourceOffset: sourceOffset, destination: target.value,
                                            tokenCount: count)
            } else {
                blitCopy(commandBuffer: cb, from: scratch.vStage, fromOffset: sourceOffset,
                         to: target.value.buffer, toOffset: target.value.offset, byteCount: count * 1024 * 2)
            }
        }
        try storeChunk(chunkTarget(start: startPosition, count: firstSpan), sourceRow: 0, count: firstSpan)
        if firstSpan < t {
            let secondCount = t - firstSpan
            try storeChunk(chunkTarget(start: startPosition + firstSpan, count: secondCount),
                           sourceRow: firstSpan, count: secondCount)
        }

        // 3. Attention Execution
        let keyView: KVView
        let valueView: KVView
        if compactRing {
            (keyView, valueView) = kv.prefillRingViews(layer: kvLayer, slot: slot,
                                                       validTokenCount: startPosition + t)
        } else {
            keyView = kv.keyView(layer: kvLayer, slot: slot, validTokenCount: startPosition + t)
            valueView = kv.valueView(layer: kvLayer, slot: slot, validTokenCount: startPosition + t)
        }
        let relProjW = try model.relLogitsProj(layer: L)
        let window: UInt32 = isFull ? UInt32(startPosition + t) : 1024
        try inklingAttn.encodeAttnPrefill(commandBuffer: cb, q: scratch.q,
                                          kCache: keyView.buffer, kOffset: keyView.offset,
                                          vCache: valueView.buffer, vOffset: valueView.offset,
                                          r: inklingPrefillR,
                                          relProj: relProjW.buffer, relProjOffset: Int(relProjW.offset),
                                          sinks: inklingPrefillSinks,
                                          gate: inklingPrefillGate,
                                          out: scratch.attentionOutput,
                                          startPosition: UInt32(startPosition),
                                          window: window,
                                          t: UInt32(t),
                                          ringCap: UInt32(ringCap))
        if compactRing {
            // The window this chunk leaves behind goes back to the layer's ring.
            let end = startPosition + t
            try kv.encodeRingTransfer(commandBuffer: cb, layer: kvLayer, slot: slot,
                                      keys: max(0, end - ringWindow)..<end,
                                      toPrefillRing: false)
        }

        // 4. Output projection & Attn SConv
        let o = try model.oProj(layer: L)
        try encodeAffineProjection(commandBuffer: cb, family: .o, weightBits: model.qoProjectionWeightBits,
                                   weights: o, x: scratch.attentionOutput, y: scratch.denseX,
                                   rows: Int(D), columns: 3072, tokenCount: t,
                                   xStrideElements: 3072, yStrideElements: Int(D), useTwoRowProjection: false)

        let attnSConvW = try model.attnSConv(layer: L)
        try inklingSConv.encodePrefill(commandBuffer: cb, x: scratch.denseX,
                                      weight: attnSConvW.buffer, weightOffset: Int(attnSConvW.offset),
                                      state: inklingSConvState, stateOffset: attnStateOffset, channels: D, t: UInt32(t))

        // 5. Attention Exit
        if L % 6 == 0 {
            let blockIdx = L / 6
            blitCopy(commandBuffer: cb, from: scratch.hidden, fromOffset: 0,
                     to: inklingPrefillBlocks, toOffset: blockIdx * tDBytes, byteCount: tDBytes)
            numBlocks = UInt32(blockIdx + 1)
            blitCopy(commandBuffer: cb, from: scratch.denseX, fromOffset: 0,
                     to: scratch.hidden, toOffset: 0, byteCount: tDBytes)
        } else {
            try elementwise.encodeResidualAdd(commandBuffer: cb, hidden: scratch.hidden,
                                              delta: scratch.denseX, count: t * Int(D))
        }

        // 6. MLP AttnRes + PostAttn Norm
        let mlpQry = try model.attnResMlpQuery(layer: L)
        try attnRes.encodePrefill(commandBuffer: cb, cur: scratch.hidden, blocks: inklingPrefillBlocks,
                                  queries: mlpQry.buffer, queriesOffset: Int(mlpQry.offset),
                                  out: inklingPrefillMixOut, numBlocks: numBlocks, numQueries: 1, d: D, t: UInt32(t))
        if let msg = messagesBuf {
            let downFFN = try model.controllerDown(layer: L, role: "mlp")
            let gainFFN = try model.controllerGain(layer: L, role: "mlp")
            let forgetFFN = try model.controllerForget(layer: L, role: "mlp")
            try controller.encodePrepPrefill(commandBuffer: cb, cur: inklingPrefillMixOut, curOffset: 0,
                                             message: msg, messageOffset: 3 * tDBytes, gateIn: inklingPrefillCtrlGateIn, d: D, t: UInt32(t))
            try controller.encodeDownPrefill(commandBuffer: cb, downWeight: downFFN.buffer,
                                             downWeightOffset: Int(downFFN.offset), gateIn: inklingPrefillCtrlGateIn,
                                             gateOut: inklingPrefillCtrlGateOut, d: D, t: UInt32(t))
            try controller.encodeGainForgetBlendPrefill(commandBuffer: cb, cur: inklingPrefillMixOut, curOffset: 0,
                                                            message: msg, messageOffset: 3 * tDBytes,
                                                            gateOut: inklingPrefillCtrlGateOut,
                                                            gainWeight: gainFFN.buffer, gainWeightOffset: Int(gainFFN.offset),
                                                            forgetWeight: forgetFFN.buffer, forgetWeightOffset: Int(forgetFFN.offset),
                                                            d: D, t: UInt32(t))
        }
        try prefillRMS.encodeBF16W(commandBuffer: cb, x: inklingPrefillMixOut,
                                   weight: postAttn.buffer, weightOffset: Int(postAttn.offset),
                                   out: scratch.routedX, t: UInt32(t), d: D, eps: eps)

        // 7. Prefill MoE
        let tMark = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        try await encodeRoutedMoEPrefill(
            cb: &cb,
            layer: L,
            views: views,
            scratch: scratch,
            tokenCount: t,
            startPosition: startPosition,
            hiddenSize: Int(D),
            layerStart: tMark,
            routeNanos: &timing.routeNanos,
            tileNanos: &timing.tileNanos,
            tailNanos: &timing.tailNanos,
            activeExperts: &timing.activeExperts)

        // 8. MLP Short Conv & Add MoE output to hidden
        let mlpSConvW = try model.mlpSConv(layer: L)
        try inklingSConv.encodePrefill(commandBuffer: cb, x: scratch.h2,
                                      weight: mlpSConvW.buffer, weightOffset: Int(mlpSConvW.offset),
                                      state: inklingSConvState, stateOffset: mlpStateOffset, channels: D, t: UInt32(t))
        try elementwise.encodeResidualAdd(commandBuffer: cb, hidden: scratch.hidden,
                                          delta: scratch.h2, count: t * Int(D))
    }

    /// Complete chunked prefill pass for Inkling 2 Mini.
    ///
    /// lint:allow-long inkling2 prefill chunk orchestrator for prelude, looped core, and coda
    func executePrefillChunkInkling2(
        tokens: ArraySlice<Int32>,
        startPosition: Int,
        slot: Int = 0,
        outputMode: PrefillOutputMode,
        logits: MTLBuffer,
        scratch: PrefillChunkScratchBuffers,
        config: PrefillRuntimeConfig,
        writeFinalHead: Bool
    ) async throws {
        let t = tokens.count
        guard t > 0 else { return }
        let D = UInt32(cfg.hiddenSize)
        let eps = Float(cfg.rmsNormEps)
        let dBytes = Int(D) * MemoryLayout<Float16>.stride
        let tDBytes = t * dBytes

        try ensureInkling2PrefillBuffers(chunkTokens: t)
        guard let blocksBuf = inklingPrefillBlocks,
              let preludeBuf = inklingPrefillPrelude,
              let bankBuf = inklingPrefillBank,
              let bankOutBuf = inklingPrefillBankOut,
              let messagesBuf = inklingPrefillMessages,
              let attnRes = inklingAttnRes else {
            throw ModelError.residentBufferWrapFailed
        }

        if startPosition == 0, let sconvState = inklingSConvState {
            memset(sconvState.contents(), 0, 48 * 19968 * MemoryLayout<Float>.stride)
        }
        prefillChunkState.markDirty(startPosition: startPosition, tokenCount: t)
        let retains = Self.inklingChunkRetention
            && t < PrefillExpertStager.minimumChunkTokens(for: cfg.family)
        if retains { model.setRoutedExpertChunkRetention(true) }
        defer { if retains { model.setRoutedExpertChunkRetention(false) } }

        // Reused UInt32 token-ID buffer
        let tokenBytes = t * MemoryLayout<UInt32>.stride
        let tokenBuffer: MTLBuffer
        if let existing = prefillTokenBuffer, existing.length >= tokenBytes {
            tokenBuffer = existing
        } else {
            guard let made = ctx.device.makeBuffer(length: tokenBytes, options: .storageModeShared) else {
                throw ModelError.residentBufferWrapFailed
            }
            made.label = "prefill.tokenIDs"
            prefillTokenBuffer = made
            tokenBuffer = made
        }
        let rows = try model.embeddingRows(for: Array(tokens))
        let emb = rows.view
        tokenBuffer.contents().copyMemory(from: rows.ids, byteCount: tokenBytes)
        let embNorm = try model.embedNorm()

        guard var cb = ctx.queue.makeCommandBuffer() else {
            throw ModelError.residentBufferWrapFailed
        }

        try prefillEmbed.encode(commandBuffer: cb,
                                table: emb.buffer, tableOffset: Int(emb.offset),
                                scales: emb.buffer, scalesOffset: Int(emb.scaleOffset),
                                biases: emb.buffer, biasesOffset: Int(emb.biasOffset),
                                tokens: tokenBuffer, out: scratch.hidden,
                                t: UInt32(t), d: D, outScale: 1.0, vocab: rows.rowCount)
        try prefillRMS.encodeBF16W(commandBuffer: cb, x: scratch.hidden,
                                   weight: embNorm.buffer, weightOffset: Int(embNorm.offset),
                                   out: scratch.hidden, t: UInt32(t), d: D, eps: eps)
        // Image rows replace normalized embeddings and are not normalized.
        try encodeVisionEmbeddings(commandBuffer: cb, target: scratch.hidden,
                                   startPosition: startPosition, tokenCount: t)

        let layerViews = try makeLayerPrefillViews()
        var timing = Inkling2PrefillTiming()
        var numBlocks: UInt32 = 0
        var step = 0

        // Prelude: layers 0..<6
        for L in 0..<6 {
            try await runInkling2LayerPrefill(
                cb: &cb, layer: L, kvLayer: L, step: step, views: layerViews[L],
                messagesBuf: nil, startPosition: startPosition, tokenCount: t,
                slot: slot, eps: eps, numBlocks: &numBlocks, scratch: scratch, timing: &timing)
            step += 1
        }

        // Save prelude state: copy hidden -> preludeBuf
        blitCopy(commandBuffer: cb, from: scratch.hidden, to: preludeBuf, byteCount: tDBytes)

        // Looped Core: 3 passes over layers 6..<18
        for pass in 0..<3 {
            if pass > 0 {
                blitCopy(commandBuffer: cb, from: blocksBuf, fromOffset: 2 * tDBytes,
                         to: bankBuf, toOffset: 0, byteCount: tDBytes)
                blitCopy(commandBuffer: cb, from: scratch.hidden, to: bankOutBuf, byteCount: tDBytes)
                blitCopy(commandBuffer: cb, from: preludeBuf, to: scratch.hidden, byteCount: tDBytes)
                numBlocks = 1
            }

            for ip in 6..<18 {
                let loopI = ip - 6
                let slotLayer = pass == 0 ? ip : 24 + (pass - 1) * 12 + loopI
                var msgBuf: MTLBuffer? = nil
                if pass > 0 {
                    try attnRes.encodePrefill(commandBuffer: cb, cur: bankOutBuf, blocks: bankBuf,
                                              queries: self.inklingMsgQueries[loopI],
                                              out: messagesBuf, numBlocks: 1, numQueries: 4, d: D, t: UInt32(t))
                    msgBuf = messagesBuf
                }
                try await runInkling2LayerPrefill(
                    cb: &cb, layer: ip, kvLayer: slotLayer, step: step, views: layerViews[ip],
                    messagesBuf: msgBuf, startPosition: startPosition, tokenCount: t,
                    slot: slot, eps: eps, numBlocks: &numBlocks, scratch: scratch, timing: &timing)
                step += 1
            }
        }

        // Coda: layers 18..<24
        for ip in 18..<24 {
            try await runInkling2LayerPrefill(
                cb: &cb, layer: ip, kvLayer: ip, step: step, views: layerViews[ip],
                messagesBuf: nil, startPosition: startPosition, tokenCount: t,
                slot: slot, eps: eps, numBlocks: &numBlocks, scratch: scratch, timing: &timing)
            step += 1
        }

        // Output AttnRes mix (4 blocks + hidden with output_query)
        let outQry = try model.attnResOutputQuery()
        try attnRes.encodePrefill(commandBuffer: cb, cur: scratch.hidden, blocks: blocksBuf,
                                  queries: outQry.buffer, queriesOffset: Int(outQry.offset),
                                  out: scratch.hidden, numBlocks: 4, numQueries: 1, d: D, t: UInt32(t))

        // Final RMSNorm + LM Head Projection (only if writeFinalHead)
        if writeFinalHead {
            let useFusedHeadForThisToken = useFusedGreedyHead && outputMode == .greedyIfAvailable
            let fNorm = try model.finalNorm()
            let lm = try model.lmHead()
            let vocabUnpadded: UInt32 = UInt32(cfg.unpaddedVocabSize)
            let lastTokenOffset = (t - 1) * Int(D) * MemoryLayout<Float16>.stride

            if useFusedHeadForThisToken {
                try self.fusionHead.encodeGreedyDecode(
                    commandBuffer: cb,
                    hidden: scratch.hidden,
                    hiddenOffset: lastTokenOffset,
                    normWeight: fNorm.buffer, normOffset: Int(fNorm.offset),
                    weights: lm.buffer, weightsOffset: Int(lm.offset),
                    scales: lm.buffer, scalesOffset: Int(lm.scaleOffset),
                    biases: lm.buffer, biasesOffset: Int(lm.biasOffset),
                    outToken: self.greedyTokenBuf,
                    d: D, vocab: vocabUnpadded,
                    rmsEps: eps)
                cb.commit()
                try waitForCompletion(cb)
                self.lastGreedyToken = self.greedyTokenBuf.contents().load(as: UInt32.self)
            } else {
                try self.rms.encodeBF16W(commandBuffer: cb, x: scratch.hidden, xOffset: lastTokenOffset,
                                         weight: fNorm.buffer, weightOffset: Int(fNorm.offset),
                                         out: self.normed, d: D, eps: eps)
                try self.encodeHeadGEMV(commandBuffer: cb,
                                        weights: lm.buffer, weightsOffset: Int(lm.offset),
                                        scales: lm.buffer, scalesOffset: Int(lm.scaleOffset),
                                        biases: lm.buffer, biasesOffset: Int(lm.biasOffset),
                                        x: self.normed, y: logits,
                                        m: vocabUnpadded, n: D)
                cb.commit()
                try waitForCompletion(cb)
            }
            recordKernelGPU(role: "head_fused", cb)
        } else {
            cb.commit()
            try waitForCompletion(cb)
        }
    }
}
