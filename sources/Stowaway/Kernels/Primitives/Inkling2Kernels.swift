import Metal
import StowawayFormat

final class Inkling2AttnRes: Sendable {
    private let pipeline: MTLComputePipelineState
    private let pipelinePrefill: MTLComputePipelineState

    init(context: MetalContext) throws {
        self.pipeline = try context.pipeline("inkling2_attn_res_decode")
        self.pipelinePrefill = try context.pipeline("inkling2_attn_res_prefill")
    }

    func encode(commandBuffer: MTLCommandBuffer,
                cur: MTLBuffer, curOffset: Int = 0,
                blocks: MTLBuffer, blocksOffset: Int = 0,
                queries: MTLBuffer, queriesOffset: Int = 0,
                out: MTLBuffer, outOffset: Int = 0,
                numBlocks: UInt32,
                numQueries: UInt32,
                d: UInt32) throws {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encodeInto(encoder: enc, cur: cur, curOffset: curOffset,
                   blocks: blocks, blocksOffset: blocksOffset,
                   queries: queries, queriesOffset: queriesOffset,
                   out: out, outOffset: outOffset,
                   numBlocks: numBlocks, numQueries: numQueries, d: d)
        enc.endEncoding()
    }

    func encodeInto(encoder enc: MTLComputeCommandEncoder,
                    cur: MTLBuffer, curOffset: Int = 0,
                    blocks: MTLBuffer, blocksOffset: Int = 0,
                    queries: MTLBuffer, queriesOffset: Int = 0,
                    out: MTLBuffer, outOffset: Int = 0,
                    numBlocks: UInt32,
                    numQueries: UInt32,
                    d: UInt32) {
        enc.setComputePipelineState(pipeline)
        enc.setBuffer(cur, offset: curOffset, index: 0)
        enc.setBuffer(blocks, offset: blocksOffset, index: 1)
        enc.setBuffer(queries, offset: queriesOffset, index: 2)
        enc.setBuffer(out, offset: outOffset, index: 3)
        var nb = numBlocks
        var dim = d
        enc.setBytes(&nb, length: MemoryLayout<UInt32>.size, index: 4)
        enc.setBytes(&dim, length: MemoryLayout<UInt32>.size, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: Int(numQueries), height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    func encodePrefill(commandBuffer: MTLCommandBuffer,
                       cur: MTLBuffer, curOffset: Int = 0,
                       blocks: MTLBuffer, blocksOffset: Int = 0,
                       queries: MTLBuffer, queriesOffset: Int = 0,
                       out: MTLBuffer, outOffset: Int = 0,
                       numBlocks: UInt32,
                       numQueries: UInt32,
                       d: UInt32,
                       t: UInt32) throws {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        enc.setComputePipelineState(pipelinePrefill)
        enc.setBuffer(cur, offset: curOffset, index: 0)
        enc.setBuffer(blocks, offset: blocksOffset, index: 1)
        enc.setBuffer(queries, offset: queriesOffset, index: 2)
        enc.setBuffer(out, offset: outOffset, index: 3)
        var nb = numBlocks
        var dim = d
        var tVar = t
        enc.setBytes(&nb, length: MemoryLayout<UInt32>.size, index: 4)
        enc.setBytes(&dim, length: MemoryLayout<UInt32>.size, index: 5)
        enc.setBytes(&tVar, length: MemoryLayout<UInt32>.size, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: Int(numQueries * t), height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.endEncoding()
    }
}

final class Inkling2Controller: Sendable {
    private let psoPrep: MTLComputePipelineState
    private let psoBlend: MTLComputePipelineState
    private let psoPrepPrefill: MTLComputePipelineState
    private let psoDownPrefill: MTLComputePipelineState
    private let psoGainForgetPrefill: MTLComputePipelineState
    private let psoBlendPrefill: MTLComputePipelineState
    private let psoGainForgetBlendPrefill: MTLComputePipelineState
    private let psoDownFused: MTLComputePipelineState
    private let psoGainForgetBlend: MTLComputePipelineState
    private let psoRmsPrep: MTLComputePipelineState
    private let psoDownBatch3: MTLComputePipelineState
    private let psoDownFast: MTLComputePipelineState
    private let psoGFBBatch3: MTLComputePipelineState
    private let bf16GEMV: BF16GEMV

    /// `STOWAWAY_INKLING_FUSED_CONTROLLER=0` runs the decode controllers as
    /// five dispatches again (prep, down, gain, forget, blend); the fused
    /// pair is bit-identical to them.
    static let fusedDecodeDefault =
        ProcessInfo.processInfo.environment["STOWAWAY_INKLING_FUSED_CONTROLLER"] != "0"

    init(context: MetalContext) throws {
        self.psoPrep = try context.pipeline("inkling2_controller_prep")
        self.psoBlend = try context.pipeline("inkling2_controller_blend")
        self.psoPrepPrefill = try context.pipeline("inkling2_controller_prep_prefill")
        self.psoDownPrefill = try context.pipeline("inkling2_controller_down_prefill")
        self.psoGainForgetPrefill = try context.pipeline("inkling2_controller_gain_forget_prefill")
        self.psoBlendPrefill = try context.pipeline("inkling2_controller_blend_prefill")
        self.psoGainForgetBlendPrefill = try context.pipeline("inkling2_controller_gain_forget_blend_prefill")
        self.psoDownFused = try context.pipeline("inkling2_controller_down_fused")
        self.psoGainForgetBlend = try context.pipeline("inkling2_controller_gain_forget_blend")
        self.psoRmsPrep = try context.pipeline("inkling2_controller_rms_prep")
        self.psoDownBatch3 = try context.pipeline("inkling2_controller_down_batch3")
        self.psoDownFast = try context.pipeline("inkling2_controller_down_fast")
        self.psoGFBBatch3 = try context.pipeline("inkling2_controller_gfb_batch3")
        self.bf16GEMV = try BF16GEMV(context: context)
    }

    /// One decode controller in two dispatches: gate = down @ [RMSNorm(cur),
    /// RMSNorm(message)], then cur blended in place with message through the
    /// gain and forget projections. Bit-identical to `encodePrep`,
    /// `encodeDown`, `encodeGain`, `encodeForget` and `encodeBlend`;
    /// `gateOut` holds the 64-wide gate in between.
    func encodeFused(commandBuffer: MTLCommandBuffer,
                     cur: MTLBuffer, curOffset: Int = 0,
                     message: MTLBuffer, messageOffset: Int = 0,
                     downWeight: MTLBuffer, downWeightOffset: Int = 0,
                     gainWeight: MTLBuffer, gainWeightOffset: Int = 0,
                     forgetWeight: MTLBuffer, forgetWeightOffset: Int = 0,
                     gateOut: MTLBuffer, gateOutOffset: Int = 0,
                     d: UInt32) throws {
        precondition(d.isMultiple(of: 32), "the fused down projection needs 2*D a multiple of 64")
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        var dim = d
        enc.setComputePipelineState(psoDownFused)
        enc.setBuffer(cur, offset: curOffset, index: 0)
        enc.setBuffer(message, offset: messageOffset, index: 1)
        enc.setBuffer(downWeight, offset: downWeightOffset, index: 2)
        enc.setBuffer(gateOut, offset: gateOutOffset, index: 3)
        enc.setBytes(&dim, length: MemoryLayout<UInt32>.size, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: 8, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.setComputePipelineState(psoGainForgetBlend)
        enc.setBuffer(cur, offset: curOffset, index: 0)
        enc.setBuffer(message, offset: messageOffset, index: 1)
        enc.setBuffer(gainWeight, offset: gainWeightOffset, index: 2)
        enc.setBuffer(forgetWeight, offset: forgetWeightOffset, index: 3)
        enc.setBuffer(gateOut, offset: gateOutOffset, index: 4)
        enc.setBytes(&dim, length: MemoryLayout<UInt32>.size, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (Int(d) + 7) / 8, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.endEncoding()
    }

    /// Batched 3-role attention controller (`attn`, `k`, `v`) inside an
    /// existing compute encoder: 1 RMS prep + 96-TG down_batch3 + 864-TG
    /// gfb_batch3 writing directly to `out0/out1/out2` (zero `blitCopy`,
    /// bit-identical to three `encodeFused` calls when `d % 64 == 0`).
    func encodeBatch3Into(
        encoder enc: MTLComputeCommandEncoder,
        cur: MTLBuffer, curOffset: Int = 0,
        message: MTLBuffer, messageOffset: Int = 0,
        down0: MTLBuffer, down0Offset: Int = 0,
        down1: MTLBuffer, down1Offset: Int = 0,
        down2: MTLBuffer, down2Offset: Int = 0,
        gain0: MTLBuffer, gain0Offset: Int = 0,
        gain1: MTLBuffer, gain1Offset: Int = 0,
        gain2: MTLBuffer, gain2Offset: Int = 0,
        forget0: MTLBuffer, forget0Offset: Int = 0,
        forget1: MTLBuffer, forget1Offset: Int = 0,
        forget2: MTLBuffer, forget2Offset: Int = 0,
        rmsScratch: MTLBuffer,
        gateOut: MTLBuffer,
        out0: MTLBuffer, out1: MTLBuffer, out2: MTLBuffer,
        d: UInt32,
        isFull: Bool
    ) {
        precondition(d.isMultiple(of: 64), "batched controller down needs D a multiple of 64")
        var dim = d
        var mode: UInt32 = isFull ? 2 : 1
        enc.setComputePipelineState(psoRmsPrep)
        enc.setBuffer(cur, offset: curOffset, index: 0)
        enc.setBuffer(message, offset: messageOffset, index: 1)
        enc.setBuffer(rmsScratch, offset: 0, index: 2)
        enc.setBytes(&dim, length: MemoryLayout<UInt32>.size, index: 3)
        enc.setBytes(&mode, length: MemoryLayout<UInt32>.size, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: isFull ? 6 : 4, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        var fullFlag: UInt32 = isFull ? 1 : 0
        enc.setComputePipelineState(psoDownBatch3)
        enc.setBuffer(cur, offset: curOffset, index: 0)
        enc.setBuffer(message, offset: messageOffset, index: 1)
        enc.setBuffer(down0, offset: down0Offset, index: 2)
        enc.setBuffer(down1, offset: down1Offset, index: 3)
        enc.setBuffer(down2, offset: down2Offset, index: 4)
        enc.setBuffer(rmsScratch, offset: 0, index: 5)
        enc.setBuffer(gateOut, offset: 0, index: 6)
        enc.setBytes(&dim, length: MemoryLayout<UInt32>.size, index: 7)
        enc.setBytes(&fullFlag, length: MemoryLayout<UInt32>.size, index: 8)
        enc.dispatchThreadgroups(MTLSize(width: 96, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

        enc.setComputePipelineState(psoGFBBatch3)
        enc.setBuffer(cur, offset: curOffset, index: 0)
        enc.setBuffer(message, offset: messageOffset, index: 1)
        enc.setBuffer(gain0, offset: gain0Offset, index: 2)
        enc.setBuffer(gain1, offset: gain1Offset, index: 3)
        enc.setBuffer(gain2, offset: gain2Offset, index: 4)
        enc.setBuffer(forget0, offset: forget0Offset, index: 5)
        enc.setBuffer(forget1, offset: forget1Offset, index: 6)
        enc.setBuffer(forget2, offset: forget2Offset, index: 7)
        enc.setBuffer(gateOut, offset: 0, index: 8)
        enc.setBuffer(out0, offset: 0, index: 9)
        enc.setBuffer(out1, offset: 0, index: 10)
        enc.setBuffer(out2, offset: 0, index: 11)
        enc.setBytes(&dim, length: MemoryLayout<UInt32>.size, index: 12)
        enc.setBytes(&fullFlag, length: MemoryLayout<UInt32>.size, index: 13)
        enc.dispatchThreadgroups(MTLSize(width: (Int(d) + 7) / 8, height: 3, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    /// High-occupancy single-role decode controller inside an existing compute
    /// encoder (2-TG RMS prep + 32-TG down_fast + gain_forget_blend, bit-identical).
    func encodeFusedFastInto(
        encoder enc: MTLComputeCommandEncoder,
        cur: MTLBuffer, curOffset: Int = 0,
        message: MTLBuffer, messageOffset: Int = 0,
        downWeight: MTLBuffer, downWeightOffset: Int = 0,
        gainWeight: MTLBuffer, gainWeightOffset: Int = 0,
        forgetWeight: MTLBuffer, forgetWeightOffset: Int = 0,
        rmsScratch: MTLBuffer,
        gateOut: MTLBuffer, gateOutOffset: Int = 0,
        d: UInt32
    ) {
        precondition(d.isMultiple(of: 64), "fast controller down needs D a multiple of 64")
        var dim = d
        var mode: UInt32 = 0
        enc.setComputePipelineState(psoRmsPrep)
        enc.setBuffer(cur, offset: curOffset, index: 0)
        enc.setBuffer(message, offset: messageOffset, index: 1)
        enc.setBuffer(rmsScratch, offset: 0, index: 2)
        enc.setBytes(&dim, length: MemoryLayout<UInt32>.size, index: 3)
        enc.setBytes(&mode, length: MemoryLayout<UInt32>.size, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: 2, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(psoDownFast)
        enc.setBuffer(cur, offset: curOffset, index: 0)
        enc.setBuffer(message, offset: messageOffset, index: 1)
        enc.setBuffer(downWeight, offset: downWeightOffset, index: 2)
        enc.setBuffer(rmsScratch, offset: 0, index: 3)
        enc.setBuffer(gateOut, offset: gateOutOffset, index: 4)
        enc.setBytes(&dim, length: MemoryLayout<UInt32>.size, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: 32, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

        enc.setComputePipelineState(psoGainForgetBlend)
        enc.setBuffer(cur, offset: curOffset, index: 0)
        enc.setBuffer(message, offset: messageOffset, index: 1)
        enc.setBuffer(gainWeight, offset: gainWeightOffset, index: 2)
        enc.setBuffer(forgetWeight, offset: forgetWeightOffset, index: 3)
        enc.setBuffer(gateOut, offset: gateOutOffset, index: 4)
        enc.setBytes(&dim, length: MemoryLayout<UInt32>.size, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (Int(d) + 7) / 8, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    /// Prepares `gateIn` [2 * D] by concatenating RMSNorm(cur) and RMSNorm(message).
    func encodePrep(commandBuffer: MTLCommandBuffer,
                    cur: MTLBuffer, curOffset: Int = 0,
                    message: MTLBuffer, messageOffset: Int = 0,
                    gateIn: MTLBuffer, gateInOffset: Int = 0,
                    d: UInt32) throws {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        enc.setComputePipelineState(psoPrep)
        enc.setBuffer(cur, offset: curOffset, index: 0)
        enc.setBuffer(message, offset: messageOffset, index: 1)
        enc.setBuffer(gateIn, offset: gateInOffset, index: 2)
        var dim = d
        enc.setBytes(&dim, length: MemoryLayout<UInt32>.size, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.endEncoding()
    }

    /// Prepares `gateIn` [T, 2 * D] for batched prefill across T tokens.
    func encodePrepPrefill(commandBuffer: MTLCommandBuffer,
                           cur: MTLBuffer, curOffset: Int = 0,
                           message: MTLBuffer, messageOffset: Int = 0,
                           gateIn: MTLBuffer, gateInOffset: Int = 0,
                           d: UInt32,
                           t: UInt32) throws {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        enc.setComputePipelineState(psoPrepPrefill)
        enc.setBuffer(cur, offset: curOffset, index: 0)
        enc.setBuffer(message, offset: messageOffset, index: 1)
        enc.setBuffer(gateIn, offset: gateInOffset, index: 2)
        var dim = d
        var tVar = t
        enc.setBytes(&dim, length: MemoryLayout<UInt32>.size, index: 3)
        enc.setBytes(&tVar, length: MemoryLayout<UInt32>.size, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: Int(t), height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.endEncoding()
    }

    /// Executes controller down projection: gate [64] = downWeight [64, 2*D] @ gateIn [2*D].
    func encodeDown(commandBuffer: MTLCommandBuffer,
                    downWeight: MTLBuffer, downWeightOffset: Int = 0,
                    gateIn: MTLBuffer, gateInOffset: Int = 0,
                    gateOut: MTLBuffer, gateOutOffset: Int = 0,
                    d: UInt32) throws {
        try bf16GEMV.encode(commandBuffer: commandBuffer,
                            weights: downWeight, weightsOffset: downWeightOffset,
                            x: gateIn, xOffset: gateInOffset,
                            y: gateOut, yOffset: gateOutOffset,
                            m: 64, n: 2 * d)
    }

    /// Executes controller down projection for T tokens: gateOut [T, 64] = downWeight @ gateIn [T, 2*D].
    func encodeDownPrefill(commandBuffer: MTLCommandBuffer,
                           downWeight: MTLBuffer, downWeightOffset: Int = 0,
                           gateIn: MTLBuffer, gateInOffset: Int = 0,
                           gateOut: MTLBuffer, gateOutOffset: Int = 0,
                           d: UInt32,
                           t: UInt32) throws {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        enc.setComputePipelineState(psoDownPrefill)
        enc.setBuffer(gateIn, offset: gateInOffset, index: 0)
        enc.setBuffer(downWeight, offset: downWeightOffset, index: 1)
        enc.setBuffer(gateOut, offset: gateOutOffset, index: 2)
        var dim = d
        var tVar = t
        enc.setBytes(&dim, length: MemoryLayout<UInt32>.size, index: 3)
        enc.setBytes(&tVar, length: MemoryLayout<UInt32>.size, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: (Int(t) + 3) / 4, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.endEncoding()
    }

    /// Executes controller gain projection: gainRaw [D] = gainWeight [D, 64] @ gateOut [64].
    func encodeGain(commandBuffer: MTLCommandBuffer,
                    gainWeight: MTLBuffer, gainWeightOffset: Int = 0,
                    gateOut: MTLBuffer, gateOutOffset: Int = 0,
                    gainRaw: MTLBuffer, gainRawOffset: Int = 0,
                    d: UInt32) throws {
        try bf16GEMV.encode(commandBuffer: commandBuffer,
                            weights: gainWeight, weightsOffset: gainWeightOffset,
                            x: gateOut, xOffset: gateOutOffset,
                            y: gainRaw, yOffset: gainRawOffset,
                            m: d, n: 64)
    }

    /// Executes controller gain projection for T tokens: gainRaw [T, D] = gainWeight @ gateOut [T, 64].
    func encodeGainPrefill(commandBuffer: MTLCommandBuffer,
                           gainWeight: MTLBuffer, gainWeightOffset: Int = 0,
                           gateOut: MTLBuffer, gateOutOffset: Int = 0,
                           gainRaw: MTLBuffer, gainRawOffset: Int = 0,
                           d: UInt32,
                           t: UInt32) throws {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        enc.setComputePipelineState(psoGainForgetPrefill)
        enc.setBuffer(gateOut, offset: gateOutOffset, index: 0)
        enc.setBuffer(gainWeight, offset: gainWeightOffset, index: 1)
        enc.setBuffer(gainRaw, offset: gainRawOffset, index: 2)
        var dim = d
        var tVar = t
        enc.setBytes(&dim, length: MemoryLayout<UInt32>.size, index: 3)
        enc.setBytes(&tVar, length: MemoryLayout<UInt32>.size, index: 4)
        let total = Int(t * d)
        let threads = 256
        let groups = (total + threads - 1) / threads
        enc.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
        enc.endEncoding()
    }

    /// Executes controller forget projection: forgetRaw [D] = forgetWeight [D, 64] @ gateOut [64].
    func encodeForget(commandBuffer: MTLCommandBuffer,
                      forgetWeight: MTLBuffer, forgetWeightOffset: Int = 0,
                      gateOut: MTLBuffer, gateOutOffset: Int = 0,
                      forgetRaw: MTLBuffer, forgetRawOffset: Int = 0,
                      d: UInt32) throws {
        try bf16GEMV.encode(commandBuffer: commandBuffer,
                            weights: forgetWeight, weightsOffset: forgetWeightOffset,
                            x: gateOut, xOffset: gateOutOffset,
                            y: forgetRaw, yOffset: forgetRawOffset,
                            m: d, n: 64)
    }

    /// Executes controller forget projection for T tokens: forgetRaw [T, D] = forgetWeight @ gateOut [T, 64].
    func encodeForgetPrefill(commandBuffer: MTLCommandBuffer,
                             forgetWeight: MTLBuffer, forgetWeightOffset: Int = 0,
                             gateOut: MTLBuffer, gateOutOffset: Int = 0,
                             forgetRaw: MTLBuffer, forgetRawOffset: Int = 0,
                             d: UInt32,
                             t: UInt32) throws {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        enc.setComputePipelineState(psoGainForgetPrefill)
        enc.setBuffer(gateOut, offset: gateOutOffset, index: 0)
        enc.setBuffer(forgetWeight, offset: forgetWeightOffset, index: 1)
        enc.setBuffer(forgetRaw, offset: forgetRawOffset, index: 2)
        var dim = d
        var tVar = t
        enc.setBytes(&dim, length: MemoryLayout<UInt32>.size, index: 3)
        enc.setBytes(&tVar, length: MemoryLayout<UInt32>.size, index: 4)
        let total = Int(t * d)
        let threads = 256
        let groups = (total + threads - 1) / threads
        enc.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
        enc.endEncoding()
    }

    /// Blends in place: cur = (1 - tanh(forgetRaw)) * cur + tanh(gainRaw) * message.
    func encodeBlend(commandBuffer: MTLCommandBuffer,
                     cur: MTLBuffer, curOffset: Int = 0,
                     message: MTLBuffer, messageOffset: Int = 0,
                     gainRaw: MTLBuffer, gainRawOffset: Int = 0,
                     forgetRaw: MTLBuffer, forgetRawOffset: Int = 0,
                     d: UInt32) throws {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        enc.setComputePipelineState(psoBlend)
        enc.setBuffer(cur, offset: curOffset, index: 0)
        enc.setBuffer(message, offset: messageOffset, index: 1)
        enc.setBuffer(gainRaw, offset: gainRawOffset, index: 2)
        enc.setBuffer(forgetRaw, offset: forgetRawOffset, index: 3)
        var dim = d
        enc.setBytes(&dim, length: MemoryLayout<UInt32>.size, index: 4)
        let threads = 256
        let groups = (Int(d) + threads - 1) / threads
        enc.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
        enc.endEncoding()
    }

    /// Gain, forget and blend for T tokens in one dispatch (bit-identical to
    /// `encodeGainPrefill`, `encodeForgetPrefill` and `encodeBlendPrefill`).
    func encodeGainForgetBlendPrefill(commandBuffer: MTLCommandBuffer,
                                      cur: MTLBuffer, curOffset: Int = 0,
                                      message: MTLBuffer, messageOffset: Int = 0,
                                      gateOut: MTLBuffer,
                                      gainWeight: MTLBuffer, gainWeightOffset: Int = 0,
                                      forgetWeight: MTLBuffer, forgetWeightOffset: Int = 0,
                                      d: UInt32,
                                      t: UInt32) throws {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        enc.setComputePipelineState(psoGainForgetBlendPrefill)
        enc.setBuffer(cur, offset: curOffset, index: 0)
        enc.setBuffer(message, offset: messageOffset, index: 1)
        enc.setBuffer(gateOut, offset: 0, index: 2)
        enc.setBuffer(gainWeight, offset: gainWeightOffset, index: 3)
        enc.setBuffer(forgetWeight, offset: forgetWeightOffset, index: 4)
        var dim = d
        var tVar = t
        enc.setBytes(&dim, length: MemoryLayout<UInt32>.size, index: 5)
        enc.setBytes(&tVar, length: MemoryLayout<UInt32>.size, index: 6)
        enc.dispatchThreads(MTLSize(width: Int(t * d), height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.endEncoding()
    }

    /// Blends in place for T tokens: cur = (1 - tanh(forgetRaw)) * cur + tanh(gainRaw) * message.
    func encodeBlendPrefill(commandBuffer: MTLCommandBuffer,
                            cur: MTLBuffer, curOffset: Int = 0,
                            message: MTLBuffer, messageOffset: Int = 0,
                            gainRaw: MTLBuffer, gainRawOffset: Int = 0,
                            forgetRaw: MTLBuffer, forgetRawOffset: Int = 0,
                            d: UInt32,
                            t: UInt32) throws {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        enc.setComputePipelineState(psoBlendPrefill)
        enc.setBuffer(cur, offset: curOffset, index: 0)
        enc.setBuffer(message, offset: messageOffset, index: 1)
        enc.setBuffer(gainRaw, offset: gainRawOffset, index: 2)
        enc.setBuffer(forgetRaw, offset: forgetRawOffset, index: 3)
        var dim = d
        var tVar = t
        enc.setBytes(&dim, length: MemoryLayout<UInt32>.size, index: 4)
        enc.setBytes(&tVar, length: MemoryLayout<UInt32>.size, index: 5)
        let total = Int(t * d)
        let threads = 256
        let groups = (total + threads - 1) / threads
        enc.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
        enc.endEncoding()
    }
}

final class Inkling2AttentionDecode: Sendable {
    private let psoQClip: MTLComputePipelineState
    private let psoRClip: MTLComputePipelineState
    private let psoKVPrep: MTLComputePipelineState
    private let psoSinkProj: MTLComputePipelineState
    private let psoAttnRel: MTLComputePipelineState

    private let psoQClipPrefill: MTLComputePipelineState
    private let psoRClipPrefill: MTLComputePipelineState
    private let psoKVPrepPrefill: MTLComputePipelineState
    private let psoSinkProjPrefill: MTLComputePipelineState
    private let psoAttnRelPrefill: MTLComputePipelineState
    private let psoAttnRelPrefillFlash: MTLComputePipelineState
    private let psoAttnRelDecodeSplit: MTLComputePipelineState
    private let psoAttnRelDecodeCombine: MTLComputePipelineState
    /// Pass 1 with one K/V load for the three query heads of a KV head. Only
    /// for an 8-bit cache: on 16-bit rows it measured no faster on full
    /// layers. Nil elsewhere, or where the GPU cannot run it.
    private let psoAttnRelDecodeSplitShared: MTLComputePipelineState?

    /// `kBits` and `vBits` are the K and V cache storage widths (16 or 8).
    /// The four attention kernels specialize independently on `FC_INKLING_K_BITS`
    /// (130) and `FC_INKLING_V_BITS` (131); at K16/V16 no constants are passed
    /// so the 16-bit path builds identically to before.
    convenience init(context: MetalContext, kvBits: Int) throws {
        try self.init(context: context, kBits: kvBits, vBits: kvBits)
    }

    init(context: MetalContext, kBits: Int = 16, vBits: Int = 16) throws {
        precondition((kBits == 16 || kBits == 8) && (vBits == 16 || vBits == 8),
                     "Inkling 2 K/V widths must each be 16 or 8")
        var kvConstants: [MetalFunctionConstant] = []
        if kBits == 8 {
            kvConstants.append(MetalFunctionConstant(index: 130, value: .uint32(8)))
        }
        if vBits == 8 {
            kvConstants.append(MetalFunctionConstant(index: 131, value: .uint32(8)))
        }
        self.psoQClip = try context.pipeline("inkling2_q_clip")
        self.psoRClip = try context.pipeline("inkling2_r_clip")
        self.psoKVPrep = try context.pipeline("inkling2_kv_prep")
        self.psoSinkProj = try context.pipeline("inkling2_sink_proj")
        self.psoAttnRel = try context.pipeline("inkling2_attn_rel_decode", constants: kvConstants)

        self.psoQClipPrefill = try context.pipeline("inkling2_q_clip_prefill")
        self.psoRClipPrefill = try context.pipeline("inkling2_r_clip_prefill")
        self.psoKVPrepPrefill = try context.pipeline("inkling2_kv_prep_prefill")
        self.psoSinkProjPrefill = try context.pipeline("inkling2_sink_proj_prefill")
        self.psoAttnRelPrefill = try context.pipeline("inkling2_attn_rel_prefill", constants: kvConstants)
        self.psoAttnRelPrefillFlash = try context.pipeline("inkling2_attn_rel_prefill_flash", constants: kvConstants)
        self.psoAttnRelDecodeSplit = try context.pipeline("inkling2_attn_rel_decode_split", constants: kvConstants)
        self.psoAttnRelDecodeCombine = try context.pipeline("inkling2_attn_rel_decode_combine")
        let shared = vBits == 8
            ? try context.pipeline("inkling2_attn_rel_decode_split_shared", constants: kvConstants)
            : nil
        self.psoAttnRelDecodeSplitShared = shared.flatMap {
            $0.threadExecutionWidth == 32 && $0.maxTotalThreadsPerThreadgroup >= 128 ? $0 : nil
        }
    }

    /// `position` and `isFullAttention` select the log-length scale the
    /// full-attention layers apply after the clip (`inkling2_log_tau`).
    func encodeQClip(commandBuffer: MTLCommandBuffer, q: MTLBuffer, scale: MTLBuffer, scaleOffset: Int = 0,
                position: UInt32, isFullAttention: Bool) throws {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { throw MetalError.commandEncoderFailed }
        enc.setComputePipelineState(psoQClip)
        enc.setBuffer(q, offset: 0, index: 0)
        enc.setBuffer(scale, offset: scaleOffset, index: 1)
        var pos = position
        var applyTau: UInt32 = isFullAttention ? 1 : 0
        enc.setBytes(&pos, length: MemoryLayout<UInt32>.size, index: 2)
        enc.setBytes(&applyTau, length: MemoryLayout<UInt32>.size, index: 3)
        enc.dispatchThreads(MTLSize(width: 24, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 24, height: 1, depth: 1))
        enc.endEncoding()
    }

    func encodeQClipPrefill(commandBuffer: MTLCommandBuffer, q: MTLBuffer, scale: MTLBuffer, scaleOffset: Int = 0, t: UInt32,
                       startPosition: UInt32, isFullAttention: Bool) throws {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { throw MetalError.commandEncoderFailed }
        enc.setComputePipelineState(psoQClipPrefill)
        enc.setBuffer(q, offset: 0, index: 0)
        enc.setBuffer(scale, offset: scaleOffset, index: 1)
        var tVar = t
        var start = startPosition
        var applyTau: UInt32 = isFullAttention ? 1 : 0
        enc.setBytes(&tVar, length: MemoryLayout<UInt32>.size, index: 2)
        enc.setBytes(&start, length: MemoryLayout<UInt32>.size, index: 3)
        enc.setBytes(&applyTau, length: MemoryLayout<UInt32>.size, index: 4)
        enc.dispatchThreads(MTLSize(width: 24 * Int(t), height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        enc.endEncoding()
    }

    /// `position` and `isFullAttention` select the log-length scale the
    /// full-attention layers apply after the clip (`inkling2_log_tau`).
    func encodeRClip(commandBuffer: MTLCommandBuffer, r: MTLBuffer, scale: MTLBuffer, scaleOffset: Int = 0,
                position: UInt32, isFullAttention: Bool) throws {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { throw MetalError.commandEncoderFailed }
        enc.setComputePipelineState(psoRClip)
        enc.setBuffer(r, offset: 0, index: 0)
        enc.setBuffer(scale, offset: scaleOffset, index: 1)
        var pos = position
        var applyTau: UInt32 = isFullAttention ? 1 : 0
        enc.setBytes(&pos, length: MemoryLayout<UInt32>.size, index: 2)
        enc.setBytes(&applyTau, length: MemoryLayout<UInt32>.size, index: 3)
        enc.dispatchThreads(MTLSize(width: 24, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 24, height: 1, depth: 1))
        enc.endEncoding()
    }

    func encodeRClipPrefill(commandBuffer: MTLCommandBuffer, r: MTLBuffer, scale: MTLBuffer, scaleOffset: Int = 0, t: UInt32,
                       startPosition: UInt32, isFullAttention: Bool) throws {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { throw MetalError.commandEncoderFailed }
        enc.setComputePipelineState(psoRClipPrefill)
        enc.setBuffer(r, offset: 0, index: 0)
        enc.setBuffer(scale, offset: scaleOffset, index: 1)
        var tVar = t
        var start = startPosition
        var applyTau: UInt32 = isFullAttention ? 1 : 0
        enc.setBytes(&tVar, length: MemoryLayout<UInt32>.size, index: 2)
        enc.setBytes(&start, length: MemoryLayout<UInt32>.size, index: 3)
        enc.setBytes(&applyTau, length: MemoryLayout<UInt32>.size, index: 4)
        enc.dispatchThreads(MTLSize(width: 24 * Int(t), height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        enc.endEncoding()
    }

    func encodeKVPrep(commandBuffer: MTLCommandBuffer, k: MTLBuffer, kOffset: Int = 0, v: MTLBuffer, vOffset: Int = 0) throws {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { throw MetalError.commandEncoderFailed }
        enc.setComputePipelineState(psoKVPrep)
        enc.setBuffer(k, offset: kOffset, index: 0)
        enc.setBuffer(v, offset: vOffset, index: 1)
        enc.dispatchThreads(MTLSize(width: 8, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 8, height: 1, depth: 1))
        enc.endEncoding()
    }

    func encodeKVPrepPrefill(commandBuffer: MTLCommandBuffer, k: MTLBuffer, kOffset: Int = 0, v: MTLBuffer, vOffset: Int = 0, t: UInt32) throws {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { throw MetalError.commandEncoderFailed }
        enc.setComputePipelineState(psoKVPrepPrefill)
        enc.setBuffer(k, offset: kOffset, index: 0)
        enc.setBuffer(v, offset: vOffset, index: 1)
        var tVar = t
        enc.setBytes(&tVar, length: MemoryLayout<UInt32>.size, index: 2)
        enc.dispatchThreads(MTLSize(width: 8 * Int(t), height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        enc.endEncoding()
    }

    func encodeSinkProj(commandBuffer: MTLCommandBuffer, x: MTLBuffer, weights: MTLBuffer, weightsOffset: Int = 0, sinks: MTLBuffer) throws {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { throw MetalError.commandEncoderFailed }
        enc.setComputePipelineState(psoSinkProj)
        enc.setBuffer(x, offset: 0, index: 0)
        enc.setBuffer(weights, offset: weightsOffset, index: 1)
        enc.setBuffer(sinks, offset: 0, index: 2)
        enc.dispatchThreads(MTLSize(width: 24, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 24, height: 1, depth: 1))
        enc.endEncoding()
    }

    func encodeSinkProjPrefill(commandBuffer: MTLCommandBuffer, x: MTLBuffer, weights: MTLBuffer, weightsOffset: Int = 0, sinks: MTLBuffer, t: UInt32) throws {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { throw MetalError.commandEncoderFailed }
        enc.setComputePipelineState(psoSinkProjPrefill)
        enc.setBuffer(x, offset: 0, index: 0)
        enc.setBuffer(weights, offset: weightsOffset, index: 1)
        enc.setBuffer(sinks, offset: 0, index: 2)
        var tVar = t
        enc.setBytes(&tVar, length: MemoryLayout<UInt32>.size, index: 3)
        enc.dispatchThreads(MTLSize(width: 24 * Int(t), height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        enc.endEncoding()
    }

    func encodeAttn(commandBuffer: MTLCommandBuffer,
                    q: MTLBuffer,
                    kCache: MTLBuffer, kOffset: Int = 0,
                    vCache: MTLBuffer, vOffset: Int = 0,
                    r: MTLBuffer,
                    relProj: MTLBuffer, relProjOffset: Int = 0,
                    sinks: MTLBuffer,
                    gate: MTLBuffer,
                    out: MTLBuffer,
                    position: UInt32,
                    window: UInt32,
                    ringCap: UInt32 = 0,
                    splitPartials: MTLBuffer? = nil) throws {
        if let splitPartials, Self.splitDecodeDefault {
            try encodeAttnSplit(commandBuffer: commandBuffer, q: q,
                                kCache: kCache, kOffset: kOffset, vCache: vCache, vOffset: vOffset,
                                r: r, relProj: relProj, relProjOffset: relProjOffset,
                                sinks: sinks, gate: gate, out: out, partials: splitPartials,
                                position: position, window: window, ringCap: ringCap)
            return
        }
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { throw MetalError.commandEncoderFailed }
        enc.setComputePipelineState(psoAttnRel)
        enc.setBuffer(q, offset: 0, index: 0)
        enc.setBuffer(kCache, offset: kOffset, index: 1)
        enc.setBuffer(vCache, offset: vOffset, index: 2)
        enc.setBuffer(r, offset: 0, index: 3)
        enc.setBuffer(relProj, offset: relProjOffset, index: 4)
        enc.setBuffer(sinks, offset: 0, index: 5)
        enc.setBuffer(gate, offset: 0, index: 6)
        enc.setBuffer(out, offset: 0, index: 7)
        var pos = position
        var win = window
        var ring = ringCap
        enc.setBytes(&pos, length: MemoryLayout<UInt32>.size, index: 8)
        enc.setBytes(&win, length: MemoryLayout<UInt32>.size, index: 9)
        enc.setBytes(&ring, length: MemoryLayout<UInt32>.size, index: 10)
        enc.dispatchThreadgroups(MTLSize(width: 24, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.endEncoding()
    }

    /// Bytes of the split-K decode scratch `encodeAttn` takes as
    /// `splitPartials`: 24 heads x 1,024 splits x (max, sum, 128 accumulators).
    static let splitPartialsBytes = 24 * 1024 * 130 * MemoryLayout<Float>.stride

    /// Decode attention runs split-K unless `STOWAWAY_INKLING_SPLIT_DECODE=0`
    /// selects the per-key kernel, which stays as the reference it is tested
    /// against.
    static let splitDecodeDefault: Bool =
        ProcessInfo.processInfo.environment["STOWAWAY_INKLING_SPLIT_DECODE"] != "0"

    /// An 8-bit cache's split-K pass 1 loads each key and value once for the
    /// three query heads that share it, bit-identically, unless
    /// `STOWAWAY_INKLING_SHARED_KV=0` selects the per-head kernel.
    static let sharedKVDecodeDefault: Bool =
        ProcessInfo.processInfo.environment["STOWAWAY_INKLING_SHARED_KV"] != "0"

    /// Split-K decode attention: `inkling2_attn_rel_decode_split` over chunks
    /// of at most 256 keys (more per chunk only past 262,144 visible keys, to
    /// stay within 1,024 splits), then `inkling2_attn_rel_decode_combine`.
    func encodeAttnSplit(commandBuffer: MTLCommandBuffer,
                         q: MTLBuffer,
                         kCache: MTLBuffer, kOffset: Int = 0,
                         vCache: MTLBuffer, vOffset: Int = 0,
                         r: MTLBuffer,
                         relProj: MTLBuffer, relProjOffset: Int = 0,
                         sinks: MTLBuffer,
                         gate: MTLBuffer,
                         out: MTLBuffer,
                         partials: MTLBuffer,
                         position: UInt32,
                         window: UInt32,
                         ringCap: UInt32 = 0,
                         sharedKV: Bool = Inkling2AttentionDecode.sharedKVDecodeDefault) throws {
        precondition(partials.length >= Self.splitPartialsBytes,
                     "encodeAttnSplit: partials must cover \(Self.splitPartialsBytes) bytes")
        let n = Int(position) + 1
        let visible = min(n, Int(window))
        let chunk = max(256, (visible + 1023) / 1024)
        precondition(chunk <= 256, "encodeAttnSplit: more than 262,144 visible keys")
        let splits = (visible + chunk - 1) / chunk
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { throw MetalError.commandEncoderFailed }
        let shared = sharedKV ? psoAttnRelDecodeSplitShared : nil
        enc.setComputePipelineState(shared ?? psoAttnRelDecodeSplit)
        enc.setBuffer(q, offset: 0, index: 0)
        enc.setBuffer(kCache, offset: kOffset, index: 1)
        enc.setBuffer(vCache, offset: vOffset, index: 2)
        enc.setBuffer(r, offset: 0, index: 3)
        enc.setBuffer(relProj, offset: relProjOffset, index: 4)
        enc.setBuffer(partials, offset: 0, index: 5)
        var pos = position
        var win = window
        var ring = ringCap
        var chunkVar = UInt32(chunk)
        enc.setBytes(&pos, length: MemoryLayout<UInt32>.size, index: 6)
        enc.setBytes(&win, length: MemoryLayout<UInt32>.size, index: 7)
        enc.setBytes(&ring, length: MemoryLayout<UInt32>.size, index: 8)
        enc.setBytes(&chunkVar, length: MemoryLayout<UInt32>.size, index: 9)
        enc.dispatchThreadgroups(MTLSize(width: splits, height: shared == nil ? 24 : 8, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.setComputePipelineState(psoAttnRelDecodeCombine)
        enc.setBuffer(partials, offset: 0, index: 0)
        enc.setBuffer(sinks, offset: 0, index: 1)
        enc.setBuffer(gate, offset: 0, index: 2)
        enc.setBuffer(out, offset: 0, index: 3)
        var splitsVar = UInt32(splits)
        enc.setBytes(&splitsVar, length: MemoryLayout<UInt32>.size, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: 24, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.endEncoding()
    }

    func encodeAttnPrefill(commandBuffer: MTLCommandBuffer,
                           q: MTLBuffer,
                           kCache: MTLBuffer, kOffset: Int = 0,
                           vCache: MTLBuffer, vOffset: Int = 0,
                           r: MTLBuffer,
                           relProj: MTLBuffer, relProjOffset: Int = 0,
                           sinks: MTLBuffer,
                           gate: MTLBuffer,
                           out: MTLBuffer,
                           startPosition: UInt32,
                           window: UInt32,
                           t: UInt32,
                           ringCap: UInt32 = 0,
                           tiled: Bool = Inkling2AttentionDecode.tiledPrefillDefault) throws {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { throw MetalError.commandEncoderFailed }
        enc.setComputePipelineState(tiled ? psoAttnRelPrefillFlash : psoAttnRelPrefill)
        enc.setBuffer(q, offset: 0, index: 0)
        enc.setBuffer(kCache, offset: kOffset, index: 1)
        enc.setBuffer(vCache, offset: vOffset, index: 2)
        enc.setBuffer(r, offset: 0, index: 3)
        enc.setBuffer(relProj, offset: relProjOffset, index: 4)
        enc.setBuffer(sinks, offset: 0, index: 5)
        enc.setBuffer(gate, offset: 0, index: 6)
        enc.setBuffer(out, offset: 0, index: 7)
        var pos = startPosition
        var win = window
        var tVar = t
        var ring = ringCap
        enc.setBytes(&pos, length: MemoryLayout<UInt32>.size, index: 8)
        enc.setBytes(&win, length: MemoryLayout<UInt32>.size, index: 9)
        enc.setBytes(&tVar, length: MemoryLayout<UInt32>.size, index: 10)
        enc.setBytes(&ring, length: MemoryLayout<UInt32>.size, index: 11)
        if tiled {
            enc.dispatchThreadgroups(MTLSize(width: (Int(t) + 7) / 8, height: 8, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 96, height: 1, depth: 1))
        } else {
            enc.dispatchThreadgroups(MTLSize(width: 24 * Int(t), height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
        enc.endEncoding()
    }

    /// Prefill attention runs the tiled (flash) kernel unless
    /// `STOWAWAY_INKLING_FLASH_PREFILL=0` selects the per-key kernel, which
    /// stays as the reference the tiled one is tested against.
    static let tiledPrefillDefault: Bool =
        ProcessInfo.processInfo.environment["STOWAWAY_INKLING_FLASH_PREFILL"] != "0"
}

final class Inkling2SConv: Sendable {
    private let psoStatic: MTLComputePipelineState
    private let psoStaticAddGated: MTLComputePipelineState
    private let psoAttnExit: MTLComputePipelineState
    private let psoDynamic: MTLComputePipelineState
    private let psoStaticPrefill: MTLComputePipelineState
    private let psoDynamicPrefill: MTLComputePipelineState

    init(context: MetalContext) throws {
        self.psoStatic = try context.pipeline("inkling2_sconv_static")
        self.psoStaticAddGated = try context.pipeline("inkling2_sconv_static_add_gated")
        self.psoAttnExit = try context.pipeline("inkling2_sconv_attn_exit")
        self.psoDynamic = try context.pipeline("inkling2_sconv_dynamic")
        self.psoStaticPrefill = try context.pipeline("inkling2_sconv_static_prefill")
        self.psoDynamicPrefill = try context.pipeline("inkling2_sconv_dynamic_prefill")
    }

    func encode(commandBuffer: MTLCommandBuffer,
                x: MTLBuffer, xOffset: Int = 0,
                weight: MTLBuffer, weightOffset: Int = 0,
                state: MTLBuffer, stateOffset: Int = 0,
                channels: UInt32) throws {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { throw MetalError.commandEncoderFailed }
        enc.setComputePipelineState(psoStatic)
        enc.setBuffer(x, offset: xOffset, index: 0)
        enc.setBuffer(weight, offset: weightOffset, index: 1)
        enc.setBuffer(state, offset: stateOffset, index: 2)
        var c = channels
        enc.setBytes(&c, length: MemoryLayout<UInt32>.size, index: 3)
        let threads = 256
        let groups = (Int(channels) + threads - 1) / threads
        enc.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
        enc.endEncoding()
    }

    func encodeStaticAddGated(commandBuffer: MTLCommandBuffer,
                              x: MTLBuffer, xOffset: Int = 0,
                              weight: MTLBuffer, weightOffset: Int = 0,
                              state: MTLBuffer, stateOffset: Int = 0,
                              hidden: MTLBuffer, hiddenOffset: Int = 0,
                              ioStatus: MTLBuffer, ioStatusOffset: Int = 0,
                              channels: UInt32) throws {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { throw MetalError.commandEncoderFailed }
        enc.setComputePipelineState(psoStaticAddGated)
        enc.setBuffer(x, offset: xOffset, index: 0)
        enc.setBuffer(weight, offset: weightOffset, index: 1)
        enc.setBuffer(state, offset: stateOffset, index: 2)
        enc.setBuffer(hidden, offset: hiddenOffset, index: 3)
        enc.setBuffer(ioStatus, offset: ioStatusOffset, index: 4)
        var c = channels
        enc.setBytes(&c, length: MemoryLayout<UInt32>.size, index: 5)
        let threads = 256
        let groups = (Int(channels) + threads - 1) / threads
        enc.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
        enc.endEncoding()
    }

    func encodeAttnExitInto(encoder enc: MTLComputeCommandEncoder,
                            x: MTLBuffer, xOffset: Int = 0,
                            weight: MTLBuffer, weightOffset: Int = 0,
                            state: MTLBuffer, stateOffset: Int = 0,
                            hidden: MTLBuffer, hiddenOffset: Int = 0,
                            blockDst: MTLBuffer, blockDstOffset: Int = 0,
                            channels: UInt32,
                            saveBlock: Bool) {
        enc.setComputePipelineState(psoAttnExit)
        enc.setBuffer(x, offset: xOffset, index: 0)
        enc.setBuffer(weight, offset: weightOffset, index: 1)
        enc.setBuffer(state, offset: stateOffset, index: 2)
        enc.setBuffer(hidden, offset: hiddenOffset, index: 3)
        enc.setBuffer(blockDst, offset: blockDstOffset, index: 4)
        var c = channels
        var sb: UInt32 = saveBlock ? 1 : 0
        enc.setBytes(&c, length: MemoryLayout<UInt32>.size, index: 5)
        enc.setBytes(&sb, length: MemoryLayout<UInt32>.size, index: 6)
        let threads = 256
        let groups = (Int(channels) + threads - 1) / threads
        enc.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
    }

    func encodePrefill(commandBuffer: MTLCommandBuffer,
                       x: MTLBuffer, xOffset: Int = 0,
                       weight: MTLBuffer, weightOffset: Int = 0,
                       state: MTLBuffer, stateOffset: Int = 0,
                       channels: UInt32,
                       t: UInt32) throws {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { throw MetalError.commandEncoderFailed }
        enc.setComputePipelineState(psoStaticPrefill)
        enc.setBuffer(x, offset: xOffset, index: 0)
        enc.setBuffer(weight, offset: weightOffset, index: 1)
        enc.setBuffer(state, offset: stateOffset, index: 2)
        var c = channels
        var tVar = t
        enc.setBytes(&c, length: MemoryLayout<UInt32>.size, index: 3)
        enc.setBytes(&tVar, length: MemoryLayout<UInt32>.size, index: 4)
        let threads = 256
        let groups = (Int(channels) + threads - 1) / threads
        enc.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
        enc.endEncoding()
    }

    func encodeDynamic(commandBuffer: MTLCommandBuffer,
                       x: MTLBuffer, xOffset: Int = 0,
                       staticWeight: MTLBuffer, staticWeightOffset: Int = 0,
                       dynamicTaps: MTLBuffer, dynamicTapsOffset: Int = 0,
                       state: MTLBuffer, stateOffset: Int = 0,
                       channels: UInt32 = 1024) throws {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { throw MetalError.commandEncoderFailed }
        enc.setComputePipelineState(psoDynamic)
        enc.setBuffer(x, offset: xOffset, index: 0)
        enc.setBuffer(staticWeight, offset: staticWeightOffset, index: 1)
        enc.setBuffer(dynamicTaps, offset: dynamicTapsOffset, index: 2)
        enc.setBuffer(state, offset: stateOffset, index: 3)
        var c = channels
        enc.setBytes(&c, length: MemoryLayout<UInt32>.size, index: 4)
        let threads = 256
        let groups = (Int(channels) + threads - 1) / threads
        enc.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
        enc.endEncoding()
    }

    func encodeDynamicPrefill(commandBuffer: MTLCommandBuffer,
                              x: MTLBuffer, xOffset: Int = 0,
                              staticWeight: MTLBuffer, staticWeightOffset: Int = 0,
                              dynamicTaps: MTLBuffer, dynamicTapsOffset: Int = 0,
                              state: MTLBuffer, stateOffset: Int = 0,
                              channels: UInt32 = 1024,
                              t: UInt32) throws {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { throw MetalError.commandEncoderFailed }
        enc.setComputePipelineState(psoDynamicPrefill)
        enc.setBuffer(x, offset: xOffset, index: 0)
        enc.setBuffer(staticWeight, offset: staticWeightOffset, index: 1)
        enc.setBuffer(dynamicTaps, offset: dynamicTapsOffset, index: 2)
        enc.setBuffer(state, offset: stateOffset, index: 3)
        var c = channels
        var tVar = t
        enc.setBytes(&c, length: MemoryLayout<UInt32>.size, index: 4)
        enc.setBytes(&tVar, length: MemoryLayout<UInt32>.size, index: 5)
        let threads = 256
        let groups = (Int(channels) + threads - 1) / threads
        enc.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
        enc.endEncoding()
    }
}
