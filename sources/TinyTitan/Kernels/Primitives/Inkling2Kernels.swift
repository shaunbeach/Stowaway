import Metal
import TinyTitanFormat

final class Inkling2AttnRes: Sendable {
    private let pipeline: MTLComputePipelineState

    init(context: MetalContext) throws {
        self.pipeline = try context.pipeline("inkling2_attn_res_decode")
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
        enc.endEncoding()
    }
}

final class Inkling2Controller: Sendable {
    private let psoPrep: MTLComputePipelineState
    private let psoBlend: MTLComputePipelineState
    private let bf16GEMV: BF16GEMV

    init(context: MetalContext) throws {
        self.psoPrep = try context.pipeline("inkling2_controller_prep")
        self.psoBlend = try context.pipeline("inkling2_controller_blend")
        self.bf16GEMV = try BF16GEMV(context: context)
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
}

final class Inkling2AttentionDecode: Sendable {
    private let psoQClip: MTLComputePipelineState
    private let psoRClip: MTLComputePipelineState
    private let psoKVPrep: MTLComputePipelineState
    private let psoSinkProj: MTLComputePipelineState
    private let psoAttnRel: MTLComputePipelineState

    init(context: MetalContext) throws {
        self.psoQClip = try context.pipeline("inkling2_q_clip")
        self.psoRClip = try context.pipeline("inkling2_r_clip")
        self.psoKVPrep = try context.pipeline("inkling2_kv_prep")
        self.psoSinkProj = try context.pipeline("inkling2_sink_proj")
        self.psoAttnRel = try context.pipeline("inkling2_attn_rel_decode")
    }

    func encodeQClip(commandBuffer: MTLCommandBuffer, q: MTLBuffer, scale: MTLBuffer, scaleOffset: Int = 0) throws {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { throw MetalError.commandEncoderFailed }
        enc.setComputePipelineState(psoQClip)
        enc.setBuffer(q, offset: 0, index: 0)
        enc.setBuffer(scale, offset: scaleOffset, index: 1)
        enc.dispatchThreads(MTLSize(width: 24, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 24, height: 1, depth: 1))
        enc.endEncoding()
    }

    func encodeRClip(commandBuffer: MTLCommandBuffer, r: MTLBuffer, scale: MTLBuffer, scaleOffset: Int = 0) throws {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { throw MetalError.commandEncoderFailed }
        enc.setComputePipelineState(psoRClip)
        enc.setBuffer(r, offset: 0, index: 0)
        enc.setBuffer(scale, offset: scaleOffset, index: 1)
        enc.dispatchThreads(MTLSize(width: 24, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 24, height: 1, depth: 1))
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

    func encodeSinkProj(commandBuffer: MTLCommandBuffer, x: MTLBuffer, weights: MTLBuffer, weightsOffset: Int = 0, sinks: MTLBuffer) throws {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { throw MetalError.commandEncoderFailed }
        enc.setComputePipelineState(psoSinkProj)
        enc.setBuffer(x, offset: 0, index: 0)
        enc.setBuffer(weights, offset: weightsOffset, index: 1)
        enc.setBuffer(sinks, offset: 0, index: 2)
        enc.dispatchThreads(MTLSize(width: 24, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 24, height: 1, depth: 1))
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
                    window: UInt32) throws {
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
        enc.setBytes(&pos, length: MemoryLayout<UInt32>.size, index: 8)
        enc.setBytes(&win, length: MemoryLayout<UInt32>.size, index: 9)
        enc.dispatchThreadgroups(MTLSize(width: 24, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.endEncoding()
    }
}

final class Inkling2SConv: Sendable {
    private let psoStatic: MTLComputePipelineState
    private let psoDynamic: MTLComputePipelineState

    init(context: MetalContext) throws {
        self.psoStatic = try context.pipeline("inkling2_sconv_static")
        self.psoDynamic = try context.pipeline("inkling2_sconv_dynamic")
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
}
