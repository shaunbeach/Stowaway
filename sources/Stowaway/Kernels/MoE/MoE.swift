import Foundation
import StowawayFormat
import Metal

/// Packing helpers for the 32-bit self-tagged atomic router mailbox words:
/// `[31:24] = gen8 (1...255, 0 is uninitialized sentinel)` and `[23:0] = payload`.
public enum TaggedRouterWord {
    public static let payloadMask: UInt32 = 0x00FF_FFFF

    @inline(__always)
    public static func nextTag(after current: UInt8) -> UInt8 {
        current == 255 ? 1 : current &+ 1
    }

    @inline(__always)
    public static func pack(tag: UInt8, payload: UInt32) -> UInt32 {
        precondition(tag != 0, "tagged router word tag 0 is reserved as sentinel")
        return (UInt32(tag) << 24) | (payload & payloadMask)
    }

    @inline(__always)
    public static func unpackTag(_ word: UInt32) -> UInt8 {
        UInt8(truncatingIfNeeded: word >> 24)
    }

    @inline(__always)
    public static func unpackPayload(_ word: UInt32) -> UInt32 {
        word & payloadMask
    }

    @inline(__always)
    public static func packFloat32Halves(tag: UInt8, value: Float) -> (lo: UInt32, hi: UInt32) {
        let bits = value.bitPattern
        return (pack(tag: tag, payload: bits & 0xFFFF),
                pack(tag: tag, payload: bits >> 16))
    }

    @inline(__always)
    public static func unpackFloat32Halves(loPayload: UInt32, hiPayload: UInt32) -> Float {
        let bits = (loPayload & 0xFFFF) | ((hiPayload & 0xFFFF) << 16)
        return Float(bitPattern: bits)
    }

    @inline(__always)
    public static func wordCount(topK: Int, numExperts: Int,
                                 publishPrediction: Bool,
                                 publishTempo: Bool) -> Int {
        var count = topK
        if publishPrediction { count += topK }
        if publishTempo { count += topK + 2 * numExperts }
        return count
    }
}

@frozen
public struct MoEExpertOffsets {
    public var gateWOff: UInt32
    public var gateSOff: UInt32
    public var gateBOff: UInt32
    public var upWOff: UInt32
    public var upSOff: UInt32
    public var upBOff: UInt32
    public var downWOff: UInt32
    public var downSOff: UInt32
    public var downBOff: UInt32

    public init(gateWOff: UInt32, gateSOff: UInt32, gateBOff: UInt32,
                upWOff: UInt32, upSOff: UInt32, upBOff: UInt32,
                downWOff: UInt32, downSOff: UInt32, downBOff: UInt32) {
        self.gateWOff = gateWOff
        self.gateSOff = gateSOff
        self.gateBOff = gateBOff
        self.upWOff = upWOff
        self.upSOff = upSOff
        self.upBOff = upBOff
        self.downWOff = downWOff
        self.downSOff = downSOff
        self.downBOff = downBOff
    }
}

final class MoE {
    /// The largest expert count `encodeRouter` accepts, and therefore the size
    /// the router-logits scratch has to cover.
    ///
    /// The allocation and `encodeRouter`'s guard are two halves of one
    /// contract and must move together. They did not: the guard was raised to
    /// 512 "for Qwen3.8-Flash-Next" with a comment calling the old 256 "a
    /// conservative guard rather than a width limit", while the scratch stayed
    /// 256 floats. At 512 experts the router GEMV writes and the selector reads
    /// 2048 bytes through a 1024-byte `MTLBuffer` — out of bounds relative to
    /// the buffer's declared length, and non-faulting only because the driver's
    /// allocation is page-granular. That is undefined behaviour that happens to
    /// work, on a pinned model, on every layer and every token.
    static let maxRouterExperts = 512
    /// Experts one routed dispatch serves — the architecture's `topKExperts`,
    /// supplied at init. It sizes the routed argument buffer and every
    /// per-dispatch validation; nothing may assume the literal 8 (the
    /// Qwen3.5-MoE value) because Qwen3.8-Flash-Next routes top-10. The Metal
    /// side is currently compiled for k = 8 (`moe_phase2_reduce_k8` and the
    /// argument-buffer encoder length); init refuses anything else so a new
    /// k arrives as explicit kernel work, never as silent misexecution.
    let maxStreamedExperts: Int

    private let realDecodeD: UInt32
    private let realDecodeF: UInt32
    /// The k baked into the specialized pipelines. This was a constant 8 --
    /// the value every shipping model used -- which made the specialization
    /// silently wrong for a family that shares those hidden dimensions but
    /// routes to a different number of experts: phase 1 simply never wrote
    /// the slots past 8, and the reduce summed zeros for them. It is the
    /// model's own top-k now, and `useRealDecodeConstants` checks it.
    private let realDecodeTopK: UInt32
    private let realDecodeNumExperts: UInt32

    private let routerGemvPSO: MTLComputePipelineState
    private let routerGemvSpecializedPSO: MTLComputePipelineState
    private let routerSelectK8PSO: MTLComputePipelineState
    private let routerSelectK8SpecializedPSO: MTLComputePipelineState
    /// Used when top-k is not 8. The k8 kernel stays the golden path.
    private let routerSelectKNPSO: MTLComputePipelineState
    /// LFM2's sigmoid + selection-bias top-k.
    private let routerSelectSigmoidBiasPSO: MTLComputePipelineState
    /// One-simdgroup top-k for k != 8, same order as the serial kernel.
    /// Default on: both Qwen3.8 goldens are byte-identical with it, and it
    /// takes the router pair (real + next-layer probe) from 11.0 to 3.8
    /// ms/token because the serial kernel's insertion sort over 512 logits
    /// was the router's cost, not the GEMV. STOWAWAY_ROUTER_TOPK_SIMD=0 restores
    /// the serial kernel.
    private let routerSelectKNSimdPSO: MTLComputePipelineState?
    private let routerTopKSimd: Bool
    private let residencyClassifyPSO: MTLComputePipelineState
    private let gpuSelectExpertsPSO: MTLComputePipelineState
    private let taggedRouterPublishPSO: MTLComputePipelineState
    private let markWaitReachedPSO: MTLComputePipelineState
    private let phase1FunctionForArgEncoder: MTLFunction
    let routerLogits: MTLBuffer
    /// Raw-logit scratch for probe routers (next-layer prediction, traces), so
    /// they never overwrite the layer's own `routerLogits`.
    let predictionLogits: MTLBuffer
    private let phase1U16PSO: MTLComputePipelineState
    private let phase1U16SpecializedPSO: MTLComputePipelineState
    private let phase1SubsetU16PSO: MTLComputePipelineState
    private let phase1SubsetU16SpecializedPSO: MTLComputePipelineState
    private let phase2ReduceK8PSO: MTLComputePipelineState
    private let phase2ReduceK8SpecializedPSO: MTLComputePipelineState
    /// Used when top-k is not 8; the k8 kernels stay the golden path.
    private let phase2ReduceKNPSO: MTLComputePipelineState
    /// LFM2-shaped wide kernels; nil unless the runner asked for them.
    private let phase1WidePSO: MTLComputePipelineState?
    private let phase2WidePSO: MTLComputePipelineState?
    /// The wide kernels' NVFP4 twins, for layers whose experts are stored in
    /// the vendor's NVFP4 (see `moe_phase1_wide_gate_up_act_nvfp4`).
    private let phase1WideNVFP4PSO: MTLComputePipelineState?
    private let phase2WideNVFP4PSO: MTLComputePipelineState?
    private let identitySlots: MTLBuffer?
    /// GGUF-block expert kernels (`moe_*_gguf_<format>`), built the first time
    /// a layer in that format runs; most models never build one.
    private let ggufContext: MetalContext
    private let ggufConstants: [MetalFunctionConstant]
    private let ggufLock = NSLock()
    private var ggufPSOs: [String: MTLComputePipelineState] = [:]
    private let ggufIdentitySlots: MTLBuffer
    private let routedArgEncoder: MTLArgumentEncoder
    private let reusableRoutedArgBuffer: MTLBuffer
    private let alwaysReadyIOStatus: MTLBuffer

    /// The model's slot residency set, attached by the runner that owns this
    /// encoder; buffers it covers on `queue` need no `useResource`.
    var slotResidency: ExpertSlotResidencySet?
    private let queue: MTLCommandQueue

    func slotResidencyCovers(_ buffer: MTLBuffer) -> Bool {
        slotResidency?.covers(buffer, on: queue) ?? false
    }

    /// `specializedD`/`specializedF`/`specializedNumExperts` describe the
    /// production shape this instance specializes for (the specialized
    /// defaults 2816/704/128 predate Qwen-only support; Qwen 3.6 passes
    /// 2048/512/256). `siluActivation` selects the expert FFN activation
    /// (false = gelu_pytorch_tanh, true = silu).
    /// lint:allow-long a list of pipelines, each assigned to its own constant.
    init(context: MetalContext,
         routerTopKSimd: Bool = true,
         siluActivation: Bool = false,
         situActivation: Bool = false,
         routedWeightBits: Int = 4,
         routerWeightBits: Int = 8,
         eventGatedIO: Bool = false,
         specializedD: UInt32 = 2816,
         specializedF: UInt32 = 704,
         specializedNumExperts: UInt32 = 128,
         topKExperts: Int = 8,
         wideExpertKernels: Bool = false) throws {
        self.queue = context.queue
        self.routerTopKSimd = routerTopKSimd
        self.realDecodeD = specializedD
        self.realDecodeF = specializedF
        self.realDecodeTopK = UInt32(topKExperts)
        self.realDecodeNumExperts = specializedNumExperts
        // 16 is the argument buffer's blob-array extent (kMaxStreamedExperts
        // in moe.metal). Router select and phase-2 reduce both have k != 8
        // variants; see docs/studies/qwen38-flash-next-port.md.
        //
        // `0` is a real value: a dense model has no routed experts, so it has
        // no router to score and no routed FFN to run. The runtime is still
        // constructed -- the argument buffers are per-runner scratch and the
        // pipelines are built once here -- and every routed stage is skipped
        // when the model has no experts, so this specialization is never
        // dispatched. The shader's own arrays are sized by the fixed
        // `kMaxStreamedExperts` rather than by this constant, so a zero needs
        // no kernel variant.
        precondition((0...16).contains(topKExperts),
                     "top-\(topKExperts) exceeds the routed argument buffer's "
                         + "expert slots (16)")
        self.maxStreamedExperts = topKExperts
        precondition([4, 8].contains(routedWeightBits))
        // 16 means the router is unquantized bf16; the shader branches on it.
        precondition([4, 8, 16].contains(routerWeightBits))
        var activationConstants: [MetalFunctionConstant] = []
        if situActivation {
            activationConstants.append(MetalFunctionConstant(index: 7, value: .bool(true)))
        } else if siluActivation {
            activationConstants.append(MetalFunctionConstant(index: 4, value: .bool(true)))
        }
        let weightConstants = routedWeightBits == 4 ? [] : [
            MetalFunctionConstant(index: 5, value: .uint32(UInt32(routedWeightBits)))
        ]
        let ioConstants = [MetalFunctionConstant(index: 6, value: .bool(eventGatedIO))]
        let moeConstants: [MetalFunctionConstant] = [
            MetalFunctionConstant(index: 0, value: .uint32(specializedD)),
            MetalFunctionConstant(index: 1, value: .uint32(specializedF)),
            MetalFunctionConstant(index: 2, value: .uint32(realDecodeTopK)),
            MetalFunctionConstant(index: 3, value: .bool(true)),
        ] + activationConstants + weightConstants + ioConstants
        self.ggufContext = context
        self.ggufConstants = moeConstants
        var ggufIdentity = (0..<UInt32(16)).map { $0 }
        guard let ggufIdentitySlots = context.device.makeBuffer(
            bytes: &ggufIdentity, length: 16 * MemoryLayout<UInt32>.stride,
            options: .storageModeShared) else {
            throw MetalError.bufferAllocationFailed("moe gguf identity slots")
        }
        self.ggufIdentitySlots = ggufIdentitySlots
        let routerConstants: [MetalFunctionConstant] = [
            MetalFunctionConstant(index: 40, value: .uint32(specializedNumExperts)),
            MetalFunctionConstant(index: 41, value: .uint32(specializedD)),
            MetalFunctionConstant(index: 42, value: .uint32(realDecodeTopK)),
            MetalFunctionConstant(index: 43, value: .bool(true)),
            MetalFunctionConstant(index: 44, value: .uint32(UInt32(routerWeightBits))),
        ]
        let routerName = "router_gemv_r4"
        self.routerGemvPSO = try context.pipeline(
            routerName,
            constants: [MetalFunctionConstant(index: 44,
                                              value: .uint32(UInt32(routerWeightBits)))],
            maxTotalThreadsPerThreadgroup: 512)
        self.routerGemvSpecializedPSO = try context.pipeline(
            routerName,
            constants: routerConstants,
            maxTotalThreadsPerThreadgroup: 512)
        self.routerSelectK8PSO = try context.pipeline("router_topk_select_k8")
        self.routerSelectK8SpecializedPSO = try context.pipeline(
            "router_topk_select_k8",
            constants: routerConstants)
        self.routerSelectKNPSO = try context.pipeline("router_topk_select_kn")
        // The simdgroup form selects exactly what the serial kernel does
        // (tested against it); the serial one stays as that reference.
        self.routerSelectSigmoidBiasPSO = try context.pipeline("router_topk_select_sigmoid_bias_simd")
        self.routerSelectKNSimdPSO = try? context.pipeline("router_topk_select_kn_simd")
        self.residencyClassifyPSO = try context.pipeline("moe_classify_expert_residency")
        self.gpuSelectExpertsPSO = try context.pipeline("moe_gpu_select_experts")
        self.taggedRouterPublishPSO = try context.pipeline("moe_publish_tagged_router")
        self.markWaitReachedPSO = try context.pipeline("moe_mark_wait_reached")
        let phase1Name = routedWeightBits == 4
            ? "moe_phase1_gate_up_act_u16load" : "moe_affine_phase1_gate_up_act"
        let phase1SubsetName = routedWeightBits == 4
            ? "moe_phase1_gate_up_act_subset_u16load" : "moe_affine_phase1_gate_up_act_subset"
        let phase2Name = routedWeightBits == 4
            ? "moe_phase2_down_reduce_k8" : "moe_affine_phase2_down_reduce_k8"
        self.phase1U16PSO = try context.pipeline(
            phase1Name, constants: activationConstants + weightConstants + ioConstants)
        self.phase1U16SpecializedPSO = try context.pipeline(
            phase1Name,
            constants: moeConstants)
        self.phase1SubsetU16PSO = try context.pipeline(
            phase1SubsetName, constants: activationConstants + weightConstants + ioConstants)
        self.phase1SubsetU16SpecializedPSO = try context.pipeline(
            phase1SubsetName,
            constants: moeConstants)
        self.phase2ReduceK8PSO = try context.pipeline(
            phase2Name, constants: weightConstants + ioConstants)
        let phase2KNName = routedWeightBits == 4
            ? "moe_phase2_down_reduce_kn" : "moe_affine_phase2_down_reduce_kn"
        self.phase2ReduceKNPSO = try context.pipeline(
            phase2KNName, constants: weightConstants + ioConstants)
        self.phase2ReduceK8SpecializedPSO = try context.pipeline(
            phase2Name,
            constants: moeConstants)
        // Wide routed-expert kernels (uint4 128-bit loads): built when asked for.
        if wideExpertKernels, routedWeightBits == 4 {
            self.phase1WidePSO = try context.pipeline(
                "moe_phase1_wide_gate_up_act", constants: moeConstants)
            self.phase2WidePSO = try context.pipeline(
                "moe_phase2_wide_down_reduce", constants: moeConstants)
            self.phase1WideNVFP4PSO = try context.pipeline(
                "moe_phase1_wide_gate_up_act_nvfp4", constants: moeConstants)
            self.phase2WideNVFP4PSO = try context.pipeline(
                "moe_phase2_down_reduce_nvfp4", constants: moeConstants)
            var identity = (0..<UInt32(16)).map { $0 }
            self.identitySlots = context.device.makeBuffer(
                bytes: &identity, length: 16 * MemoryLayout<UInt32>.stride,
                options: .storageModeShared)
        } else {
            self.phase1WidePSO = nil
            self.phase2WidePSO = nil
            self.phase1WideNVFP4PSO = nil
            self.phase2WideNVFP4PSO = nil
            self.identitySlots = nil
        }

        guard let logits = context.device.makeBuffer(
            length: Int(Self.maxRouterExperts) * MemoryLayout<Float>.stride,
            options: .storageModeShared),
              let readyStatus = context.device.makeBuffer(
            length: MemoryLayout<UInt32>.stride,
            options: .storageModeShared),
              let phase1Function = context.library.makeFunction(name: phase1Name) else {
            throw MetalError.noDevice
        }
        self.routerLogits = logits
        guard let predictionLogits = context.device.makeBuffer(
            length: Int(Self.maxRouterExperts) * MemoryLayout<Float>.stride,
            options: .storageModeShared) else {
            throw MetalError.noDevice
        }
        self.predictionLogits = predictionLogits
        readyStatus.contents().storeBytes(of: UInt32(1), as: UInt32.self)
        self.alwaysReadyIOStatus = readyStatus
        self.phase1FunctionForArgEncoder = phase1Function
        self.routedArgEncoder = phase1Function.makeArgumentEncoder(bufferIndex: 0)
        guard let reusable = context.device.makeBuffer(
            length: routedArgEncoder.encodedLength,
            options: .storageModeShared) else {
            throw MetalError.noDevice
        }
        self.reusableRoutedArgBuffer = reusable
    }

    func encodeRouter(commandBuffer: MTLCommandBuffer,
                                   weights: MTLBuffer, weightsOffset: Int = 0,
                                   scales: MTLBuffer, scalesOffset: Int = 0,
                                   biases: MTLBuffer, biasesOffset: Int = 0,
                                   hidden: MTLBuffer,
                                   effectiveScale: MTLBuffer, effectiveScaleOffset: Int = 0,
                                   perExpertScale: MTLBuffer, perExpertScaleOffset: Int = 0,
                                   outIndices: MTLBuffer,
                                   outWeights: MTLBuffer,
                                   numExperts: UInt32,
                                   d: UInt32,
                                   topK: UInt32,
                                   selectionBias: (buffer: MTLBuffer, offset: Int)? = nil,
                                   routeScale: Float = 1.0,
                                   logits: MTLBuffer? = nil) throws {
        // Where the raw logits land. The layer's own router uses
        // `routerLogits`, which Tempo reads back to pick stand-ins; probe
        // routers (next-layer prediction, traces) must pass
        // `predictionLogits`, or they overwrite it with another layer's scores.
        let logitsScratch = logits ?? routerLogits
        precondition(d.isMultiple(of: UInt32(Quantization.groupSize)))
        // Expert ids are UInt32 end to end (ExpertResidencyTable) and the
        // kernels read num_experts dynamically, so the guard is a real width
        // limit on the scratch, not a conservative one: see `maxRouterExperts`.
        precondition(numExperts <= Self.maxRouterExperts,
                     "encodeRouter: numExperts \(numExperts) exceeds the router-logits scratch (\(Self.maxRouterExperts))")
        // The scratch is sized for the maximum above, but this is the check that
        // would have caught the two drifting apart in the first place.
        precondition(logitsScratch.length >= Int(numExperts) * MemoryLayout<Float>.stride,
                     "encodeRouter: logitsScratch must cover [numExperts] Float (allocated \(logitsScratch.length) bytes, need \(Int(numExperts) * MemoryLayout<Float>.stride))")
        precondition(topK == UInt32(maxStreamedExperts))
        // K16: `router_gemv_r4` multiplies every hidden element by
        // `effective_scale[idx]` and `router_topk_select_k8` multiplies every
        // weight by `per_expert_scale[expert]`. Qwen 3.6 has no router scale
        // tensors, so the runner synthesizes 1.0-filled buffers for both —
        // they must always be supplied with at least the addressed element
        // count, never nil/undersized, or the kernels read out of bounds.
        precondition(effectiveScale.length >= Int(d) * MemoryLayout<UInt16>.stride,
                     "encodeRouter: effectiveScale must cover [d] BF16 (runner synthesizes a 1.0 buffer for Qwen; the kernel always reads it)")
        precondition(perExpertScale.length >= Int(numExperts) * MemoryLayout<UInt16>.stride,
                     "encodeRouter: perExpertScale must cover [numExperts] BF16 (runner synthesizes a 1.0 buffer for Qwen; router_topk_select_k8 always dereferences it)")

        var expertCount = numExperts
        var dimension = d
        let useSpecialized = numExperts == realDecodeNumExperts
            && d == realDecodeD
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.setComputePipelineState(
            useSpecialized ? routerGemvSpecializedPSO : routerGemvPSO)
        encoder.setBuffer(weights, offset: weightsOffset, index: 0)
        encoder.setBuffer(scales, offset: scalesOffset, index: 1)
        encoder.setBuffer(biases, offset: biasesOffset, index: 2)
        encoder.setBuffer(hidden, offset: 0, index: 3)
        encoder.setBuffer(effectiveScale, offset: effectiveScaleOffset, index: 4)
        encoder.setBuffer(logitsScratch, offset: 0, index: 5)
        encoder.setBytes(&expertCount, length: MemoryLayout<UInt32>.stride, index: 6)
        encoder.setBytes(&dimension, length: MemoryLayout<UInt32>.stride, index: 7)
        encoder.dispatchThreadgroups(
            MTLSize(width: (Int(numExperts) + 3) / 4, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        encoder.endEncoding()

        guard let selector = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        if let selectionBias {
            // LFM2: sigmoid scores, biased selection, unbiased weights.
            precondition(selectionBias.buffer.length - selectionBias.offset
                            >= Int(numExperts) * MemoryLayout<Float>.stride,
                         "encodeRouter: selectionBias must cover [numExperts] fp32")
            precondition(numExperts <= 1024,
                         "encodeRouter: the simdgroup selector tracks at most 1024 experts")
            selector.setComputePipelineState(routerSelectSigmoidBiasPSO)
            selector.setBuffer(logitsScratch, offset: 0, index: 0)
            selector.setBuffer(selectionBias.buffer, offset: selectionBias.offset, index: 1)
            selector.setBuffer(outIndices, offset: 0, index: 2)
            selector.setBuffer(outWeights, offset: 0, index: 3)
            selector.setBytes(&expertCount, length: MemoryLayout<UInt32>.stride, index: 4)
            var k = UInt32(maxStreamedExperts)
            selector.setBytes(&k, length: MemoryLayout<UInt32>.stride, index: 5)
            var scale = routeScale
            selector.setBytes(&scale, length: MemoryLayout<Float>.stride, index: 6)
            selector.dispatchThreadgroups(
                MTLSize(width: 1, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            selector.endEncoding()
            return
        }
        // The one-simdgroup selector serves every k, k == 8 included: the k8
        // kernel is the same single-thread insertion sort, and the simd
        // kernel reproduces its order exactly (checked byte-identical on the
        // AgentWorld goldens, top-8 over 256 experts).
        let simdSelect = routerTopKSimd && expertCount <= 1024 && routerSelectKNSimdPSO != nil
        selector.setComputePipelineState(
            simdSelect ? routerSelectKNSimdPSO!
                : maxStreamedExperts == 8
                    ? (useSpecialized ? routerSelectK8SpecializedPSO : routerSelectK8PSO)
                    : routerSelectKNPSO)
        selector.setBuffer(logitsScratch, offset: 0, index: 0)
        selector.setBuffer(perExpertScale, offset: perExpertScaleOffset, index: 1)
        selector.setBuffer(outIndices, offset: 0, index: 2)
        selector.setBuffer(outWeights, offset: 0, index: 3)
        selector.setBytes(&expertCount, length: MemoryLayout<UInt32>.stride, index: 4)
        if maxStreamedExperts != 8 || simdSelect {
            var k = UInt32(maxStreamedExperts)
            selector.setBytes(&k, length: MemoryLayout<UInt32>.stride, index: 5)
        }
        selector.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        selector.endEncoding()
    }

    func makeRoutedArgumentBuffer(routedBlobs: [MTLBuffer],
                                         topK: UInt32,
                                         routedBufferOffsets: [Int]? = nil) -> MTLBuffer? {
        validate(routedBlobs: routedBlobs, topK: topK)
        guard let buffer = routedBlobs.first?.device.makeBuffer(
            length: routedArgEncoder.encodedLength,
            options: .storageModeShared) else {
            return nil
        }
        encodeRoutedArgumentBuffer(buffer, routedBlobs: routedBlobs,
                                   routedBufferOffsets: routedBufferOffsets)
        return buffer
    }

    func encodeResidencyClassification(
        commandBuffer: MTLCommandBuffer,
        topKIndices: MTLBuffer,
        residencyTable: MTLBuffer,
        hitCount: MTLBuffer,
        hitPositions: MTLBuffer,
        missCount: MTLBuffer,
        missPositions: MTLBuffer,
        missExperts: MTLBuffer,
        resolvedSlots: MTLBuffer,
        resolvedGenerations: MTLBuffer,
        topK: UInt32,
        numExperts: UInt32
    ) throws {
        precondition(topK <= UInt32(maxStreamedExperts))
        var topKValue = topK
        var expertCount = numExperts
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.setComputePipelineState(residencyClassifyPSO)
        encoder.setBuffer(topKIndices, offset: 0, index: 0)
        encoder.setBuffer(residencyTable, offset: 0, index: 1)
        encoder.setBuffer(hitCount, offset: 0, index: 2)
        encoder.setBuffer(hitPositions, offset: 0, index: 3)
        encoder.setBuffer(missCount, offset: 0, index: 4)
        encoder.setBuffer(missPositions, offset: 0, index: 5)
        encoder.setBuffer(missExperts, offset: 0, index: 6)
        encoder.setBuffer(resolvedSlots, offset: 0, index: 7)
        encoder.setBuffer(resolvedGenerations, offset: 0, index: 8)
        encoder.setBytes(&topKValue, length: MemoryLayout<UInt32>.stride, index: 9)
        encoder.setBytes(&expertCount, length: MemoryLayout<UInt32>.stride, index: 10)
        encoder.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        encoder.endEncoding()
    }

    struct GPUSelectParams {
        var numExperts: UInt32
        var topK: UInt32
        var slotCount: UInt32
        var minRank: UInt32
        var tempoEnabled: UInt32
        var sigmoidBiasMode: UInt32
        var knapsackEnabled: UInt32
        var regretPromote: UInt32
        var budget: Float
        var cliffMultiplier: Float
        var layerCapMultiplier: Float
        var hardRegretMult: Float
        var regretDecay: Float
    }

    func encodeGPUSelectExperts(
        commandBuffer: MTLCommandBuffer,
        topKIndices: MTLBuffer,
        topKWeights: MTLBuffer,
        routerLogits: MTLBuffer,
        selectionBias: MTLBuffer,
        selectionBiasOffset: Int = 0,
        residencyTable: MTLBuffer,
        slotAddresses: MTLBuffer,
        ghostRegret: MTLBuffer,
        ghostRegretOffset: Int = 0,
        routedArgOut: MTLBuffer,
        ioStatusOut: MTLBuffer,
        selectedOut: MTLBuffer,
        params: GPUSelectParams
    ) throws {
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        var p = params
        encoder.setComputePipelineState(gpuSelectExpertsPSO)
        encoder.setBuffer(topKIndices, offset: 0, index: 0)
        encoder.setBuffer(topKWeights, offset: 0, index: 1)
        encoder.setBuffer(routerLogits, offset: 0, index: 2)
        encoder.setBuffer(selectionBias, offset: selectionBiasOffset, index: 3)
        encoder.setBuffer(residencyTable, offset: 0, index: 4)
        encoder.setBuffer(slotAddresses, offset: 0, index: 5)
        encoder.setBuffer(ghostRegret, offset: ghostRegretOffset, index: 6)
        encoder.setBuffer(routedArgOut, offset: 0, index: 7)
        encoder.setBuffer(ioStatusOut, offset: 0, index: 8)
        encoder.setBuffer(selectedOut, offset: 0, index: 9)
        encoder.setBytes(&p, length: MemoryLayout<GPUSelectParams>.stride, index: 10)
        encoder.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        encoder.endEncoding()
    }

    /// Encodes phase-1 and phase-2 directly from a GPU-populated argument
    /// buffer (`moe_gpu_select_experts`) when `slotResidency` covers every
    /// cache slot on `queue` (so no per-slot `useResource` list is needed).
    func encodeRoutedGPUFastPath(
        commandBuffer: MTLCommandBuffer,
        routedArgBuffer: MTLBuffer,
        routedOffsets: MoEExpertOffsets,
        x: MTLBuffer,
        acts: MTLBuffer,
        routingWeights: MTLBuffer,
        residual: MTLBuffer,
        y: MTLBuffer,
        d: UInt32,
        f: UInt32,
        topK: UInt32,
        ioStatus: MTLBuffer,
        nvfp4: Bool = false,
        gguf: GGUFExpertFormats? = nil
    ) throws {
        precondition(topK == UInt32(maxStreamedExperts))
        precondition(slotResidency != nil, "GPU fast-path requires slotResidency on queue")
        try requireNVFP4Support(nvfp4, d: d, f: f, offsets: routedOffsets)
        if let gguf {
            try encodeGGUFPhase1(commandBuffer: commandBuffer, routedArgBuffer: routedArgBuffer,
                                 routedBlobs: [], routedOffsets: routedOffsets,
                                 x: x, xOffset: 0, acts: acts, actsOffset: 0,
                                 activeSlots: ggufIdentitySlots, activeCount: topK, d: d, f: f,
                                 ioStatus: ioStatus, ioStatusOffset: 0, format: gguf.gateUp)
        } else if useWideKernels(d: d, f: f, offsets: routedOffsets), let identitySlots {
            try encodeWidePhase1(commandBuffer: commandBuffer, routedArgBuffer: routedArgBuffer,
                                 routedBlobs: [], routedOffsets: routedOffsets,
                                 x: x, xOffset: 0, acts: acts, actsOffset: 0,
                                 activeSlots: identitySlots, activeCount: topK, d: d, f: f,
                                 ioStatus: ioStatus, ioStatusOffset: 0, nvfp4: nvfp4)
        } else {
            var dimension = d
            var intermediate = f
            var expertCount = topK
            guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
                throw MetalError.commandEncoderFailed
            }
            encoder.setComputePipelineState(
                useRealDecodeConstants(d: d, f: f) ? phase1U16SpecializedPSO : phase1U16PSO)
            encoder.setBuffer(routedArgBuffer, offset: 0, index: 0)
            var offsets = routedOffsets
            encoder.setBytes(&offsets, length: MemoryLayout<MoEExpertOffsets>.stride, index: 1)
            encoder.setBuffer(x, offset: 0, index: 2)
            encoder.setBuffer(acts, offset: 0, index: 3)
            encoder.setBytes(&dimension, length: MemoryLayout<UInt32>.stride, index: 4)
            encoder.setBytes(&intermediate, length: MemoryLayout<UInt32>.stride, index: 5)
            encoder.setBytes(&expertCount, length: MemoryLayout<UInt32>.stride, index: 6)
            encoder.setBuffer(ioStatus, offset: 0, index: 7)
            encoder.dispatchThreadgroups(
                MTLSize(width: (Int(topK * f) + 15) / 16, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
            encoder.endEncoding()
        }
        try encodeRoutedPhase2Body(commandBuffer: commandBuffer,
                                   routedArgBuffer: routedArgBuffer,
                                   routedBlobs: [],
                                   routedOffsets: routedOffsets,
                                   acts: acts, actsOffset: 0,
                                   routingWeights: routingWeights, routingWeightsOffset: 0,
                                   residual: residual, residualOffset: 0,
                                   y: y, yOffset: 0,
                                   d: d, f: f,
                                   ioStatus: ioStatus, ioStatusOffset: 0,
                                   nvfp4: nvfp4, gguf: gguf)
    }

    /// Creates a dedicated argument encoder for a background worker thread so
    /// argument-buffer updates never contend with the main encoding thread.
    func makeWorkerArgumentEncoder() -> MTLArgumentEncoder {
        phase1FunctionForArgEncoder.makeArgumentEncoder(bufferIndex: 0)
    }

    /// Re-encodes an argument buffer using a caller-owned `MTLArgumentEncoder`.
    static func writeRoutedArgumentBuffer(encoder: MTLArgumentEncoder,
                                          buffer: MTLBuffer,
                                          routedBlobs: [MTLBuffer],
                                          routedBufferOffsets: [Int]?) {
        encoder.setArgumentBuffer(buffer, offset: 0)
        for (index, blob) in routedBlobs.enumerated() {
            encoder.setBuffer(blob, offset: routedBufferOffsets?[index] ?? 0, index: index)
        }
    }

    struct TaggedRouterPublishParams {
        var tagShifted: UInt32
        var topK: UInt32
        var numExperts: UInt32
        var publishPrediction: UInt32
        var publishTempo: UInt32
    }

    /// Publishes router outputs as self-tagged 32-bit atomic words into shared
    /// memory right after `encodeRouter` inside the same command buffer.
    func encodeTaggedRouterPublish(
        commandBuffer: MTLCommandBuffer,
        topKIndices: MTLBuffer,
        topKWeights: MTLBuffer,
        routerLogits: MTLBuffer,
        predictionIndices: MTLBuffer,
        mailbox: MTLBuffer,
        mailboxOffset: Int = 0,
        tag: UInt8,
        topK: UInt32,
        numExperts: UInt32,
        publishPrediction: Bool,
        publishTempo: Bool
    ) throws {
        precondition(tag != 0, "tagged router publish requires non-zero generation tag")
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        var params = TaggedRouterPublishParams(
            tagShifted: UInt32(tag) << 24,
            topK: topK,
            numExperts: numExperts,
            publishPrediction: publishPrediction ? 1 : 0,
            publishTempo: publishTempo ? 1 : 0)
        encoder.setComputePipelineState(taggedRouterPublishPSO)
        encoder.setBuffer(topKIndices, offset: 0, index: 0)
        encoder.setBuffer(topKWeights, offset: 0, index: 1)
        encoder.setBuffer(routerLogits, offset: 0, index: 2)
        encoder.setBuffer(predictionIndices, offset: 0, index: 3)
        encoder.setBuffer(mailbox, offset: mailboxOffset, index: 4)
        encoder.setBytes(&params, length: MemoryLayout<TaggedRouterPublishParams>.stride, index: 5)
        encoder.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        encoder.endEncoding()
    }

    /// Profiler-only marker right before `encodeWaitForEvent`.
    func encodeMarkWaitReached(
        commandBuffer: MTLCommandBuffer,
        waitReachedBuffer: MTLBuffer,
        waitReachedOffset: Int = 0,
        sequence: UInt32
    ) throws {
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        var seq = sequence
        encoder.setComputePipelineState(markWaitReachedPSO)
        encoder.setBuffer(waitReachedBuffer, offset: waitReachedOffset, index: 0)
        encoder.setBytes(&seq, length: MemoryLayout<UInt32>.stride, index: 1)
        encoder.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
        encoder.endEncoding()
    }

    /// An argument buffer with no views encoded yet, for callers that
    /// re-encode per use via `writeRoutedArgumentBuffer`.
    func makeEmptyRoutedArgumentBuffer(device: MTLDevice) -> MTLBuffer? {
        device.makeBuffer(length: routedArgEncoder.encodedLength,
                          options: .storageModeShared)
    }

    /// Re-encode the views of an argument buffer created by
    /// `makeRoutedArgumentBuffer`. The caller owns the hazard: the buffer must
    /// not be rewritten while a committed command still reads it.
    func writeRoutedArgumentBuffer(_ buffer: MTLBuffer,
                                   routedBlobs: [MTLBuffer],
                                   topK: UInt32,
                                   routedBufferOffsets: [Int]? = nil) {
        validate(routedBlobs: routedBlobs, topK: topK)
        encodeRoutedArgumentBuffer(buffer, routedBlobs: routedBlobs,
                                   routedBufferOffsets: routedBufferOffsets)
    }

    func makeReusedRoutedArgumentBuffer(routedBlobs: [MTLBuffer],
                                               topK: UInt32,
                                               routedBufferOffsets: [Int]? = nil) -> MTLBuffer {
        validate(routedBlobs: routedBlobs, topK: topK)
        encodeRoutedArgumentBuffer(reusableRoutedArgBuffer, routedBlobs: routedBlobs,
                                   routedBufferOffsets: routedBufferOffsets)
        return reusableRoutedArgBuffer
    }

    func encodeRoutedPersistentPhase1U16Load(
        commandBuffer: MTLCommandBuffer,
        routedArgBuffer: MTLBuffer,
        routedBlobs: [MTLBuffer],
        routedOffsets: MoEExpertOffsets,
        x: MTLBuffer,
        xOffset: Int = 0,
        acts: MTLBuffer,
        actsOffset: Int = 0,
        d: UInt32,
        f: UInt32,
        topK: UInt32,
        ioStatus: MTLBuffer? = nil,
        ioStatusOffset: Int = 0,
        nvfp4: Bool = false,
        gguf: GGUFExpertFormats? = nil
    ) throws {
        validate(routedBlobs: routedBlobs, topK: topK)
        try requireNVFP4Support(nvfp4, d: d, f: f, offsets: routedOffsets)
        if let gguf {
            try encodeGGUFPhase1(commandBuffer: commandBuffer, routedArgBuffer: routedArgBuffer,
                                 routedBlobs: routedBlobs, routedOffsets: routedOffsets,
                                 x: x, xOffset: xOffset, acts: acts, actsOffset: actsOffset,
                                 activeSlots: ggufIdentitySlots, activeCount: topK, d: d, f: f,
                                 ioStatus: ioStatus, ioStatusOffset: ioStatusOffset,
                                 format: gguf.gateUp)
            return
        }
        if useWideKernels(d: d, f: f, offsets: routedOffsets), let identitySlots {
            try encodeWidePhase1(commandBuffer: commandBuffer, routedArgBuffer: routedArgBuffer,
                                 routedBlobs: routedBlobs, routedOffsets: routedOffsets,
                                 x: x, xOffset: xOffset, acts: acts, actsOffset: actsOffset,
                                 activeSlots: identitySlots, activeCount: topK, d: d, f: f,
                                 ioStatus: ioStatus, ioStatusOffset: ioStatusOffset,
                                 nvfp4: nvfp4)
            return
        }
        var dimension = d
        var intermediate = f
        var expertCount = topK
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.setComputePipelineState(
            useRealDecodeConstants(d: d, f: f)
                ? phase1U16SpecializedPSO
                : phase1U16PSO)
        encoder.setBuffer(routedArgBuffer, offset: 0, index: 0)
        for buffer in routedBlobs where !slotResidencyCovers(buffer) {
            encoder.useResource(buffer, usage: .read)
        }
        var offsets = routedOffsets
        encoder.setBytes(&offsets, length: MemoryLayout<MoEExpertOffsets>.stride, index: 1)
        encoder.setBuffer(x, offset: xOffset, index: 2)
        encoder.setBuffer(acts, offset: actsOffset, index: 3)
        encoder.setBytes(&dimension, length: MemoryLayout<UInt32>.stride, index: 4)
        encoder.setBytes(&intermediate, length: MemoryLayout<UInt32>.stride, index: 5)
        encoder.setBytes(&expertCount, length: MemoryLayout<UInt32>.stride, index: 6)
        encoder.setBuffer(ioStatus ?? alwaysReadyIOStatus,
                          offset: ioStatus == nil ? 0 : ioStatusOffset,
                          index: 7)
        // Phase-1 uses 16 rows per threadgroup (threadgroup-staged x), so the
        // dispatch is (topK*f)/16 groups of 512 threads.
        encoder.dispatchThreadgroups(
            MTLSize(width: (Int(topK * f) + 15) / 16, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
        encoder.endEncoding()
    }

    func encodeRoutedPersistentPhase1SubsetU16Load(
        commandBuffer: MTLCommandBuffer,
        routedArgBuffer: MTLBuffer,
        routedBlobs: [MTLBuffer],
        routedOffsets: MoEExpertOffsets,
        x: MTLBuffer,
        acts: MTLBuffer,
        activeSlots: MTLBuffer,
        activeSlotIndices: [UInt32],
        activeCount: UInt32,
        d: UInt32,
        f: UInt32,
        topK: UInt32,
        ioStatus: MTLBuffer? = nil,
        ioStatusOffset: Int = 0,
        nvfp4: Bool = false,
        gguf: GGUFExpertFormats? = nil
    ) throws {
        guard activeCount > 0 else { return }
        validate(routedBlobs: routedBlobs, topK: topK)
        precondition(activeSlotIndices.count == Int(activeCount))
        try requireNVFP4Support(nvfp4, d: d, f: f, offsets: routedOffsets)
        if let gguf {
            try encodeGGUFPhase1(commandBuffer: commandBuffer, routedArgBuffer: routedArgBuffer,
                                 routedBlobs: activeSlotIndices.map { routedBlobs[Int($0)] },
                                 routedOffsets: routedOffsets, x: x, xOffset: 0,
                                 acts: acts, actsOffset: 0, activeSlots: activeSlots,
                                 activeCount: activeCount, d: d, f: f,
                                 ioStatus: ioStatus, ioStatusOffset: ioStatusOffset,
                                 format: gguf.gateUp)
            return
        }
        if useWideKernels(d: d, f: f, offsets: routedOffsets) {
            try encodeWidePhase1(commandBuffer: commandBuffer, routedArgBuffer: routedArgBuffer,
                                 routedBlobs: activeSlotIndices.map { routedBlobs[Int($0)] },
                                 routedOffsets: routedOffsets, x: x, xOffset: 0,
                                 acts: acts, actsOffset: 0, activeSlots: activeSlots,
                                 activeCount: activeCount, d: d, f: f,
                                 ioStatus: ioStatus, ioStatusOffset: ioStatusOffset,
                                 nvfp4: nvfp4)
            return
        }
        var dimension = d
        var intermediate = f
        var expertCount = topK
        var active = activeCount
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.setComputePipelineState(
            useRealDecodeConstants(d: d, f: f)
                ? phase1SubsetU16SpecializedPSO
                : phase1SubsetU16PSO)
        encoder.setBuffer(routedArgBuffer, offset: 0, index: 0)
        for slot in activeSlotIndices where !slotResidencyCovers(routedBlobs[Int(slot)]) {
            encoder.useResource(routedBlobs[Int(slot)], usage: .read)
        }
        var offsets = routedOffsets
        encoder.setBytes(&offsets, length: MemoryLayout<MoEExpertOffsets>.stride, index: 1)
        encoder.setBuffer(x, offset: 0, index: 2)
        encoder.setBuffer(acts, offset: 0, index: 3)
        encoder.setBytes(&dimension, length: MemoryLayout<UInt32>.stride, index: 4)
        encoder.setBytes(&intermediate, length: MemoryLayout<UInt32>.stride, index: 5)
        encoder.setBytes(&expertCount, length: MemoryLayout<UInt32>.stride, index: 6)
        encoder.setBuffer(activeSlots, offset: 0, index: 7)
        encoder.setBytes(&active, length: MemoryLayout<UInt32>.stride, index: 8)
        encoder.setBuffer(ioStatus ?? alwaysReadyIOStatus,
                          offset: ioStatus == nil ? 0 : ioStatusOffset,
                          index: 9)
        // Phase-1 uses 16 rows per threadgroup (threadgroup-staged x).
        encoder.dispatchThreadgroups(
            MTLSize(width: (Int(activeCount * f) + 15) / 16, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
        encoder.endEncoding()
    }

    func encodeRoutedPersistentPhase2Reduce(
        commandBuffer: MTLCommandBuffer,
        routedArgBuffer: MTLBuffer,
        routedBlobs: [MTLBuffer],
        routedOffsets: MoEExpertOffsets,
        acts: MTLBuffer,
        actsOffset: Int = 0,
        routingWeights: MTLBuffer,
        routingWeightsOffset: Int = 0,
        residual: MTLBuffer,
        residualOffset: Int = 0,
        y: MTLBuffer,
        yOffset: Int = 0,
        d: UInt32,
        f: UInt32,
        topK: UInt32,
        ioStatus: MTLBuffer? = nil,
        ioStatusOffset: Int = 0,
        nvfp4: Bool = false,
        gguf: GGUFExpertFormats? = nil
    ) throws {
        validate(routedBlobs: routedBlobs, topK: topK)
        try requireNVFP4Support(nvfp4, d: d, f: f, offsets: routedOffsets)
        try encodeRoutedPhase2Body(commandBuffer: commandBuffer,
                                   routedArgBuffer: routedArgBuffer,
                                   routedBlobs: routedBlobs,
                                   routedOffsets: routedOffsets,
                                   acts: acts, actsOffset: actsOffset,
                                   routingWeights: routingWeights,
                                   routingWeightsOffset: routingWeightsOffset,
                                   residual: residual, residualOffset: residualOffset,
                                   y: y, yOffset: yOffset,
                                   d: d, f: f,
                                   ioStatus: ioStatus, ioStatusOffset: ioStatusOffset,
                                   nvfp4: nvfp4, gguf: gguf)
    }

    private func encodeRoutedPhase2Body(
        commandBuffer: MTLCommandBuffer,
        routedArgBuffer: MTLBuffer,
        routedBlobs: [MTLBuffer],
        routedOffsets: MoEExpertOffsets,
        acts: MTLBuffer,
        actsOffset: Int,
        routingWeights: MTLBuffer,
        routingWeightsOffset: Int,
        residual: MTLBuffer,
        residualOffset: Int,
        y: MTLBuffer,
        yOffset: Int,
        d: UInt32,
        f: UInt32,
        ioStatus: MTLBuffer?,
        ioStatusOffset: Int,
        nvfp4: Bool,
        gguf: GGUFExpertFormats?
    ) throws {
        var dimension = d
        var intermediate = f
        let ggufPhase2 = try gguf.map {
            try ggufPipeline(phase: "moe_phase2_down_reduce_gguf_", format: $0.down, d: d, f: f)
        }
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        if let phase2 = ggufPhase2 ?? (nvfp4 ? phase2WideNVFP4PSO : nil) {
            // One threadgroup per output row, one simdgroup per slot.
            encoder.setComputePipelineState(phase2)
            encoder.setBuffer(routedArgBuffer, offset: 0, index: 0)
            for buffer in routedBlobs where !slotResidencyCovers(buffer) {
                encoder.useResource(buffer, usage: .read)
            }
            var offsets = routedOffsets
            encoder.setBytes(&offsets, length: MemoryLayout<MoEExpertOffsets>.stride, index: 1)
            encoder.setBuffer(acts, offset: actsOffset, index: 2)
            encoder.setBuffer(routingWeights, offset: routingWeightsOffset, index: 3)
            encoder.setBuffer(residual, offset: residualOffset, index: 4)
            encoder.setBuffer(y, offset: yOffset, index: 5)
            encoder.setBytes(&dimension, length: MemoryLayout<UInt32>.stride, index: 6)
            encoder.setBytes(&intermediate, length: MemoryLayout<UInt32>.stride, index: 7)
            encoder.setBuffer(ioStatus ?? alwaysReadyIOStatus,
                              offset: ioStatus == nil ? 0 : ioStatusOffset, index: 8)
            var k = UInt32(maxStreamedExperts)
            encoder.setBytes(&k, length: MemoryLayout<UInt32>.stride, index: 9)
            encoder.dispatchThreadgroups(
                MTLSize(width: Int(d), height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32 * maxStreamedExperts, height: 1, depth: 1))
            encoder.endEncoding()
            return
        }
        let widePhase2 = maxStreamedExperts != 8 && useWideKernels(d: d, f: f, offsets: routedOffsets)
            ? phase2WidePSO : nil
        if let widePhase2 {
            encoder.setComputePipelineState(widePhase2)
            encoder.setBuffer(routedArgBuffer, offset: 0, index: 0)
            for buffer in routedBlobs where !slotResidencyCovers(buffer) {
                encoder.useResource(buffer, usage: .read)
            }
            var offsets = routedOffsets
            encoder.setBytes(&offsets, length: MemoryLayout<MoEExpertOffsets>.stride, index: 1)
            encoder.setBuffer(acts, offset: actsOffset, index: 2)
            encoder.setBuffer(routingWeights, offset: routingWeightsOffset, index: 3)
            encoder.setBuffer(residual, offset: residualOffset, index: 4)
            encoder.setBuffer(y, offset: yOffset, index: 5)
            encoder.setBytes(&dimension, length: MemoryLayout<UInt32>.stride, index: 6)
            encoder.setBytes(&intermediate, length: MemoryLayout<UInt32>.stride, index: 7)
            encoder.setBuffer(ioStatus ?? alwaysReadyIOStatus,
                              offset: ioStatus == nil ? 0 : ioStatusOffset, index: 8)
            var k = UInt32(maxStreamedExperts)
            encoder.setBytes(&k, length: MemoryLayout<UInt32>.stride, index: 9)
            let rows = 32 / maxStreamedExperts
            encoder.dispatchThreadgroups(
                MTLSize(width: (Int(d) + rows - 1) / rows, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 1024, height: 1, depth: 1))
            encoder.endEncoding()
            return
        }
        encoder.setComputePipelineState(
            maxStreamedExperts == 8
                ? (useRealDecodeConstants(d: d, f: f)
                    ? phase2ReduceK8SpecializedPSO
                    : phase2ReduceK8PSO)
                : phase2ReduceKNPSO)
        encoder.setBuffer(routedArgBuffer, offset: 0, index: 0)
        for buffer in routedBlobs where !slotResidencyCovers(buffer) {
            encoder.useResource(buffer, usage: .read)
        }
        var offsets = routedOffsets
        encoder.setBytes(&offsets, length: MemoryLayout<MoEExpertOffsets>.stride, index: 1)
        encoder.setBuffer(acts, offset: actsOffset, index: 2)
        encoder.setBuffer(routingWeights, offset: routingWeightsOffset, index: 3)
        encoder.setBuffer(residual, offset: residualOffset, index: 4)
        encoder.setBuffer(y, offset: yOffset, index: 5)
        encoder.setBytes(&dimension, length: MemoryLayout<UInt32>.stride, index: 6)
        encoder.setBytes(&intermediate, length: MemoryLayout<UInt32>.stride, index: 7)
        encoder.setBuffer(ioStatus ?? alwaysReadyIOStatus,
                          offset: ioStatus == nil ? 0 : ioStatusOffset,
                          index: 8)
        // One simdgroup per expert slot. The kn kernel has no sg >= k guard
        // precisely because the launch width says k, so this must stay in
        // step with it: 32 lanes x k.
        if maxStreamedExperts != 8 {
            var k = UInt32(maxStreamedExperts)
            encoder.setBytes(&k, length: MemoryLayout<UInt32>.stride, index: 9)
        }
        encoder.dispatchThreadgroups(
            MTLSize(width: Int(d), height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32 * maxStreamedExperts,
                                           height: 1, depth: 1))
        encoder.endEncoding()
    }

    private func validate(routedBlobs: [MTLBuffer], topK: UInt32) {
        precondition(topK == UInt32(maxStreamedExperts))
        precondition(routedBlobs.count == Int(topK))
    }

    private func encodeRoutedArgumentBuffer(_ buffer: MTLBuffer,
                                            routedBlobs: [MTLBuffer],
                                            routedBufferOffsets: [Int]?) {
        precondition(routedBufferOffsets == nil
                     || routedBufferOffsets?.count == routedBlobs.count)
        routedArgEncoder.setArgumentBuffer(buffer, offset: 0)
        for (index, blob) in routedBlobs.enumerated() {
            routedArgEncoder.setBuffer(
                blob,
                offset: routedBufferOffsets?[index] ?? 0,
                index: index)
        }
    }

    /// The wide kernels' preconditions: built for this runner, hidden D
    /// (quantization groups of 64), a whole number of groups per expert row,
    /// K dividing 32, the K activations fitting the staged tile, and
    /// 16-byte-aligned weight tensors.
    private func useWideKernels(d: UInt32, f: UInt32, offsets: MoEExpertOffsets) -> Bool {
        guard phase1WidePSO != nil, phase2WidePSO != nil,
              d % 64 == 0, d <= 2816,
              f % 64 == 0, f / 64 <= 32, f % 32 == 0,
              32 % maxStreamedExperts == 0, maxStreamedExperts * Int(f) <= 12288 else { return false }
        return [offsets.gateWOff, offsets.upWOff, offsets.downWOff].allSatisfy { $0 % 16 == 0 }
    }

    private func encodeWidePhase1(commandBuffer: MTLCommandBuffer, routedArgBuffer: MTLBuffer,
                                  routedBlobs: [MTLBuffer], routedOffsets: MoEExpertOffsets,
                                  x: MTLBuffer, xOffset: Int, acts: MTLBuffer, actsOffset: Int,
                                  activeSlots: MTLBuffer, activeCount: UInt32, d: UInt32, f: UInt32,
                                  ioStatus: MTLBuffer?, ioStatusOffset: Int,
                                  nvfp4: Bool = false) throws {
        guard let pso = nvfp4 ? phase1WideNVFP4PSO : phase1WidePSO,
              let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.setComputePipelineState(pso)
        encoder.setBuffer(routedArgBuffer, offset: 0, index: 0)
        for buffer in routedBlobs where !slotResidencyCovers(buffer) {
            encoder.useResource(buffer, usage: .read)
        }
        var offsets = routedOffsets
        encoder.setBytes(&offsets, length: MemoryLayout<MoEExpertOffsets>.stride, index: 1)
        encoder.setBuffer(x, offset: xOffset, index: 2)
        encoder.setBuffer(acts, offset: actsOffset, index: 3)
        var intermediate = f
        var count = activeCount
        var dimension = d
        encoder.setBytes(&intermediate, length: MemoryLayout<UInt32>.stride, index: 4)
        encoder.setBuffer(activeSlots, offset: 0, index: 5)
        encoder.setBytes(&count, length: MemoryLayout<UInt32>.stride, index: 6)
        encoder.setBuffer(ioStatus ?? alwaysReadyIOStatus,
                          offset: ioStatus == nil ? 0 : ioStatusOffset, index: 7)
        encoder.setBytes(&dimension, length: MemoryLayout<UInt32>.stride, index: 8)
        encoder.dispatchThreadgroups(
            MTLSize(width: (Int(activeCount * f) + 15) / 16, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
        encoder.endEncoding()
    }

    /// The GGUF-block kernel for `format`, built on first use. Refuses a shape
    /// the kernels do not cover rather than reading it wrongly: rows must be
    /// whole blocks and the staged activation must fit.
    private func ggufPipeline(phase: String, format: GGUFExpertBlockFormat,
                              d: UInt32, f: UInt32) throws -> MTLComputePipelineState {
        // Phase 1 reads gate/up rows of d values, phase 2 down rows of f: a
        // format has to tile only the width its own matrices have (Inkling's
        // Q5_K gate/up beside 32-value down blocks: d 2304, f 1152).
        let columns = phase.contains("phase1") ? d : f
        guard format.rowBytes(columns: Int(columns)) != nil, d <= 2816 else {
            throw MetalError.invalidState(
                "GGUF \(format.kernelSuffix) experts: rows of \(columns) values are not whole blocks "
                    + "(d \(d), f \(f)), or d exceeds the staged activation (2816)")
        }
        let name = phase + format.kernelSuffix
        ggufLock.lock()
        defer { ggufLock.unlock() }
        if let pso = ggufPSOs[name] { return pso }
        let pso = try ggufContext.pipeline(name, constants: ggufConstants)
        ggufPSOs[name] = pso
        return pso
    }

    private func encodeGGUFPhase1(commandBuffer: MTLCommandBuffer, routedArgBuffer: MTLBuffer,
                                  routedBlobs: [MTLBuffer], routedOffsets: MoEExpertOffsets,
                                  x: MTLBuffer, xOffset: Int, acts: MTLBuffer, actsOffset: Int,
                                  activeSlots: MTLBuffer, activeCount: UInt32, d: UInt32, f: UInt32,
                                  ioStatus: MTLBuffer?, ioStatusOffset: Int,
                                  format: GGUFExpertBlockFormat) throws {
        let pso = try ggufPipeline(phase: "moe_phase1_gate_up_act_gguf_", format: format, d: d, f: f)
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.setComputePipelineState(pso)
        encoder.setBuffer(routedArgBuffer, offset: 0, index: 0)
        for buffer in routedBlobs where !slotResidencyCovers(buffer) {
            encoder.useResource(buffer, usage: .read)
        }
        var offsets = routedOffsets
        encoder.setBytes(&offsets, length: MemoryLayout<MoEExpertOffsets>.stride, index: 1)
        encoder.setBuffer(x, offset: xOffset, index: 2)
        encoder.setBuffer(acts, offset: actsOffset, index: 3)
        var intermediate = f
        var count = activeCount
        var dimension = d
        encoder.setBytes(&intermediate, length: MemoryLayout<UInt32>.stride, index: 4)
        encoder.setBuffer(activeSlots, offset: 0, index: 5)
        encoder.setBytes(&count, length: MemoryLayout<UInt32>.stride, index: 6)
        encoder.setBuffer(ioStatus ?? alwaysReadyIOStatus,
                          offset: ioStatus == nil ? 0 : ioStatusOffset, index: 7)
        encoder.setBytes(&dimension, length: MemoryLayout<UInt32>.stride, index: 8)
        encoder.dispatchThreadgroups(
            MTLSize(width: (Int(activeCount * f) + 15) / 16, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
        encoder.endEncoding()
    }

    /// NVFP4 experts run only on the wide kernels; a layer that cannot use
    /// them must fail rather than be read as 4-bit affine.
    private func requireNVFP4Support(_ nvfp4: Bool, d: UInt32, f: UInt32,
                                     offsets: MoEExpertOffsets) throws {
        guard nvfp4 else { return }
        guard phase1WideNVFP4PSO != nil, phase2WideNVFP4PSO != nil,
              useWideKernels(d: d, f: f, offsets: offsets) else {
            throw MetalError.invalidState(
                "NVFP4 experts need the wide routed-expert kernels (d \(d), f \(f))")
        }
    }

    private func useRealDecodeConstants(d: UInt32, f: UInt32) -> Bool {
        d == realDecodeD && f == realDecodeF
    }
}
