import Foundation
import Metal

struct PrefillAttentionParams: Sendable, Equatable {
    var startPosition: UInt32
    var queryCount: UInt32
    var headDim: UInt32
    var numQHeads: UInt32
    var numKVHeads: UInt32
    var kvValidCount: UInt32
    var slidingWindow: UInt32
    var kvTokenStrideElements: UInt32
    var qTokenStrideElements: UInt32
    var oTokenStrideElements: UInt32
    var scale: Float
    var kvBits: UInt32
    var kvTokenStrideBytes: UInt32
    var kvValueBytes: UInt32
    var kvGroupSize: UInt32
    /// Absolute positions `[start, end)` of an image block whose queries see
    /// every key of the block (Gemma 4's sliding layers). Empty when equal.
    var bidirectionalBlockStart: UInt32
    var bidirectionalBlockEnd: UInt32
    /// Value-cache bit width (4, 8, or 16), or 0 to inherit `kvBits`.
    var vBits: UInt32
    /// Value-cache row stride in bytes, or 0 to inherit `kvTokenStrideBytes`.
    var vTokenStrideBytes: UInt32
    /// Value-cache packed value bytes per row, or 0 to inherit `kvValueBytes`.
    var vValueBytes: UInt32

    init(startPosition: UInt32,
                queryCount: UInt32,
                headDim: UInt32,
                numQHeads: UInt32,
                numKVHeads: UInt32,
                kvValidCount: UInt32,
                slidingWindow: UInt32,
                kvTokenStrideElements: UInt32,
                qTokenStrideElements: UInt32,
                oTokenStrideElements: UInt32,
                scale: Float,
                kvBits: UInt32 = 16,
                kvTokenStrideBytes: UInt32 = 0,
                kvValueBytes: UInt32 = 0,
                kvGroupSize: UInt32 = UInt32(KVCacheManager.quantizationGroupSize),
                bidirectionalBlock: Range<UInt32>? = nil,
                vBits: UInt32 = 0,
                vTokenStrideBytes: UInt32 = 0,
                vValueBytes: UInt32 = 0) {
        self.startPosition = startPosition
        self.queryCount = queryCount
        self.headDim = headDim
        self.numQHeads = numQHeads
        self.numKVHeads = numKVHeads
        self.kvValidCount = kvValidCount
        self.slidingWindow = slidingWindow
        self.kvTokenStrideElements = kvTokenStrideElements
        self.qTokenStrideElements = qTokenStrideElements
        self.oTokenStrideElements = oTokenStrideElements
        self.scale = scale
        self.kvBits = kvBits
        self.kvTokenStrideBytes = kvTokenStrideBytes
        self.kvValueBytes = kvValueBytes
        self.kvGroupSize = kvGroupSize
        self.bidirectionalBlockStart = bidirectionalBlock?.lowerBound ?? 0
        self.bidirectionalBlockEnd = bidirectionalBlock?.upperBound ?? 0
        self.vBits = vBits
        self.vTokenStrideBytes = vTokenStrideBytes
        self.vValueBytes = vValueBytes
    }

    func resolvingValueFormat() -> PrefillAttentionParams {
        guard vBits == 0 else { return self }
        var copy = self
        copy.vBits = kvBits
        copy.vTokenStrideBytes = kvTokenStrideBytes
        copy.vValueBytes = kvValueBytes
        return copy
    }
}


enum PrefillAttentionError: Error, CustomStringConvertible {
    case tensorOpsUnavailable(reason: String)
    case commandEncoderFailed

    public var description: String {
        switch self {
        case .tensorOpsUnavailable(let reason):
            return "TensorOps 2D prefill attention requested but unavailable: \(reason)"
        case .commandEncoderFailed:
            return "Failed to create Metal compute command encoder"
        }
    }
}


final class PrefillAttention {
    private let context: MetalContext
    private let psoCausalTiled: MTLComputePipelineState
    private let psoCausalQSATiled: MTLComputePipelineState?
    /// The same attention with one load of each key and value for the eight
    /// query heads that share it; bit-identical. `STOWAWAY_QSA_SHARED_KV=0`
    /// falls back for A/B on one build. Tests set it directly.
    private let psoQSASharedKV: MTLComputePipelineState?
    private let psoQSASharedKVK8V4: MTLComputePipelineState?
    var qsaSharedKVEnabled = ProcessInfo.processInfo.environment["STOWAWAY_QSA_SHARED_KV"] != "0"
    /// Dispatches that took it; tests use it to prove the path ran.
    private(set) var qsaSharedKVDispatchCount = 0
    /// One byte, bound whenever no selection is in play; `useKeep` is what
    /// actually turns the mask off.
    private let emptyKeepMask: MTLBuffer
    private let psoFullTensorOps2DValidityV2: MTLComputePipelineState?
    /// K7: recorded once at init so an explicit TensorOps path request can
    /// throw the real reason instead of a bare `preconditionFailure`.
    private let tensorOpsUnavailableReason: String
    /// Simdgroup-matrix flash attention for GPUs without Apple10 tensor ops.
    /// On by default; STOWAWAY_FLASH_ATTN=0 falls back to the per-key tiled
    /// kernel for A/B on one build. Tests set it directly.
    var flashAttentionEnabled: Bool =
        ProcessInfo.processInfo.environment["STOWAWAY_FLASH_ATTN"] != "0"
    /// Dispatches that took the flash kernel; tests use it to prove the path ran.
    private(set) var flashDispatchCount = 0

    init(context: MetalContext) throws {
        self.context = context
        self.psoCausalTiled = try context.pipeline("attention_prefill_causal_tiled")
        // Tile-synchronised variant: one barrier per tile of keys instead of
        // one per key. STOWAWAY_QSA_TILED=0 falls back for A/B on one build.
        self.psoCausalQSATiled = (try? context.pipeline(
            "attention_prefill_causal_qsa_tiled"))
        self.psoQSASharedKV = try? context.pipeline("attention_prefill_causal_qsa_shared_kv")
        self.psoQSASharedKVK8V4 = try? context.pipeline("attention_prefill_causal_qsa_shared_kv_k8v4")
        // Four bytes, not one: the kernels declare `keepIdx`/`keepIndices` as
        // `device const uint*`, and Metal's own validation aborts a binding
        // whose length is shorter than the argument it is bound to ("space for
        // 1 bytes, but argument has a length(4)"). The value is never read when
        // `useKeep` is 0, so zero is also the honest placeholder: a stray read
        // keeps nothing rather than whatever the allocator left there.
        guard let empty = context.device.makeBuffer(
                  length: MemoryLayout<UInt32>.size, options: .storageModeShared) else {
            throw PrefillAttentionError.commandEncoderFailed
        }
        empty.contents().bindMemory(to: UInt32.self, capacity: 1).pointee = 0
        empty.label = "prefillAttention.keepMask.unused"
        self.emptyKeepMask = empty
        if context.device.supportsFamily(.apple10) {
            do {
                self.psoFullTensorOps2DValidityV2 = try context.pipeline(
                    "attention_prefill_full_tensorops_2d_validity_v2")
                self.tensorOpsUnavailableReason = ""
            } catch {
                self.psoFullTensorOps2DValidityV2 = nil
                self.tensorOpsUnavailableReason = "\(error)"
            }
        } else {
            self.psoFullTensorOps2DValidityV2 = nil
            self.tensorOpsUnavailableReason =
                "device does not support Apple10 MPP tensor operations"
        }
    }

    /// `STOWAWAY_QSA_COMPACT=0` makes the kernel scan the mask instead of
    /// the index list (the runner then builds the selection on the host,
    /// where the mask is made).
    static let compactionAllowed =
        ProcessInfo.processInfo.environment["STOWAWAY_QSA_COMPACT"] != "0"

    func encodeCausal(commandBuffer: MTLCommandBuffer,
                             q: MTLBuffer, qOffset: Int = 0,
                             k: MTLBuffer, kOffset: Int = 0,
                             v: MTLBuffer, vOffset: Int = 0,
                             out: MTLBuffer, outOffset: Int = 0,
                             params: PrefillAttentionParams,
                             kvRingCapacity: UInt32 = 0,
                             keepMask: MTLBuffer? = nil,
                             keepStride: Int = 0,
                             keepIndices: MTLBuffer? = nil,
                             keepIndexStride: Int = 0,
                             keepCounts: MTLBuffer? = nil,
                             path: RuntimePrefillAttentionPath = .causalTiled,
                             softmaxOffset: MTLBuffer? = nil) throws {
        let resolved = params.resolvingValueFormat()
        validate(resolved)
        let hasSelection = keepMask != nil || keepIndices != nil  // GPU selection: indices only

        let requestsTensorOps = (path == .fullTensorOps2DPreferred
            || path == .fullTensorOps2DValidityV2) && softmaxOffset == nil
        // The pinned model uses 512/16/2 only for full attention; its
        // sliding-window layers use 256/16/8. A future model that reuses this
        // shape for sliding attention must add a full-visibility check here.
        let tensorOpsShape = requestsTensorOps
            && resolved.kvBits == 16
            && resolved.vBits == 16
            && kvRingCapacity == 0
            && resolved.headDim == 512
            && resolved.numQHeads == 16
            && resolved.numKVHeads == 2
            && resolved.scale == 1.0
            && resolved.bidirectionalBlockStart == resolved.bidirectionalBlockEnd
        let tensorOpsPipeline = tensorOpsShape ? psoFullTensorOps2DValidityV2 : nil
        let useTensorOps = tensorOpsPipeline != nil
        let pipeline: MTLComputePipelineState
        var sharesKV = false
        if let tensorOpsPipeline {
            pipeline = tensorOpsPipeline
        } else if tensorOpsShape && path == .fullTensorOps2DValidityV2 {
            // K7: the caller explicitly requested the TensorOps path — fail
            // loudly with the recorded reason instead of crashing or silently
            // running a different kernel. Only auto-selected paths fall back.
            throw PrefillAttentionError.tensorOpsUnavailable(
                reason: tensorOpsUnavailableReason.isEmpty
                    ? "TensorOps pipeline failed to compile"
                    : tensorOpsUnavailableReason)
        } else {
            // Explicit mode also falls back for incompatible shapes. Benchmark
            // fixtures must use 512/16/2 to prove that TensorOps ran.
            if hasSelection, kvRingCapacity == 0,
               let qsa = qsaPipeline(params: resolved, hasIndices: keepIndices != nil && keepCounts != nil) {
                (pipeline, sharesKV) = qsa
            } else if !hasSelection,
                      let flash = flashPipeline(params: resolved, kvRingCapacity: kvRingCapacity) {
                try encodeFlash(commandBuffer: commandBuffer, pipeline: flash,
                                q: q, qOffset: qOffset, k: k, kOffset: kOffset,
                                v: v, vOffset: vOffset, out: out, outOffset: outOffset,
                                params: resolved,
                                softmaxOffset: softmaxOffset)
                return
            } else {
                pipeline = causalTiledPipeline(kvRingCapacity: kvRingCapacity)
            }
        }
        let headDim = Int(resolved.headDim)
        let threadWidth = max(1, pipeline.threadExecutionWidth)
        let threadCount = useTensorOps
            ? 128
            : roundUp(max(threadWidth, headDim), toMultipleOf: threadWidth)
        precondition(threadCount <= pipeline.maxTotalThreadsPerThreadgroup,
                     "tiled prefill attention requires headDim <= maxTotalThreadsPerThreadgroup")

        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
            throw PrefillAttentionError.commandEncoderFailed
        }
        enc.setComputePipelineState(pipeline)
        enc.setBuffer(q, offset: qOffset, index: 0)
        enc.setBuffer(k, offset: kOffset, index: 1)
        enc.setBuffer(v, offset: vOffset, index: 2)
        enc.setBuffer(out, offset: outOffset, index: 3)
        var p = resolved
        enc.setBytes(&p, length: MemoryLayout<PrefillAttentionParams>.stride, index: 4)
        // Only the tiled kernel reads the selection; the TensorOps path would
        // ignore it, which is the wrong kind of quiet for a mask.
        precondition(!hasSelection || !useTensorOps,
                     "sparse key selection is not implemented for the "
                         + "TensorOps prefill path")
        // useKeep 2 means "the selection arrived compacted": loop over the
        // index list instead of scanning every visible key for a mask byte.
        // STOWAWAY_QSA_COMPACT=0 keeps the mask scan, so the two forms can be
        // compared on one build. They must agree token for token: the
        // compacted list is the same selection, only enumerated.
        let compacted = Self.compactionAllowed && keepIndices != nil && keepCounts != nil
        precondition(!hasSelection || compacted || keepMask != nil, "selection needs indices or a mask")
        var useKeep = UInt32(!hasSelection ? 0 : (compacted ? 2 : 1))
        var stride = UInt32(keepStride)
        var indexStride = UInt32(keepIndexStride)
        enc.setBuffer(keepMask ?? emptyKeepMask, offset: 0, index: 5)
        enc.setBytes(&useKeep, length: MemoryLayout<UInt32>.size, index: 6)
        enc.setBytes(&stride, length: MemoryLayout<UInt32>.size, index: 7)
        enc.setBuffer(keepIndices ?? emptyKeepMask, offset: 0, index: 8)
        enc.setBuffer(keepCounts ?? emptyKeepMask, offset: 0, index: 9)
        enc.setBytes(&indexStride, length: MemoryLayout<UInt32>.size, index: 10)
        var useSink = UInt32(softmaxOffset != nil ? 1 : 0)
        enc.setBuffer(softmaxOffset ?? emptyKeepMask, offset: 0, index: 11)
        enc.setBytes(&useSink, length: MemoryLayout<UInt32>.size, index: 12)
        let groups = useTensorOps
            ? MTLSize(width: Int(params.queryCount),
                      height: Int(params.numQHeads) / 8,
                      depth: 1)
            : MTLSize(width: Int(params.queryCount),
                      height: Int(sharesKV ? params.numKVHeads : params.numQHeads),
                      depth: 1)
        enc.dispatchThreadgroups(
            groups,
            threadsPerThreadgroup: MTLSize(width: threadCount, height: 1, depth: 1))
        enc.endEncoding()
    }


    /// The kernel for a sparse selection, and whether it takes one threadgroup
    /// per KV head instead of one per query head. Only better when there is a
    /// selection to iterate: with none the loop is the whole visible range and
    /// the per-tile bookkeeping buys nothing. Nil falls back to the per-key one.
    private func qsaPipeline(params: PrefillAttentionParams,
                             hasIndices: Bool) -> (MTLComputePipelineState, Bool)? {
        guard ProcessInfo.processInfo.environment["STOWAWAY_QSA_TILED"] != "0" else { return nil }
        if hasIndices, Self.compactionAllowed, let shared = qsaSharedKVPipeline(params: params) {
            qsaSharedKVDispatchCount += 1
            return (shared, true)
        }
        return psoCausalQSATiled.map { ($0, false) }
    }

    /// Nil when the shared-K/V kernel is off or does not cover this shape.
    private func qsaSharedKVPipeline(params: PrefillAttentionParams) -> MTLComputePipelineState? {
        guard qsaSharedKVEnabled, params.kvBits == 8, params.kvGroupSize == 64,
              params.headDim == 256, params.numQHeads == params.numKVHeads * 8,
              params.kvTokenStrideBytes % 4 == 0 else { return nil }
        let candidate: MTLComputePipelineState?
        switch params.vBits {
        case 8: candidate = psoQSASharedKV
        case 4: candidate = psoQSASharedKVK8V4
        default: candidate = nil
        }
        guard let pso = candidate, pso.threadExecutionWidth == 32,
              pso.maxTotalThreadsPerThreadgroup >= 256 else { return nil }
        return pso
    }

    private func validate(_ params: PrefillAttentionParams) {
        precondition(params.headDim > 0, "headDim must be positive")
        precondition(params.queryCount > 0, "queryCount must be positive")
        precondition(params.numQHeads > 0, "numQHeads must be positive")
        precondition(params.numKVHeads > 0, "numKVHeads must be positive")
        precondition(params.numQHeads % params.numKVHeads == 0,
                     "numQHeads must be divisible by numKVHeads")
        precondition(params.qTokenStrideElements >= params.numQHeads * params.headDim,
                     "q token stride is too small")
        precondition(params.oTokenStrideElements >= params.numQHeads * params.headDim,
                     "output token stride is too small")
        if params.kvBits == 16 {
            precondition(params.kvTokenStrideElements >= params.numKVHeads * params.headDim,
                         "KV token stride is too small")
        } else {
            precondition(params.kvBits == 4 || params.kvBits == 8,
                         "K bits must be 4, 8, or 16")
            precondition(params.kvTokenStrideBytes > 0,
                         "quantized K token stride must be positive")
        }
        if params.vBits == 16 {
            precondition(params.kvTokenStrideElements >= params.numKVHeads * params.headDim,
                         "KV token stride is too small")
        } else {
            precondition(params.vBits == 4 || params.vBits == 8,
                         "V bits must be 4, 8, or 16")
            precondition(params.vTokenStrideBytes > 0,
                         "quantized V token stride must be positive")
        }
        precondition(params.startPosition + params.queryCount <= params.kvValidCount,
                     "kvValidCount must include all in-flight query rows")
        precondition(params.bidirectionalBlockStart <= params.bidirectionalBlockEnd
                        && params.bidirectionalBlockEnd <= params.kvValidCount,
                     "the bidirectional block must lie inside the valid keys")
    }


    private func roundUp(_ value: Int, toMultipleOf multiple: Int) -> Int {
        ((value + multiple - 1) / multiple) * multiple
    }

    /// Nil when the flash kernel is off or does not cover this shape: it needs
    /// headDim 128 or 256 and at most 8 query heads per KV head (one
    /// simdgroup each).
    /// Simdgroups per query head in the flash kernel: four for head dim 512.
    /// One simdgroup holding a whole 512-wide head spilled its registers:
    /// a 4,096-query chunk over 12,288 keys (Gemma 4 full attention) took
    /// 8,120 ms; split two ways 3,141 ms, four ways 1,044 ms (tiled: 43,528).
    static func flashSplit(_ params: PrefillAttentionParams) -> Int {
        params.headDim == 512 ? 4 : 1
    }

    private func flashPipeline(params: PrefillAttentionParams,
                               kvRingCapacity: UInt32) -> MTLComputePipelineState? {
        guard flashAttentionEnabled,
              [128, 256, 512].contains(params.headDim) else { return nil }
        let qPerKV = params.numQHeads / params.numKVHeads
        guard qPerKV >= 1, qPerKV <= 8 else { return nil }
        // Head dim 512 splits each query head over two simdgroups.
        // Two query heads a KV head at 256 (Gemma 4's sliding layers) take the
        // variant with scratch for two simdgroups: same arithmetic, ~20% less
        // time from the smaller threadgroup footprint.
        let name = params.headDim == 512
            ? "attention_prefill_causal_flash_sgmm_512_split\(Self.flashSplit(params))"
            : params.headDim == 256 && qPerKV <= 2
                ? "attention_prefill_causal_flash_sgmm_256_sg2"
                : "attention_prefill_causal_flash_sgmm_\(params.headDim)"
        let constants = kvRingCapacity > 0
            ? [MetalFunctionConstant(index: 76, value: .uint32(kvRingCapacity))]
            : []
        guard let pso = try? context.pipeline(name, constants: constants),
              pso.maxTotalThreadsPerThreadgroup >= Int(qPerKV) * 32 * Self.flashSplit(params)
        else { return nil }
        return pso
    }

    private func encodeFlash(commandBuffer: MTLCommandBuffer,
                             pipeline: MTLComputePipelineState,
                             q: MTLBuffer, qOffset: Int,
                             k: MTLBuffer, kOffset: Int,
                             v: MTLBuffer, vOffset: Int,
                             out: MTLBuffer, outOffset: Int,
                             params: PrefillAttentionParams,
                             softmaxOffset: MTLBuffer? = nil) throws {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
            throw PrefillAttentionError.commandEncoderFailed
        }
        flashDispatchCount += 1
        enc.setComputePipelineState(pipeline)
        enc.setBuffer(q, offset: qOffset, index: 0)
        enc.setBuffer(k, offset: kOffset, index: 1)
        enc.setBuffer(v, offset: vOffset, index: 2)
        enc.setBuffer(out, offset: outOffset, index: 3)
        var p = params
        enc.setBytes(&p, length: MemoryLayout<PrefillAttentionParams>.stride, index: 4)
        var useSink = UInt32(softmaxOffset != nil ? 1 : 0)
        enc.setBuffer(softmaxOffset ?? emptyKeepMask, offset: 0, index: 5)
        enc.setBytes(&useSink, length: MemoryLayout<UInt32>.size, index: 6)
        let qPerKV = Int(params.numQHeads / params.numKVHeads)
        enc.dispatchThreadgroups(
            MTLSize(width: (Int(params.queryCount) + 7) / 8,
                    height: Int(params.numKVHeads),
                    depth: 1),
            threadsPerThreadgroup: MTLSize(width: qPerKV * 32 * Self.flashSplit(params),
                                           height: 1, depth: 1))
        enc.endEncoding()
    }

    private func causalTiledPipeline(kvRingCapacity: UInt32) -> MTLComputePipelineState {
        guard kvRingCapacity > 0 else { return psoCausalTiled }
        do {
            return try context.pipeline(
                "attention_prefill_causal_tiled",
                constants: [MetalFunctionConstant(index: 76, value: .uint32(kvRingCapacity))])
        } catch {
            preconditionFailure("failed to build KV ring prefill attention pipeline: \(error)")
        }
    }
}
