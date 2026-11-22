import Foundation
import Metal

@frozen
public struct PrefillTokenExpertPair: Equatable, Sendable {
    public var token: UInt32
    public var expert: UInt32
    public var rank: UInt32
    public var weightBitsAndReserved: UInt32

    public init(token: UInt32, expert: UInt32, rank: UInt32, weight: Float16) {
        self.token = token
        self.expert = expert
        self.rank = rank
        self.weightBitsAndReserved = UInt32(weight.bitPattern)
    }

    public init(token: UInt32, expert: UInt32, rank: UInt32, weightBitsAndReserved: UInt32) {
        self.token = token
        self.expert = expert
        self.rank = rank
        self.weightBitsAndReserved = weightBitsAndReserved
    }

    public var weight: Float16 {
        Float16(bitPattern: UInt16(truncatingIfNeeded: weightBitsAndReserved))
    }
}

final class PrefillRouter {
    private let pso: MTLComputePipelineState
    /// Block scores on simdgroup matrices, then the unchanged selection.
    /// Nil for bf16 routers. TINYTITAN_ROUTER_SGMM=0 disables; tests set it.
    private let scoresPSO: MTLComputePipelineState?
    var sgmmEnabled: Bool =
        ProcessInfo.processInfo.environment["TINYTITAN_ROUTER_SGMM"] != "0"
    private var scoreScratch: MTLBuffer?
    private let device: MTLDevice
    private(set) var sgmmDispatchCount = 0

    init(context: MetalContext, weightBits: Int = 8) throws {
        // 16 means the router is unquantized bf16; the shader branches on it,
        // and must stay in step with moe.metal's decode-side router.
        precondition([4, 8, 16].contains(weightBits))
        self.pso = try context.pipeline(
            "prefill_router_block",
            constants: [MetalFunctionConstant(index: 79,
                                              value: .uint32(UInt32(weightBits)))])
        self.device = context.device
        self.scoresPSO = weightBits == 16 ? nil : try? context.pipeline(
            "prefill_router_scores_sgmm",
            constants: [MetalFunctionConstant(index: 79,
                                              value: .uint32(UInt32(weightBits)))])
    }

    func encodeBlock(commandBuffer: MTLCommandBuffer,
                                  weights: MTLBuffer,
                                  weightsOffset: Int = 0,
                                  scales: MTLBuffer,
                                  scalesOffset: Int = 0,
                                  biases: MTLBuffer,
                                  biasesOffset: Int = 0,
                                  hidden: MTLBuffer,
                                  hiddenOffset: Int = 0,
                                  effectiveScale: MTLBuffer,
                                  effectiveScaleOffset: Int = 0,
                                  perExpertScale: MTLBuffer,
                                  perExpertScaleOffset: Int = 0,
                                  outIndices: MTLBuffer,
                                  outIndicesOffset: Int = 0,
                                  outWeights: MTLBuffer,
                                  outWeightsOffset: Int = 0,
                                  queryCount: UInt32,
                                  numExperts: UInt32,
                                  d: UInt32,
                                  topK: UInt32,
                                  hiddenStrideElements: UInt32,
                                  selectionBias: (buffer: MTLBuffer, offset: Int)? = nil,
                                  routeScale: Float = 1.0) throws {
        precondition(queryCount > 0, "queryCount must be positive")
        // Must track kPrefillRouterMaxExperts in prefill.metal: past it the
        // kernel clamps rather than failing, which routes as if the surplus
        // experts did not exist.
        precondition(numExperts <= 512, "numExperts > 512 is not supported")
        precondition(topK > 0 && topK <= 64, "topK must be in 1...64")
        precondition(d % UInt32(Quantization.groupSize) == 0,
                     "D must be a multiple of \(Quantization.groupSize)")
        precondition(hiddenStrideElements >= d, "hidden stride is too small")
        var useScores: UInt32 = 0
        var scoreBuffer: MTLBuffer? = nil
        if sgmmEnabled, let scoresPSO, queryCount >= 32, numExperts % 32 == 0 {
            let bytes = Int(queryCount) * Int(numExperts) * MemoryLayout<Float>.stride
            if (scoreScratch?.length ?? 0) < bytes {
                scoreScratch = device.makeBuffer(length: bytes, options: .storageModePrivate)
                scoreScratch?.label = "prefill.router.scores"
            }
            if let scratch = scoreScratch {
                guard let enc = commandBuffer.makeComputeCommandEncoder() else {
                    throw MetalError.commandEncoderFailed
                }
                enc.setComputePipelineState(scoresPSO)
                enc.setBuffer(weights, offset: weightsOffset, index: 0)
                enc.setBuffer(scales, offset: scalesOffset, index: 1)
                enc.setBuffer(biases, offset: biasesOffset, index: 2)
                enc.setBuffer(hidden, offset: hiddenOffset, index: 3)
                enc.setBuffer(effectiveScale, offset: effectiveScaleOffset, index: 4)
                var t = queryCount, ne = numExperts, dd = d, stride = hiddenStrideElements
                enc.setBytes(&t, length: 4, index: 8)
                enc.setBytes(&ne, length: 4, index: 9)
                enc.setBytes(&dd, length: 4, index: 10)
                enc.setBytes(&stride, length: 4, index: 12)
                enc.setBuffer(scratch, offset: 0, index: 13)
                enc.dispatchThreadgroups(
                    MTLSize(width: Int(numExperts) / 32, height: (Int(queryCount) + 31) / 32, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                enc.endEncoding()
                useScores = 1
                scoreBuffer = scratch
                sgmmDispatchCount += 1
            }
        }
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        enc.setComputePipelineState(pso)
        // The selection-only mode reads `precomputed`; otherwise it is never
        // read, but Metal still wants the slot bound.
        enc.setBuffer(scoreBuffer ?? outWeights, offset: scoreBuffer == nil ? outWeightsOffset : 0,
                      index: 13)
        enc.setBytes(&useScores, length: MemoryLayout<UInt32>.size, index: 14)
        // LFM2's sigmoid + selection-bias top-k; the slot is bound either way.
        var sigmoidSelect: UInt32 = selectionBias == nil ? 0 : 1
        enc.setBuffer(selectionBias?.buffer ?? outWeights,
                      offset: selectionBias?.offset ?? outWeightsOffset, index: 15)
        enc.setBytes(&sigmoidSelect, length: MemoryLayout<UInt32>.size, index: 16)
        var routeScaleVar = routeScale
        enc.setBytes(&routeScaleVar, length: MemoryLayout<Float>.size, index: 17)
        enc.setBuffer(weights, offset: weightsOffset, index: 0)
        enc.setBuffer(scales, offset: scalesOffset, index: 1)
        enc.setBuffer(biases, offset: biasesOffset, index: 2)
        enc.setBuffer(hidden, offset: hiddenOffset, index: 3)
        enc.setBuffer(effectiveScale, offset: effectiveScaleOffset, index: 4)
        enc.setBuffer(perExpertScale, offset: perExpertScaleOffset, index: 5)
        enc.setBuffer(outIndices, offset: outIndicesOffset, index: 6)
        enc.setBuffer(outWeights, offset: outWeightsOffset, index: 7)
        var tVar = queryCount
        var neVar = numExperts
        var dVar = d
        var topKVar = topK
        var strideVar = hiddenStrideElements
        enc.setBytes(&tVar, length: MemoryLayout<UInt32>.size, index: 8)
        enc.setBytes(&neVar, length: MemoryLayout<UInt32>.size, index: 9)
        enc.setBytes(&dVar, length: MemoryLayout<UInt32>.size, index: 10)
        enc.setBytes(&topKVar, length: MemoryLayout<UInt32>.size, index: 11)
        enc.setBytes(&strideVar, length: MemoryLayout<UInt32>.size, index: 12)
        let tgWidth = min(max(Int(numExperts), 32), pso.maxTotalThreadsPerThreadgroup)
        enc.dispatchThreadgroups(MTLSize(width: Int(queryCount), height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: tgWidth, height: 1, depth: 1))
        enc.endEncoding()
    }

    static func makeTokenExpertPairs(indices: [UInt32],
                                            weights: [Float16],
                                            queryCount: Int,
                                            topK: Int) -> [PrefillTokenExpertPair] {
        precondition(queryCount >= 0, "queryCount must be non-negative")
        precondition(topK >= 0, "topK must be non-negative")
        precondition(indices.count == queryCount * topK, "indices count mismatch")
        precondition(weights.count == queryCount * topK, "weights count mismatch")
        var pairs: [PrefillTokenExpertPair] = []
        pairs.reserveCapacity(indices.count)
        for token in 0..<queryCount {
            for rank in 0..<topK {
                let i = token * topK + rank
                pairs.append(PrefillTokenExpertPair(token: UInt32(token),
                                                    expert: indices[i],
                                                    rank: UInt32(rank),
                                                    weight: weights[i]))
            }
        }
        return pairs
    }
}
