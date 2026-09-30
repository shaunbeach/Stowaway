import Foundation
import Metal

final class PrefillSharedExpert {
    private let shared: SharedExpertRuntime
    private let device: MTLDevice
    /// Batched block path: gate, up and down as one affine matmul each over
    /// the whole chunk instead of three GEMVs and an activation per row.
    /// Nil when the MPP pipeline does not build or the width is not 4/8 bits.
    private let batchedQMM: MPPPrefillInt4QMM?
    private let activationPSO: MTLComputePipelineState
    /// Grown on demand to queryCount x intermediate halves each.
    private var batchedScratch: (gate: MTLBuffer, up: MTLBuffer, act: MTLBuffer)?
    /// TINYTITAN_BATCHED_SHARED_EXPERT=0 keeps the per-row form; tests set it.
    var batchedEnabled: Bool =
        ProcessInfo.processInfo.environment["TINYTITAN_BATCHED_SHARED_EXPERT"] != "0"
    /// Chunks shorter than this keep the per-row GEMVs, which are cheaper for
    /// a handful of rows (decode verify, short tails).
    static let batchedMinRows = 32
    private(set) var batchedDispatchCount = 0
    /// Whether this GPU builds the batched pipeline at all (MPP tensor ops);
    /// a virtualized CI GPU does not, and every chunk then takes the per-row
    /// path.
    var batchedAvailable: Bool { batchedQMM != nil }

    init(context: MetalContext, weightBits: Int = 8, siluActivation: Bool = false) throws {
        self.shared = try SharedExpertRuntime(context: context,
                                              weightBits: weightBits,
                                              siluActivation: siluActivation)
        self.device = context.device
        if weightBits == 4 || weightBits == 8 {
            let candidate = MPPPrefillInt4QMM(context: context, weightBits: weightBits)
            self.batchedQMM = candidate.isAvailable ? candidate : nil
        } else {
            self.batchedQMM = nil
        }
        self.activationPSO = try context.pipeline(
            siluActivation ? "silu_mul_fp16" : "gelu_mul_fp16")
    }

    private func scratch(elements: Int) throws -> (gate: MTLBuffer, up: MTLBuffer, act: MTLBuffer) {
        let bytes = elements * MemoryLayout<Float16>.stride
        if let existing = batchedScratch, existing.gate.length >= bytes {
            return existing
        }
        func make(_ label: String) throws -> MTLBuffer {
            guard let buffer = device.makeBuffer(length: bytes, options: .storageModePrivate) else {
                throw SharedExpertInt8Error.dimensionMismatch("batched shared-expert scratch alloc failed")
            }
            buffer.label = label
            return buffer
        }
        let made = (gate: try make("prefill.sharedBatched.gate"),
                    up: try make("prefill.sharedBatched.up"),
                    act: try make("prefill.sharedBatched.act"))
        batchedScratch = made
        return made
    }

    /// Returns false when the batched path does not apply, leaving `cb` untouched.
    private func encodeBatched(commandBuffer cb: MTLCommandBuffer,
                               x: MTLBuffer, xOffset: Int,
                               y: MTLBuffer, yOffset: Int,
                               gate: SharedExpertInt8Proj,
                               up: SharedExpertInt8Proj,
                               down: SharedExpertInt8Proj,
                               queryCount: Int, d: Int, intermediate: Int,
                               xStrideElements: Int, yStrideElements: Int) throws -> Bool {
        guard batchedEnabled, let qmm = batchedQMM,
              queryCount >= Self.batchedMinRows,
              xStrideElements == d, yStrideElements == d,
              d.isMultiple(of: MPPPrefillInt4QMM.tileK),
              intermediate.isMultiple(of: MPPPrefillInt4QMM.tileK),
              xOffset.isMultiple(of: MemoryLayout<Float16>.stride),
              yOffset.isMultiple(of: MemoryLayout<Float16>.stride) else {
            return false
        }
        let buffers = try scratch(elements: queryCount * intermediate)
        for (proj, out) in [(gate, buffers.gate), (up, buffers.up)] {
            try qmm.encode(commandBuffer: cb,
                           weights: proj.weights, weightsOffset: proj.weightsOffset,
                           scales: proj.scales, scalesOffset: proj.scalesOffset,
                           biases: proj.biases, biasesOffset: proj.biasesOffset,
                           x: x, xOffset: xOffset, y: out,
                           m: queryCount, n: intermediate, k: d, required: true)
        }
        guard let encoder = cb.makeComputeCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.setComputePipelineState(activationPSO)
        encoder.setBuffer(buffers.gate, offset: 0, index: 0)
        encoder.setBuffer(buffers.up, offset: 0, index: 1)
        encoder.setBuffer(buffers.act, offset: 0, index: 2)
        var count = UInt32(queryCount * intermediate)
        encoder.setBytes(&count, length: MemoryLayout<UInt32>.size, index: 3)
        let width = min(activationPSO.maxTotalThreadsPerThreadgroup, 256)
        encoder.dispatchThreads(MTLSize(width: Int(count), height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
        encoder.endEncoding()
        try qmm.encode(commandBuffer: cb,
                       weights: down.weights, weightsOffset: down.weightsOffset,
                       scales: down.scales, scalesOffset: down.scalesOffset,
                       biases: down.biases, biasesOffset: down.biasesOffset,
                       x: buffers.act, y: y, yOffset: yOffset,
                       m: queryCount, n: d, k: intermediate, required: true)
        batchedDispatchCount += 1
        return true
    }

    func encodeBlock(commandBuffer cb: MTLCommandBuffer,
                            x: MTLBuffer,
                            xOffset: Int = 0,
                            y: MTLBuffer,
                            yOffset: Int = 0,
                            gate: SharedExpertInt8Proj,
                            up: SharedExpertInt8Proj,
                            down: SharedExpertInt8Proj,
                            scratchGate: MTLBuffer,
                            scratchGateOffset: Int = 0,
                            scratchUp: MTLBuffer,
                            scratchUpOffset: Int = 0,
                            scratchAct: MTLBuffer,
                            scratchActOffset: Int = 0,
                            queryCount: Int,
                            d: Int,
                            intermediate: Int,
                            xStrideElements: Int,
                            yStrideElements: Int) throws {
        precondition(queryCount >= 0, "queryCount must be non-negative")
        precondition(d > 0, "d must be positive")
        precondition(intermediate > 0, "intermediate must be positive")
        precondition(xStrideElements >= d, "x stride is too small")
        precondition(yStrideElements >= d, "y stride is too small")
        guard gate.rows == UInt32(intermediate), gate.cols == UInt32(d),
              up.rows == UInt32(intermediate), up.cols == UInt32(d),
              down.rows == UInt32(d), down.cols == UInt32(intermediate) else {
            throw SharedExpertInt8Error.dimensionMismatch(
                "expected gate/up=(\(intermediate),\(d)) down=(\(d),\(intermediate))")
        }

        if try encodeBatched(commandBuffer: cb, x: x, xOffset: xOffset,
                             y: y, yOffset: yOffset,
                             gate: gate, up: up, down: down,
                             queryCount: queryCount, d: d, intermediate: intermediate,
                             xStrideElements: xStrideElements,
                             yStrideElements: yStrideElements) {
            return
        }
        let halfBytes = MemoryLayout<Float16>.stride
        for row in 0..<queryCount {
            try shared.encode(commandBuffer: cb,
                              x: x,
                              xOffset: xOffset + row * xStrideElements * halfBytes,
                              gate: gate,
                              up: up,
                              down: down,
                              y: y,
                              yOffset: yOffset + row * yStrideElements * halfBytes,
                              scratchGate: scratchGate,
                              scratchGateOffset: scratchGateOffset,
                              scratchUp: scratchUp,
                              scratchUpOffset: scratchUpOffset,
                              scratchAct: scratchAct,
                              scratchActOffset: scratchActOffset)
        }
    }
}
