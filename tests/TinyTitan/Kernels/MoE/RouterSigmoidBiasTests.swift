import Foundation
import Metal
import Testing
@testable import TinyTitan
import TinyTitanValidationSupport

/// LFM2's routing (mlx-lm `Lfm2MoeSparseMoeBlock`): experts are selected on
/// `sigmoid(logit) + expert_bias` and weighted by the unbiased sigmoid scores
/// over their sum plus 1e-6.
@Suite struct RouterSigmoidBiasTests {
    private static let experts = 64
    private static let dimension = 128
    private static let topK = 4

    @Test func selectionUsesBiasAndWeightsDoNot() throws {
        var rng = SplitMix64(seed: 0x51_6B1A5)
        let weights = (0..<Self.experts).map { _ in
            (0..<Self.dimension).map { _ in rng.uniform(-0.1, 0.1) }
        }
        let hidden = (0..<Self.dimension).map { _ in rng.uniform(-1, 1) }
        // A bias large enough to change the selection on its own.
        var bias = (0..<Self.experts).map { _ in rng.uniform(-0.05, 0.05) }
        bias[Self.experts - 1] = 2.0

        let rows = weights.map { Quantization.quantizeInt8Affine($0) }
        let logits = DequantInt8GemvRef.apply(weightRows: rows, x: hidden, n: Self.dimension)
        let scores = logits.map { 1 / (1 + exp(-$0)) }
        let order = (0..<Self.experts).sorted {
            let a = scores[$0] + bias[$0], b = scores[$1] + bias[$1]
            return a == b ? $0 < $1 : a > b
        }
        let chosen = Array(order.prefix(Self.topK))
        let sum = chosen.map { scores[$0] }.reduce(0, +) + 1e-6
        let expectedWeights = chosen.map { scores[$0] / sum }
        #expect(chosen.contains(Self.experts - 1), "the biased expert must be selected")

        let context = try MetalContext()
        let kernel = try MoE(context: context, topKExperts: Self.topK)
        let packed = rows.flatMap(\.packed)
        let scales = rows.flatMap(\.scales)
        let biases = rows.flatMap(\.biases)
        let ones = [UInt16](repeating: 0x3F80, count: max(Self.dimension, Self.experts))
        guard let w = context.device.makeBuffer(bytes: packed, length: packed.count,
                                                options: .storageModeShared),
              let s = context.device.makeBuffer(bytes: scales, length: scales.count * 2,
                                                options: .storageModeShared),
              let b = context.device.makeBuffer(bytes: biases, length: biases.count * 2,
                                                options: .storageModeShared),
              let h = Fp16Buffer.make(context.device, values: hidden),
              let one = context.device.makeBuffer(bytes: ones, length: ones.count * 2,
                                                  options: .storageModeShared),
              let selectionBias = context.device.makeBuffer(bytes: bias, length: bias.count * 4,
                                                            options: .storageModeShared),
              let idx = context.device.makeBuffer(length: Self.topK * 4, options: .storageModeShared),
              let out = Fp16Buffer.make(context.device, count: Self.topK),
              let cb = context.queue.makeCommandBuffer() else {
            throw CocoaError(.fileReadUnknown)
        }
        try kernel.encodeRouter(commandBuffer: cb, weights: w, scales: s, biases: b,
                                hidden: h, effectiveScale: one, perExpertScale: one,
                                outIndices: idx, outWeights: out,
                                numExperts: UInt32(Self.experts), d: UInt32(Self.dimension),
                                topK: UInt32(Self.topK), selectionBias: (selectionBias, 0))
        cb.commit()
        cb.waitUntilCompleted()
        #expect(cb.error == nil)
        let indices = (0..<Self.topK).map {
            Int(idx.contents().bindMemory(to: UInt32.self, capacity: Self.topK)[$0])
        }
        #expect(indices == chosen)
        let actual = Fp16Buffer.read(out, count: Self.topK)
        let maxError = zip(actual, expectedWeights).map { abs($0 - $1) }.max() ?? 0
        #expect(maxError < 2e-3)
    }

    /// The batched (prefill) router must choose and weight exactly as the
    /// decode router does, or a prompt and its continuation route differently.
    @Test func prefillBlockMatchesDecodeRouterRowByRow() throws {
        var rng = SplitMix64(seed: 0xB10C_5161)
        let rows = 5
        let weights = (0..<Self.experts).map { _ in
            (0..<Self.dimension).map { _ in rng.uniform(-0.1, 0.1) }
        }
        let hidden = (0..<(rows * Self.dimension)).map { _ in rng.uniform(-1, 1) }
        let bias = (0..<Self.experts).map { _ in rng.uniform(-0.1, 0.1) }
        let q = weights.map { Quantization.quantizeInt8Affine($0) }
        let packed = q.flatMap(\.packed), scales = q.flatMap(\.scales), biases = q.flatMap(\.biases)
        let ones = [UInt16](repeating: 0x3F80, count: max(Self.dimension, Self.experts))
        let context = try MetalContext()
        let decode = try MoE(context: context, topKExperts: Self.topK)
        let prefill = try PrefillRouter(context: context)
        let dev = context.device
        guard let w = dev.makeBuffer(bytes: packed, length: packed.count, options: .storageModeShared),
              let s = dev.makeBuffer(bytes: scales, length: scales.count * 2, options: .storageModeShared),
              let b = dev.makeBuffer(bytes: biases, length: biases.count * 2, options: .storageModeShared),
              let one = dev.makeBuffer(bytes: ones, length: ones.count * 2, options: .storageModeShared),
              let sel = dev.makeBuffer(bytes: bias, length: bias.count * 4, options: .storageModeShared),
              let block = Fp16Buffer.make(dev, values: hidden),
              let blockIdx = dev.makeBuffer(length: rows * Self.topK * 4, options: .storageModeShared),
              let blockW = Fp16Buffer.make(dev, count: rows * Self.topK),
              let cb = context.queue.makeCommandBuffer() else { throw CocoaError(.fileReadUnknown) }
        try prefill.encodeBlock(commandBuffer: cb, weights: w, scales: s, biases: b, hidden: block,
                                effectiveScale: one, perExpertScale: one,
                                outIndices: blockIdx, outWeights: blockW,
                                queryCount: UInt32(rows), numExperts: UInt32(Self.experts),
                                d: UInt32(Self.dimension), topK: UInt32(Self.topK),
                                hiddenStrideElements: UInt32(Self.dimension),
                                selectionBias: (sel, 0))
        cb.commit()
        cb.waitUntilCompleted()
        let gotIdx = UnsafeBufferPointer(start: blockIdx.contents().assumingMemoryBound(to: UInt32.self),
                                         count: rows * Self.topK)
        let gotW = Fp16Buffer.read(blockW, count: rows * Self.topK)
        for row in 0..<rows {
            let slice = Array(hidden[(row * Self.dimension)..<((row + 1) * Self.dimension)])
            guard let h = Fp16Buffer.make(dev, values: slice),
                  let idx = dev.makeBuffer(length: Self.topK * 4, options: .storageModeShared),
                  let out = Fp16Buffer.make(dev, count: Self.topK),
                  let step = context.queue.makeCommandBuffer() else { throw CocoaError(.fileReadUnknown) }
            try decode.encodeRouter(commandBuffer: step, weights: w, scales: s, biases: b,
                                    hidden: h, effectiveScale: one, perExpertScale: one,
                                    outIndices: idx, outWeights: out,
                                    numExperts: UInt32(Self.experts), d: UInt32(Self.dimension),
                                    topK: UInt32(Self.topK), selectionBias: (sel, 0))
            step.commit()
            step.waitUntilCompleted()
            let want = UnsafeBufferPointer(start: idx.contents().assumingMemoryBound(to: UInt32.self),
                                           count: Self.topK)
            #expect(Array(gotIdx[(row * Self.topK)..<((row + 1) * Self.topK)]) == Array(want), "row \(row)")
            let wantW = Fp16Buffer.read(out, count: Self.topK)
            let err = zip(gotW[(row * Self.topK)..<((row + 1) * Self.topK)], wantW)
                .map { abs($0 - $1) }.max() ?? 0
            #expect(err < 2e-3, "row \(row) weights differ by \(err)")
        }
    }
}
