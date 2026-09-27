import Foundation
import Metal
import Testing
@testable import TinyTitan
import TinyTitanValidationSupport

/// The simdgroup score kernel must choose the experts the per-row kernel
/// chooses, except where two scores are within rounding of each other.
@Suite struct PrefillRouterSgmmTests {
    @Test func sgmmScoresSelectTheSameExperts() throws {
        let experts = 256, d = 512, topK = 8, rows = 100, stride = d + 8
        var rng = SeedTree(0x2077).key("router-sgmm")
        var packed = [UInt8](), scales = [UInt16](), biases = [UInt16]()
        for _ in 0..<experts {
            let q = Quantization.quantizeInt8Affine((0..<d).map { _ in rng.uniform(-0.3, 0.3) })
            packed += q.packed; scales += q.scales; biases += q.biases
        }
        var hidden = [Float16](repeating: 0, count: rows * stride)
        for r in 0..<rows { for k in 0..<d { hidden[r * stride + k] = Float16(rng.uniform(-2, 2)) } }
        let eff = (0..<d).map { _ in Quantization.bf16Bits(rng.uniform(0.5, 1.5)) }
        let per = (0..<experts).map { _ in Quantization.bf16Bits(rng.uniform(0.8, 1.2)) }

        let ctx = try MetalContext()
        let dev = ctx.device
        let w = dev.makeBuffer(bytes: packed, length: packed.count, options: .storageModeShared)!
        let s = dev.makeBuffer(bytes: scales, length: scales.count * 2, options: .storageModeShared)!
        let b = dev.makeBuffer(bytes: biases, length: biases.count * 2, options: .storageModeShared)!
        let h = Fp16Buffer.make(dev, halves: hidden)!
        let e = dev.makeBuffer(bytes: eff, length: eff.count * 2, options: .storageModeShared)!
        let p = dev.makeBuffer(bytes: per, length: per.count * 2, options: .storageModeShared)!

        func run(sgmm: Bool) throws -> ([UInt32], [Float16]) {
            let router = try PrefillRouter(context: ctx, weightBits: 8)
            router.sgmmEnabled = sgmm
            let idx = dev.makeBuffer(length: rows * topK * 4, options: .storageModeShared)!
            let wts = dev.makeBuffer(length: rows * topK * 2, options: .storageModeShared)!
            let cb = ctx.queue.makeCommandBuffer()!
            try router.encodeBlock(commandBuffer: cb, weights: w, scales: s, biases: b,
                                   hidden: h, effectiveScale: e, perExpertScale: p,
                                   outIndices: idx, outWeights: wts, queryCount: UInt32(rows),
                                   numExperts: UInt32(experts), d: UInt32(d), topK: UInt32(topK),
                                   hiddenStrideElements: UInt32(stride))
            cb.commit(); cb.waitUntilCompleted()
            #expect(cb.error == nil)
            #expect(router.sgmmDispatchCount == (sgmm ? 1 : 0))
            let ip = idx.contents().bindMemory(to: UInt32.self, capacity: rows * topK)
            return (Array(UnsafeBufferPointer(start: ip, count: rows * topK)),
                    Fp16Buffer.readHalf(wts, count: rows * topK))
        }
        let (refIdx, refW) = try run(sgmm: false)
        let (gotIdx, gotW) = try run(sgmm: true)
        var sameSets = 0
        var maxWeightDiff: Float = 0
        for r in 0..<rows {
            let a = refIdx[(r * topK)..<((r + 1) * topK)], g = gotIdx[(r * topK)..<((r + 1) * topK)]
            if Set(a) == Set(g) { sameSets += 1 }
            if Array(a) == Array(g) {
                for i in (r * topK)..<((r + 1) * topK) {
                    maxWeightDiff = max(maxWeightDiff, abs(Float(refW[i]) - Float(gotW[i])))
                }
            }
        }
        #expect(sameSets >= rows - 2, "same expert sets in \(sameSets) of \(rows) rows")
        #expect(maxWeightDiff <= 5e-3, "max route weight diff \(maxWeightDiff)")
        print("ROUTERSGMM same sets \(sameSets)/\(rows) max weight diff \(maxWeightDiff)")
    }
}
