import Testing
import Foundation
import Metal
@testable import TinyTitan

/// The simdgroup sigmoid-bias top-k selector against the serial one it
/// replaced: same experts in the same order and bit-identical weights,
/// including exact key ties (lower index wins) and non-multiple-of-32 counts.
@Suite struct RouterSigmoidBiasSelectTests {
    private func run(_ pipeline: String, logits: [Float], bias: [Float], k: UInt32)
        throws -> ([UInt32], [UInt16]) {
        let ctx = try MetalContext()
        let pso = try ctx.pipeline(pipeline)
        let n = logits.count
        let l = try #require(ctx.device.makeBuffer(bytes: logits, length: n * 4, options: .storageModeShared))
        let b = try #require(ctx.device.makeBuffer(bytes: bias, length: n * 4, options: .storageModeShared))
        let idx = try #require(ctx.device.makeBuffer(length: 64, options: .storageModeShared))
        let w = try #require(ctx.device.makeBuffer(length: 64, options: .storageModeShared))
        let cb = try #require(ctx.queue.makeCommandBuffer())
        let e = try #require(cb.makeComputeCommandEncoder())
        e.setComputePipelineState(pso)
        e.setBuffer(l, offset: 0, index: 0); e.setBuffer(b, offset: 0, index: 1)
        e.setBuffer(idx, offset: 0, index: 2); e.setBuffer(w, offset: 0, index: 3)
        var ne = UInt32(n), kk = k
        var scale: Float = 8
        e.setBytes(&ne, length: 4, index: 4); e.setBytes(&kk, length: 4, index: 5)
        e.setBytes(&scale, length: 4, index: 6)
        e.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        e.endEncoding()
        cb.commit(); cb.waitUntilCompleted()
        let ip = idx.contents().bindMemory(to: UInt32.self, capacity: Int(k))
        let wp = w.contents().bindMemory(to: UInt16.self, capacity: Int(k))
        return ((0..<Int(k)).map { ip[$0] }, (0..<Int(k)).map { wp[$0] })
    }

    private func expectSame(logits: [Float], bias: [Float]) throws {
        let serial = try run("router_topk_select_sigmoid_bias", logits: logits, bias: bias, k: 8)
        let simd = try run("router_topk_select_sigmoid_bias_simd", logits: logits, bias: bias, k: 8)
        #expect(serial.0 == simd.0)
        #expect(serial.1 == simd.1)
    }

    @Test func randomLogitsMatchSerial() throws {
        var state: UInt64 = 0x1234
        func next() -> Float {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            return Float((state >> 40) & 0xFFFFFF) / Float(0xFFFFFF) * 8 - 4
        }
        for _ in 0..<20 {
            let logits = (0..<128).map { _ in next() }
            let bias = (0..<128).map { _ in next() * 0.05 }
            try expectSame(logits: logits, bias: bias)
        }
    }

    @Test func tiedKeysPreferTheLowerIndex() throws {
        // Coarse logits and zero bias: many experts share each key exactly.
        let logits = (0..<128).map { Float(($0 * 7) % 5) }
        try expectSame(logits: logits, bias: [Float](repeating: 0, count: 128))
    }

    @Test func expertCountNotAMultipleOf32() throws {
        let logits = (0..<48).map { Float(($0 * 37) % 23) / 5 - 2 }
        try expectSame(logits: logits, bias: (0..<48).map { Float($0 % 3) * 0.01 })
    }
}
