import Testing
import Foundation
import Metal
@testable import TinyTitan
import TinyTitanValidationSupport

/// `shared_scalar_gate_rows` replaces one GEMV plus one sigmoid-mul dispatch
/// per chunk row; it must reproduce them bit for bit.
@Suite struct SharedScalarGateRowsTests {
    @Test(arguments: [true, false])
    func batchedGateMatchesPerRowDispatchesBitForBit(_ int8: Bool) throws {
        let ctx = try MetalContext()
        let rows = 37
        let n = 2048
        let groups = n / Quantization.groupSize
        var rng = SeedTree(0x5CA1).key("scalar-gate-\(int8)")
        let x = (0..<(rows * n)).map { _ in Float16(rng.uniform(-1, 1)) }
        let y = (0..<(rows * n)).map { _ in Float16(rng.uniform(-2, 2)) }
        func bf16(_ v: Float) -> UInt16 { UInt16(v.bitPattern >> 16) }

        // Weights, then scales, then biases in one buffer, like a TensorView.
        var blob = [UInt8]()
        if int8 {
            blob += (0..<n).map { _ in UInt8(Int(rng.uniform(0, 255.99))) }
            for _ in 0..<groups { let b = bf16(rng.uniform(0.001, 0.01)); blob += [UInt8(b & 0xff), UInt8(b >> 8)] }
            for _ in 0..<groups { let b = bf16(rng.uniform(-0.5, 0.5)); blob += [UInt8(b & 0xff), UInt8(b >> 8)] }
        } else {
            for _ in 0..<n { let b = bf16(rng.uniform(-0.05, 0.05)); blob += [UInt8(b & 0xff), UInt8(b >> 8)] }
        }
        let scaleOffset = n
        let biasOffset = n + groups * 2
        let device = ctx.device
        let w = device.makeBuffer(bytes: blob, length: blob.count, options: .storageModeShared)!
        let xBuf = Fp16Buffer.make(device, halves: x)!
        let yRef = Fp16Buffer.make(device, halves: y)!
        let yNew = Fp16Buffer.make(device, halves: y)!
        let gates = Fp16Buffer.make(device, count: rows)!
        let halfBytes = MemoryLayout<Float16>.stride

        let cb = ctx.queue.makeCommandBuffer()!
        let elementwise = try Elementwise(context: ctx)
        let int8GEMV = try DequantInt8GEMV(context: ctx)
        let bf16GEMV = try BF16GEMV(context: ctx)
        for row in 0..<rows {
            if int8 {
                try int8GEMV.encode(commandBuffer: cb, weights: w, scales: w, scalesOffset: scaleOffset,
                                    biases: w, biasesOffset: biasOffset,
                                    x: xBuf, xOffset: row * n * halfBytes,
                                    y: gates, yOffset: row * halfBytes, m: 1, n: UInt32(n))
            } else {
                try bf16GEMV.encode(commandBuffer: cb, weights: w, x: xBuf, xOffset: row * n * halfBytes,
                                    y: gates, yOffset: row * halfBytes, m: 1, n: UInt32(n))
            }
        }
        for row in 0..<rows {
            try elementwise.encodeSigmoidScalarMul(commandBuffer: cb, y: yRef, yOffset: row * n * halfBytes,
                                                   gate: gates, gateOffset: row * halfBytes, count: n)
        }
        let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(try ctx.pipeline("shared_scalar_gate_rows"))
        enc.setBuffer(w, offset: 0, index: 0)
        enc.setBuffer(w, offset: int8 ? scaleOffset : 0, index: 1)
        enc.setBuffer(w, offset: int8 ? biasOffset : 0, index: 2)
        enc.setBuffer(xBuf, offset: 0, index: 3)
        enc.setBuffer(yNew, offset: 0, index: 4)
        var r = UInt32(rows), width = UInt32(n), flag: UInt32 = int8 ? 1 : 0
        enc.setBytes(&r, length: 4, index: 5)
        enc.setBytes(&width, length: 4, index: 6)
        enc.setBytes(&flag, length: 4, index: 7)
        enc.dispatchThreadgroups(MTLSize(width: (rows + 7) / 8, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        #expect(cb.error == nil)

        let a = yRef.contents().bindMemory(to: UInt16.self, capacity: rows * n)
        let b = yNew.contents().bindMemory(to: UInt16.self, capacity: rows * n)
        var mismatches = 0
        var changed = 0
        for i in 0..<(rows * n) {
            if a[i] != b[i] { mismatches += 1 }
            if b[i] != y[i].bitPattern { changed += 1 }
        }
        #expect(mismatches == 0, "int8=\(int8): \(mismatches) of \(rows * n) differ")
        #expect(changed > rows * n / 2, "gate did not change y")
    }
}
