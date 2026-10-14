import Metal
import Testing
@testable import TinyTitan
import TinyTitanValidationSupport

@Suite struct AffineQuantTests {
    private static func packed(bits: Int, rows: Int, columns: Int) -> ([UInt8], [[UInt32]]) {
        let rowBytes = columns * bits / 8
        var bytes = [UInt8](repeating: 0, count: rows * rowBytes)
        var values = Array(repeating: [UInt32](repeating: 0, count: columns), count: rows)
        let mask = UInt32((1 << bits) - 1)
        for row in 0..<rows {
            for column in 0..<columns {
                let value = UInt32((row * 11 + column * 3) & Int(mask))
                values[row][column] = value
                let bit = column * bits
                let byte = row * rowBytes + bit / 8
                let shift = bit % 8
                var word = UInt32(value) << shift
                var remaining = bits + shift
                var index = byte
                while remaining > 0 {
                    bytes[index] |= UInt8(truncatingIfNeeded: word)
                    word >>= 8
                    remaining -= 8
                    index += 1
                }
            }
        }
        return (bytes, values)
    }

    @Test(arguments: [4, 8])
    func gemvDecodesPackedAffine(bits: Int) throws {
        let rows = 3, columns = 128
        let (packed, values) = Self.packed(bits: bits, rows: rows, columns: columns)
        let one = UInt16(truncatingIfNeeded: Float(1).bitPattern >> 16)
        let scales = [UInt16](repeating: one, count: rows * columns / 64)
        let biases = [UInt16](repeating: 0, count: scales.count)
        let input = [Float16](repeating: 1, count: columns)
        let ctx = try MetalContext()
        let kernel = try AffineQuantGEMV(context: ctx, weightBits: bits)
        let w = ctx.device.makeBuffer(bytes: packed, length: packed.count)!
        let s = ctx.device.makeBuffer(bytes: scales, length: scales.count * 2)!
        let b = ctx.device.makeBuffer(bytes: biases, length: biases.count * 2)!
        let x = Fp16Buffer.make(ctx.device, halves: input)!
        let y = Fp16Buffer.make(ctx.device, count: rows)!
        let cb = ctx.queue.makeCommandBuffer()!
        try kernel.encode(commandBuffer: cb, weights: w, scales: s, biases: b,
                      x: x, y: y, m: UInt32(rows), n: UInt32(columns))
        cb.commit(); cb.waitUntilCompleted()
        #expect(cb.status == .completed)
        let actual = Fp16Buffer.read(y, count: rows)
        let expected = values.map { Float($0.reduce(0, +)) }
        #expect(RelError.compute(actual: actual, reference: expected) < 0.002)
    }

    /// The 8-bit GEMV runs `dequant_int8_gemv_vec`: 4-group blocks of 8
    /// bytes a lane, then a 2-bytes-a-lane tail. 2048 columns are all blocks,
    /// 320 are one block plus one tail group, 512 two blocks. Varied weights,
    /// per-group scales and biases, and x, against an exact CPU affine dot;
    /// an x offset that is not 8-byte aligned must still be right (it takes
    /// the generic kernel).
    @Test(arguments: [2048, 320, 512])
    func int8GemvMatchesTheAffineReference(columns: Int) throws {
        let rows = 37
        let groups = columns / 64
        var weights = [UInt8](repeating: 0, count: rows * columns)
        for i in weights.indices { weights[i] = UInt8((i * 37 + i / 7) & 0xFF) }
        func bf16(_ v: Float) -> UInt16 { UInt16(truncatingIfNeeded: v.bitPattern >> 16) }
        func fromBF16(_ h: UInt16) -> Float { Float(bitPattern: UInt32(h) << 16) }
        let scales = (0..<(rows * groups)).map { bf16(0.001 + Float($0 % 13) * 0.0007) }
        let biases = (0..<(rows * groups)).map { bf16(-0.09 + Float($0 % 7) * 0.02) }
        let input = (0..<columns).map { Float16(Float(($0 * 29) % 61 - 30) / 40) }
        var expected = [Float](repeating: 0, count: rows)
        for r in 0..<rows {
            var acc = 0.0
            for c in 0..<columns {
                let g = r * groups + c / 64
                let w = Double(fromBF16(scales[g])) * Double(weights[r * columns + c])
                    + Double(fromBF16(biases[g]))
                acc += w * Double(Float(input[c]))
            }
            expected[r] = Float(acc)
        }
        let ctx = try MetalContext()
        let kernel = try AffineQuantGEMV(context: ctx, weightBits: 8)
        let w = ctx.device.makeBuffer(bytes: weights, length: weights.count)!
        let s = ctx.device.makeBuffer(bytes: scales, length: scales.count * 2)!
        let b = ctx.device.makeBuffer(bytes: biases, length: biases.count * 2)!
        // Offset 0 (vectorized) and 2 halves = 4 bytes (generic fallback).
        for xShift in [0, 2] {
            let x = Fp16Buffer.make(ctx.device,
                                    halves: [Float16](repeating: 0, count: xShift) + input)!
            let y = Fp16Buffer.make(ctx.device, count: rows)!
            let cb = ctx.queue.makeCommandBuffer()!
            try kernel.encode(commandBuffer: cb, weights: w, scales: s, biases: b,
                              x: x, xOffset: xShift * 2, y: y,
                              m: UInt32(rows), n: UInt32(columns))
            cb.commit(); cb.waitUntilCompleted()
            #expect(cb.status == .completed)
            let actual = Fp16Buffer.read(y, count: rows)
            #expect(RelError.compute(actual: actual, reference: expected) < 0.002,
                    "columns \(columns) x offset \(xShift * 2)")
        }
    }

    @Test(arguments: [4, 8])
    func embeddingDecodesPackedAffine(bits: Int) throws {
        let rows = 3, columns = 128
        let (packed, values) = Self.packed(bits: bits, rows: rows, columns: columns)
        let one = UInt16(truncatingIfNeeded: Float(1).bitPattern >> 16)
        let scales = [UInt16](repeating: one, count: rows * columns / 64)
        let biases = [UInt16](repeating: 0, count: scales.count)
        let ctx = try MetalContext()
        let kernel = try AffineQuantEmbeddingLookup(context: ctx, weightBits: bits)
        let w = ctx.device.makeBuffer(bytes: packed, length: packed.count)!
        let s = ctx.device.makeBuffer(bytes: scales, length: scales.count * 2)!
        let b = ctx.device.makeBuffer(bytes: biases, length: biases.count * 2)!
        let y = Fp16Buffer.make(ctx.device, count: columns)!
        let cb = ctx.queue.makeCommandBuffer()!
        try kernel.encode(commandBuffer: cb, table: w, scales: s, biases: b,
                      out: y, tokenId: 1, d: UInt32(columns), outScale: 1,
                      vocab: UInt32(rows))
        cb.commit(); cb.waitUntilCompleted()
        #expect(cb.status == .completed)
        let actual = Fp16Buffer.read(y, count: columns)
        #expect(actual == values[1].map { Float($0) })
    }
}
