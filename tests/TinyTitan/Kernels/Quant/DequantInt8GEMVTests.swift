import Testing
import Foundation
import Metal
@testable import TinyTitan
import TinyTitanValidationSupport

/// Compares the Metal `dequant_int8_gemv` kernel against
/// `DequantInt8GemvRef`, which bulk-dequantizes each row to FP32 and dots
/// with `vDSP_dotpr`. Reference is unit-tested in `DequantInt8GemvRefTests`.
///
/// Covers:
///   * Router shape  — M=128, N=2816
///   * lm_head sub-shape — M=1024, N=2816 (real lm_head is M=262144)
@Suite struct DequantInt8GEMVTests {

    private static func runAndCompare(m: Int, n: Int, seed: UInt64) throws -> Float {
        precondition(n % Quantization.groupSize == 0)
        let groupsPerRow = n / Quantization.groupSize
        var rng = SeedTree(seed).key("int8-gemv-m\(m)-n\(n)")

        var rows: [Quantization.Int8AffineRow] = []
        rows.reserveCapacity(m)
        for _ in 0..<m {
            let raw = (0..<n).map { _ in rng.uniform(-1.0, 1.0) }
            rows.append(Quantization.quantizeInt8Affine(raw))
        }

        var packed = [UInt8](repeating: 0, count: m * n)
        var scales = [UInt16](repeating: 0, count: m * groupsPerRow)
        var biases = [UInt16](repeating: 0, count: m * groupsPerRow)
        for row in 0..<m {
            for i in 0..<n { packed[row * n + i] = rows[row].packed[i] }
            for g in 0..<groupsPerRow {
                scales[row * groupsPerRow + g] = rows[row].scales[g]
                biases[row * groupsPerRow + g] = rows[row].biases[g]
            }
        }

        let xFp32 = (0..<n).map { _ in rng.uniform(-1.0, 1.0) }
        let xFp16 = xFp32.map { Float16($0) }
        let xRef = xFp16.map { Float($0) }

        let ctx = try MetalContext()
        let kernel = try DequantInt8GEMV(context: ctx)

        guard let wBuf = ctx.device.makeBuffer(
                bytes: packed, length: packed.count,
                options: .storageModeShared),
              let sBuf = ctx.device.makeBuffer(
                bytes: scales, length: scales.count * MemoryLayout<UInt16>.size,
                options: .storageModeShared),
              let bBuf = ctx.device.makeBuffer(
                bytes: biases, length: biases.count * MemoryLayout<UInt16>.size,
                options: .storageModeShared),
              let xBuf = Fp16Buffer.make(ctx.device, halves: xFp16),
              let yBuf = Fp16Buffer.make(ctx.device, count: m) else {
            Issue.record("Failed to allocate buffers"); return .infinity
        }
        guard let cmd = ctx.queue.makeCommandBuffer() else {
            Issue.record("Failed to make command buffer"); return .infinity
        }
        try kernel.encode(commandBuffer: cmd,
                      weights: wBuf, scales: sBuf, biases: bBuf,
                      x: xBuf, y: yBuf,
                      m: UInt32(m), n: UInt32(n))
        cmd.commit()
        cmd.waitUntilCompleted()

        let ref = DequantInt8GemvRef.apply(weightRows: rows, x: xRef, n: n)
        let actual = Fp16Buffer.read(yBuf, count: m)
        return RelError.compute(actual: actual, reference: ref)
    }

    @Test func gemv_router_shape() throws {
        let rel = try Self.runAndCompare(m: 128, n: 2816, seed: 0x151)
        #expect(rel < Tolerance.fp16Reduction, "router rel=\(rel)")
    }

    @Test func gemv_lmHeadSubShape() throws {
        let rel = try Self.runAndCompare(m: 1024, n: 2816, seed: 0x152)
        #expect(rel < Tolerance.fp16Reduction, "lm_head sub-shape rel=\(rel)")
    }

    @Test(arguments: [128, 256, 1024] as [Int],
                     OffByMultiples.multiplesOfGroup.filter { $0 <= 512 })
    func gemv_sweep(m: Int, n: Int) throws {
        let rel = try Self.runAndCompare(m: m, n: n, seed: UInt64(m * 1000 + n))
        #expect(rel < Tolerance.fp16Reduction, "M=\(m) N=\(n) rel=\(rel)")
    }
}

/// The pair-load variants (function constant 75) read the same bytes and
/// halves two at a time; their output must be the byte-load kernels' bit for
/// bit, generic and shape-specialized, for the GEMV and the shared expert's
/// fused gate/up.
@Suite struct Int8PairLoadTests {
    private static func randomBuffers(_ ctx: MetalContext, rows: Int, cols: Int,
                                      rng: inout SplitMix64) throws -> (w: MTLBuffer, s: MTLBuffer, b: MTLBuffer) {
        let groups = rows * cols / Quantization.groupSize
        let w = (0..<(rows * cols)).map { _ in UInt8(truncatingIfNeeded: Int(rng.uniform(0, 255.99))) }
        let s = (0..<groups).map { _ in Quantization.bf16Bits(rng.uniform(0.001, 0.02)) }
        let b = (0..<groups).map { _ in Quantization.bf16Bits(rng.uniform(-0.5, 0.5)) }
        return (try #require(ctx.device.makeBuffer(bytes: w, length: w.count, options: .storageModeShared)),
                try #require(ctx.device.makeBuffer(bytes: s, length: groups * 2, options: .storageModeShared)),
                try #require(ctx.device.makeBuffer(bytes: b, length: groups * 2, options: .storageModeShared)))
    }

    private static func run(_ ctx: MetalContext, _ pso: MTLComputePipelineState,
                            buffers: [MTLBuffer], m: Int, n: Int, out: MTLBuffer) throws -> [UInt16] {
        let cb = try #require(ctx.queue.makeCommandBuffer())
        let enc = try #require(cb.makeComputeCommandEncoder())
        enc.setComputePipelineState(pso)
        for (i, buffer) in buffers.enumerated() { enc.setBuffer(buffer, offset: 0, index: i) }
        var mm = UInt32(m), nn = UInt32(n)
        enc.setBytes(&mm, length: 4, index: buffers.count)
        enc.setBytes(&nn, length: 4, index: buffers.count + 1)
        enc.dispatchThreadgroups(MTLSize(width: (m + 7) / 8, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.endEncoding()
        cb.commit(); cb.waitUntilCompleted()
        return Fp16Buffer.readHalf(out, count: m).map(\.bitPattern)
    }

    @Test("GEMV pair loads match byte loads", arguments: [(2048, 512), (512, 2048), (128, 2816)])
    func gemv(shape: (Int, Int)) throws {
        let (m, n) = shape
        let ctx = try MetalContext()
        var rng = SeedTree(0x75).key("int8-pair-\(m)x\(n)")
        let (w, s, b) = try Self.randomBuffers(ctx, rows: m, cols: n, rng: &rng)
        let x = try #require(Fp16Buffer.make(ctx.device, halves: (0..<n).map { _ in Float16(rng.uniform(-2.0, 2.0)) }))
        let y = try #require(Fp16Buffer.make(ctx.device, count: m))
        let shapeFC = [MetalFunctionConstant(index: 70, value: .uint32(UInt32(m))),
                       MetalFunctionConstant(index: 71, value: .uint32(UInt32(n))),
                       MetalFunctionConstant(index: 72, value: .bool(true))]
        let bytes = try Self.run(ctx, ctx.pipeline("dequant_int8_gemv_simd"), buffers: [w, s, b, x, y], m: m, n: n, out: y)
        for constants in [[DequantInt8GEMV.pairConstant], shapeFC + [DequantInt8GEMV.pairConstant]] {
            let pairs = try Self.run(ctx, ctx.pipeline("dequant_int8_gemv_simd", constants: constants),
                                     buffers: [w, s, b, x, y], m: m, n: n, out: y)
            #expect(pairs == bytes, "\(zip(pairs, bytes).filter { $0 != $1 }.count) of \(m) rows differ")
        }
        #expect(bytes.contains { $0 != 0 })
    }

    @Test("Shared gate/up pair loads match byte loads", arguments: [false, true])
    func sharedGateUp(silu: Bool) throws {
        let m = 512, n = 2048
        let ctx = try MetalContext()
        var rng = SeedTree(0x75).key("int8-pair-shared-\(silu)")
        let gate = try Self.randomBuffers(ctx, rows: m, cols: n, rng: &rng)
        let up = try Self.randomBuffers(ctx, rows: m, cols: n, rng: &rng)
        let x = try #require(Fp16Buffer.make(ctx.device, halves: (0..<n).map { _ in Float16(rng.uniform(-2.0, 2.0)) }))
        let act = try #require(Fp16Buffer.make(ctx.device, count: m))
        let activation = silu ? [MetalFunctionConstant(index: 74, value: .bool(true))] : []
        let buffers = [gate.w, gate.s, gate.b, up.w, up.s, up.b, x, act]
        let bytes = try Self.run(ctx, ctx.pipeline("shared_int8_gate_up_act_simd", constants: activation),
                                 buffers: buffers, m: m, n: n, out: act)
        let paired = try ctx.pipeline("shared_int8_gate_up_act_simd", constants: [
            MetalFunctionConstant(index: 70, value: .uint32(UInt32(m))),
            MetalFunctionConstant(index: 71, value: .uint32(UInt32(n))),
            MetalFunctionConstant(index: 72, value: .bool(true)),
            MetalFunctionConstant(index: 73, value: .uint32(8)),
            DequantInt8GEMV.pairConstant,
        ] + activation)
        let pairs = try Self.run(ctx, paired, buffers: buffers, m: m, n: n, out: act)
        #expect(pairs == bytes, "\(zip(pairs, bytes).filter { $0 != $1 }.count) of \(m) rows differ")
        #expect(bytes.contains { $0 != 0 })
    }
}
