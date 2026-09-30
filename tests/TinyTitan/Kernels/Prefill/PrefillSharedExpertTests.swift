import Foundation
import Metal
import Testing
@testable import TinyTitan
import TinyTitanValidationSupport

@Suite struct PrefillSharedExpertTests {
    private static let rows = 4
    private static let d = 128
    private static let f = 64
    private static let xStride = 144
    private static let yStride = 137
    private static let sentinel = Float16(-7.25)

    @Test func blockSharedExpertMatchesRepeatedScalarRows() throws {
        try Self.runBlockSharedExpertMatchesRepeatedScalarRows()
    }

    @Test func sharedExpertPhaseSplitMatchesCurrentPrefillBlock() throws {
        var rng = SeedTree(0xC0FFEE).key("prefill-shared-expert-phase-split")
        let ctx = try MetalContext()
        let shared = try SharedExpertInt8(context: ctx)
        let prefill = try PrefillSharedExpert(context: ctx)

        let x = Self.makeInputBlock(rng: &rng)
        let gate = Self.makeWeights(rows: Self.f, cols: Self.d, rng: &rng)
        let up = Self.makeWeights(rows: Self.f, cols: Self.d, rng: &rng)
        let down = Self.makeWeights(rows: Self.d, cols: Self.f, rng: &rng)
        let yElements = Self.rows * Self.d

        guard let xBuf = Fp16Buffer.make(ctx.device, halves: x),
              let yRef = Fp16Buffer.make(ctx.device, halves: Array(repeating: Self.sentinel, count: yElements)),
              let ySplit = Fp16Buffer.make(ctx.device, halves: Array(repeating: Self.sentinel, count: yElements)),
              let scratchGate = Fp16Buffer.make(ctx.device, count: Self.f),
              let scratchUp = Fp16Buffer.make(ctx.device, count: Self.f),
              let scratchAct = Fp16Buffer.make(ctx.device, count: Self.rows * Self.f) else {
            Issue.record("buffer allocation failed")
            return
        }

        let gateProj = Self.makeProjection(ctx: ctx, packed: gate, rows: Self.f, cols: Self.d)
        let upProj = Self.makeProjection(ctx: ctx, packed: up, rows: Self.f, cols: Self.d)
        let downProj = Self.makeProjection(ctx: ctx, packed: down, rows: Self.d, cols: Self.f)
        let halfBytes = MemoryLayout<Float16>.stride

        let refCB = ctx.queue.makeCommandBuffer()!
        try prefill.encodeBlock(commandBuffer: refCB,
                                x: xBuf,
                                y: yRef,
                                gate: gateProj,
                                up: upProj,
                                down: downProj,
                                scratchGate: scratchGate,
                                scratchUp: scratchUp,
                                scratchAct: scratchAct,
                                queryCount: Self.rows,
                                d: Self.d,
                                intermediate: Self.f,
                                xStrideElements: Self.xStride,
                                yStrideElements: Self.d)
        refCB.commit()
        refCB.waitUntilCompleted()
        #expect(refCB.error == nil)

        let splitCB = ctx.queue.makeCommandBuffer()!
        for row in 0..<Self.rows {
            try shared.encodePhase1(commandBuffer: splitCB,
                                    x: xBuf,
                                    xOffset: row * Self.xStride * halfBytes,
                                    gate: gateProj,
                                    up: upProj,
                                    scratchAct: scratchAct,
                                    scratchActOffset: row * Self.f * halfBytes)
        }
        for row in 0..<Self.rows {
            try shared.encodeDown(commandBuffer: splitCB,
                                  down: downProj,
                                  y: ySplit,
                                  yOffset: row * Self.d * halfBytes,
                                  scratchAct: scratchAct,
                                  scratchActOffset: row * Self.f * halfBytes)
        }
        splitCB.commit()
        splitCB.waitUntilCompleted()
        #expect(splitCB.error == nil)

        let ref = Fp16Buffer.readHalf(yRef, count: yElements)
        let got = Fp16Buffer.readHalf(ySplit, count: yElements)
        #expect(got == ref)
    }

    @Test func blockSharedExpertThenPostF1NormMatchesRepeatedScalarRows() throws {
        var rng = SeedTree(0xC0FFEE).key("prefill-shared-expert-postf1")
        let ctx = try MetalContext()
        let scalar = try SharedExpertInt8(context: ctx)
        let scalarRMS = try RMSNorm(context: ctx)
        let prefill = try PrefillSharedExpert(context: ctx)
        let prefillRMS = try PrefillRMSNorm(context: ctx)

        let x = Self.makeInputBlock(rng: &rng)
        let gate = Self.makeWeights(rows: Self.f, cols: Self.d, rng: &rng)
        let up = Self.makeWeights(rows: Self.f, cols: Self.d, rng: &rng)
        let down = Self.makeWeights(rows: Self.d, cols: Self.f, rng: &rng)
        let postF1 = Self.makeBF16Weights(rng: &rng)
        let yElements = Self.rows * Self.d

        guard let xBuf = Fp16Buffer.make(ctx.device, halves: x),
              let yRef = Fp16Buffer.make(ctx.device, halves: Array(repeating: Self.sentinel, count: yElements)),
              let yGot = Fp16Buffer.make(ctx.device, halves: Array(repeating: Self.sentinel, count: yElements)),
              let scratchGate = Fp16Buffer.make(ctx.device, count: Self.f),
              let scratchUp = Fp16Buffer.make(ctx.device, count: Self.f),
              let scratchAct = Fp16Buffer.make(ctx.device, count: Self.f),
              let postF1Buf = ctx.device.makeBuffer(bytes: postF1,
                                                     length: postF1.count * MemoryLayout<UInt16>.stride,
                                                     options: .storageModeShared) else {
            Issue.record("buffer allocation failed")
            return
        }

        let gateProj = Self.makeProjection(ctx: ctx, packed: gate, rows: Self.f, cols: Self.d)
        let upProj = Self.makeProjection(ctx: ctx, packed: up, rows: Self.f, cols: Self.d)
        let downProj = Self.makeProjection(ctx: ctx, packed: down, rows: Self.d, cols: Self.f)

        let halfBytes = MemoryLayout<Float16>.stride
        let refCB = ctx.queue.makeCommandBuffer()!
        for row in 0..<Self.rows {
            try scalar.encode(commandBuffer: refCB,
                              x: xBuf,
                              xOffset: row * Self.xStride * halfBytes,
                              gate: gateProj,
                              up: upProj,
                              down: downProj,
                              y: yRef,
                              yOffset: row * Self.d * halfBytes,
                              scratchAct: scratchAct)
            try scalarRMS.encodeBF16W(commandBuffer: refCB,
                                  x: yRef,
                                  xOffset: row * Self.d * halfBytes,
                                  weight: postF1Buf,
                                  out: yRef,
                                  outOffset: row * Self.d * halfBytes,
                                  d: UInt32(Self.d),
                                  eps: 1e-6)
        }
        refCB.commit()
        refCB.waitUntilCompleted()
        #expect(refCB.error == nil)

        let gotCB = ctx.queue.makeCommandBuffer()!
        try prefill.encodeBlock(commandBuffer: gotCB,
                                x: xBuf,
                                y: yGot,
                                gate: gateProj,
                                up: upProj,
                                down: downProj,
                                scratchGate: scratchGate,
                                scratchUp: scratchUp,
                                scratchAct: scratchAct,
                                queryCount: Self.rows,
                                d: Self.d,
                                intermediate: Self.f,
                                xStrideElements: Self.xStride,
                                yStrideElements: Self.d)
        try prefillRMS.encodeBF16W(commandBuffer: gotCB,
                               x: yGot,
                               weight: postF1Buf,
                               out: yGot,
                               t: UInt32(Self.rows),
                               d: UInt32(Self.d),
                               eps: 1e-6)
        gotCB.commit()
        gotCB.waitUntilCompleted()
        #expect(gotCB.error == nil)

        let ref = Fp16Buffer.readHalf(yRef, count: yElements)
        let got = Fp16Buffer.readHalf(yGot, count: yElements)
        #expect(got == ref)
    }

    @Test(arguments: [(4, 37), (4, 100), (8, 64), (8, 129)])
    func batchedBlockTracksPerRowPath(_ c: (bits: Int, rows: Int)) throws {
        var rng = SeedTree(0xBA7C).key("prefill-shared-batched-\(c.bits)-\(c.rows)")
        let ctx = try MetalContext()
        let d = 256
        let f = 128
        let batched = try PrefillSharedExpert(context: ctx, weightBits: c.bits, siluActivation: true)
        batched.batchedEnabled = true
        let perRow = try PrefillSharedExpert(context: ctx, weightBits: c.bits, siluActivation: true)
        perRow.batchedEnabled = false

        func projection(rows: Int, cols: Int) -> SharedExpertInt8Proj {
            var packed = [UInt8](), scales = [UInt16](), biases = [UInt16]()
            for _ in 0..<rows {
                let values = (0..<cols).map { _ in rng.uniform(-0.4, 0.4) }
                if c.bits == 4 {
                    let q = Quantization.quantizeInt4Affine(values)
                    packed += q.packed; scales += q.scales; biases += q.biases
                } else {
                    let q = Quantization.quantizeInt8Affine(values)
                    packed += q.packed; scales += q.scales; biases += q.biases
                }
            }
            return Self.makeProjection(ctx: ctx, packed: (packed, scales, biases), rows: rows, cols: cols)
        }
        let gate = projection(rows: f, cols: d)
        let up = projection(rows: f, cols: d)
        let down = projection(rows: d, cols: f)
        let x = (0..<(c.rows * d)).map { _ in Float16(rng.uniform(-1, 1)) }
        let prefix = 8
        guard let xBuf = Fp16Buffer.make(ctx.device, halves: Array(repeating: 0, count: prefix) + x),
              let yRef = Fp16Buffer.make(ctx.device, count: prefix + c.rows * d),
              let yGot = Fp16Buffer.make(ctx.device, count: prefix + c.rows * d),
              let sg = Fp16Buffer.make(ctx.device, count: f),
              let su = Fp16Buffer.make(ctx.device, count: f),
              let sa = Fp16Buffer.make(ctx.device, count: f) else {
            Issue.record("buffer allocation failed")
            return
        }
        let cb = ctx.queue.makeCommandBuffer()!
        let offset = prefix * MemoryLayout<Float16>.stride
        for (runner, y) in [(perRow, yRef), (batched, yGot)] {
            try runner.encodeBlock(commandBuffer: cb, x: xBuf, xOffset: offset,
                                   y: y, yOffset: offset,
                                   gate: gate, up: up, down: down,
                                   scratchGate: sg, scratchUp: su, scratchAct: sa,
                                   queryCount: c.rows, d: d, intermediate: f,
                                   xStrideElements: d, yStrideElements: d)
        }
        cb.commit()
        cb.waitUntilCompleted()
        #expect(cb.error == nil)
        // Where the GPU cannot build the batched pipeline (GitHub's virtualized
        // runners) both take the per-row path; the outputs must still agree.
        let expected = batched.batchedAvailable ? 1 : 0
        #expect(batched.batchedDispatchCount == expected && perRow.batchedDispatchCount == 0)
        let ref = Array(Fp16Buffer.read(yRef, count: prefix + c.rows * d).dropFirst(prefix))
        let got = Array(Fp16Buffer.read(yGot, count: prefix + c.rows * d).dropFirst(prefix))
        let rel = RelError.compute(actual: got, reference: ref)
        let maxAbs = RelError.maxAbsDiff(got, ref)
        #expect(rel <= 5e-3, "bits=\(c.bits) rows=\(c.rows) rel=\(rel) maxAbs=\(maxAbs)")
    }

    private static func runBlockSharedExpertMatchesRepeatedScalarRows() throws {
        var rng = SeedTree(0xC0FFEE).key("prefill-shared-expert")
        let ctx = try MetalContext()
        let scalar = try SharedExpertInt8(context: ctx)
        let prefill = try PrefillSharedExpert(context: ctx)

        let x = makeInputBlock(rng: &rng)
        let gate = makeWeights(rows: f, cols: d, rng: &rng)
        let up = makeWeights(rows: f, cols: d, rng: &rng)
        let down = makeWeights(rows: d, cols: f, rng: &rng)

        guard let xBuf = Fp16Buffer.make(ctx.device, halves: x),
              let yRef = Fp16Buffer.make(ctx.device, halves: Array(repeating: sentinel, count: rows * yStride)),
              let yGot = Fp16Buffer.make(ctx.device, halves: Array(repeating: sentinel, count: rows * yStride)),
              let scratchGate = Fp16Buffer.make(ctx.device, count: f),
              let scratchUp = Fp16Buffer.make(ctx.device, count: f),
              let scratchAct = Fp16Buffer.make(ctx.device, count: f) else {
            Issue.record("buffer allocation failed")
            return
        }

        let gateProj = makeProjection(ctx: ctx, packed: gate, rows: f, cols: d)
        let upProj = makeProjection(ctx: ctx, packed: up, rows: f, cols: d)
        let downProj = makeProjection(ctx: ctx, packed: down, rows: d, cols: f)

        let halfBytes = MemoryLayout<Float16>.stride
        let refCB = ctx.queue.makeCommandBuffer()!
        for row in 0..<rows {
            try scalar.encode(commandBuffer: refCB,
                              x: xBuf,
                              xOffset: row * xStride * halfBytes,
                              gate: gateProj,
                              up: upProj,
                              down: downProj,
                              y: yRef,
                              yOffset: row * yStride * halfBytes,
                              scratchAct: scratchAct)
        }
        refCB.commit()
        refCB.waitUntilCompleted()
        #expect(refCB.error == nil)

        let gotCB = ctx.queue.makeCommandBuffer()!
        try prefill.encodeBlock(commandBuffer: gotCB,
                                x: xBuf,
                                y: yGot,
                                gate: gateProj,
                                up: upProj,
                                down: downProj,
                                scratchGate: scratchGate,
                                scratchUp: scratchUp,
                                scratchAct: scratchAct,
                                queryCount: rows,
                                d: d,
                                intermediate: f,
                                xStrideElements: xStride,
                                yStrideElements: yStride)
        gotCB.commit()
        gotCB.waitUntilCompleted()
        #expect(gotCB.error == nil)

        let ref = Fp16Buffer.readHalf(yRef, count: rows * yStride)
        let got = Fp16Buffer.readHalf(yGot, count: rows * yStride)
        #expect(got == ref)
        assertPaddingUnchanged(got)
    }

    private static func makeInputBlock(rng: inout SplitMix64) -> [Float16] {
        var block = Array(repeating: sentinel, count: rows * xStride)
        for row in 0..<rows {
            for col in 0..<d {
                block[row * xStride + col] = Float16(rng.uniform(-0.35, 0.35))
            }
        }
        return block
    }

    private static func makeWeights(rows: Int,
                                    cols: Int,
                                    rng: inout SplitMix64)
        -> (packed: [UInt8], scales: [UInt16], biases: [UInt16])
    {
        let groupsPerRow = cols / Quantization.groupSize
        var packed = [UInt8](repeating: 0, count: rows * cols)
        var scales = [UInt16](repeating: 0, count: rows * groupsPerRow)
        var biases = [UInt16](repeating: 0, count: rows * groupsPerRow)
        for row in 0..<rows {
            let values = (0..<cols).map { _ in rng.uniform(-0.4, 0.4) }
            let q = Quantization.quantizeInt8Affine(values)
            for col in 0..<cols {
                packed[row * cols + col] = q.packed[col]
            }
            for group in 0..<groupsPerRow {
                scales[row * groupsPerRow + group] = q.scales[group]
                biases[row * groupsPerRow + group] = q.biases[group]
            }
        }
        return (packed, scales, biases)
    }

    private static func makeBF16Weights(rng: inout SplitMix64) -> [UInt16] {
        (0..<d).map { _ in Quantization.bf16Bits(rng.uniform(0.75, 1.25)) }
    }

    private static func makeProjection(
        ctx: MetalContext,
        packed: (packed: [UInt8], scales: [UInt16], biases: [UInt16]),
        rows: Int,
        cols: Int
    ) -> SharedExpertInt8Proj {
        let w = ctx.device.makeBuffer(bytes: packed.packed,
                                      length: packed.packed.count,
                                      options: .storageModeShared)!
        let s = ctx.device.makeBuffer(bytes: packed.scales,
                                      length: packed.scales.count * MemoryLayout<UInt16>.stride,
                                      options: .storageModeShared)!
        let b = ctx.device.makeBuffer(bytes: packed.biases,
                                      length: packed.biases.count * MemoryLayout<UInt16>.stride,
                                      options: .storageModeShared)!
        return SharedExpertInt8Proj(weights: w,
                                    scales: s,
                                    biases: b,
                                    rows: UInt32(rows),
                                    cols: UInt32(cols))
    }

    private static func assertPaddingUnchanged(_ values: [Float16]) {
        for row in 0..<rows {
            for col in d..<yStride {
                #expect(values[row * yStride + col] == sentinel)
            }
        }
    }
}
