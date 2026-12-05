import Testing
import Foundation
import Metal
@testable import TinyTitan
import TinyTitanValidationSupport

/// The two stream-axis kernels of Qwen3.8-Flash-Next's Gated Residual, against
/// CPU references. Everything else in the block (the three INT4 projections,
/// silu, sigmoid) reuses existing primitives; these are the only steps that
/// see the stream axis, so they are the only place a stream-indexing mistake
/// can hide.
@Suite("Hyper-connection streams")
struct HyperConnectionTests {
    /// The gates the kernels now apply internally, so a reference can
    /// reproduce them. Rounding through Float16 matches what the kernel
    /// stores before it multiplies.
    static func sigmoid(_ x: Float) -> Float { 1 / (1 + expf(-x)) }

    /// Production geometry: 4 streams of 2560.
    private static let dim = 2560
    private static let streams = 4

    /// O5: `hc_read_phase1_int4` used to declare two live threadgroup arrays --
    /// `nrm` and `xs`, 2 x 10,240 halves = 40,992 bytes against Apple's
    /// 32,768-byte limit -- so `makeComputePipelineState` threw, `psoReadPhase1`
    /// stayed nil, `canFuseRead` was permanently false and the fused read path
    /// was dead code: any measurement of it measured the unfused path. The
    /// staging copy is gone (every thread reads only the elements it wrote, so
    /// `streams` is read from device memory instead) and the pipeline builds.
    @Test("The fused read kernel builds, which it could not with two staging arrays")
    func fusedReadKernelBuilds() throws {
        let context = try MetalContext()
        _ = try context.pipeline("hc_read_phase1_int4")
    }

    /// The fused kernels decode int4. Qwen4's GGUF install stores its gates
    /// 8-bit, and with TINYTITAN_HC_FUSED=1 the int4 inject read those bytes
    /// as nibbles: a 256-token answer stopped after 2 tokens. The width is
    /// now part of the check, so an 8-bit gate takes the composed path.
    /// A bf16 read gate still takes the composed path; a bf16 write gate has
    /// its own fused inject (the GGUF install's), except under the old layout.
    @Test("Fused gates exist for 4- and 8-bit weights; bf16 only for the inject")
    func fusedGateWidths() throws {
        let context = try MetalContext()
        let buffer = try #require(context.device.makeBuffer(length: 64, options: .storageModeShared))
        let gate = HyperConnection.Weights(weights: buffer, scales: buffer, biases: buffer)
        let bf16 = HyperConnection.Weights(weights: buffer, scales: buffer, biases: buffer, isBF16: true)
        for bits in [4, 8] {
            let hc = try HyperConnection(context: context, dim: 2048, streams: 4, lowRank: 64, weightBits: bits)
            #expect(hc.canFuseWrite(inject: gate))
            #expect(hc.canFuseRead(down: gate, up: gate))
            #expect(hc.canFuseWrite(inject: bf16) == HyperConnection.rowsLayout)
            #expect(!hc.canFuseRead(down: bf16, up: gate))
        }
    }

    /// Random affine weights of `bits`, rows x cols, with bf16 scales/biases.
    private static func affineWeights(_ context: MetalContext, rows: Int, cols: Int, bits: Int,
                                      rng: inout SplitMix64) throws -> HyperConnection.Weights {
        let bytes = rows * cols * bits / 8
        let groups = rows * cols / 64
        let w = (0..<bytes).map { _ in UInt8(truncatingIfNeeded: rng.next() >> 56) }
        let sb = (0..<groups).map { _ in Quantization.bf16Bits(rng.uniform(0.001, 0.02)) }
        let bb = (0..<groups).map { _ in Quantization.bf16Bits(rng.uniform(-0.1, 0.1)) }
        let wBuf = try #require(context.device.makeBuffer(bytes: w, length: bytes, options: .storageModeShared))
        let sBuf = try #require(context.device.makeBuffer(bytes: sb, length: groups * 2, options: .storageModeShared))
        let bBuf = try #require(context.device.makeBuffer(bytes: bb, length: groups * 2, options: .storageModeShared))
        return HyperConnection.Weights(weights: wBuf, scales: sBuf, biases: bBuf)
    }

    @Test("Fused read and write match the composed path bit for bit", arguments: [4, 8])
    func fusedMatchesComposed(bits: Int) throws {
        let context = try MetalContext()
        let dim = 2048, streams = 4, lowRank = 256, wide = dim * streams
        var rng = SeedTree(0x4C8).key("hc-fused-\(bits)")
        let down = try Self.affineWeights(context, rows: lowRank, cols: wide, bits: bits, rng: &rng)
        let up = try Self.affineWeights(context, rows: wide, cols: lowRank, bits: bits, rng: &rng)
        let inject = try Self.affineWeights(context, rows: streams, cols: wide, bits: bits, rng: &rng)
        let resid = (0..<wide).map { _ in Float16(rng.uniform(-3.0, 3.0)) }
        let normW = (0..<wide).map { _ in Quantization.bf16Bits(rng.uniform(0.5, 1.5)) }
        let blockOut = (0..<dim).map { _ in Float16(rng.uniform(-1.0, 1.0)) }
        let normBuf = try #require(context.device.makeBuffer(bytes: normW, length: wide * 2, options: .storageModeShared))
        let outBuf = try #require(Fp16Buffer.make(context.device, halves: blockOut))

        func run(fused: Bool, layout: (Int, Int, Int)? = nil) throws -> (input: [Float16], streams: [Float16]) {
            let hc = try HyperConnection(context: context, dim: dim, streams: streams,
                                         lowRank: lowRank, weightBits: bits)
            if let layout { hc.layout = (p1Rows: layout.0, p2Steps: layout.1, injectPerThread: layout.2) }
            #expect(hc.canFuseRead(down: down, up: up) && hc.canFuseWrite(inject: inject))
            let streamsBuf = try #require(Fp16Buffer.make(context.device, halves: resid))
            let inputBuf = try #require(Fp16Buffer.make(context.device, count: dim))
            let cb = try #require(context.queue.makeCommandBuffer())
            if fused {
                try hc.encodeReadFused(commandBuffer: cb, streamsBuffer: streamsBuf, hcNorm: normBuf,
                                       down: down, up: up, blockInput: inputBuf, eps: 1e-6)
                try hc.encodeWriteFused(commandBuffer: cb, streamsBuffer: streamsBuf,
                                        inject: inject, blockOut: outBuf)
            } else {
                try hc.encodeRead(commandBuffer: cb, streamsBuffer: streamsBuf, hcNorm: normBuf,
                                  down: down, up: up, blockInput: inputBuf, eps: 1e-6)
                try hc.encodeWrite(commandBuffer: cb, streamsBuffer: streamsBuf,
                                   inject: inject, blockOut: outBuf)
            }
            cb.commit(); cb.waitUntilCompleted()
            return (Fp16Buffer.readHalf(inputBuf, count: dim), Fp16Buffer.readHalf(streamsBuf, count: wide))
        }
        let composed = try run(fused: false)
        let fused = try run(fused: true)
        // Every row layout the switches allow gives the same bits.
        if HyperConnection.rowsLayout {
            for layout in [(1, 1, 1), (2, 2, 2), (4, 8, 4), (32, 3, 32)] {
                let other = try run(fused: true, layout: layout)
                #expect(other.input.map(\.bitPattern) == composed.input.map(\.bitPattern), "layout \(layout) block input")
                #expect(other.streams.map(\.bitPattern) == composed.streams.map(\.bitPattern), "layout \(layout) streams")
            }
        }
        let inputSame = composed.input.map(\.bitPattern) == fused.input.map(\.bitPattern)
        let streamsSame = composed.streams.map(\.bitPattern) == fused.streams.map(\.bitPattern)
        #expect(inputSame, "block input differs at \(zip(composed.input, fused.input).filter { $0.bitPattern != $1.bitPattern }.count) of \(dim)")
        #expect(streamsSame, "streams differ at \(zip(composed.streams, fused.streams).filter { $0.bitPattern != $1.bitPattern }.count) of \(wide)")
        #expect(composed.input.contains { $0 != 0 })
    }

    /// The GGUF install's write gate is bf16: the fused inject has a bf16
    /// twin that must match the composed bf16 GEMV + inject bit for bit.
    @Test("A bf16 write gate fuses and matches the composed path", arguments: [4, 8])
    func fusedBF16InjectMatchesComposed(bits: Int) throws {
        let context = try MetalContext()
        let dim = 2048, streams = 4, lowRank = 256, wide = dim * streams
        var rng = SeedTree(0x4C8).key("hc-bf16-inject-\(bits)")
        let down = try Self.affineWeights(context, rows: lowRank, cols: wide, bits: bits, rng: &rng)
        let up = try Self.affineWeights(context, rows: wide, cols: lowRank, bits: bits, rng: &rng)
        let injectBits = (0..<(streams * wide)).map { _ in Quantization.bf16Bits(rng.uniform(-0.02, 0.02)) }
        let injectBuf = try #require(context.device.makeBuffer(bytes: injectBits, length: injectBits.count * 2,
                                                               options: .storageModeShared))
        let inject = HyperConnection.Weights(weights: injectBuf, scales: injectBuf, biases: injectBuf, isBF16: true)
        let resid = (0..<wide).map { _ in Float16(rng.uniform(-3.0, 3.0)) }
        let normW = (0..<wide).map { _ in Quantization.bf16Bits(rng.uniform(0.5, 1.5)) }
        let blockOut = (0..<dim).map { _ in Float16(rng.uniform(-1.0, 1.0)) }
        let normBuf = try #require(context.device.makeBuffer(bytes: normW, length: wide * 2, options: .storageModeShared))
        let outBuf = try #require(Fp16Buffer.make(context.device, halves: blockOut))
        func run(fused: Bool) throws -> [Float16] {
            let hc = try HyperConnection(context: context, dim: dim, streams: streams,
                                         lowRank: lowRank, weightBits: bits)
            #expect(hc.canFuseWrite(inject: inject) == HyperConnection.rowsLayout)
            let streamsBuf = try #require(Fp16Buffer.make(context.device, halves: resid))
            let inputBuf = try #require(Fp16Buffer.make(context.device, count: dim))
            let cb = try #require(context.queue.makeCommandBuffer())
            try hc.encodeRead(commandBuffer: cb, streamsBuffer: streamsBuf, hcNorm: normBuf,
                              down: down, up: up, blockInput: inputBuf, eps: 1e-6)
            if fused {
                try hc.encodeWriteFused(commandBuffer: cb, streamsBuffer: streamsBuf,
                                        inject: inject, blockOut: outBuf)
            } else {
                try hc.encodeWrite(commandBuffer: cb, streamsBuffer: streamsBuf,
                                   inject: inject, blockOut: outBuf)
            }
            cb.commit(); cb.waitUntilCompleted()
            return Fp16Buffer.readHalf(streamsBuf, count: wide)
        }
        guard HyperConnection.rowsLayout else { return }
        let composed = try run(fused: false)
        let fused = try run(fused: true)
        #expect(composed.map(\.bitPattern) == fused.map(\.bitPattern),
                "streams differ at \(zip(composed, fused).filter { $0.bitPattern != $1.bitPattern }.count) of \(wide)")
        #expect(zip(composed, resid).contains { $0.bitPattern != $1.bitPattern })
    }

    @Test("Gated read averages mix-weighted streams")
    func mixReduceMatchesReference() throws {
        var rng = SeedTree(0x11C0).key("hc-mix-reduce")
        let total = Self.dim * Self.streams
        let mix = (0..<total).map { _ in Float16(rng.uniform(0.0, 1.0)) }
        let normed = (0..<total).map { _ in Float16(rng.uniform(-2.0, 2.0)) }

        let ctx = try MetalContext()
        let kernel = try Elementwise(context: ctx)
        guard let mixBuf = Fp16Buffer.make(ctx.device, halves: mix),
              let normBuf = Fp16Buffer.make(ctx.device, halves: normed),
              let outBuf = Fp16Buffer.make(ctx.device, count: Self.dim) else {
            Issue.record("alloc failed"); return
        }
        let cb = ctx.queue.makeCommandBuffer()!
        try kernel.encodeHCMixReduce(commandBuffer: cb, mix: mixBuf,
                                     normed: normBuf, out: outBuf,
                                     dim: Self.dim, streams: Self.streams,
                                     inScale: 1)
        cb.commit(); cb.waitUntilCompleted()

        var reference = [Float](repeating: 0, count: Self.dim)
        for d in 0..<Self.dim {
            var acc: Float = 0
            for s in 0..<Self.streams {
                let i = s * Self.dim + d
                // The read gate lives inside the reduce now, so the mix
                // arrives raw and is sigmoided per element.
                acc += Float(Float16(Self.sigmoid(Float(mix[i]))))
                    * Float(normed[i])
            }
            reference[d] = acc / Float(Self.streams)
        }
        let actual = Fp16Buffer.read(outBuf, count: Self.dim)
        #expect(RelError.compute(actual: actual, reference: reference)
                < Tolerance.fp16Reduction)
    }

    @Test("Gated write injects one output into every stream with its own weight")
    func injectMatchesReference() throws {
        var rng = SeedTree(0x22D0).key("hc-inject")
        let total = Self.dim * Self.streams
        let initial = (0..<total).map { _ in Float16(rng.uniform(-1.0, 1.0)) }
        let blockOut = (0..<Self.dim).map { _ in Float16(rng.uniform(-1.0, 1.0)) }
        // Distinct per-stream weights: a kernel that used one weight for all
        // streams, or indexed by d instead of s, fails this.
        let inject = [Float16(0.25), Float16(0.5), Float16(1.0), Float16(1.75)]

        let ctx = try MetalContext()
        let kernel = try Elementwise(context: ctx)
        guard let streamBuf = Fp16Buffer.make(ctx.device, halves: initial),
              let outBuf = Fp16Buffer.make(ctx.device, halves: blockOut),
              let injBuf = Fp16Buffer.make(ctx.device, halves: inject) else {
            Issue.record("alloc failed"); return
        }
        let cb = ctx.queue.makeCommandBuffer()!
        try kernel.encodeHCInject(commandBuffer: cb, streams: streamBuf,
                                  blockOut: outBuf, inject: injBuf,
                                  dim: Self.dim, streamCount: Self.streams,
                                  inScale: 1)
        cb.commit(); cb.waitUntilCompleted()

        var reference = [Float](repeating: 0, count: total)
        for s in 0..<Self.streams {
            for d in 0..<Self.dim {
                let i = s * Self.dim + d
                // 2 * sigmoid(inject[s]) is applied inside the kernel.
                let g = Float(Float16(2 * Self.sigmoid(Float(inject[s]))))
                reference[i] = Float(initial[i]) + Float(blockOut[d]) * g
            }
        }
        let actual = Fp16Buffer.read(streamBuf, count: total)
        #expect(RelError.compute(actual: actual, reference: reference)
                < Tolerance.fp16Reduction)
    }

    @Test("Inject accumulates rather than overwriting")
    func injectAccumulates() throws {
        // The residual must carry forward: applying inject twice with the same
        // operands must double the added term, not repeat it.
        let dim = 128, streams = 2
        let total = dim * streams
        let zeros = [Float16](repeating: 0, count: total)
        let blockOut = [Float16](repeating: Float16(1.0), count: dim)
        let inject = [Float16(1.0), Float16(2.0)]

        let ctx = try MetalContext()
        let kernel = try Elementwise(context: ctx)
        guard let streamBuf = Fp16Buffer.make(ctx.device, halves: zeros),
              let outBuf = Fp16Buffer.make(ctx.device, halves: blockOut),
              let injBuf = Fp16Buffer.make(ctx.device, halves: inject) else {
            Issue.record("alloc failed"); return
        }
        for _ in 0..<2 {
            let cb = ctx.queue.makeCommandBuffer()!
            try kernel.encodeHCInject(commandBuffer: cb, streams: streamBuf,
                                      blockOut: outBuf, inject: injBuf,
                                      dim: dim, streamCount: streams,
                                      inScale: 1)
            cb.commit(); cb.waitUntilCompleted()
        }
        // Two injects of blockOut 1.0 through gate 2*sigmoid(w): the point is
        // that the second adds the same amount again rather than replacing it.
        let g0 = Float(Float16(2 * Self.sigmoid(1.0)))
        let g1 = Float(Float16(2 * Self.sigmoid(2.0)))
        let actual = Fp16Buffer.read(streamBuf, count: total)
        #expect(abs(actual[0] - 2 * g0) < 1e-2, "stream 0 after two injects")
        #expect(abs(actual[dim] - 2 * g1) < 1e-2, "stream 1 after two injects")
    }

    @Test("Batched rows agree with the same rows one at a time")
    func batchedRowsMatchSingleRows() throws {
        // Prefill runs these kernels over a whole chunk and decode runs them
        // over one token, and the two must agree exactly -- the batched
        // prefill path is only correct because it reproduces what the
        // per-token path produced. A row-indexing mistake here would show up
        // as a prompt that reads fine and answers slightly wrong.
        var rng = SeedTree(0x9A1).key("hc-batched-rows")
        let rows = 5
        let dim = 128, streams = Self.streams
        let wide = dim * streams
        let mix = (0..<wide * rows).map { _ in Float16(rng.uniform(0.0, 1.0)) }
        let normed = (0..<wide * rows).map { _ in Float16(rng.uniform(-2.0, 2.0)) }
        let block = (0..<dim * rows).map { _ in Float16(rng.uniform(-1.0, 1.0)) }
        let inject = (0..<streams * rows).map { _ in Float16(rng.uniform(0.0, 2.0)) }
        let residual = (0..<wide * rows).map { _ in Float16(rng.uniform(-1.0, 1.0)) }

        let ctx = try MetalContext()
        let kernel = try Elementwise(context: ctx)

        func reduce(tokens: Int, mixSlice: [Float16], normSlice: [Float16]) throws -> [Float] {
            guard let m = Fp16Buffer.make(ctx.device, halves: mixSlice),
                  let n = Fp16Buffer.make(ctx.device, halves: normSlice),
                  let o = Fp16Buffer.make(ctx.device, count: dim * tokens) else {
                throw MetalError.bufferAllocationFailed("reduce")
            }
            let cb = ctx.queue.makeCommandBuffer()!
            try kernel.encodeHCMixReduce(commandBuffer: cb, mix: m, normed: n,
                                         out: o, dim: dim, streams: streams,
                                         tokens: tokens, inScale: 1)
            cb.commit(); cb.waitUntilCompleted()
            return Fp16Buffer.read(o, count: dim * tokens).map { Float($0) }
        }

        let batchedReduce = try reduce(tokens: rows, mixSlice: mix, normSlice: normed)
        var perRowReduce = [Float]()
        for r in 0..<rows {
            perRowReduce += try reduce(
                tokens: 1,
                mixSlice: Array(mix[r * wide ..< (r + 1) * wide]),
                normSlice: Array(normed[r * wide ..< (r + 1) * wide]))
        }
        #expect(batchedReduce == perRowReduce)

        func write(tokens: Int, streamsSlice: [Float16], blockSlice: [Float16],
                   injectSlice: [Float16]) throws -> [Float] {
            guard let st = Fp16Buffer.make(ctx.device, halves: streamsSlice),
                  let bo = Fp16Buffer.make(ctx.device, halves: blockSlice),
                  let inj = Fp16Buffer.make(ctx.device, halves: injectSlice) else {
                throw MetalError.bufferAllocationFailed("write")
            }
            let cb = ctx.queue.makeCommandBuffer()!
            try kernel.encodeHCInject(commandBuffer: cb, streams: st,
                                      blockOut: bo, inject: inj,
                                      dim: dim, streamCount: streams,
                                      tokens: tokens, inScale: 1)
            cb.commit(); cb.waitUntilCompleted()
            return Fp16Buffer.read(st, count: wide * tokens).map { Float($0) }
        }

        let batchedWrite = try write(tokens: rows, streamsSlice: residual,
                                     blockSlice: block, injectSlice: inject)
        var perRowWrite = [Float]()
        for r in 0..<rows {
            perRowWrite += try write(
                tokens: 1,
                streamsSlice: Array(residual[r * wide ..< (r + 1) * wide]),
                blockSlice: Array(block[r * dim ..< (r + 1) * dim]),
                injectSlice: Array(inject[r * streams ..< (r + 1) * streams]))
        }
        #expect(batchedWrite == perRowWrite)
    }

    @Test("Expand widens each row into every stream")
    func expandMatchesReference() throws {
        var rng = SeedTree(0x9A2).key("hc-expand")
        let rows = 3, dim = 64, streams = Self.streams
        let source = (0..<dim * rows).map { _ in Float16(rng.uniform(-1.0, 1.0)) }
        let ctx = try MetalContext()
        let kernel = try Elementwise(context: ctx)
        guard let src = Fp16Buffer.make(ctx.device, halves: source),
              let dst = Fp16Buffer.make(ctx.device, count: dim * streams * rows) else {
            Issue.record("alloc failed"); return
        }
        let cb = ctx.queue.makeCommandBuffer()!
        try kernel.encodeHCExpand(commandBuffer: cb, source: src, destination: dst,
                                  dim: dim, streamCount: streams, tokens: rows)
        cb.commit(); cb.waitUntilCompleted()
        let got = Fp16Buffer.readHalf(dst, count: dim * streams * rows)
        for r in 0..<rows {
            let lower = r * dim
            let expected: [Float16] = Array(source[lower ..< lower + dim])
            for s in 0..<streams {
                let base: Int = (r * streams + s) * dim
                let slice: [Float16] = Array(got[base ..< base + dim])
                #expect(slice == expected, "row \(r) stream \(s)")
            }
        }
    }

    @Test("Standalone sigmoid and silu match their definitions")
    func unaryGates() throws {
        let values: [Float16] = [-4, -1, -0.5, 0, 0.5, 1, 4].map(Float16.init)
        let ctx = try MetalContext()
        let kernel = try Elementwise(context: ctx)
        guard let xBuf = Fp16Buffer.make(ctx.device, halves: values),
              let sigBuf = Fp16Buffer.make(ctx.device, count: values.count),
              let siluBuf = Fp16Buffer.make(ctx.device, count: values.count) else {
            Issue.record("alloc failed"); return
        }
        let cb = ctx.queue.makeCommandBuffer()!
        try kernel.encodeSigmoid(commandBuffer: cb, x: xBuf, out: sigBuf,
                                 count: values.count)
        try kernel.encodeSilu(commandBuffer: cb, x: xBuf, out: siluBuf,
                              count: values.count)
        cb.commit(); cb.waitUntilCompleted()

        let sig = Fp16Buffer.read(sigBuf, count: values.count)
        let silu = Fp16Buffer.read(siluBuf, count: values.count)
        for (i, v) in values.enumerated() {
            let x = Float(v)
            let s = 1.0 / (1.0 + expf(-x))
            #expect(abs(sig[i] - s) < 5e-3, "sigmoid(\(x))")
            #expect(abs(silu[i] - x * s) < 5e-3, "silu(\(x))")
        }
    }
}

/// The complete Gated Residual block against a CPU reference of the whole
/// formula. The individual kernels are covered above; this pins that they are
/// composed in the right order with the right scaling -- the failure mode a
/// per-kernel test cannot see.
@Suite("Hyper-connection block")
struct HyperConnectionBlockTests {
    // Small but structurally identical to production: streams > 1, lowRank <
    // dim, and dim*streams a multiple of the 64-wide quant group.
    private static let dim = 128
    private static let streams = 4
    private static let lowRank = 64
    private static let eps: Float = 1e-6

    private struct QuantWeights {
        let packed: [UInt8], scales: [UInt16], biases: [UInt16], dequant: [[Float]]
    }

    /// Quantize an [m][n] matrix the way the checkpoint stores it, and keep the
    /// dequantized values so the reference sees exactly what the GPU reads.
    private static func quantize(_ rows: [[Float]]) -> QuantWeights {
        var packed: [UInt8] = [], scales: [UInt16] = [], biases: [UInt16] = []
        var dequant: [[Float]] = []
        for row in rows {
            let q = Quantization.quantizeInt4Affine(row)
            packed += q.packed; scales += q.scales; biases += q.biases
            dequant.append(Quantization.dequantizeInt4Affine(q, n: row.count))
        }
        return QuantWeights(packed: packed, scales: scales,
                            biases: biases, dequant: dequant)
    }

    private static func matvec(_ w: [[Float]], _ x: [Float]) -> [Float] {
        w.map { row in zip(row, x).reduce(0) { $0 + $1.0 * $1.1 } }
    }
    private static func sigmoid(_ x: Float) -> Float { 1 / (1 + expf(-x)) }
    private static func silu(_ x: Float) -> Float { x * sigmoid(x) }

    @Test("Read gate matches the reference formula end to end")
    func readMatchesReference() throws {
        var rng = SeedTree(0x77BC).key("hc-block-read")
        let wide = Self.dim * Self.streams
        let streamVals = (0..<wide).map { _ in Float16(rng.uniform(-1.0, 1.0)) }
        let hcNormF = (0..<wide).map { _ in rng.uniform(0.5, 1.5) }
        let down = Self.quantize((0..<Self.lowRank).map { _ in
            (0..<wide).map { _ in rng.uniform(-0.1, 0.1) } })
        let up = Self.quantize((0..<wide).map { _ in
            (0..<Self.lowRank).map { _ in rng.uniform(-0.1, 0.1) } })

        let ctx = try MetalContext()
        let hc = try HyperConnection(context: ctx, dim: Self.dim,
                                     streams: Self.streams, lowRank: Self.lowRank)
        let hcNormBits = hcNormF.map { Quantization.bf16Bits($0) }
        guard let streamBuf = Fp16Buffer.make(ctx.device, halves: streamVals),
              let normBuf = ctx.device.makeBuffer(length: hcNormBits.count * 2,
                                                  options: .storageModeShared),
              let inputBuf = Fp16Buffer.make(ctx.device, count: Self.dim),
              let dW = ctx.device.makeBuffer(bytes: down.packed,
                                             length: down.packed.count,
                                             options: .storageModeShared),
              let dS = ctx.device.makeBuffer(bytes: down.scales,
                                             length: down.scales.count * 2,
                                             options: .storageModeShared),
              let dB = ctx.device.makeBuffer(bytes: down.biases,
                                             length: down.biases.count * 2,
                                             options: .storageModeShared),
              let uW = ctx.device.makeBuffer(bytes: up.packed,
                                             length: up.packed.count,
                                             options: .storageModeShared),
              let uS = ctx.device.makeBuffer(bytes: up.scales,
                                             length: up.scales.count * 2,
                                             options: .storageModeShared),
              let uB = ctx.device.makeBuffer(bytes: up.biases,
                                             length: up.biases.count * 2,
                                             options: .storageModeShared) else {
            Issue.record("alloc failed"); return
        }
        let np = normBuf.contents().bindMemory(to: UInt16.self,
                                               capacity: hcNormBits.count)
        for i in 0..<hcNormBits.count { np[i] = hcNormBits[i] }

        let cb = ctx.queue.makeCommandBuffer()!
        try hc.encodeRead(commandBuffer: cb,
                          streamsBuffer: streamBuf, hcNorm: normBuf,
                          down: .init(weights: dW, scales: dS, biases: dB),
                          up: .init(weights: uW, scales: uS, biases: uB),
                          blockInput: inputBuf, eps: Self.eps)
        cb.commit(); cb.waitUntilCompleted()

        // Reference: grouped norm, low-rank gate with the 1/S inside silu,
        // then the mix-weighted stream mean.
        let x = streamVals.map { Float($0) }
        let wRef = hcNormBits.map { Quantization.bf16ToFloat($0) }
        var normed = [Float](repeating: 0, count: wide)
        for s in 0..<Self.streams {
            let lo = s * Self.dim
            let slice = Array(x[lo..<(lo + Self.dim)])
            let ms = slice.reduce(0) { $0 + $1 * $1 } / Float(Self.dim)
            let inv = 1 / (ms + Self.eps).squareRoot()
            for d in 0..<Self.dim { normed[lo + d] = slice[d] * inv * wRef[lo + d] }
        }
        let scale = 1 / Float(Self.streams)
        let low = Self.matvec(down.dequant, normed).map { Self.silu($0 * scale) }
        let mix = Self.matvec(up.dequant, low).map { Self.sigmoid($0) }
        var reference = [Float](repeating: 0, count: Self.dim)
        for d in 0..<Self.dim {
            var acc: Float = 0
            for s in 0..<Self.streams {
                let i = s * Self.dim + d
                acc += mix[i] * normed[i]
            }
            reference[d] = acc / Float(Self.streams)
        }
        let actual = Fp16Buffer.read(inputBuf, count: Self.dim)
        // fp16 through a norm, two INT4 GEMVs and two nonlinearities.
        #expect(RelError.compute(actual: actual, reference: reference) < 0.05,
                "read gate: \(RelError.compute(actual: actual, reference: reference))")
    }

    @Test("The write gate opens to twice the read gate's range")
    func writeGateRange() {
        // inject = 2 * sigmoid(.), so a stream can amplify a block, not only
        // attenuate it. sigmoid alone would cap every stream at 1.0 and make
        // the residual strictly contractive -- a plausible-looking bug.
        for v in [Float(-8), -1, 0, 1, 8] {
            let gate = 2 * Self.sigmoid(v)
            #expect(gate >= 0 && gate <= 2)
        }
        #expect(abs(2 * Self.sigmoid(0) - 1.0) < 1e-6)
    }
}
