import Foundation
import Metal
import Testing

@testable import TinyTitan
import TinyTitanFormat

/// The GGUF-block expert kernels (`gguf_blocks.metal`, `moe_*_gguf_*`) against
/// the CPU decoders in `GGUFDequant`, which match ggml bit for bit. Random
/// blocks with sane fp16 scales; Qwen 3.6's expert geometry (D 2048, F 512,
/// 8 experts, SiLU).
@Suite struct GGUFExpertKernelTests {
    static let d = 2048, f = 512, k = 8

    struct Rng {
        var state: UInt64
        mutating func next() -> UInt64 {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            return state >> 11
        }
        mutating func unit() -> Float { Float(next() & 0xFFFFFF) / Float(0xFFFFFF) * 2 - 1 }
    }

    static func ggufType(_ format: GGUFExpertBlockFormat) -> GGUFType {
        switch format {
        case .q3K: .q3K
        case .q4K: .q4K
        case .q5K: .q5K
        case .q6K: .q6K
        case .q8_0: .q8_0
        case .iq2XXS: .iq2XXS
        case .iq2XS: .iq2XS
        case .iq2S: .iq2S
        case .iq3XXS: .iq3XXS
        case .iq3S: .iq3S
        case .iq4NL: .iq4NL
        case .iq4XS: .iq4XS
        case .q4_0: .q4_0
        case .q4_1: .q4_1
        case .q5_0: .q5_0
        case .q5_1: .q5_1
        case .q2_0: .q2_0
        case .nvfp4: .nvfp4
        case .iq1S: .iq1S
        case .iq1M: .iq1M
        }
    }

    /// Offsets of the fp16 scale fields inside one block, which random bytes
    /// would otherwise fill with infinities and NaNs.
    static func scaleFields(_ format: GGUFExpertBlockFormat) -> [Int] {
        switch format {
        case .q3K: [108]
        case .q4K, .q5K: [0, 2]
        case .q6K: [208]
        case .q4_1, .q5_1: [0, 2]
        case .nvfp4: []
        case .iq1M: []  // spread over four nibbles; see `setIQ1MScale`
        default: [0]
        }
    }

    /// The largest |sub-scale x quant| a block can hold, so the test can pick
    /// block scales that keep weights near real ones (|w| up to ~0.2) rather
    /// than overflowing the fp16 activations.
    static func largestFactor(_ format: GGUFExpertBlockFormat) -> Double {
        switch format {
        case .q3K: 32 * 4
        case .q4K: 63 * 15
        case .q5K: 63 * 31
        case .q6K: 128 * 32
        case .q8_0, .iq4NL: 127
        case .iq2XXS, .iq2XS, .iq2S: 43 * 3.875
        case .iq3XXS: 62 * 7.75
        case .iq3S: 15 * 31
        case .iq4XS: 127 * 32
        case .q4_0: 8
        case .q4_1: 15
        case .q5_0: 16
        case .q5_1: 31
        case .q2_0: 2
        case .nvfp4: 1  // decoded without its matrix scale; see `matrixScale`
        case .iq1S, .iq1M: 15 * 1.125
        }
    }

    /// `rows` rows of `columns` values: random quants and sub-scales, block
    /// scales in [0.5, 2] x 0.1 / largestFactor.
    static func randomRows(_ format: GGUFExpertBlockFormat, rows: Int, columns: Int,
                           rng: inout Rng) -> [UInt8] {
        let rowBytes = format.rowBytes(columns: columns)!
        var bytes = (0..<(rows * rowBytes)).map { _ in UInt8(truncatingIfNeeded: rng.next()) }
        for block in stride(from: 0, to: bytes.count, by: format.blockBytes) {
            for field in scaleFields(format) {
                let unit = 0.5 + 1.5 * Double(rng.next() % 1000) / 1000
                let value = Float16(Float(unit * 0.1 / largestFactor(format)))
                let bits = value.bitPattern
                bytes[block + field] = UInt8(bits & 0xFF)
                bytes[block + field + 1] = UInt8(bits >> 8)
            }
            if format == .iq1M {
                let unit = 0.5 + 1.5 * Double(rng.next() % 1000) / 1000
                setIQ1MScale(Float16(Float(unit * 0.1 / largestFactor(format))), in: &bytes, block: block)
            }
        }
        return bytes
    }

    /// IQ1_M keeps its fp16 block scale in the top nibbles of the four scale
    /// words at bytes 48-55 (nibble n of the scale in word n), leaving the low
    /// twelve bits of each word, its 3-bit sub-scales, as they were.
    static func setIQ1MScale(_ value: Float16, in bytes: inout [UInt8], block: Int) {
        let bits = value.bitPattern
        for word in 0..<4 {
            let index = block + 48 + 2 * word + 1
            bytes[index] = (bytes[index] & 0x0F) | UInt8((bits >> (4 * word)) & 0x0F) << 4
        }
    }

    static func decodeCPU(_ format: GGUFExpertBlockFormat, _ bytes: ArraySlice<UInt8>) throws -> [Float] {
        try GGUFDequant.decode(type: ggufType(format), bytes: bytes)
    }

    @Test(arguments: GGUFExpertBlockFormat.allCases)
    func decoderMatchesTheCPUReference(format: GGUFExpertBlockFormat) throws {
        let ctx = try MetalContext()
        let rows = 6, columns = 512
        var rng = Rng(state: 0x9E00 + UInt64(format.rawValue))
        let bytes = Self.randomRows(format, rows: rows, columns: columns, rng: &rng)
        let expected = try Self.decodeCPU(format, bytes[...])
        let pso = try ctx.pipeline("gguf_decode_rows_f32")
        let src = try #require(ctx.device.makeBuffer(bytes: bytes, length: bytes.count, options: .storageModeShared))
        let dst = try #require(ctx.device.makeBuffer(length: rows * columns * 4, options: .storageModeShared))
        let cb = try #require(ctx.queue.makeCommandBuffer())
        let encoder = try #require(cb.makeComputeCommandEncoder())
        encoder.setComputePipelineState(pso)
        encoder.setBuffer(src, offset: 0, index: 0)
        encoder.setBuffer(dst, offset: 0, index: 1)
        var code = format.rawValue, cols = UInt32(columns), count = UInt32(rows)
        encoder.setBytes(&code, length: 4, index: 2)
        encoder.setBytes(&cols, length: 4, index: 3)
        encoder.setBytes(&count, length: 4, index: 4)
        encoder.dispatchThreads(MTLSize(width: rows * columns / 16, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        encoder.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        let got = dst.contents().bindMemory(to: Float.self, capacity: rows * columns)
        var exact = 0
        var worst: Float = 0
        for i in 0..<(rows * columns) {
            if got[i].bitPattern == expected[i].bitPattern { exact += 1 }
            worst = max(worst, abs(got[i] - expected[i]))
        }
        // Same arithmetic in the same order; a fused multiply-add in the
        // Q4_K/Q5_K `d*q - m` may differ in the last bit, nothing more.
        #expect(worst <= 1e-6, "\(format.kernelSuffix): worst absolute difference \(worst)")
        print("[gguf] \(format.kernelSuffix): \(exact)/\(rows * columns) values bit-identical, worst \(worst)")
    }

    /// One expert: gate, up (F x D) and down (D x F) as rows of blocks, each
    /// region 16-byte aligned (as the installer lays them out).
    struct Expert {
        let formats: GGUFExpertFormats
        let bytes: [UInt8]
        let gate: [Float], up: [Float], down: [Float]
        static func align(_ v: Int) -> Int { (v + 15) / 16 * 16 }
        /// Gate, up, down, then (for GGUF NVFP4) a 16-byte fp32 matrix scale
        /// for each, which the kernels read at `*_s_off`.
        /// A role without a scale has `*_s_off` 0, which the kernels read as
        /// "none". `scaledGateUp` gives a non-NVFP4 gate/up one too (a file
        /// that requantized NVFP4 and kept its `.scale`, UD-Q3_K_XL).
        static func offsets(_ formats: GGUFExpertFormats, scaledGateUp: Bool = false) -> MoEExpertOffsets {
            let gateBytes = align(f * formats.gateUp.rowBytes(columns: d)!)
            let downEnd = 2 * gateBytes + align(d * formats.down.rowBytes(columns: f)!)
            let gu = formats.gateUp.hasMatrixScale || scaledGateUp
            return MoEExpertOffsets(gateWOff: 0, gateSOff: gu ? UInt32(downEnd) : 0, gateBOff: 0,
                                    upWOff: UInt32(gateBytes), upSOff: gu ? UInt32(downEnd + 16) : 0, upBOff: 0,
                                    downWOff: UInt32(2 * gateBytes),
                                    downSOff: formats.down.hasMatrixScale ? UInt32(downEnd + 32) : 0, downBOff: 0)
        }
    }

    static func makeExpert(_ formats: GGUFExpertFormats, scaledGateUp: Bool = false,
                           rng: inout Rng) throws -> Expert {
        let gate = randomRows(formats.gateUp, rows: f, columns: d, rng: &rng)
        let up = randomRows(formats.gateUp, rows: f, columns: d, rng: &rng)
        let down = randomRows(formats.down, rows: d, columns: f, rng: &rng)
        let offsets = Expert.offsets(formats, scaledGateUp: scaledGateUp)
        let downEnd = 2 * Expert.align(f * formats.gateUp.rowBytes(columns: d)!)
            + Expert.align(d * formats.down.rowBytes(columns: f)!)
        var bytes = [UInt8](repeating: 0, count: downEnd + 48)
        bytes.replaceSubrange(0..<gate.count, with: gate)
        bytes.replaceSubrange(Int(offsets.upWOff)..<(Int(offsets.upWOff) + up.count), with: up)
        bytes.replaceSubrange(Int(offsets.downWOff)..<(Int(offsets.downWOff) + down.count), with: down)
        func scale(_ format: GGUFExpertBlockFormat, at offset: UInt32) -> Float {
            guard offset != 0 else { return 1 }
            // Brings NVFP4's unscaled values (up to ~2880) to real weights;
            // a scaled non-NVFP4 matrix just gets a modest factor.
            let base = format.hasMatrixScale ? 0.1 / 2880 : 0.5
            let value = Float(base * (0.5 + Double(rng.next() % 1000) / 1000))
            withUnsafeBytes(of: value.bitPattern.littleEndian) { bytes.replaceSubrange(Int(offset)..<(Int(offset) + 4), with: $0) }
            return value
        }
        let (gs, us, ds) = (scale(formats.gateUp, at: offsets.gateSOff), scale(formats.gateUp, at: offsets.upSOff),
                            scale(formats.down, at: offsets.downSOff))
        return Expert(formats: formats, bytes: bytes,
                      gate: try decodeCPU(formats.gateUp, gate[...]).map { $0 * gs },
                      up: try decodeCPU(formats.gateUp, up[...]).map { $0 * us },
                      down: try decodeCPU(formats.down, down[...]).map { $0 * ds })
    }

    static func silu(_ g: Double) -> Double { g / (1 + exp(-g)) }

    static let layerFormats: [GGUFExpertFormats] = [
        GGUFExpertFormats(gateUp: .q3K, down: .q3K),
        GGUFExpertFormats(gateUp: .q3K, down: .q4K),
        GGUFExpertFormats(gateUp: .q4K, down: .q6K),
        GGUFExpertFormats(gateUp: .q5K, down: .q8_0),
        GGUFExpertFormats(gateUp: .q6K, down: .q5K),
        GGUFExpertFormats(gateUp: .q8_0, down: .q4K),
        // Unsloth's Qwen 3.6 and Qwen3.8 mixes.
        GGUFExpertFormats(gateUp: .iq3XXS, down: .iq4XS),
        GGUFExpertFormats(gateUp: .iq3XXS, down: .iq4NL),
        GGUFExpertFormats(gateUp: .iq2S, down: .q5_0),
        GGUFExpertFormats(gateUp: .iq3S, down: .q6K),
        GGUFExpertFormats(gateUp: .iq2XXS, down: .q2_0),
        GGUFExpertFormats(gateUp: .iq2XS, down: .q4_1),
        GGUFExpertFormats(gateUp: .q4_0, down: .q5_1),
        // Unsloth's Inkling mixes: IQ gate/up beside GGUF NVFP4 down.
        GGUFExpertFormats(gateUp: .iq3XXS, down: .nvfp4),
        GGUFExpertFormats(gateUp: .nvfp4, down: .iq4NL),
        // ISTA-DASLab's GSQ-RCO Inkling mixes: IQ1_S gate/up beside Q2_0 or IQ4_NL down.
        GGUFExpertFormats(gateUp: .iq1S, down: .q2_0),
        GGUFExpertFormats(gateUp: .iq1S, down: .iq4NL),
        // ISTA-DASLab's GSQ-RCO Qwen4 layer 1: IQ1_M gate/up beside IQ3_S
        // (the IQ3_S build) or IQ2_XXS down (IQ3_XXS).
        GGUFExpertFormats(gateUp: .iq1M, down: .iq3S),
        GGUFExpertFormats(gateUp: .iq1M, down: .iq2XXS),
    ]

    @Test(arguments: layerFormats)
    func phase1AndPhase2MatchTheReference(formats: GGUFExpertFormats) throws {
        try checkPhases(formats, scaledGateUp: false)
    }

    /// UD-Q3_K_XL's case: IQ gate/up requantized from NVFP4, keeping the
    /// matrix scale, beside NVFP4 down.
    @Test func aScaledNonNVFP4GateUpIsMultipliedByItsScale() throws {
        try checkPhases(GGUFExpertFormats(gateUp: .iq2XS, down: .nvfp4), scaledGateUp: true)
        try checkPhases(GGUFExpertFormats(gateUp: .q3K, down: .nvfp4), scaledGateUp: true)
    }

    /// lint:allow-long one end-to-end check: build, dispatch, compare both phases.
    func checkPhases(_ formats: GGUFExpertFormats, scaledGateUp: Bool) throws {
        let ctx = try MetalContext()
        let moe = try MoE(context: ctx, siluActivation: true, routedWeightBits: 4,
                          specializedD: UInt32(Self.d), specializedF: UInt32(Self.f),
                          specializedNumExperts: 256, topKExperts: Self.k)
        var rng = Rng(state: 0x6600 + UInt64(formats.gateUp.rawValue * 8 + formats.down.rawValue))
        let experts = try (0..<Self.k).map { _ in try Self.makeExpert(formats, scaledGateUp: scaledGateUp, rng: &rng) }
        let blobs = try experts.map { e in
            try #require(ctx.device.makeBuffer(bytes: e.bytes, length: e.bytes.count, options: .storageModeShared))
        }
        let argBuf = try #require(moe.makeRoutedArgumentBuffer(routedBlobs: blobs, topK: UInt32(Self.k)))
        let x = (0..<Self.d).map { _ in Float16(rng.unit()) }
        func buf<T>(_ v: [T]) throws -> MTLBuffer {
            try #require(ctx.device.makeBuffer(bytes: v, length: v.count * MemoryLayout<T>.stride,
                                               options: .storageModeShared))
        }
        let xB = try buf(x)
        let acts = try buf([Float16](repeating: 0, count: Self.k * Self.f))
        let routing: [Float16] = (0..<Self.k).map { Float16(0.4 + 0.15 * Double($0)) }
        let residual: [Float16] = (0..<Self.d).map { Float16(sin(Double($0))) }
        let wB = try buf(routing), rB = try buf(residual)
        let y = try buf([Float16](repeating: 0, count: Self.d))
        let offsets = Expert.offsets(formats, scaledGateUp: scaledGateUp)
        let cb = try #require(ctx.queue.makeCommandBuffer())
        try moe.encodeRoutedPersistentPhase1U16Load(
            commandBuffer: cb, routedArgBuffer: argBuf, routedBlobs: blobs,
            routedOffsets: offsets, x: xB, acts: acts,
            d: UInt32(Self.d), f: UInt32(Self.f), topK: UInt32(Self.k), gguf: formats)
        try moe.encodeRoutedPersistentPhase2Reduce(
            commandBuffer: cb, routedArgBuffer: argBuf, routedBlobs: blobs,
            routedOffsets: offsets, acts: acts, routingWeights: wB, residual: rB, y: y,
            d: UInt32(Self.d), f: UInt32(Self.f), topK: UInt32(Self.k), gguf: formats)
        cb.commit()
        cb.waitUntilCompleted()
        #expect(cb.status == .completed)

        let gpuActs = acts.contents().bindMemory(to: Float16.self, capacity: Self.k * Self.f)
        var worstAct = 0.0
        for e in 0..<Self.k {
            for row in stride(from: 0, to: Self.f, by: 3) {
                var g = 0.0, u = 0.0
                for c in 0..<Self.d {
                    let xv = Double(x[c])
                    g += Double(experts[e].gate[row * Self.d + c]) * xv
                    u += Double(experts[e].up[row * Self.d + c]) * xv
                }
                let ref = Self.silu(g) * u
                worstAct = max(worstAct, abs(Double(gpuActs[e * Self.f + row]) - ref) / max(1, abs(ref)))
            }
        }
        #expect(worstAct < 4e-3, "\(formats) phase 1 worst relative error \(worstAct)")

        let gpuY = y.contents().bindMemory(to: Float16.self, capacity: Self.d)
        var worstY = 0.0
        for row in stride(from: 0, to: Self.d, by: 3) {
            var acc = Double(residual[row])
            for e in 0..<Self.k {
                var dot = 0.0
                for c in 0..<Self.f {
                    dot += Double(experts[e].down[row * Self.f + c]) * Double(gpuActs[e * Self.f + c])
                }
                acc += Double(routing[e]) * dot
            }
            worstY = max(worstY, abs(Double(gpuY[row]) - acc) / max(1, abs(acc)))
        }
        #expect(worstY < 4e-3, "\(formats) phase 2 worst relative error \(worstY)")
        print(String(format: "[gguf] %@/%@ worst relative error: phase 1 %.2e, phase 2 %.2e",
                     formats.gateUp.kernelSuffix, formats.down.kernelSuffix, worstAct, worstY))
    }

    @Test func subsetPhase1MatchesTheFullDispatchOnItsSlots() throws {
        let formats = GGUFExpertFormats(gateUp: .q3K, down: .q4K)
        let ctx = try MetalContext()
        let moe = try MoE(context: ctx, siluActivation: true, routedWeightBits: 4,
                          specializedD: UInt32(Self.d), specializedF: UInt32(Self.f),
                          specializedNumExperts: 256, topKExperts: Self.k)
        var rng = Rng(state: 0x77)
        let experts = try (0..<Self.k).map { _ in try Self.makeExpert(formats, rng: &rng) }
        let blobs = try experts.map { e in
            try #require(ctx.device.makeBuffer(bytes: e.bytes, length: e.bytes.count, options: .storageModeShared))
        }
        let argBuf = try #require(moe.makeRoutedArgumentBuffer(routedBlobs: blobs, topK: UInt32(Self.k)))
        let x = (0..<Self.d).map { _ in Float16(rng.unit()) }
        let xB = try #require(ctx.device.makeBuffer(bytes: x, length: Self.d * 2, options: .storageModeShared))
        let full = try #require(ctx.device.makeBuffer(length: Self.k * Self.f * 2, options: .storageModeShared))
        let part = try #require(ctx.device.makeBuffer(length: Self.k * Self.f * 2, options: .storageModeShared))
        memset(part.contents(), 0, part.length)
        let slots: [UInt32] = [0, 3, 7]
        let slotsB = try #require(ctx.device.makeBuffer(bytes: slots, length: slots.count * 4, options: .storageModeShared))
        let offsets = Expert.offsets(formats)
        let cb = try #require(ctx.queue.makeCommandBuffer())
        try moe.encodeRoutedPersistentPhase1U16Load(
            commandBuffer: cb, routedArgBuffer: argBuf, routedBlobs: blobs,
            routedOffsets: offsets, x: xB, acts: full,
            d: UInt32(Self.d), f: UInt32(Self.f), topK: UInt32(Self.k), gguf: formats)
        try moe.encodeRoutedPersistentPhase1SubsetU16Load(
            commandBuffer: cb, routedArgBuffer: argBuf, routedBlobs: blobs,
            routedOffsets: offsets, x: xB, acts: part, activeSlots: slotsB,
            activeSlotIndices: slots, activeCount: UInt32(slots.count),
            d: UInt32(Self.d), f: UInt32(Self.f), topK: UInt32(Self.k), gguf: formats)
        cb.commit()
        cb.waitUntilCompleted()
        let a = full.contents().bindMemory(to: UInt16.self, capacity: Self.k * Self.f)
        let b = part.contents().bindMemory(to: UInt16.self, capacity: Self.k * Self.f)
        for s in slots {
            let base = Int(s) * Self.f
            #expect((0..<Self.f).allSatisfy { a[base + $0] == b[base + $0] }, "slot \(s) differs")
        }
    }

    @Test func refusesRowsThatAreNotWholeBlocks() throws {
        let ctx = try MetalContext()
        let moe = try MoE(context: ctx, siluActivation: true, routedWeightBits: 4,
                          specializedD: 2048, specializedF: 512, specializedNumExperts: 256, topKExperts: 8)
        let blobs = try (0..<8).map { _ in try #require(ctx.device.makeBuffer(length: 4096, options: .storageModeShared)) }
        let argBuf = try #require(moe.makeRoutedArgumentBuffer(routedBlobs: blobs, topK: 8))
        let scratch = try #require(ctx.device.makeBuffer(length: 1 << 16, options: .storageModeShared))
        let cb = try #require(ctx.queue.makeCommandBuffer())
        let offsets = Expert.offsets(GGUFExpertFormats(gateUp: .q4K, down: .q4K))
        // Gate/up rows of 2304 - 128 values are not whole 256-value blocks.
        #expect(throws: MetalError.self) {
            try moe.encodeRoutedPersistentPhase1U16Load(
                commandBuffer: cb, routedArgBuffer: argBuf, routedBlobs: blobs,
                routedOffsets: offsets, x: scratch, acts: scratch, d: 2176, f: 1152, topK: 8,
                gguf: GGUFExpertFormats(gateUp: .q4K, down: .q8_0))
        }
        // Down rows of 1152 values are not whole K-quant blocks either...
        #expect(throws: MetalError.self) {
            try moe.encodeRoutedPersistentPhase2Reduce(
                commandBuffer: cb, routedArgBuffer: argBuf, routedBlobs: blobs, routedOffsets: offsets,
                acts: scratch, routingWeights: scratch, residual: scratch, y: scratch,
                d: 2304, f: 1152, topK: 8, gguf: GGUFExpertFormats(gateUp: .q5K, down: .q5K))
        }
        // ...but K-quant gate/up only has to tile d (Inkling: d 2304, f 1152).
        try moe.encodeRoutedPersistentPhase1U16Load(
            commandBuffer: cb, routedArgBuffer: argBuf, routedBlobs: blobs,
            routedOffsets: offsets, x: scratch, acts: scratch, d: 2304, f: 1152, topK: 8,
            gguf: GGUFExpertFormats(gateUp: .q5K, down: .q8_0))
    }
}

extension GGUFExpertFormats: CustomStringConvertible {
    public var description: String { "\(gateUp.kernelSuffix)/\(down.kernelSuffix)" }
}
