import Testing
import Foundation
import Metal
@testable import TinyTitan

/// The NVFP4 routed-expert kernels (`moe_phase1_wide_gate_up_act_nvfp4`,
/// `moe_phase2_wide_down_reduce_nvfp4`) against a float64 CPU reference that
/// decodes the same bytes the way tools/prepare_inkling2.py's `dequant_nvfp4`
/// does: e2m1(code) * e4m3(block scale) * matrix scale. Inkling 2 Mini's
/// geometry (D 2304, F 1152, 8 experts, SITU activation), random experts.
///
/// `NVFP4_BENCH=1` also times both phases against the 4-bit affine kernels on
/// experts of the same size.
@Suite struct NVFP4ExpertKernelTests {
    static let d = 2304, f = 1152, k = 8

    struct Rng {
        var state: UInt64
        mutating func next() -> UInt64 {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            return state >> 11
        }
        mutating func unit() -> Float { Float(next() & 0xFFFFFF) / Float(0xFFFFFF) * 2 - 1 }
    }

    static func e2m1(_ nibble: UInt8) -> Double {
        let table: [Double] = [0, 0.5, 1, 1.5, 2, 3, 4, 6]
        let v = table[Int(nibble & 7)]
        return nibble & 8 != 0 ? -v : v
    }

    static func e4m3(_ code: UInt8) -> Double {
        let sign: Double = code & 0x80 != 0 ? -1 : 1
        let e = Int((code >> 3) & 0xF), m = Double(code & 7)
        return sign * (e == 0 ? m / 8 * pow(2, -6) : (1 + m / 8) * pow(2, Double(e - 7)))
    }

    /// One NVFP4 expert: gate, up (F x D) and down (D x F), each codes then
    /// block scales, then the three fp32 matrix scales.
    struct Layout {
        let gateW = 0
        var gateS: Int { gateW + f * d / 2 }
        var upW: Int { gateS + f * d / 16 }
        var upS: Int { upW + f * d / 2 }
        var downW: Int { upS + f * d / 16 }
        var downS: Int { downW + d * f / 2 }
        var gateG: Int { downS + d * f / 16 }
        var upG: Int { gateG + 4 }
        var downG: Int { upG + 4 }
        var bytes: Int { downG + 16 }
        var offsets: MoEExpertOffsets {
            MoEExpertOffsets(gateWOff: UInt32(gateW), gateSOff: UInt32(gateS), gateBOff: UInt32(gateG),
                             upWOff: UInt32(upW), upSOff: UInt32(upS), upBOff: UInt32(upG),
                             downWOff: UInt32(downW), downSOff: UInt32(downS), downBOff: UInt32(downG))
        }
        let f: Int, d: Int
    }

    struct Expert {
        var bytes: [UInt8]
        /// Dequantized weight of matrix role (0 gate, 1 up, 2 down) at (row, col).
        func weight(_ layout: Layout, role: Int, row: Int, col: Int) -> Double {
            let (w, s, g, cols): (Int, Int, Int, Int) = role == 0 ? (layout.gateW, layout.gateS, layout.gateG, layout.d)
                : role == 1 ? (layout.upW, layout.upS, layout.upG, layout.d)
                : (layout.downW, layout.downS, layout.downG, layout.f)
            let byte = bytes[w + row * cols / 2 + col / 2]
            let nibble = col % 2 == 0 ? byte & 0xF : byte >> 4
            let scale = bytes[s + row * cols / 16 + col / 16]
            let global = bytes[g..<(g + 4)].withUnsafeBytes { Double($0.loadUnaligned(as: Float.self)) }
            return e2m1(nibble) * e4m3(scale) * global
        }
    }

    static func makeExpert(_ layout: Layout, rng: inout Rng) -> Expert {
        var bytes = [UInt8](repeating: 0, count: layout.bytes)
        for i in 0..<layout.gateG {
            bytes[i] = UInt8(truncatingIfNeeded: rng.next())
        }
        // Block scales: positive E4M3 with exponent 3...10 (about 0.03 to 15).
        for region in [(layout.gateS, layout.f * layout.d / 16), (layout.upS, layout.f * layout.d / 16),
                       (layout.downS, layout.d * layout.f / 16)] {
            for i in 0..<region.1 {
                let e = UInt8(3 + rng.next() % 8), m = UInt8(rng.next() % 8)
                bytes[region.0 + i] = (e << 3) | m
            }
        }
        for g in [layout.gateG, layout.upG, layout.downG] {
            var v = Float(0.0015 + Double(rng.next() % 1000) / 1_000_000)
            withUnsafeBytes(of: &v) { for i in 0..<4 { bytes[g + i] = $0[i] } }
        }
        return Expert(bytes: bytes)
    }

    static func situ(_ g: Double, _ u: Double) -> Double {
        4 * tanh(g / 4) * (1 / (1 + exp(-g))) * (25 * tanh(u / 25))
    }

    struct Fixture {
        let ctx: MetalContext
        let moe: MoE
        let layout: Layout
        let experts: [Expert]
        let blobs: [MTLBuffer]
        let argBuf: MTLBuffer
        let x: [Float16]
    }

    static func fixture(seed: UInt64) throws -> Fixture {
        let ctx = try MetalContext()
        let moe = try MoE(context: ctx, situActivation: true, routedWeightBits: 4,
                          specializedD: UInt32(d), specializedF: UInt32(f), topKExperts: k,
                          wideExpertKernels: true)
        let layout = Layout(f: f, d: d)
        var rng = Rng(state: seed)
        let experts = (0..<k).map { _ in makeExpert(layout, rng: &rng) }
        let blobs = try experts.map { e in
            try #require(ctx.device.makeBuffer(bytes: e.bytes, length: e.bytes.count, options: .storageModeShared))
        }
        let argBuf = try #require(moe.makeRoutedArgumentBuffer(routedBlobs: blobs, topK: UInt32(k)))
        let x = (0..<d).map { _ in Float16(rng.unit()) }
        return Fixture(ctx: ctx, moe: moe, layout: layout, experts: experts, blobs: blobs, argBuf: argBuf, x: x)
    }

    @Test func phase1AndPhase2MatchTheReferenceDecode() throws {
        let fx = try Self.fixture(seed: 0xA1)
        let ctx = fx.ctx
        func buf<T>(_ v: [T]) throws -> MTLBuffer {
            try #require(ctx.device.makeBuffer(bytes: v, length: v.count * MemoryLayout<T>.stride,
                                               options: .storageModeShared))
        }
        let xB = try buf(fx.x)
        let acts = try buf([Float16](repeating: 0, count: Self.k * Self.f))
        let routing: [Float16] = (0..<Self.k).map { Float16(0.4 + 0.15 * Double($0)) }
        let residual: [Float16] = (0..<Self.d).map { Float16(sin(Double($0))) }
        let wB = try buf(routing), rB = try buf(residual)
        let y = try buf([Float16](repeating: 0, count: Self.d))
        let cb = try #require(ctx.queue.makeCommandBuffer())
        try fx.moe.encodeRoutedPersistentPhase1U16Load(
            commandBuffer: cb, routedArgBuffer: fx.argBuf, routedBlobs: fx.blobs,
            routedOffsets: fx.layout.offsets, x: xB, acts: acts,
            d: UInt32(Self.d), f: UInt32(Self.f), topK: UInt32(Self.k), nvfp4: true)
        try fx.moe.encodeRoutedPersistentPhase2Reduce(
            commandBuffer: cb, routedArgBuffer: fx.argBuf, routedBlobs: fx.blobs,
            routedOffsets: fx.layout.offsets, acts: acts, routingWeights: wB, residual: rB, y: y,
            d: UInt32(Self.d), f: UInt32(Self.f), topK: UInt32(Self.k), nvfp4: true)
        cb.commit()
        cb.waitUntilCompleted()
        #expect(cb.status == .completed)

        let gpuActs = acts.contents().bindMemory(to: Float16.self, capacity: Self.k * Self.f)
        var worstAct = 0.0
        for e in 0..<Self.k {
            for row in stride(from: 0, to: Self.f, by: 7) {   // every 7th row: ~1,300 rows
                var g = 0.0, u = 0.0
                for c in 0..<Self.d {
                    let xv = Double(fx.x[c])
                    g += fx.experts[e].weight(fx.layout, role: 0, row: row, col: c) * xv
                    u += fx.experts[e].weight(fx.layout, role: 1, row: row, col: c) * xv
                }
                let ref = Self.situ(g, u)
                let got = Double(gpuActs[e * Self.f + row])
                worstAct = max(worstAct, abs(got - ref) / max(1, abs(ref)))
            }
        }
        #expect(worstAct < 4e-3, "phase 1 worst relative error \(worstAct)")

        let gpuY = y.contents().bindMemory(to: Float16.self, capacity: Self.d)
        var worstY = 0.0
        for row in stride(from: 0, to: Self.d, by: 5) {
            var acc = Double(residual[row])
            for e in 0..<Self.k {
                var dot = 0.0
                for c in 0..<Self.f {
                    dot += fx.experts[e].weight(fx.layout, role: 2, row: row, col: c) * Double(gpuActs[e * Self.f + c])
                }
                acc += Double(routing[e]) * dot
            }
            worstY = max(worstY, abs(Double(gpuY[row]) - acc) / max(1, abs(acc)))
        }
        #expect(worstY < 4e-3, "phase 2 worst relative error \(worstY)")
        print(String(format: "[nvfp4] worst relative error: phase 1 %.2e, phase 2 %.2e", worstAct, worstY))
    }

    @Test func subsetPhase1MatchesTheFullDispatchOnItsSlots() throws {
        let fx = try Self.fixture(seed: 0xA2)
        let ctx = fx.ctx
        let xB = try #require(ctx.device.makeBuffer(bytes: fx.x, length: Self.d * 2, options: .storageModeShared))
        let full = try #require(ctx.device.makeBuffer(length: Self.k * Self.f * 2, options: .storageModeShared))
        let part = try #require(ctx.device.makeBuffer(length: Self.k * Self.f * 2, options: .storageModeShared))
        memset(part.contents(), 0, part.length)
        let slots: [UInt32] = [1, 4, 6]
        let slotsB = try #require(ctx.device.makeBuffer(bytes: slots, length: slots.count * 4, options: .storageModeShared))
        let cb = try #require(ctx.queue.makeCommandBuffer())
        try fx.moe.encodeRoutedPersistentPhase1U16Load(
            commandBuffer: cb, routedArgBuffer: fx.argBuf, routedBlobs: fx.blobs,
            routedOffsets: fx.layout.offsets, x: xB, acts: full,
            d: UInt32(Self.d), f: UInt32(Self.f), topK: UInt32(Self.k), nvfp4: true)
        try fx.moe.encodeRoutedPersistentPhase1SubsetU16Load(
            commandBuffer: cb, routedArgBuffer: fx.argBuf, routedBlobs: fx.blobs,
            routedOffsets: fx.layout.offsets, x: xB, acts: part, activeSlots: slotsB,
            activeSlotIndices: slots, activeCount: UInt32(slots.count),
            d: UInt32(Self.d), f: UInt32(Self.f), topK: UInt32(Self.k), nvfp4: true)
        cb.commit()
        cb.waitUntilCompleted()
        let a = full.contents().bindMemory(to: UInt16.self, capacity: Self.k * Self.f)
        let b = part.contents().bindMemory(to: UInt16.self, capacity: Self.k * Self.f)
        for s in slots {
            let base = Int(s) * Self.f
            #expect((0..<Self.f).allSatisfy { a[base + $0] == b[base + $0] }, "slot \(s) differs")
        }
    }

    /// `NVFP4_BENCH=1`: GPU time of one layer's phase 1 + phase 2, NVFP4
    /// against 4-bit affine experts of the same size (random bytes).
    @Test func benchmark() throws {
        guard ProcessInfo.processInfo.environment["NVFP4_BENCH"] == "1" else { return }
        let fx = try Self.fixture(seed: 0xA3)
        let ctx = fx.ctx
        let (d, f, k) = (Self.d, Self.f, Self.k)
        // Affine experts: codes, bf16 scales, bf16 biases per 64.
        let g = d * f / 64 * 2
        let aff = MoEExpertOffsets(gateWOff: 0, gateSOff: UInt32(f * d / 2), gateBOff: UInt32(f * d / 2 + g),
                                   upWOff: UInt32(f * d / 2 + 2 * g), upSOff: UInt32(f * d + 2 * g),
                                   upBOff: UInt32(f * d + 3 * g), downWOff: UInt32(f * d + 4 * g),
                                   downSOff: UInt32(3 * f * d / 2 + 4 * g), downBOff: UInt32(3 * f * d / 2 + 5 * g))
        var rng = Rng(state: 7)
        let affBlobs = try (0..<k).map { _ -> MTLBuffer in
            var bytes = [UInt8](repeating: 0, count: 3 * f * d / 2 + 6 * g)
            for i in 0..<bytes.count { bytes[i] = UInt8(truncatingIfNeeded: rng.next()) }
            // Keep the bf16 scales and biases finite: clear their exponent's top bit.
            for i in stride(from: f * d / 2, to: bytes.count, by: 2) where i >= f * d / 2 { bytes[i + 1] &= 0x3F }
            return try #require(ctx.device.makeBuffer(bytes: bytes, length: bytes.count, options: .storageModeShared))
        }
        let affArg = try #require(fx.moe.makeRoutedArgumentBuffer(routedBlobs: affBlobs, topK: UInt32(k)))
        let xB = try #require(ctx.device.makeBuffer(bytes: fx.x, length: d * 2, options: .storageModeShared))
        let acts = try #require(ctx.device.makeBuffer(length: k * f * 2, options: .storageModeShared))
        let wB = try #require(ctx.device.makeBuffer(length: k * 2, options: .storageModeShared))
        let rB = try #require(ctx.device.makeBuffer(length: d * 2, options: .storageModeShared))
        let y = try #require(ctx.device.makeBuffer(length: d * 2, options: .storageModeShared))
        memset(wB.contents(), 0, k * 2); memset(rB.contents(), 0, d * 2)
        func time(_ nvfp4: Bool) throws -> (Double, Double) {
            var p1 = Double.infinity, p2 = Double.infinity
            for _ in 0..<30 {
                for phase in 1...2 {
                    let cb = try #require(ctx.queue.makeCommandBuffer())
                    for _ in 0..<20 {
                        if phase == 1 {
                            try fx.moe.encodeRoutedPersistentPhase1U16Load(
                                commandBuffer: cb, routedArgBuffer: nvfp4 ? fx.argBuf : affArg,
                                routedBlobs: nvfp4 ? fx.blobs : affBlobs,
                                routedOffsets: nvfp4 ? fx.layout.offsets : aff, x: xB, acts: acts,
                                d: UInt32(d), f: UInt32(f), topK: UInt32(k), nvfp4: nvfp4)
                        } else {
                            try fx.moe.encodeRoutedPersistentPhase2Reduce(
                                commandBuffer: cb, routedArgBuffer: nvfp4 ? fx.argBuf : affArg,
                                routedBlobs: nvfp4 ? fx.blobs : affBlobs,
                                routedOffsets: nvfp4 ? fx.layout.offsets : aff, acts: acts,
                                routingWeights: wB, residual: rB, y: y,
                                d: UInt32(d), f: UInt32(f), topK: UInt32(k), nvfp4: nvfp4)
                        }
                    }
                    cb.commit()
                    cb.waitUntilCompleted()
                    let ms = (cb.gpuEndTime - cb.gpuStartTime) * 1000 / 20
                    if phase == 1 { p1 = min(p1, ms) } else { p2 = min(p2, ms) }
                }
            }
            return (p1, p2)
        }
        let a = try time(false), n = try time(true)
        let gb = { (ms: Double, bytes: Double) in bytes / ms / 1e6 }
        let p1Bytes = Double(k * 2 * f * d) * 0.5625, p2Bytes = Double(k * d * f) * 0.5625
        print(String(format: "[nvfp4-bench] phase 1: affine %.3f ms (%.0f GB/s), nvfp4 %.3f ms (%.0f GB/s); "
                     + "phase 2: affine %.3f ms (%.0f GB/s), nvfp4 %.3f ms (%.0f GB/s)",
                     a.0, gb(a.0, p1Bytes), n.0, gb(n.0, p1Bytes), a.1, gb(a.1, p2Bytes), n.1, gb(n.1, p2Bytes)))
    }
}
