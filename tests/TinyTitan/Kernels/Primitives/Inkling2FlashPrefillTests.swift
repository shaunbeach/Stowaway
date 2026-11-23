import Testing
import Foundation
import Metal
@testable import TinyTitan

/// The tiled Inkling 2 prefill attention (`inkling2_attn_rel_prefill_flash`)
/// against the per-key kernel it replaces, on random data: sliding-window
/// layers through a wrapping ring, full layers with partial tiles, and
/// distances past the 1,024-entry relative-bias table. The reduction order
/// differs, so the two agree to rounding, not bit for bit.
@Suite struct Inkling2FlashPrefillTests {
    private struct Rng {
        var state: UInt64
        mutating func next() -> Float {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            return Float((state >> 40) & 0xFFFFFF) / Float(0xFFFFFF) * 2 - 1
        }
    }

    private struct Case {
        let startPos: Int
        let t: Int
        let window: Int      // 1024 for sliding layers; startPos + t for full ones
        let ringCap: Int     // 0: linear cache holding every position
    }

    private static func halves(_ n: Int, _ rng: inout Rng, scale: Float) -> [Float16] {
        (0..<n).map { _ in Float16(rng.next() * scale) }
    }

    private static func makeBuffer<T>(_ ctx: MetalContext, _ values: [T]) throws -> MTLBuffer {
        try #require(ctx.device.makeBuffer(bytes: values,
                                           length: max(1, values.count * MemoryLayout<T>.stride),
                                           options: .storageModeShared))
    }

    /// Runs both kernels on one case; returns (per-key output, tiled output,
    /// per-key ms, tiled ms) for the given number of timed repetitions.
    private static func run(_ c: Case, seed: UInt64, reps: Int = 1)
        throws -> ([Float], [Float], Double, Double) {
        let ctx = try MetalContext()
        let attn = try Inkling2AttentionDecode(context: ctx)
        var rng = Rng(state: seed)
        let n = c.startPos + c.t
        let slots = c.ringCap != 0 ? c.ringCap : n
        let q = halves(c.t * 24 * 128, &rng, scale: 1.5)
        var kCache = [Float16](repeating: 0, count: slots * 1024)
        var vCache = [Float16](repeating: 0, count: slots * 1024)
        let firstNeeded = max(0, c.startPos + 1 - c.window)
        for pos in firstNeeded..<n {
            let slot = c.ringCap != 0 ? pos % c.ringCap : pos
            for e in 0..<1024 {
                kCache[slot * 1024 + e] = Float16(rng.next() * 1.5)
                vCache[slot * 1024 + e] = Float16(rng.next())
            }
        }
        let r = halves(c.t * 24 * 16, &rng, scale: 1.0)
        let relProj: [UInt16] = (0..<(16 * 1024)).map { _ in
            // bf16: the top half of an IEEE float.
            UInt16(truncatingIfNeeded: rng.next().bitPattern >> 16)
        }
        let sinks = halves(c.t * 24, &rng, scale: 2.0)
        let gate = halves(c.t * 24 * 128, &rng, scale: 3.0)

        let qB = try makeBuffer(ctx, q), kB = try makeBuffer(ctx, kCache)
        let vB = try makeBuffer(ctx, vCache), rB = try makeBuffer(ctx, r)
        let relB = try makeBuffer(ctx, relProj), sB = try makeBuffer(ctx, sinks)
        let gB = try makeBuffer(ctx, gate)
        let outCount = c.t * 24 * 128
        let outA = try makeBuffer(ctx, [Float16](repeating: 0, count: outCount))
        let outB = try makeBuffer(ctx, [Float16](repeating: 0, count: outCount))

        func time(_ tiled: Bool, _ out: MTLBuffer) throws -> Double {
            var best = Double.infinity
            for _ in 0..<reps {
                let cb = try #require(ctx.queue.makeCommandBuffer())
                try attn.encodeAttnPrefill(commandBuffer: cb, q: qB, kCache: kB, vCache: vB,
                                           r: rB, relProj: relB, sinks: sB, gate: gB, out: out,
                                           startPosition: UInt32(c.startPos),
                                           window: UInt32(c.window), t: UInt32(c.t),
                                           ringCap: UInt32(c.ringCap), tiled: tiled)
                cb.commit()
                cb.waitUntilCompleted()
                best = min(best, (cb.gpuEndTime - cb.gpuStartTime) * 1000)
            }
            return best
        }
        let msA = try time(false, outA)
        let msB = try time(true, outB)
        func read(_ b: MTLBuffer) -> [Float] {
            let p = b.contents().bindMemory(to: Float16.self, capacity: outCount)
            return (0..<outCount).map { Float(p[$0]) }
        }
        return (read(outA), read(outB), msA, msB)
    }

    private static func expectClose(_ c: Case, seed: UInt64) throws {
        let (ref, tiled, _, _) = try run(c, seed: seed)
        var maxDiff: Float = 0
        for i in 0..<ref.count {
            #expect(tiled[i].isFinite)
            maxDiff = max(maxDiff, abs(ref[i] - tiled[i]))
        }
        #expect(maxDiff < 4e-3, "case \(c): max |per-key - tiled| = \(maxDiff)")
    }

    @Test func slidingLayerThroughWrappingRing() throws {
        try Self.expectClose(Case(startPos: 1500, t: 37, window: 1024, ringCap: 1024 + 64),
                             seed: 0x51)
    }

    @Test func fullLayerFirstChunkPartialTile() throws {
        try Self.expectClose(Case(startPos: 0, t: 50, window: 50, ringCap: 0), seed: 0x52)
    }

    @Test func fullLayerPastTheBiasTable() throws {
        try Self.expectClose(Case(startPos: 1100, t: 19, window: 1119, ringCap: 0), seed: 0x53)
    }

    /// `INKLING_FLASH_BENCH=1` prints both kernels' GPU time at prefill sizes.
    @Test func benchmark() throws {
        guard ProcessInfo.processInfo.environment["INKLING_FLASH_BENCH"] == "1" else { return }
        let cases = [
            ("sliding, 4096-token chunk", Case(startPos: 0, t: 4096, window: 1024, ringCap: 1024 + 4096)),
            ("full, chunk 0..4096", Case(startPos: 0, t: 4096, window: 4096, ringCap: 0)),
            ("full, chunk 8192..12288", Case(startPos: 8192, t: 4096, window: 12288, ringCap: 0)),
        ]
        for (name, c) in cases {
            let (ref, tiled, a, b) = try Self.run(c, seed: 0x60, reps: 2)
            var maxDiff: Float = 0
            for i in 0..<ref.count { maxDiff = max(maxDiff, abs(ref[i] - tiled[i])) }
            print(String(format: "[inkling-flash] %@: per-key %.1f ms, tiled %.1f ms (%.1fx), max diff %.2e",
                         name, a, b, a / b, maxDiff))
        }
    }
}
