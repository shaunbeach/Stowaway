import Testing
import Foundation
import Metal
@testable import TinyTitan

/// Split-K Inkling 2 decode attention (`inkling2_attn_rel_decode_split` +
/// `_combine`) against the per-key kernel it replaces, on random data: the
/// first token, sliding layers through a wrapping ring, full layers with a
/// ragged last chunk, and distances past the 1,024-entry relative-bias table.
/// The reduction order differs, so they agree to rounding, not bit for bit.
@Suite struct Inkling2SplitDecodeTests {
    private struct Rng {
        var state: UInt64
        mutating func next() -> Float {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            return Float((state >> 40) & 0xFFFFFF) / Float(0xFFFFFF) * 2 - 1
        }
    }

    private struct Case {
        let position: Int
        let window: Int      // 1024 for sliding layers; position + 1 for full ones
        let ringCap: Int     // 0: linear cache
    }

    private static func run(_ c: Case, seed: UInt64, reps: Int = 1)
        throws -> (perKey: [Float], split: [Float], perKeyMs: Double, splitMs: Double) {
        let ctx = try MetalContext()
        let attn = try Inkling2AttentionDecode(context: ctx)
        var rng = Rng(state: seed)
        let n = c.position + 1
        let slots = c.ringCap != 0 ? c.ringCap : n
        func halves(_ count: Int, _ scale: Float) -> [Float16] {
            (0..<count).map { _ in Float16(rng.next() * scale) }
        }
        let q = halves(24 * 128, 1.5)
        var kCache = [Float16](repeating: 0, count: slots * 1024)
        var vCache = [Float16](repeating: 0, count: slots * 1024)
        for pos in max(0, n - c.window)..<n {
            let slot = c.ringCap != 0 ? pos % c.ringCap : pos
            for e in 0..<1024 {
                kCache[slot * 1024 + e] = Float16(rng.next() * 1.5)
                vCache[slot * 1024 + e] = Float16(rng.next())
            }
        }
        let r = halves(24 * 16, 1.0)
        let relProj: [UInt16] = (0..<(16 * 1024)).map { _ in
            UInt16(truncatingIfNeeded: rng.next().bitPattern >> 16)
        }
        let sinks = halves(24, 2.0)
        let gate = halves(24 * 128, 3.0)
        func buf<T>(_ values: [T]) throws -> MTLBuffer {
            try #require(ctx.device.makeBuffer(bytes: values, length: values.count * MemoryLayout<T>.stride,
                                               options: .storageModeShared))
        }
        let qB = try buf(q), kB = try buf(kCache), vB = try buf(vCache), rB = try buf(r)
        let relB = try buf(relProj), sB = try buf(sinks), gB = try buf(gate)
        let outA = try buf([Float16](repeating: 0, count: 24 * 128))
        let outB = try buf([Float16](repeating: 0, count: 24 * 128))
        let partials = try #require(ctx.device.makeBuffer(length: Inkling2AttentionDecode.splitPartialsBytes,
                                                          options: .storageModePrivate))
        func time(_ split: Bool, _ out: MTLBuffer) throws -> Double {
            var best = Double.infinity
            for _ in 0..<reps {
                let cb = try #require(ctx.queue.makeCommandBuffer())
                if split {
                    try attn.encodeAttnSplit(commandBuffer: cb, q: qB, kCache: kB, vCache: vB, r: rB,
                                             relProj: relB, sinks: sB, gate: gB, out: out,
                                             partials: partials, position: UInt32(c.position),
                                             window: UInt32(c.window), ringCap: UInt32(c.ringCap))
                } else {
                    try attn.encodeAttn(commandBuffer: cb, q: qB, kCache: kB, vCache: vB, r: rB,
                                        relProj: relB, sinks: sB, gate: gB, out: out,
                                        position: UInt32(c.position), window: UInt32(c.window),
                                        ringCap: UInt32(c.ringCap))
                }
                cb.commit()
                cb.waitUntilCompleted()
                best = min(best, (cb.gpuEndTime - cb.gpuStartTime) * 1000)
            }
            return best
        }
        let msA = try time(false, outA)
        let msB = try time(true, outB)
        func read(_ b: MTLBuffer) -> [Float] {
            let p = b.contents().bindMemory(to: Float16.self, capacity: 24 * 128)
            return (0..<(24 * 128)).map { Float(p[$0]) }
        }
        return (read(outA), read(outB), msA, msB)
    }

    private static func expectClose(_ c: Case, seed: UInt64) throws {
        let result = try run(c, seed: seed)
        var maxDiff: Float = 0
        for i in 0..<result.perKey.count {
            #expect(result.split[i].isFinite)
            maxDiff = max(maxDiff, abs(result.perKey[i] - result.split[i]))
        }
        #expect(maxDiff < 4e-3, "case \(c): max |per-key - split| = \(maxDiff)")
    }

    @Test func firstToken() throws {
        try Self.expectClose(Case(position: 0, window: 1, ringCap: 0), seed: 0x71)
    }

    @Test func slidingLayerThroughWrappingRing() throws {
        try Self.expectClose(Case(position: 2999, window: 1024, ringCap: 1024 + 128), seed: 0x72)
    }

    @Test func fullLayerRaggedLastChunk() throws {
        try Self.expectClose(Case(position: 700, window: 701, ringCap: 0), seed: 0x73)
    }

    @Test func fullLayerPastTheBiasTable() throws {
        try Self.expectClose(Case(position: 2600, window: 2601, ringCap: 0), seed: 0x74)
    }

    /// `INKLING_SPLIT_BENCH=1` prints both kernels' GPU time per call.
    @Test func benchmark() throws {
        guard ProcessInfo.processInfo.environment["INKLING_SPLIT_BENCH"] == "1" else { return }
        let cases = [
            ("sliding, 1,024 keys", Case(position: 4095, window: 1024, ringCap: 1024 + 4096)),
            ("full, 3,700 keys", Case(position: 3699, window: 3700, ringCap: 0)),
            ("full, 12,000 keys", Case(position: 11999, window: 12000, ringCap: 0)),
        ]
        for (name, c) in cases {
            let r = try Self.run(c, seed: 0x80, reps: 20)
            var maxDiff: Float = 0
            for i in 0..<r.perKey.count { maxDiff = max(maxDiff, abs(r.perKey[i] - r.split[i])) }
            print(String(format: "[inkling-split] %@: per-key %.3f ms, split %.3f ms (%.1fx), max diff %.2e",
                         name, r.perKeyMs, r.splitMs, r.perKeyMs / r.splitMs, maxDiff))
        }
    }
}
