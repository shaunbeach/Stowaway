import Testing
import Foundation
import Metal
@testable import Stowaway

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

    /// On an 8-bit cache the pass that loads each key and value once for three
    /// heads must leave the same bits in every fp32 partial, and so in the
    /// output, as the per-head pass.
    @Test(arguments: [
        (0, 1, 0), (2, 1024, 1088), (255, 1024, 1088), (2999, 1024, 1088), (4095, 1024, 5120),
        (256, 257, 0), (700, 701, 0), (2600, 2601, 0), (9001, 9002, 0),
    ])
    func sharedKVIsBitIdentical(position: Int, window: Int, ringCap: Int) throws {
        let ctx = try MetalContext()
        let attn = try Inkling2AttentionDecode(context: ctx, kvBits: 8)
        var rng = Rng(state: 0x90 &+ UInt64(position))
        let rows = ringCap != 0 ? ringCap : position + 1
        func buf<T>(_ values: [T]) throws -> MTLBuffer {
            try #require(ctx.device.makeBuffer(bytes: values, length: values.count * MemoryLayout<T>.stride,
                                               options: .storageModeShared))
        }
        func halves(_ count: Int, _ scale: Float) -> [Float16] {
            (0..<count).map { _ in Float16(rng.next() * scale) }
        }
        // 1,024 values, then 16 half scales and 16 half biases a row.
        func cache() throws -> MTLBuffer {
            let buffer = try #require(ctx.device.makeBuffer(length: rows * 1088, options: .storageModeShared))
            for row in 0..<rows {
                let base = buffer.contents() + row * 1088
                let bytes = base.assumingMemoryBound(to: UInt8.self)
                for i in 0..<1024 { bytes[i] = UInt8((rng.next() + 1) * 127.5) }
                let affine = (base + 1024).assumingMemoryBound(to: Float16.self)
                for g in 0..<16 {
                    affine[g] = Float16(0.010 + 0.004 * rng.next())
                    affine[16 + g] = Float16(-1.3 + 0.2 * rng.next())
                }
            }
            return buffer
        }
        let q = try buf(halves(24 * 128, 1.5)), k = try cache(), v = try cache()
        let r = try buf(halves(24 * 16, 1))
        let rel = try buf((0..<(16 * 1024)).map { _ in UInt16(truncatingIfNeeded: rng.next().bitPattern >> 16) })
        let sinks = try buf(halves(24, 2)), gate = try buf(halves(24 * 128, 3))
        func run(shared: Bool) throws -> (partials: [UInt32], out: [UInt16]) {
            let partials = try #require(ctx.device.makeBuffer(
                length: Inkling2AttentionDecode.splitPartialsBytes, options: .storageModeShared))
            let out = try #require(ctx.device.makeBuffer(length: 24 * 128 * 2, options: .storageModeShared))
            let cb = try #require(ctx.queue.makeCommandBuffer())
            try attn.encodeAttnSplit(commandBuffer: cb, q: q, kCache: k, vCache: v, r: r, relProj: rel,
                                     sinks: sinks, gate: gate, out: out, partials: partials,
                                     position: UInt32(position), window: UInt32(window),
                                     ringCap: UInt32(ringCap), sharedKV: shared)
            cb.commit()
            cb.waitUntilCompleted()
            #expect(cb.status == .completed)
            let splits = (min(position + 1, window) + 255) / 256
            let p = partials.contents().assumingMemoryBound(to: UInt32.self)
            let o = out.contents().assumingMemoryBound(to: UInt16.self)
            return ((0..<24).flatMap { h in (0..<(splits * 130)).map { p[h * 1024 * 130 + $0] } },
                    (0..<(24 * 128)).map { o[$0] })
        }
        let perHead = try run(shared: false), shared = try run(shared: true)
        #expect(zip(perHead.partials, shared.partials).filter { $0 != $1 }.count == 0)
        #expect(perHead.out == shared.out)
        #expect(Set(shared.out).count > 100)
    }

    /// Asymmetric K16/V8: un-normed K stays exact FP16 while V is 8-bit affine.
    /// Verifies decode per-key, split-K per-head, shared-KV split-K (bit-identical
    /// to per-head split-K!), and both prefill kernels (`inkling2_attn_rel_prefill`
    /// and `inkling2_attn_rel_prefill_flash`) match the K16/V16 reference closely.
    @Test(arguments: [
        (position: 0, window: 1, ringCap: 0),
        (position: 700, window: 701, ringCap: 0),
        (position: 1700, window: 1024, ringCap: 1088),
    ])
    func asymmetricK16V8DecodeAndPrefillMatchReference(
        position: Int, window: Int, ringCap: Int
    ) throws {
        let ctx = try MetalContext()
        let attn16 = try Inkling2AttentionDecode(context: ctx, kBits: 16, vBits: 16)
        let attnK16V8 = try Inkling2AttentionDecode(context: ctx, kBits: 16, vBits: 8)
        let quantizer = try KVCacheQuantizer(context: ctx)

        var rng = Rng(state: 0x1608 &+ UInt64(position))
        let rows = ringCap != 0 ? ringCap : position + 1
        func buf<T>(_ values: [T]) throws -> MTLBuffer {
            try #require(ctx.device.makeBuffer(bytes: values, length: values.count * MemoryLayout<T>.stride,
                                               options: .storageModeShared))
        }
        func halves(_ count: Int, _ scale: Float) -> [Float16] {
            (0..<count).map { _ in Float16(rng.next() * scale) }
        }
        let q = try buf(halves(24 * 128, 1.5))
        let kFP16 = try buf(halves(rows * 1024, 1.5))
        let vFP16 = try buf(halves(rows * 1024, 1.0))
        let vInt8Buf = try #require(ctx.device.makeBuffer(length: rows * 1088, options: .storageModeShared))
        let vView = KVView(buffer: vInt8Buf, offset: 0, stride: 1088, validTokenCount: position + 1,
                           precision: .int8, valueBytes: 1024, groupSize: 64)
        let qcb = try #require(ctx.queue.makeCommandBuffer())
        try quantizer.encode(commandBuffer: qcb, source: vFP16, sourceTokenStrideElements: 1024,
                             destination: vView, tokenCount: rows, elementCount: 1024)
        qcb.commit(); qcb.waitUntilCompleted()
        #expect(qcb.error == nil)

        let r = try buf(halves(24 * 16, 1.0))
        let rel = try buf((0..<(16 * 1024)).map { _ in UInt16(truncatingIfNeeded: rng.next().bitPattern >> 16) })
        let sinks = try buf(halves(24, 2.0))
        let gate = try buf(halves(24 * 128, 3.0))
        let partials = try #require(ctx.device.makeBuffer(
            length: Inkling2AttentionDecode.splitPartialsBytes, options: .storageModeShared))

        func runDecode(_ attn: Inkling2AttentionDecode, vBuf: MTLBuffer,
                       mode: Int) throws -> [UInt16] {
            let out = try #require(ctx.device.makeBuffer(length: 24 * 128 * 2, options: .storageModeShared))
            let cb = try #require(ctx.queue.makeCommandBuffer())
            switch mode {
            case 0:
                try attn.encodeAttn(commandBuffer: cb, q: q, kCache: kFP16, vCache: vBuf,
                                    r: r, relProj: rel, sinks: sinks, gate: gate, out: out,
                                    position: UInt32(position), window: UInt32(window),
                                    ringCap: UInt32(ringCap))
            case 1:
                try attn.encodeAttnSplit(commandBuffer: cb, q: q, kCache: kFP16, vCache: vBuf,
                                         r: r, relProj: rel, sinks: sinks, gate: gate, out: out,
                                         partials: partials, position: UInt32(position),
                                         window: UInt32(window), ringCap: UInt32(ringCap),
                                         sharedKV: false)
            default:
                try attn.encodeAttnSplit(commandBuffer: cb, q: q, kCache: kFP16, vCache: vBuf,
                                         r: r, relProj: rel, sinks: sinks, gate: gate, out: out,
                                         partials: partials, position: UInt32(position),
                                         window: UInt32(window), ringCap: UInt32(ringCap),
                                         sharedKV: true)
            }
            cb.commit(); cb.waitUntilCompleted()
            #expect(cb.error == nil)
            let p = out.contents().assumingMemoryBound(to: UInt16.self)
            return (0..<(24 * 128)).map { p[$0] }
        }

        let ref16 = try runDecode(attn16, vBuf: vFP16, mode: 1)
        let perKey = try runDecode(attnK16V8, vBuf: vInt8Buf, mode: 0)
        let splitPerHead = try runDecode(attnK16V8, vBuf: vInt8Buf, mode: 1)
        let splitShared = try runDecode(attnK16V8, vBuf: vInt8Buf, mode: 2)

        // Shared-KV split-K must be bit-identical to per-head split-K on K16/V8.
        #expect(splitPerHead == splitShared)
        func toFloat(_ bits: [UInt16]) -> [Float] { bits.map { Float(Float16(bitPattern: $0)) } }
        let maxRefDiff = zip(toFloat(ref16), toFloat(splitShared)).map { abs($0 - $1) }.max() ?? 0
        let maxSplitDiff = zip(toFloat(perKey), toFloat(splitShared)).map { abs($0 - $1) }.max() ?? 0
        #expect(maxRefDiff < 2e-2, "K16/V8 vs K16/V16 maxDiff=\(maxRefDiff)")
        #expect(maxSplitDiff < 4e-3, "K16/V8 per-key vs split maxDiff=\(maxSplitDiff)")

        // Prefill check on a small tail window (T = 16) for both scalar and flash prefill.
        if position >= 15 {
            let t = 16
            let startPos = position + 1 - t
            let qP = try buf(halves(t * 24 * 128, 1.5))
            let rP = try buf(halves(t * 24 * 16, 1.0))
            let sP = try buf(halves(t * 24, 2.0))
            let gP = try buf(halves(t * 24 * 128, 3.0))
            let outRef = try #require(ctx.device.makeBuffer(length: t * 24 * 128 * 2, options: .storageModeShared))
            let outFlash = try #require(ctx.device.makeBuffer(length: t * 24 * 128 * 2, options: .storageModeShared))
            let outScalar = try #require(ctx.device.makeBuffer(length: t * 24 * 128 * 2, options: .storageModeShared))
            let cb = try #require(ctx.queue.makeCommandBuffer())
            try attn16.encodeAttnPrefill(commandBuffer: cb, q: qP, kCache: kFP16, vCache: vFP16,
                                         r: rP, relProj: rel, sinks: sP, gate: gP, out: outRef,
                                         startPosition: UInt32(startPos), window: UInt32(window),
                                         t: UInt32(t), ringCap: UInt32(ringCap), tiled: true)
            try attnK16V8.encodeAttnPrefill(commandBuffer: cb, q: qP, kCache: kFP16, vCache: vInt8Buf,
                                            r: rP, relProj: rel, sinks: sP, gate: gP, out: outFlash,
                                            startPosition: UInt32(startPos), window: UInt32(window),
                                            t: UInt32(t), ringCap: UInt32(ringCap), tiled: true)
            try attnK16V8.encodeAttnPrefill(commandBuffer: cb, q: qP, kCache: kFP16, vCache: vInt8Buf,
                                            r: rP, relProj: rel, sinks: sP, gate: gP, out: outScalar,
                                            startPosition: UInt32(startPos), window: UInt32(window),
                                            t: UInt32(t), ringCap: UInt32(ringCap), tiled: false)
            cb.commit(); cb.waitUntilCompleted()
            #expect(cb.error == nil)
            func readPrefill(_ b: MTLBuffer) -> [Float] {
                let p = b.contents().bindMemory(to: Float16.self, capacity: t * 24 * 128)
                return (0..<(t * 24 * 128)).map { Float(p[$0]) }
            }
            let rF = readPrefill(outRef), fK16V8 = readPrefill(outFlash), sK16V8 = readPrefill(outScalar)
            let diffFlashRef = zip(rF, fK16V8).map { abs($0 - $1) }.max() ?? 0
            let diffFlashScalar = zip(sK16V8, fK16V8).map { abs($0 - $1) }.max() ?? 0
            #expect(diffFlashRef < 2e-2, "prefill K16/V8 flash vs K16/V16 maxDiff=\(diffFlashRef)")
            #expect(diffFlashScalar < 5e-3, "prefill K16/V8 flash vs scalar maxDiff=\(diffFlashScalar)")
        }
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
