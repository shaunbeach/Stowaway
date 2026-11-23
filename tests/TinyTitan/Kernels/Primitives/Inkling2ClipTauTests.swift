import Testing
import Foundation
import Metal
@testable import TinyTitan

/// The full-attention layers of Inkling 2 multiply q and r by the log-length
/// scale tau = 1 + 0.1 * ln(max(1, (pos + 1) / 8192)) after their L2 clip
/// (llama.cpp's inkling2 graph). Below 8192 tokens tau is 1 and the kernels
/// must leave the clipped values exactly as before; sliding-window layers
/// never scale.
@Suite struct Inkling2ClipTauTests {
    private static func tau(_ pos: Int) -> Float {
        let n = Float(pos + 1) / 8192
        return n > 1 ? 1 + 0.1 * log(n) : 1
    }

    private static func buffer(_ ctx: MetalContext, halves: [Float16]) throws -> MTLBuffer {
        try #require(ctx.device.makeBuffer(bytes: halves, length: halves.count * 2,
                                           options: .storageModeShared))
    }

    private static func read(_ b: MTLBuffer, _ count: Int) -> [Float] {
        let p = b.contents().bindMemory(to: Float16.self, capacity: count)
        return (0..<count).map { Float(p[$0]) }
    }

    /// Runs one command buffer and returns the q values (all inputs 0.5, below
    /// the clip threshold, so only tau can change them).
    private static func runQ(position: Int, full: Bool, prefillT: Int? = nil) throws -> [Float] {
        let ctx = try MetalContext()
        let attn = try Inkling2AttentionDecode(context: ctx)
        let rows = prefillT ?? 1
        let q = try buffer(ctx, halves: [Float16](repeating: 0.5, count: rows * 24 * 128))
        let scale = try #require(ctx.device.makeBuffer(
            bytes: [Float](repeating: 1, count: 24 * 128), length: 24 * 128 * 4,
            options: .storageModeShared))
        let cb = try #require(ctx.queue.makeCommandBuffer())
        if let t = prefillT {
            try attn.encodeQClipPrefill(commandBuffer: cb, q: q, scale: scale, t: UInt32(t),
                                        startPosition: UInt32(position), isFullAttention: full)
        } else {
            try attn.encodeQClip(commandBuffer: cb, q: q, scale: scale,
                                 position: UInt32(position), isFullAttention: full)
        }
        cb.commit()
        cb.waitUntilCompleted()
        return read(q, rows * 24 * 128)
    }

    @Test func shortContextIsUnchanged() throws {
        let out = try Self.runQ(position: 100, full: true)
        #expect(out.allSatisfy { $0 == 0.5 })
    }

    @Test func longContextScalesFullAttentionOnly() throws {
        let pos = 20_000
        let expected = Float(Float16(0.5 * Self.tau(pos)))
        let full = try Self.runQ(position: pos, full: true)
        #expect(expected > 0.5)
        #expect(full.allSatisfy { abs($0 - expected) <= 1e-3 })

        let swa = try Self.runQ(position: pos, full: false)
        #expect(swa.allSatisfy { $0 == 0.5 })
    }

    @Test func prefillAppliesPerTokenPosition() throws {
        // Token 0 sits at position 8191 ((8191 + 1) / 8192 == 1, tau exactly 1);
        // token 1 at 8192 is the first position the scale touches.
        let out = try Self.runQ(position: 8191, full: true, prefillT: 2)
        let first = out[0..<(24 * 128)]
        let second = out[(24 * 128)...]
        #expect(first.allSatisfy { $0 == 0.5 })
        let expected = Float(Float16(0.5 * Self.tau(8192)))
        #expect(second.allSatisfy { abs($0 - expected) <= 1e-3 })
    }

    @Test func relativeQueryScalesLikeQ() throws {
        let ctx = try MetalContext()
        let attn = try Inkling2AttentionDecode(context: ctx)
        let r = try Self.buffer(ctx, halves: [Float16](repeating: 0.5, count: 24 * 16))
        let scale = try #require(ctx.device.makeBuffer(
            bytes: [Float](repeating: 1, count: 24 * 16), length: 24 * 16 * 4,
            options: .storageModeShared))
        let cb = try #require(ctx.queue.makeCommandBuffer())
        try attn.encodeRClip(commandBuffer: cb, r: r, scale: scale,
                             position: 20_000, isFullAttention: true)
        cb.commit()
        cb.waitUntilCompleted()
        let expected = Float(Float16(0.5 * Self.tau(20_000)))
        #expect(Self.read(r, 24 * 16).allSatisfy { abs($0 - expected) <= 1e-3 })
    }
}
