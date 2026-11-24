import Testing
import Foundation
import Metal
@testable import TinyTitan

/// The fused decode controller (`encodeFused`: prep + down in one dispatch,
/// gain + forget + blend in another) against the five dispatches it replaces
/// (`encodePrep`, `encodeDown`, `encodeGain`, `encodeForget`, `encodeBlend`),
/// at Inkling 2 Mini's width, on random data: the gate and the blended vector
/// must match bit for bit.
@Suite struct Inkling2FusedControllerTests {
    private struct Rng {
        var state: UInt64
        mutating func next() -> Float {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            return Float((state >> 40) & 0xFFFFFF) / Float(0xFFFFFF) * 2 - 1
        }
    }

    private static func run(seed: UInt64, curOffsetRows: Int, messageOffsetRows: Int) throws {
        let d = 2304
        let ctx = try MetalContext()
        let controller = try Inkling2Controller(context: ctx)
        var rng = Rng(state: seed)
        func halves(_ n: Int, _ scale: Float) -> [Float16] { (0..<n).map { _ in Float16(rng.next() * scale) } }
        func bf16(_ n: Int, _ scale: Float) -> [UInt16] {
            (0..<n).map { _ in UInt16(truncatingIfNeeded: (rng.next() * scale).bitPattern >> 16) }
        }
        // cur and message live at row offsets inside wider buffers, as the
        // decode loop passes them (mixOut rows, the 4-row message block).
        let curRows = halves((curOffsetRows + 1) * d, 3)
        let msgRows = halves((messageOffsetRows + 1) * d, 2)
        let down = bf16(64 * 2 * d, 0.05), gain = bf16(d * 64, 0.3), forget = bf16(d * 64, 0.3)
        func buf<T>(_ v: [T]) throws -> MTLBuffer {
            try #require(ctx.device.makeBuffer(bytes: v, length: v.count * MemoryLayout<T>.stride,
                                               options: .storageModeShared))
        }
        let curA = try buf(curRows), curB = try buf(curRows), msg = try buf(msgRows)
        let downB = try buf(down), gainB = try buf(gain), forgetB = try buf(forget)
        let gateIn = try buf([Float16](repeating: 0, count: 2 * d))
        let gateA = try buf([Float16](repeating: 0, count: 64)), gateB = try buf([Float16](repeating: 0, count: 64))
        let gainRaw = try buf([Float16](repeating: 0, count: d)), forgetRaw = try buf([Float16](repeating: 0, count: d))
        let co = curOffsetRows * d * 2, mo = messageOffsetRows * d * 2
        let cb = try #require(ctx.queue.makeCommandBuffer())
        try controller.encodePrep(commandBuffer: cb, cur: curA, curOffset: co, message: msg, messageOffset: mo,
                                  gateIn: gateIn, d: UInt32(d))
        try controller.encodeDown(commandBuffer: cb, downWeight: downB, gateIn: gateIn, gateOut: gateA, d: UInt32(d))
        try controller.encodeGain(commandBuffer: cb, gainWeight: gainB, gateOut: gateA, gainRaw: gainRaw, d: UInt32(d))
        try controller.encodeForget(commandBuffer: cb, forgetWeight: forgetB, gateOut: gateA, forgetRaw: forgetRaw,
                                    d: UInt32(d))
        try controller.encodeBlend(commandBuffer: cb, cur: curA, curOffset: co, message: msg, messageOffset: mo,
                                   gainRaw: gainRaw, forgetRaw: forgetRaw, d: UInt32(d))
        try controller.encodeFused(commandBuffer: cb, cur: curB, curOffset: co, message: msg, messageOffset: mo,
                                   downWeight: downB, gainWeight: gainB, forgetWeight: forgetB,
                                   gateOut: gateB, d: UInt32(d))
        cb.commit()
        cb.waitUntilCompleted()
        #expect(cb.status == .completed)
        func bits(_ b: MTLBuffer, _ n: Int, _ offset: Int = 0) -> [UInt16] {
            let p = b.contents().advanced(by: offset).bindMemory(to: UInt16.self, capacity: n)
            return (0..<n).map { p[$0] }
        }
        #expect(bits(gateA, 64) == bits(gateB, 64), "gate differs")
        let a = bits(curA, d, co), b = bits(curB, d, co)
        let mismatches = zip(a, b).filter { $0 != $1 }.count
        if mismatches > 0 {
            let diffs = zip(a, b).enumerated().filter { $0.element.0 != $0.element.1 }.prefix(5).map {
                "i=\($0.offset) \(Float(Float16(bitPattern: $0.element.0))) vs \(Float(Float16(bitPattern: $0.element.1)))"
            }
            print("[fused] seed \(seed): \(mismatches) differ: \(diffs)")
        }
        #expect(mismatches == 0, "\(mismatches) of \(d) blended values differ")
        #expect(a != bits(try buf(curRows), d, co), "the blend changed nothing; the test is vacuous")
    }

    @Test func matchesTheFiveDispatchesAtRowZero() throws {
        // A last-bit difference in the blend showed up in 1 of 2,304 values
        // for one seed, so cover many.
        for seed in UInt64(0x91)..<UInt64(0x91 + 24) {
            try Self.run(seed: seed, curOffsetRows: 0, messageOffsetRows: 0)
        }
    }

    @Test func matchesAtTheOffsetsTheDecodeLoopUses() throws {
        // Attention-side v controller (mixOut row 2, message row 2) and the
        // MLP controller (message row 3).
        try Self.run(seed: 0x92, curOffsetRows: 2, messageOffsetRows: 2)
        try Self.run(seed: 0x93, curOffsetRows: 0, messageOffsetRows: 3)
    }
}
