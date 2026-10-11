import Foundation
import Metal
import Testing
@testable import TinyTitan

/// The four-row prefill recurrence must be the one-row kernel's arithmetic,
/// not an approximation of it: same y for every token, same final state, same
/// first-token checkpoint, bit for bit. Checked at the small test shape and at
/// the 128-wide heads the 35B-A3B models run.
@Suite struct GDNDeltaPrefillRowsTests {
    @Test(arguments: [
        LinearAttentionConfig(numKHeads: 2, numVHeads: 4, keyHeadDim: 32,
                              valueHeadDim: 32, convKernelSize: 4),
        LinearAttentionConfig(numKHeads: 2, numVHeads: 4, keyHeadDim: 128,
                              valueHeadDim: 128, convKernelSize: 4),
    ])
    func fourRowKernelMatchesOneRowKernelExactly(cfg: LinearAttentionConfig) throws {
        let ctx = try MetalContext()
        let oneRow = try GDN(context: ctx, config: cfg, multiRowDeltaPrefill: false)
        let fourRow = try GDN(context: ctx, config: cfg, multiRowDeltaPrefill: true)
        #expect(oneRow.deltaPrefillRowsPerSimdgroup == 1)
        #expect(fourRow.deltaPrefillRowsPerSimdgroup == 4)

        let rows = 37
        var rng = SystemRandomNumberGenerator()
        func halves(_ count: Int) -> [Float16] {
            (0..<count).map { _ in Float16(Float.random(in: -1...1, using: &rng)) }
        }
        func bf16(_ count: Int, _ range: ClosedRange<Float>) -> [UInt16] {
            (0..<count).map { _ in
                UInt16(truncatingIfNeeded: Float.random(in: range, using: &rng).bitPattern >> 16)
            }
        }
        let convOut = halves(rows * cfg.qkvDim)
        let a = halves(rows * cfg.numVHeads)
        let b = halves(rows * cfg.numVHeads)
        let aLog = bf16(cfg.numVHeads, -1...1.5)
        let dtBias = bf16(cfg.numVHeads, -0.5...0.5)
        let stateCount = cfg.numVHeads * cfg.valueHeadDim * cfg.keyHeadDim
        let initialState = (0..<stateCount).map { _ in Float.random(in: -0.1...0.1, using: &rng) }

        func run(_ gdn: GDN) throws -> (y: [Float16], state: [Float], checkpoint: [Float]) {
            func buffer<T>(_ values: [T]) -> MTLBuffer {
                values.withUnsafeBytes {
                    ctx.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count,
                                          options: .storageModeShared)!
                }
            }
            let state = buffer(initialState)
            let checkpoint = buffer([Float](repeating: 0, count: stateCount))
            let y = buffer([Float16](repeating: 0, count: rows * cfg.valueDim))
            let cb = try #require(ctx.queue.makeCommandBuffer())
            try gdn.encodeDeltaStepPrefill(commandBuffer: cb, convOut: buffer(convOut),
                                           aProj: buffer(a), bProj: buffer(b),
                                           aLog: buffer(aLog), aLogOffset: 0,
                                           dtBias: buffer(dtBias), dtBiasOffset: 0,
                                           state: state, checkpointState: checkpoint,
                                           y: y, rows: rows)
            cb.commit()
            cb.waitUntilCompleted()
            #expect(cb.error == nil)
            func read<T>(_ buffer: MTLBuffer, _ count: Int, as _: T.Type) -> [T] {
                Array(UnsafeBufferPointer(
                    start: buffer.contents().bindMemory(to: T.self, capacity: count),
                    count: count))
            }
            return (read(y, rows * cfg.valueDim, as: Float16.self),
                    read(state, stateCount, as: Float.self),
                    read(checkpoint, stateCount, as: Float.self))
        }

        let want = try run(oneRow)
        let got = try run(fourRow)
        #expect(got.y.map(\.bitPattern) == want.y.map(\.bitPattern), "y differs")
        #expect(got.state.map(\.bitPattern) == want.state.map(\.bitPattern), "final state differs")
        #expect(got.checkpoint.map(\.bitPattern) == want.checkpoint.map(\.bitPattern),
                "first-token checkpoint differs")
        #expect(want.y.contains { $0 != 0 }, "the reference produced no output")
    }
}
