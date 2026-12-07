import Testing
import Foundation
import Metal
@testable import TinyTitan

/// The GPU prefill selection (`qsa_select_prefill_rows`) against the host
/// selection it replaces (`QSAIndexer.selectKeysPrefill`): the same keys, in
/// the same ascending order, for every row of a chunk, including rows inside
/// the dense window, ties, zero scores, a budget that cuts a block, and a
/// chunk selected in several groups of rows.
@Suite("QSA prefill selection on the GPU")
struct QSAPrefillSelectionTests {
    private static let config = SparseIndexerConfig(
        numHeads: 4, numKVHeads: 1, headDim: 128,
        budget: 64, compressRatio: 4)

    /// Deterministic scores with many exact ties and zeros: values on a
    /// coarse grid, so equal scores are common and the index tie-break is
    /// exercised everywhere.
    private static func scores(rows: Int, blocks: Int, seed: UInt64) -> [Float] {
        var state = seed
        return (0..<rows * blocks).map { _ in
            state = state &* 6364136223846793005 &+ 1442695040888963407
            let v = Int((state >> 33) % 9)
            return v < 2 ? 0 : Float(v) * 0.25
        }
    }

    private static func write(_ values: ArraySlice<Float>, to buffer: MTLBuffer) {
        let ptr = buffer.contents().bindMemory(to: Float.self, capacity: values.count)
        for (i, v) in values.enumerated() { ptr[i] = v }
    }

    private static func run(startPosition: Int, tokens: Int, groupRows: Int,
                            seed: UInt64) throws -> (gpu: [[UInt32]], host: [[UInt32]]) {
        let ctx = try MetalContext()
        let indexer = try QSAIndexer(context: ctx, config: config,
                                     ropeTheta: 10_000_000, rotaryDim: 64, capacity: 8192)
        let blocks = (startPosition + tokens - 1) / config.compressRatio + 1
        let all = scores(rows: tokens, blocks: blocks, seed: seed)

        // Host: every row's scores at once, as the scoring pass leaves them.
        _ = try indexer.prepareSelectionScratch(blocks: blocks, tokens: tokens, groupRows: tokens)
        write(all[...], to: indexer.scoresForTesting)
        _ = indexer.selectKeysPrefill(startPosition: startPosition, tokens: tokens)
        let host = indexer.compactedSelection(rows: tokens)

        // GPU: group by group, each group's scores at the scratch's start.
        _ = try indexer.prepareSelectionScratch(blocks: blocks, tokens: tokens, groupRows: groupRows)
        var first = 0
        while first < tokens {
            let rows = min(groupRows, tokens - first)
            write(all[(first * blocks)..<((first + rows) * blocks)], to: indexer.scoresForTesting)
            let cb = try #require(ctx.queue.makeCommandBuffer())
            try indexer.encodeSelectRows(commandBuffer: cb, startPosition: startPosition,
                                         firstRow: first, rows: rows, blocks: blocks)
            cb.commit()
            cb.waitUntilCompleted()
            #expect(cb.status == .completed)
            first += rows
        }
        return (indexer.compactedSelection(rows: tokens), host)
    }

    @Test("A chunk crossing the dense window", arguments: [(0, 200), (30, 100)])
    func crossesTheWindow(start: Int, tokens: Int) throws {
        let (gpu, host) = try Self.run(startPosition: start, tokens: tokens,
                                       groupRows: tokens, seed: 1)
        #expect(gpu.count == tokens)
        #expect(gpu == host)
        // A row inside the window keeps everything it sees.
        #expect(gpu[0] == (0..<UInt32(start + 1)).map { $0 })
    }

    @Test("Deep rows, one group and several", arguments: [300, 96, 64, 32])
    func deepRows(groupRows: Int) throws {
        let (gpu, host) = try Self.run(startPosition: 1_000, tokens: 300,
                                       groupRows: groupRows, seed: 7)
        #expect(gpu == host)
        #expect(gpu.allSatisfy { $0.count == 67 })
        #expect(gpu.allSatisfy { zip($0, $0.dropFirst()).allSatisfy { $0 < $1 } })
    }

    @Test("Every remainder of the ragged tail")
    func everyTail() throws {
        // Rows at 2,000..2,011 see each tail length (0-3) three times.
        let (gpu, host) = try Self.run(startPosition: 1_999, tokens: 12,
                                       groupRows: 12, seed: 3)
        #expect(gpu == host)
    }

    @Test("The group size keeps the score scratch under its cap")
    func groupRowsRespectTheCap() {
        let cap = QSAIndexer.prefillScoreScratchBytes
        #expect(QSAIndexer.prefillSelectionGroupRows(blocks: 1_000, tokens: 4_096) == 4_096)
        for blocks in [10_000, 32_768, 65_536] {
            let rows = QSAIndexer.prefillSelectionGroupRows(blocks: blocks, tokens: 4_096)
            #expect(rows % 32 == 0 && rows >= 32)
            #expect(rows * blocks * MemoryLayout<Float>.stride <= cap)
        }
    }
}
