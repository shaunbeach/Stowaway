import Testing
import Foundation
import Metal
@testable import TinyTitan

/// A prompt-cache snapshot carries the indexer's key caches, so a restored
/// Qwen4 conversation ranks the same blocks a live one would.
@Suite("QSA indexer snapshot")
struct QSAIndexerSnapshotTests {
    private static let headDim = 128
    private static let config = SparseIndexerConfig(
        numHeads: 4, numKVHeads: 1, headDim: headDim,
        budget: 64, compressRatio: 4)

    private static func makeIndexer(capacity: Int = 100_000) throws -> QSAIndexer {
        try QSAIndexer(context: try MetalContext(), config: config,
                       ropeTheta: 10_000_000, rotaryDim: 64, capacity: capacity)
    }

    /// A payload as `snapshotSegmentLengths` lays it out, every fp16 value
    /// distinct per layer and per cache so a swapped or shifted copy shows.
    private static func payload(position: Int, layers: [Int], lengths: [Int]) -> Data {
        var data = Data()
        for (index, layer) in layers.enumerated() {
            for (cache, length) in [(0, lengths[2 * index]), (1, lengths[2 * index + 1])] {
                let values = (0..<length / 2).map {
                    Float16(Float(($0 + 31 * layer + 7 * cache) % 2039) * 0.25)
                }
                values.withUnsafeBytes { data.append(contentsOf: $0) }
            }
        }
        return data
    }

    private static func roundTrip(position: Int, layers: [Int]) throws {
        let source = try makeIndexer()
        let lengths = try source.snapshotSegmentLengths(at: position, layers: layers)
        let blocks = (position + 3) / 4
        #expect(lengths == layers.flatMap { _ in [position * headDim * 2, blocks * headDim * 2] })
        let data = payload(position: position, layers: layers, lengths: lengths)

        var offset = 0
        try data.withUnsafeBytes {
            try source.restoreSnapshot(position: position, layers: layers,
                                       segmentLengths: lengths, bytes: $0, offset: &offset)
        }
        #expect(offset == data.count)
        #expect(source.snapshotLayers == layers.sorted())
        #expect(source.reservedTokens >= position)

        // What was restored is read back byte for byte.
        let back = UnsafeMutableRawPointer.allocate(byteCount: data.count, alignment: 16)
        defer { back.deallocate() }
        let written = try source.writeSnapshotPayload(to: back, position: position,
                                                      layers: layers, segmentLengths: lengths)
        #expect(written == data.count)
        #expect(Data(bytes: back, count: written) == data)

        // And it is what the attention reads: raw rows and pooled blocks.
        let firstRaw = try #require(source.debugRawKeys(layer: layers[0], count: position))
        let first = layers[0]
        let expectedRaw: [Float] = (0..<5).map { (i: Int) -> Float in
            Float(Float16(Float((i + 31 * first) % 2039) * 0.25))
        }
        #expect(Array(firstRaw.prefix(5)) == expectedRaw)
        let pooled = try #require(source.debugPooled(layer: first, blocks: blocks))
        let expectedPooled = Float(Float16(Float((31 * first + 7) % 2039) * 0.25))
        #expect(pooled[0] == expectedPooled)
    }

    @Test("A snapshot round-trips, a partial last block included")
    func roundTripPartialBlock() throws {
        try Self.roundTrip(position: 1_027, layers: [3, 7, 11])
    }

    @Test("Restoring past the initial size grows the caches first")
    func roundTripPastInitialSize() throws {
        try Self.roundTrip(position: 9_001, layers: [3, 39])
    }

    @Test("Restore drops the previous sequence's layers")
    func restoreReplacesLayers() throws {
        let indexer = try Self.makeIndexer()
        _ = try indexer.rawKeyDestination(layer: 5, startPosition: 0)
        let lengths = try indexer.snapshotSegmentLengths(at: 64, layers: [3])
        let data = Self.payload(position: 64, layers: [3], lengths: lengths)
        var offset = 0
        try data.withUnsafeBytes {
            try indexer.restoreSnapshot(position: 64, layers: [3],
                                        segmentLengths: lengths, bytes: $0, offset: &offset)
        }
        #expect(indexer.snapshotLayers == [3])
    }

    @Test("A layout that does not fit is refused")
    func mismatchedLayoutThrows() throws {
        let indexer = try Self.makeIndexer()
        let lengths = try indexer.snapshotSegmentLengths(at: 64, layers: [3])
        let data = Self.payload(position: 64, layers: [3], lengths: lengths)
        var offset = 0
        // Lengths for another position.
        #expect(throws: InferenceStateSnapshotError.self) {
            try data.withUnsafeBytes {
                try indexer.restoreSnapshot(position: 65, layers: [3],
                                            segmentLengths: lengths, bytes: $0, offset: &offset)
            }
        }
        // A payload shorter than its lengths.
        offset = 0
        #expect(throws: InferenceStateSnapshotError.self) {
            try data.prefix(data.count - 2).withUnsafeBytes {
                try indexer.restoreSnapshot(position: 64, layers: [3],
                                            segmentLengths: lengths, bytes: $0, offset: &offset)
            }
        }
        // No layers at all.
        offset = 0
        #expect(throws: InferenceStateSnapshotError.self) {
            try data.withUnsafeBytes {
                try indexer.restoreSnapshot(position: 64, layers: [],
                                            segmentLengths: [], bytes: $0, offset: &offset)
            }
        }
    }
}
