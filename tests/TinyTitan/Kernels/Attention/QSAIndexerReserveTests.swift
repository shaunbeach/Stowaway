import Testing
import Foundation
import Metal
@testable import TinyTitan

/// The indexer's key caches grow with the conversation, as the K/V cache
/// does, instead of being sized to the full context on first use.
@Suite("QSA indexer reserve")
struct QSAIndexerReserveTests {
    private static let config = SparseIndexerConfig(
        numHeads: 4, numKVHeads: 1, headDim: 128,
        budget: 64, compressRatio: 4)

    private static func makeIndexer(capacity: Int) throws -> QSAIndexer {
        try QSAIndexer(context: try MetalContext(), config: config,
                       ropeTheta: 10_000_000, rotaryDim: 64, capacity: capacity)
    }

    /// Fills the first `rows` raw-key rows of `layer` with a known pattern.
    private static func fillRaw(_ indexer: QSAIndexer, layer: Int, rows: Int) throws {
        let dest = try indexer.rawKeyDestination(layer: layer, startPosition: 0)
        let ptr = (dest.buffer.contents() + dest.offset)
            .bindMemory(to: Float16.self, capacity: rows * 128)
        for i in 0..<(rows * 128) { ptr[i] = Float16(Float(i % 2039) * 0.25) }
    }

    private static func rawMatches(_ indexer: QSAIndexer, layer: Int, rows: Int) -> Bool {
        guard let raw = indexer.debugRawKeys(layer: layer, count: rows) else { return false }
        return raw.enumerated().allSatisfy { $0.element == Float(Float16(Float($0.offset % 2039) * 0.25)) }
    }

    @Test("Bytes for a context match what reserving it allocates")
    func bytesHoldingMatchReserve() throws {
        let indexer = try Self.makeIndexer(capacity: 262_144)
        _ = try indexer.rawKeyDestination(layer: 0, startPosition: 0)
        _ = try indexer.rawKeyDestination(layer: 3, startPosition: 0)
        #expect(indexer.allocatedBytes == indexer.allocatedBytes(holding: 1))
        for tokens in [40_000, 70_000] {
            let predicted = indexer.allocatedBytes(holding: tokens)
            try indexer.reserve(tokens: tokens)
            #expect(indexer.allocatedBytes == predicted, "\(tokens) tokens")
        }
    }

    @Test("Starts at the K/V cache's initial size, not the context")
    func startsSmall() throws {
        let indexer = try Self.makeIndexer(capacity: 262_144)
        #expect(indexer.reservedTokens == KVCacheManager.initialCapacityTokens)
        _ = try indexer.rawKeyDestination(layer: 3, startPosition: 0)
        #expect(indexer.allocatedBytes
                == QSAIndexer.layerBytes(headDim: 128, compressRatio: 4, tokens: 8_192))
    }

    @Test("Growing keeps the rows already written")
    func growKeepsRows() throws {
        let indexer = try Self.makeIndexer(capacity: 100_000)
        try Self.fillRaw(indexer, layer: 3, rows: 8_192)
        try indexer.reserve(tokens: 9_000)
        #expect(indexer.reservedTokens == 16_384)
        #expect(Self.rawMatches(indexer, layer: 3, rows: 8_192))
        #expect(indexer.allocatedBytes
                == QSAIndexer.layerBytes(headDim: 128, compressRatio: 4, tokens: 16_384))
        // A layer first used after the grow is made at the reserved size.
        _ = try indexer.rawKeyDestination(layer: 7, startPosition: 0)
        #expect(indexer.allocatedBytes
                == 2 * QSAIndexer.layerBytes(headDim: 128, compressRatio: 4, tokens: 16_384))
    }

    @Test("Writing past the reservation throws instead of overrunning")
    func unreservedWriteThrows() throws {
        let indexer = try Self.makeIndexer(capacity: 100_000)
        #expect(throws: (any Error).self) {
            _ = try indexer.rawKeyDestination(layer: 3, startPosition: 8_000, tokens: 400)
        }
        try indexer.reserve(tokens: 8_400)
        _ = try indexer.rawKeyDestination(layer: 3, startPosition: 8_000, tokens: 400)
    }

    @Test("A much shorter sequence gives memory back; reset returns to the start")
    func shrinkAndReset() throws {
        let indexer = try Self.makeIndexer(capacity: 100_000)
        try Self.fillRaw(indexer, layer: 3, rows: 8_192)
        try indexer.reserve(tokens: 70_000)
        #expect(indexer.reservedTokens == 81_920)
        // Within the slack: kept.
        try indexer.reserve(tokens: 60_000)
        #expect(indexer.reservedTokens == 81_920)
        try indexer.reserve(tokens: 100)
        #expect(indexer.reservedTokens == 8_192)
        #expect(Self.rawMatches(indexer, layer: 3, rows: 8_192))
        try indexer.reserve(tokens: 70_000)
        indexer.reset()
        #expect(indexer.reservedTokens == 8_192)
        #expect(indexer.allocatedBytes == 0)
    }

    @Test("Never past the context")
    func cappedAtCapacity() throws {
        let indexer = try Self.makeIndexer(capacity: 40_000)
        try indexer.reserve(tokens: 39_999)
        #expect(indexer.reservedTokens == 40_000)
        let small = try Self.makeIndexer(capacity: 512)
        #expect(small.reservedTokens == 512)
    }

    @Test("The --ram plan counts every sparse layer at the covered context")
    func plannedBytes() throws {
        let cfg = try ArchConfig.qwen4Exp(
            manifest: ArchConfigQwen4ExpTests.manifest(ArchConfigQwen4ExpTests.leaked35B))
        let layers = cfg.fullAttentionLayerMask.filter { $0 == 1 }.count
        #expect(layers == 10)
        let perLayer = QSAIndexer.layerBytes(
            headDim: cfg.sparseIndexer.headDim, compressRatio: cfg.sparseIndexer.compressRatio,
            tokens: 32_768)
        #expect(QSAIndexer.plannedBytes(config: cfg, tokens: 32_768, maxContext: 262_144)
                == layers * perLayer)
        // ~10.5 MB a layer at 32k against ~84 MB at the full context.
        #expect(perLayer == (32_768 + 8_192 + 1) * 128 * 2)
        #expect(QSAIndexer.plannedBytes(config: .qwen36MTP, tokens: 32_768,
                                        maxContext: 262_144) == 0)
    }
}
