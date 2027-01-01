import Testing
import Foundation
import Metal
@testable import Stowaway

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

    /// Fills `layer`'s pooled blocks and tail ring with distinct fp16 patterns.
    private static func fillLayer(_ indexer: QSAIndexer, layer: Int,
                                  pooledBlocks: Int) throws {
        _ = try indexer.rawKeyDestination(layer: layer, startPosition: 0)
        let buffers = try #require(indexer.debugLayerBuffers(layer: layer))
        let rawCount = indexer.rawRingCapacity * 128
        let rawPtr = buffers.raw.contents().bindMemory(to: Float16.self, capacity: rawCount)
        for i in 0..<rawCount { rawPtr[i] = Float16(Float(i % 2039) * 0.25) }
        let poolCount = pooledBlocks * 128
        let poolPtr = buffers.pooled.contents().bindMemory(to: Float16.self, capacity: poolCount)
        for i in 0..<poolCount { poolPtr[i] = Float16(Float((i + 17) % 2039) * 0.125) }
    }

    private static func layerMatches(_ indexer: QSAIndexer, layer: Int,
                                     pooledBlocks: Int) -> Bool {
        guard let raw = indexer.debugRawKeys(layer: layer, count: indexer.rawRingCapacity),
              let pooled = indexer.debugPooled(layer: layer, blocks: pooledBlocks) else {
            return false
        }
        let rawOK = raw.enumerated().allSatisfy {
            $0.element == Float(Float16(Float($0.offset % 2039) * 0.25))
        }
        let poolOK = pooled.enumerated().allSatisfy {
            $0.element == Float(Float16(Float(($0.offset + 17) % 2039) * 0.125))
        }
        return rawOK && poolOK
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

    @Test("Growing keeps the pooled blocks and tail ring already written")
    func growKeepsRows() throws {
        let indexer = try Self.makeIndexer(capacity: 100_000)
        try Self.fillLayer(indexer, layer: 3, pooledBlocks: 2_048)
        try indexer.reserve(tokens: 9_000)
        #expect(indexer.reservedTokens == 16_384)
        #expect(Self.layerMatches(indexer, layer: 3, pooledBlocks: 2_048))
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
        try Self.fillLayer(indexer, layer: 3, pooledBlocks: 2_048)
        try indexer.reserve(tokens: 70_000)
        #expect(indexer.reservedTokens == 81_920)
        // Within the slack: kept.
        try indexer.reserve(tokens: 60_000)
        #expect(indexer.reservedTokens == 81_920)
        try indexer.reserve(tokens: 100)
        #expect(indexer.reservedTokens == 8_192)
        #expect(Self.layerMatches(indexer, layer: 3, pooledBlocks: 2_048))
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
        // ~2.1 MB a layer at 32k (64-row tail ring + 8,193 pooled blocks)
        // against ~10.5 MB before compact raw rings and ~84 MB at full context.
        #expect(perLayer == (QSAIndexer.rawRingRows(compressRatio: 4) + 8_192 + 1) * 128 * 2)
        #expect(QSAIndexer.plannedBytes(config: .qwen36MTP, tokens: 32_768,
                                        maxContext: 262_144) == 0)
        // Shared prefill raw staging adds ~1 MiB across all layers at 4,096 chunk tokens.
        let chunk = 4_096
        let expectedScratch = chunk * 4 * 128 * 2
            + (chunk + 3) * 128 * 2
            + chunk * (cfg.sparseIndexer.budget + 4) * 4
            + QSAIndexer.prefillScoreScratchBytes
        #expect(QSAIndexer.prefillScratchBytes(config: cfg.sparseIndexer, chunkTokens: chunk)
                == expectedScratch)
    }

    private static func waitUntilEmpty(_ buffers: [MTLBuffer], on queue: MTLCommandQueue) {
        let marker = queue.makeCommandBuffer()
        marker?.commit()
        marker?.waitUntilCompleted()
        for buffer in buffers {
            var state = MTLPurgeableState.nonVolatile
            for _ in 0..<200 {
                state = buffer.setPurgeableState(.keepCurrent)
                if state == .empty { break }
                Thread.sleep(forTimeInterval: 0.01)
            }
            #expect(state == .empty)
        }
    }

    @Test("willGrow reports only genuine capacity increases")
    func willGrowMatchesReservation() throws {
        let indexer = try Self.makeIndexer(capacity: 40_000)
        #expect(!indexer.willGrow(forTokens: 1))
        #expect(!indexer.willGrow(forTokens: 8_192))
        #expect(indexer.willGrow(forTokens: 8_193))
        try indexer.reserve(tokens: 40_000)
        #expect(!indexer.willGrow(forTokens: 40_000))
        #expect(!indexer.willGrow(forTokens: 50_000))
    }

    @Test("Replaced pooled buffers are emptied on retireQueue while fixed raw rings stay in place")
    func reserveRetiresReplacedLayerBuffers() throws {
        let ctx = try MetalContext()
        let indexer = try QSAIndexer(context: ctx, config: Self.config,
                                     ropeTheta: 10_000_000, rotaryDim: 64, capacity: 262_144)
        indexer.retireQueue = ctx.queue
        _ = try indexer.rawKeyDestination(layer: 3, startPosition: 0)
        let old = try #require(indexer.debugLayerBuffers(layer: 3))
        #expect(old.raw.heap == nil && old.raw.hazardTrackingMode != .untracked)
        #expect(old.pooled.heap == nil && old.pooled.hazardTrackingMode != .untracked)

        try indexer.reserve(tokens: KVCacheManager.initialCapacityTokens + 1)
        let replacement = try #require(indexer.debugLayerBuffers(layer: 3))
        #expect(replacement.raw === old.raw)
        #expect(replacement.pooled !== old.pooled)

        Self.waitUntilEmpty([old.pooled], on: ctx.queue)
        #expect(replacement.raw.setPurgeableState(.keepCurrent) != .empty)
        #expect(replacement.pooled.setPurgeableState(.keepCurrent) != .empty)
    }

    @Test("reserve purges replaced pooled buffers synchronously right after each layer's copy")
    func reservePurgesPooledBuffersSynchronously() throws {
        let ctx = try MetalContext()
        let indexer = try QSAIndexer(context: ctx, config: Self.config,
                                     ropeTheta: 10_000_000, rotaryDim: 64, capacity: 262_144)
        indexer.retireQueue = ctx.queue
        _ = try indexer.rawKeyDestination(layer: 3, startPosition: 0)
        _ = try indexer.rawKeyDestination(layer: 7, startPosition: 0)
        let old3 = try #require(indexer.debugLayerBuffers(layer: 3)).pooled
        let old7 = try #require(indexer.debugLayerBuffers(layer: 7)).pooled

        try indexer.reserve(tokens: KVCacheManager.initialCapacityTokens + 1)
        #expect(old3.setPurgeableState(.keepCurrent) == .empty)
        #expect(old7.setPurgeableState(.keepCurrent) == .empty)
    }

    @Test("reset empties removed layer buffers on retireQueue")
    func resetRetiresLayerBuffers() throws {
        let ctx = try MetalContext()
        let indexer = try QSAIndexer(context: ctx, config: Self.config,
                                     ropeTheta: 10_000_000, rotaryDim: 64, capacity: 65_536)
        indexer.retireQueue = ctx.queue
        _ = try indexer.rawKeyDestination(layer: 3, startPosition: 0)
        _ = try indexer.rawKeyDestination(layer: 7, startPosition: 0)
        let first = try #require(indexer.debugLayerBuffers(layer: 3))
        let second = try #require(indexer.debugLayerBuffers(layer: 7))

        indexer.reset()
        #expect(indexer.allocatedBytes == 0)
        Self.waitUntilEmpty([first.raw, first.pooled, second.raw, second.pooled], on: ctx.queue)
    }

    @Test("Growing selection scratch empties replaced buffers on retireQueue")
    func scratchGrowthRetiresReplacedBuffers() throws {
        let ctx = try MetalContext()
        // Use a capacity large enough that initial `scoresBuf` and `keepBuf`
        // exceed one VM page; Metal ignores `setPurgeableState(.empty)` on
        // sub-page buffers.
        let indexer = try QSAIndexer(context: ctx, config: Self.config,
                                     ropeTheta: 10_000_000, rotaryDim: 64, capacity: 32_768)
        indexer.retireQueue = ctx.queue
        let oldScores = indexer.scoresForTesting
        let oldKeep = indexer.keepMask
        #expect(oldScores.heap == nil && oldScores.hazardTrackingMode != .untracked)
        #expect(oldKeep.heap == nil && oldKeep.hazardTrackingMode != .untracked)

        _ = try indexer.prepareSelectionScratch(blocks: 251, tokens: 64, groupRows: 64)
        let newScores = indexer.scoresForTesting
        #expect(newScores !== oldScores)
        Self.waitUntilEmpty([oldScores], on: ctx.queue)
        #expect(newScores.setPurgeableState(.keepCurrent) != .empty)

        _ = indexer.selectKeysPrefill(startPosition: 1_000, tokens: 64)
        let newKeep = indexer.keepMask
        #expect(newKeep !== oldKeep)
        Self.waitUntilEmpty([oldKeep], on: ctx.queue)
        #expect(newKeep.setPurgeableState(.keepCurrent) != .empty)
    }
}
