import Testing
import Foundation
import Metal
@testable import TinyTitan

/// How many expert slots K/V past the planned context costs, and the byte
/// counts that rule compares: what the stores would hold at a context must be
/// exactly what they hold once reserved for it.
@Suite struct ElasticExpertSlotsTests {
    @Test func slotsToRetireRoundsTheExcessUp() {
        #expect(ElasticExpertSlots.slotsToRetire(held: 100, covered: 100, slotBytes: 30) == 0)
        #expect(ElasticExpertSlots.slotsToRetire(held: 90, covered: 100, slotBytes: 30) == 0)
        #expect(ElasticExpertSlots.slotsToRetire(held: 101, covered: 100, slotBytes: 30) == 1)
        #expect(ElasticExpertSlots.slotsToRetire(held: 160, covered: 100, slotBytes: 30) == 2)
        #expect(ElasticExpertSlots.slotsToRetire(held: 161, covered: 100, slotBytes: 30) == 3)
        #expect(ElasticExpertSlots.slotsToRetire(held: 500, covered: 100, slotBytes: 0) == 0)
    }

    /// Qwen 3.6's full-attention stores grow; its linear layers hold a fixed
    /// placeholder. Gemma 4's sliding-window layers keep fixed rings.
    @Test(arguments: [(ArchConfig.qwen36_35B_A3B, false), (ArchConfig.gemma4_26B_A4B, true)])
    func kvBytesHoldingMatchWhatReserveAllocates(config: ArchConfig, rings: Bool) throws {
        let ctx = try MetalContext()
        for tokens in [100, 20_000, 33_000] {
            let kv = try KVCacheManager(device: ctx.device, config: config,
                                        maxContext: 65_536, slots: 1,
                                        fp16RingEnabled: rings,
                                        slidingWindow: config.slidingWindow,
                                        maxPrefillChunkTokens: 4_096)
            let predicted = kv.allocatedBytes(holding: tokens)
            let before = kv.resizeCount
            try kv.reserve(tokens: tokens)
            #expect(kv.allocatedBytes == predicted, "\(tokens) tokens")
            #expect(tokens <= KVCacheManager.initialCapacityTokens || kv.resizeCount > before)
        }
    }

    @Test func kvWillGrowChecksLinearLayersOnly() throws {
        let ctx = try MetalContext()
        let kv = try KVCacheManager(device: ctx.device, config: .qwen36_35B_A3B,
                                    maxContext: 65_536, slots: 1,
                                    fp16RingEnabled: true,
                                    slidingWindow: ArchConfig.qwen36_35B_A3B.slidingWindow,
                                    maxPrefillChunkTokens: 4_096)
        #expect(!kv.willGrow(forTokens: 1))
        #expect(!kv.willGrow(forTokens: KVCacheManager.initialCapacityTokens))
        #expect(kv.willGrow(forTokens: KVCacheManager.initialCapacityTokens + 1))
        try kv.reserve(tokens: 65_536)
        #expect(!kv.willGrow(forTokens: 65_536))
        #expect(!kv.willGrow(forTokens: 100_000))
    }

    @Test func preRetireIsGrowOnlyAndSkipsDuplicateReconcile() {
        var state = ElasticExpertSlots(coveredTokens: 32_768, minimumSlots: 8, slotBytes: 100)
        // Grow: retires before allocation, leaves signature untouched.
        let planned = state.planPreRetire(predictedWanted: 3)
        #expect(planned == 3)
        #expect(state.signature == (-1, -1))
        state.recordPreRetire(wanted: 3, complete: true)
        #expect(state.needsReconcile)

        // Post-reserve actual matches prediction: no redundant apply or log.
        let matched = state.reconcile(signature: (10, 49_152), actualWanted: 3)
        #expect(!matched.shouldApply)
        #expect(!matched.changed)
        #expect(!state.needsReconcile)
        #expect(state.signature == (10, 49_152))

        // Shrink: pre-retire declines; post-reserve restores.
        #expect(state.planPreRetire(predictedWanted: 1) == nil)
        let shrunk = state.reconcile(signature: (20, 16_384), actualWanted: 1)
        #expect(shrunk.shouldApply)
        #expect(shrunk.changed)
    }

    @Test func nonZeroSlotExcludesPredictedIndexerGrowth() {
        let slot0 = ElasticExpertSlots.predictedSlotsToRetire(
            slot: 0,
            kvHeld: 500, kvCovered: 300,
            currentIndexerBytes: 100, predictedIndexerBytes: 250, indexerCovered: 100,
            slotBytes: 100)
        let slot1 = ElasticExpertSlots.predictedSlotsToRetire(
            slot: 1,
            kvHeld: 500, kvCovered: 300,
            currentIndexerBytes: 100, predictedIndexerBytes: 250, indexerCovered: 100,
            slotBytes: 100)
        // Slot 0 includes predicted indexer growth: (500 + 250) - (300 + 100) = 350 -> 4 slots.
        #expect(slot0 == 4)
        // Slot 1 keeps current indexer bytes only: (500 + 100) - (300 + 100) = 200 -> 2 slots.
        #expect(slot1 == 2)
    }

    @Test func failedColdRestoreReconcilesAndRestoresPreRetiredSlots() {
        var state = ElasticExpertSlots(coveredTokens: 32_768, minimumSlots: 8, slotBytes: 100)
        // Initial cold state: no resizes yet, indexer at initial 8,192 tokens.
        _ = state.reconcile(signature: (0, 8_192), actualWanted: 0)
        #expect(state.signature == (0, 8_192))
        #expect(state.retired == 0)
        #expect(!state.pending)

        // Pre-retire for a large cold snapshot leaves signature at (0, 8192).
        let pre = state.planPreRetire(predictedWanted: 5)
        #expect(pre == 5)
        state.recordPreRetire(wanted: 5, complete: true)
        #expect(state.signature == (0, 8_192))
        #expect(!state.pending)

        // Restore throws before resizing; catch calls reset() with the same (0, 8192) signature.
        let recovery = state.reconcile(signature: (0, 8_192), actualWanted: 0)
        #expect(recovery.shouldApply)
        #expect(recovery.changed)
    }
}
