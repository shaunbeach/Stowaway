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
}
