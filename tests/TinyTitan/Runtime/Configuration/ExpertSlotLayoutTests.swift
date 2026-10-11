import Testing
@testable import TinyTitan

/// The per-layer slot layout moves slots between layers and never adds any:
/// the cache's memory is what the RAM budget allowed, whatever the layout.
@Suite struct ExpertSlotLayoutTests {
    @Test func uniformGivesEveryLayerTheBase() {
        #expect(ExpertSlotLayout.uniform.slotCounts(base: 96, layers: 40)
                == [Int](repeating: 96, count: 40))
    }

    @Test(arguments: [48, 64, 96, 112, 128, 160, 192, 256])
    func earlyHeavyKeepsTheTotalAndTheGranularity(base: Int) {
        let counts = ExpertSlotLayout.earlyHeavy.slotCounts(base: base, layers: 40,
                                                             maxPerLayer: 256)
        #expect(counts.count == 40)
        #expect(counts.reduce(0, +) <= base * 40)
        #expect(counts.allSatisfy { $0 % 8 == 0 && $0 >= 32 && $0 <= 256 })
        if base < 256 {
            #expect(counts.reduce(0, +) > base * 40 - 8, "budget left unassigned")
            // The start and the end of the stack gain; the middle gives.
            #expect(counts[0] > base && counts[39] > base && counts[20] < base)
        } else {
            #expect(counts == [Int](repeating: 256, count: 40))
        }
    }

    /// The layout measured on Ornith 1.5 4-bit at `--ram 9` (96 slots).
    @Test func earlyHeavyAtNinetySixSlots() {
        let counts = ExpertSlotLayout.earlyHeavy.slotCounts(base: 96, layers: 40,
                                                             maxPerLayer: 256)
        #expect(Array(counts[0..<3]) == [192, 192, 192])
        #expect(Array(counts[3..<6]) == [128, 128, 128])
        #expect(counts[39] == 128)
        let middle = Set(counts[6..<39])
        #expect(middle.count <= 2 && middle.max()! - middle.min()! <= 8)
        #expect(counts.reduce(0, +) == 96 * 40)
    }

    @Test func smallBudgetsStayUniform() {
        #expect(ExpertSlotLayout.earlyHeavy.slotCounts(base: 32, layers: 40)
                == [Int](repeating: 32, count: 40))
    }

    @Test func onlyTheMeasuredFamilyTakesTheLayout() {
        let ornith = ModelProfile.resolve(modelID: "ornith-1.5-35b-a3b-4bit", family: .qwen36,
                                          weightBits: 4, environment: [:])
        let qwen38 = ModelProfile.resolve(modelID: "qwen3.8-flash-next-4bit", family: .qwen38flash,
                                          weightBits: 4, environment: [:])
        #expect(ornith.slotLayout == .earlyHeavy)
        #expect(qwen38.slotLayout == .uniform)
        let off = ModelProfile.resolve(modelID: "ornith-1.5-35b-a3b-4bit", family: .qwen36,
                                       weightBits: 4,
                                       environment: ["TINYTITAN_SLOT_LAYOUT": "uniform"])
        #expect(off.slotLayout == .uniform)
    }
}
