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

    @Test func onlyTheMeasuredModelsTakeNonUniformLayouts() {
        let ornith = ModelProfile.resolve(modelID: "ornith-1.5-35b-a3b-4bit", family: .qwen36,
                                          weightBits: 4, environment: [:])
        let qwen4 = ModelProfile.resolve(modelID: "qwen4-35b-a3b-ud-q4_k_m", family: .qwen38flash,
                                         weightBits: 4, environment: [:])
        let inkling = ModelProfile.resolve(modelID: "swift-inkling-2-mini", family: .inkling2,
                                           weightBits: 4, environment: [:])
        let qwen38 = ModelProfile.resolve(modelID: "qwen3.8-flash-next-4bit", family: .qwen38flash,
                                          weightBits: 4, environment: [:])
        #expect(ornith.slotLayout == .earlyHeavy)
        #expect(qwen4.slotLayout == .qwen4Sensitivity)
        #expect(inkling.slotLayout == .inkling2Sensitivity)
        #expect(qwen38.slotLayout == .uniform)
        let off = ModelProfile.resolve(modelID: "ornith-1.5-35b-a3b-4bit", family: .qwen36,
                                       weightBits: 4,
                                       environment: ["TINYTITAN_SLOT_LAYOUT": "uniform"])
        #expect(off.slotLayout == .uniform)
        let qwen4Off = ModelProfile.resolve(modelID: "qwen4-35b-a3b-ud-q4_k_m", family: .qwen38flash,
                                            weightBits: 4,
                                            environment: ["TINYTITAN_SLOT_LAYOUT": "uniform"])
        #expect(qwen4Off.slotLayout == .uniform)
        let inklingOff = ModelProfile.resolve(modelID: "swift-inkling-2-mini", family: .inkling2,
                                              weightBits: 4,
                                              environment: ["TINYTITAN_SLOT_LAYOUT": "uniform"])
        #expect(inklingOff.slotLayout == .uniform)
    }

    @Test func qwen4SensitivityMatchesS2BalancedAt96AndRespectsByteBudget() {
        // Exact page-aligned strides of Qwen4 35B-A3B UD-Q4_K_M (L0-7, L8-31, L32-39).
        let qwen4Strides = [Int](repeating: 1_835_008, count: 8)
            + [Int](repeating: 1_900_544, count: 24)
            + [Int](repeating: 2_310_144, count: 8)
        let counts96 = ExpertSlotLayout.qwen4Sensitivity.slotCounts(
            base: 96, layers: 40, maxPerLayer: 256, slotBytes: qwen4Strides)
        #expect(counts96 == ExpertSlotLayout.qwen4Sensitivity96)
        let used96 = zip(counts96, qwen4Strides).reduce(0) { $0 + $1.0 * $1.1 }
        let budget96 = 96 * qwen4Strides.reduce(0, +)
        #expect(used96 <= budget96)
        // Below 80 slots (e.g. 64-slot golden baseline), stays uniform.
        #expect(ExpertSlotLayout.qwen4Sensitivity.slotCounts(
            base: 64, layers: 40, maxPerLayer: 256, slotBytes: qwen4Strides)
            == [Int](repeating: 64, count: 40))
        // Other 96-slot-class bases (80, 88, 112) stay within the byte budget and granularity.
        for base in [80, 88, 112, 160] {
            let counts = ExpertSlotLayout.qwen4Sensitivity.slotCounts(
                base: base, layers: 40, maxPerLayer: 256, slotBytes: qwen4Strides)
            #expect(counts.count == 40)
            #expect(counts.allSatisfy { $0 % 8 == 0 && $0 >= 48 && $0 <= 256 })
            let used = zip(counts, qwen4Strides).reduce(0) { $0 + $1.0 * $1.1 }
            #expect(used <= base * qwen4Strides.reduce(0, +))
        }
        // Uniform strides (nil slotBytes) trim cleanly so slot count never exceeds base * layers.
        let uniformCounts = ExpertSlotLayout.qwen4Sensitivity.slotCounts(
            base: 96, layers: 40, maxPerLayer: 256)
        #expect(uniformCounts.reduce(0, +) <= 96 * 40)
    }

    @Test func inkling2SensitivityMatchesI3At48AndRespectsBudget() {
        let inklingStrides = [Int](repeating: 4_489_216, count: 24)
        let counts48 = ExpertSlotLayout.inkling2Sensitivity.slotCounts(
            base: 48, layers: 24, maxPerLayer: 128, slotBytes: inklingStrides)
        #expect(counts48 == ExpertSlotLayout.inkling2Sensitivity48)
        #expect(counts48.reduce(0, +) == 48 * 24)
        // Below 40 slots stays uniform so coda layers are not squeezed.
        #expect(ExpertSlotLayout.inkling2Sensitivity.slotCounts(
            base: 32, layers: 24, maxPerLayer: 128, slotBytes: inklingStrides)
            == [Int](repeating: 32, count: 24))
        for base in [40, 56, 64, 72, 80] {
            let counts = ExpertSlotLayout.inkling2Sensitivity.slotCounts(
                base: base, layers: 24, maxPerLayer: 128, slotBytes: inklingStrides)
            #expect(counts.count == 24)
            #expect(counts.allSatisfy { $0 % 8 == 0 && $0 >= 24 && $0 <= 128 })
            #expect(counts.reduce(0, +) <= base * 24)
        }
    }
}
