import Testing
@testable import TinyTitan

/// HotRod's stand-in rule (`HotRodPlan`).
@Suite struct HotRodPlanTests {
    // Logits by expert id; weights by rank.
    private static let logits: [Int: Float] = [0: 5, 1: 4, 2: 3.5, 3: 1, 10: 3.75, 11: 3.0, 12: 0.5]
    private static func logit(_ e: Int) -> Float { logits[e] ?? -10 }

    @Test func rankZeroIsNeverReplaced() {
        let r = HotRodPlan.applyStandIns(experts: [0, 1], weight: { _ in 0.01 }, logit: Self.logit,
                                         available: [10], minRank: 1, budget: 100)
        #expect(r.experts == [0, 10])
        #expect(r.substitutions == 1)
    }

    @Test func budgetBoundaryIsInclusiveAndStandInsAreNotReused() {
        // Rank 1: expert 1 (logit 4) vs best available 10 (3.75): gap 0.25, weight 1 -> 0.25 <= 0.25 (exact in Float).
        // Rank 2: expert 2 (3.5) vs next best 11 (3.0): gap 0.5 x 1 > 0.25 -> kept, must be read.
        let r = HotRodPlan.applyStandIns(experts: [0, 1, 2], weight: { _ in 1 }, logit: Self.logit,
                                         available: [10, 11], minRank: 1, budget: 0.25)
        #expect(r.experts == [0, 10, 2])
        #expect(r.substitutions == 1)
    }

    @Test func availablePicksStayAndReserveTheirSlot() {
        // Expert 10 is picked and available, so it cannot also stand in for expert 1.
        let r = HotRodPlan.applyStandIns(experts: [0, 10, 1], weight: { _ in 1 }, logit: Self.logit,
                                         available: [10, 12], minRank: 1, budget: 10)
        #expect(r.experts == [0, 10, 12])
    }

    @Test func emptyCacheChangesNothing() {
        let r = HotRodPlan.applyStandIns(experts: [0, 1, 2], weight: { _ in 0 }, logit: Self.logit,
                                         available: [], minRank: 1, budget: 100)
        #expect(r.experts == [0, 1, 2] && r.substitutions == 0)
    }

    @Test func availablePicksAreNeverReplaced() {
        let r = HotRodPlan.applyStandIns(experts: [10, 11], weight: { _ in 1 }, logit: Self.logit,
                                         available: [10, 11, 12], minRank: 0, budget: 100)
        #expect(r.experts == [10, 11] && r.substitutions == 0)
    }

    @Test func denseMaskOverloadMatchesSetOverload() {
        let available: Set<Int> = [10, 11]
        var mask = [Bool](repeating: false, count: 16)
        for e in available { mask[e] = true }
        let setRes = HotRodPlan.applyStandIns(experts: [0, 1, 2], weight: { _ in 1 },
                                              logit: Self.logit, available: available,
                                              minRank: 1, budget: 0.25)
        let maskRes = HotRodPlan.applyStandIns(experts: [0, 1, 2], weight: { _ in 1 },
                                               logit: Self.logit, isAvailable: { mask[$0] },
                                               expertCount: mask.count, minRank: 1, budget: 0.25)
        #expect(maskRes.experts == setRes.experts)
        #expect(maskRes.substitutions == setRes.substitutions)
    }

    @Test func sigmoidBiasRanksBySelectionKeyAndCompressesTailGap() {
        // Expert 1 (missing): logit = 6.0, bias = 0.0 -> sigmoid ≈ 0.9975, key ≈ 0.9975.
        // Expert 10 (resident): logit = 3.0, bias = -0.60 -> sigmoid ≈ 0.9526, key ≈ 0.3526.
        // Expert 11 (resident): logit = 2.0, bias = +0.05 -> sigmoid ≈ 0.8808, key ≈ 0.9308.
        // Raw logit would wrongly pick 10 (logit 3 > 2) and see a huge gap of 3.0.
        // Sigmoid + bias picks 11 (key 0.9308 > 0.3526) with 4 * Δkey ≈ 0.267 <= 0.30.
        let logits: [Int: Float] = [0: 7.0, 1: 6.0, 10: 3.0, 11: 2.0]
        let biases: [Int: Float] = [0: 0.0, 1: 0.0, 10: -0.60, 11: 0.05]
        let r = HotRodPlan.applyStandIns(
            experts: [0, 1],
            weight: { _ in 1.0 },
            logit: { logits[$0] ?? -10 },
            available: [10, 11],
            minRank: 1,
            budget: 0.30,
            selectionBias: { biases[$0] ?? 0 })
        #expect(r.experts == [0, 11])
        #expect(r.substitutions == 1)
    }

    @Test func sigmoidBiasRankOnlyUsesBiasToPickCandidateAndRawLogitToGateBudget() {
        // Expert 1 (missing): logit = 6.0, bias = 0.0 -> key ≈ 0.9975.
        // Expert 10 (resident, suppressed hub): logit = 5.0, bias = -0.70 -> key ≈ 0.2933.
        // Expert 11 (resident, true runner-up): logit = 2.0, bias = +0.05 -> key ≈ 0.9308.
        // Rank-only picks 11 (highest selection key), then checks raw logit gap 6.0 - 2.0 = 4.0:
        // rejects at budget 2.0 (avoiding the <= 4 sigmoid ceiling), accepts at budget 4.5.
        let logits: [Int: Float] = [0: 7.0, 1: 6.0, 10: 5.0, 11: 2.0]
        let biases: [Int: Float] = [0: 0.0, 1: 0.0, 10: -0.70, 11: 0.05]
        var mask = [Bool](repeating: false, count: 16)
        mask[0] = true; mask[10] = true; mask[11] = true
        let rejected = HotRodPlan.applyStandInsKnapsack(
            experts: [0, 1], weight: { _ in 1.0 }, logit: { logits[$0] ?? -10 },
            isAvailable: { mask[$0] }, expertCount: 16, minRank: 1, budget: 2.0,
            selectionBias: { biases[$0] ?? 0 }, costUsesSelectionBias: false)
        #expect(rejected.experts == [0, 1] && rejected.substitutions == 0)
        let accepted = HotRodPlan.applyStandInsKnapsack(
            experts: [0, 1], weight: { _ in 1.0 }, logit: { logits[$0] ?? -10 },
            isAvailable: { mask[$0] }, expertCount: 16, minRank: 1, budget: 4.5,
            selectionBias: { biases[$0] ?? 0 }, costUsesSelectionBias: false)
        #expect(accepted.experts == [0, 11] && accepted.substitutions == 1)
    }

    @Test func prefetchLayerGateThrottlesBlindLayersAndRecoversOnProbes() {
        let gate = PrefetchLayerGate(numLayers: 4, threshold: 0.20, alpha: 0.25, probeInterval: 4)
        // Drive layer 1's adoption EMA below 0.20 with consecutive misses.
        for _ in 0..<8 { gate.recordOutcome(layer: 1, adopted: 0, wrong: 1) }
        #expect(gate.adoptionEMA(for: 1) < 0.20)
        // Layer 1 should skip 3 times, then probe on the 4th call.
        #expect(gate.shouldPrefetch(layer: 1) == false)
        #expect(gate.shouldPrefetch(layer: 1) == false)
        #expect(gate.shouldPrefetch(layer: 1) == false)
        #expect(gate.shouldPrefetch(layer: 1) == true)
        #expect(gate.gatedSkips == 3)
        // Unrelated layer 2 stays open.
        #expect(gate.shouldPrefetch(layer: 2) == true)
        // Successful probe adoptions recover layer 1 above threshold.
        for _ in 0..<4 { gate.recordOutcome(layer: 1, adopted: 1, wrong: 0) }
        #expect(gate.adoptionEMA(for: 1) >= 0.20)
        #expect(gate.shouldPrefetch(layer: 1) == true)
    }

    @Test func knapsackZeroMissCliffClearsBorderlineRankTwoMiss() {
        // Ranks 0 & 1 (experts 0, 11) hit; rank 2 (expert 2, logit 4.0) misses with best resident 10 (3.5).
        // Regret = 0.1 * 0.5 = 0.05 > budget (0.04), but <= 1.35 * 0.04 (0.054) -> clears m=1->0.
        let logits: [Int: Float] = [0: 5.0, 11: 4.5, 2: 4.0, 10: 3.5]
        var mask = [Bool](repeating: false, count: 16)
        mask[0] = true; mask[11] = true; mask[10] = true
        let r = HotRodPlan.applyStandInsKnapsack(
            experts: [0, 11, 2], weight: { _ in 0.1 }, logit: { logits[$0] ?? -10 },
            isAvailable: { mask[$0] }, expertCount: 16, minRank: 1, budget: 0.04)
        #expect(r.experts == [0, 11, 10])
        #expect(r.substitutions == 1)
        #expect(r.keptMissExperts.isEmpty)
    }

    @Test func knapsackZeroMissCliffNeverLoosensRankOne() {
        // Rank 0 (expert 0) hits; rank 1 (expert 1) has regret = 0.1 * 0.5 = 0.05 (> 0.04, <= 0.054).
        // Rank 1 is clamped to 1.0 * budget even on a zero-miss cliff, so it must NOT substitute.
        let logits: [Int: Float] = [0: 5.0, 1: 4.0, 10: 3.5]
        var mask = [Bool](repeating: false, count: 16)
        mask[0] = true; mask[10] = true
        let r = HotRodPlan.applyStandInsKnapsack(
            experts: [0, 1], weight: { _ in 0.1 }, logit: { logits[$0] ?? -10 },
            isAvailable: { mask[$0] }, expertCount: 16, minRank: 1, budget: 0.04)
        #expect(r.experts == [0, 1])
        #expect(r.substitutions == 0)
        #expect(r.keptMissExperts == [1])
    }

    @Test func knapsackSunkCostTightensWhenRank0Misses() {
        // Rank 0 (expert 0) misses -> m >= 1 inevitable, so sunk threshold = 0.5 * 0.04 = 0.02.
        // Rank 1 (expert 1): regret = 0.1 * 0.3 = 0.03 (> 0.02 -> kept & piggybacked).
        // Rank 2 (expert 2): regret = 0.1 * 0.1 = 0.01 (<= 0.02 -> substituted with 10).
        let logits: [Int: Float] = [0: 6.0, 1: 4.0, 2: 3.8, 10: 3.7, 11: 3.0]
        var mask = [Bool](repeating: false, count: 16)
        mask[10] = true; mask[11] = true
        let r = HotRodPlan.applyStandInsKnapsack(
            experts: [0, 1, 2], weight: { _ in 0.1 }, logit: { logits[$0] ?? -10 },
            isAvailable: { mask[$0] }, expertCount: 16, minRank: 1, budget: 0.04)
        #expect(r.experts == [0, 1, 10])
        #expect(r.substitutions == 1)
        #expect(r.keptMissExperts == [0, 1])
    }

    @Test func regretPromoteBreaksStarvationAndPiggybacksWhenMissPresent() {
        // Expert 1 has accumulated ghostRegret = 0.15 (>= 4*0.04 - 0.02 = 0.14) -> hard-promoted!
        let logits: [Int: Float] = [0: 5.0, 1: 4.0, 2: 3.9, 10: 3.8, 11: 3.7]
        var mask = [Bool](repeating: false, count: 16)
        mask[0] = true; mask[10] = true; mask[11] = true
        var ghost = [Float](repeating: 0, count: 16)
        ghost[1] = 0.15
        ghost[2] = 0.06  // >= 1.5*0.04 - 0.01 = 0.05 -> piggybacks once expert 1 triggers m >= 1!
        let r = HotRodPlan.applyStandInsKnapsack(
            experts: [0, 1, 2], weight: { _ in 0.1 }, logit: { logits[$0] ?? -10 },
            isAvailable: { mask[$0] }, expertCount: 16, minRank: 1, budget: 0.04,
            ghostRegret: ghost)
        #expect(r.experts == [0, 1, 2])
        #expect(r.substitutions == 0)
        #expect(r.keptMissExperts == [1, 2])
    }

    @Test func zeroBudgetAllowsExactZeroGapTieWithRegretPromoteEnabled() {
        // Expert 1 (missing) ties expert 10 (resident) at logit 4.0 -> gap = 0, regret = 0.
        // With budget == 0 and regretPromote enabled, hardTh/piggyTh must not block r == 0 ties.
        let logits: [Int: Float] = [0: 5.0, 1: 4.0, 10: 4.0]
        var mask = [Bool](repeating: false, count: 16)
        mask[0] = true; mask[10] = true
        let r = HotRodPlan.applyStandInsKnapsack(
            experts: [0, 1], weight: { _ in 0.1 }, logit: { logits[$0] ?? -10 },
            isAvailable: { mask[$0] }, expertCount: 16, minRank: 1, budget: 0.0,
            ghostRegret: [Float](repeating: 0, count: 16))
        #expect(r.experts == [0, 10])
        #expect(r.substitutions == 1)
        #expect(r.keptMissExperts.isEmpty)
    }
}
