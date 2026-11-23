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
}
