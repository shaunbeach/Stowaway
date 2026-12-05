import Testing
@testable import TinyTitan

/// The HotRod budget used when none is given is measured per family and, for
/// Inkling 2, per build: the all-4-bit build keeps 0.25, the mixed build
/// (8-bit attention) takes 1, the NVFP4 build 2; Qwen4 (the
/// hyper-connection Qwen3.8 build) takes 0.05, and unmeasured families stay
/// unbounded.
@Suite struct HotRodBudgetDefaultTests {
    @Test func inklingFollowsTheAttentionWidth() {
        #expect(RealForwardRunner.defaultHotRodBudget(for: .inkling2, attentionBits: 4) == 0.25)
        #expect(RealForwardRunner.defaultHotRodBudget(for: .inkling2, attentionBits: 8) == 1)
    }

    @Test func inklingNVFP4BuildTakesTwo() {
        #expect(RealForwardRunner.defaultHotRodBudget(for: .inkling2, attentionBits: 8, nvfp4Experts: true) == 2)
    }

    @Test func qwen4TakesFivePercent() {
        #expect(RealForwardRunner.defaultHotRodBudget(for: .qwen38flash, attentionBits: 8,
                                                      hyperConnections: true) == 0.05)
    }

    @Test func unmeasuredFamiliesStayUnbounded() {
        #expect(RealForwardRunner.defaultHotRodBudget(for: .qwen36, attentionBits: 8) == 1e30)
        // Qwen3.8 Flash itself (no hyper-connections) is not measured.
        #expect(RealForwardRunner.defaultHotRodBudget(for: .qwen38flash, attentionBits: 8) == 1e30)
    }
}
