import Testing
@testable import TinyTitan

/// The HotRod budget used when none is given is measured per family and, for
/// Inkling 2, per build: the all-4-bit build keeps 0.25, the mixed build
/// (8-bit attention) and the NVFP4 build take 1.0 (recalibrated under
/// `4 * Δ(sigmoid + bias)`); Qwen4 (the hyper-connection Qwen3.8 build) takes
/// 0.03, Gemma 4 takes 0.04, and unmeasured families stay unbounded.
@Suite struct HotRodBudgetDefaultTests {
    @Test func inklingFollowsTheAttentionWidth() {
        #expect(RealForwardRunner.defaultHotRodBudget(for: .inkling2, attentionBits: 4) == 0.25)
        #expect(RealForwardRunner.defaultHotRodBudget(for: .inkling2, attentionBits: 8) == 1)
    }

    @Test func inklingNVFP4BuildTakesOne() {
        #expect(RealForwardRunner.defaultHotRodBudget(for: .inkling2, attentionBits: 8, nvfp4Experts: true) == 1.0)
    }

    @Test func inklingUsesCalibratedSigmoidBiasAndNoPrefetchGateByDefault() {
        #expect(HotRodTuning.sigmoidBiasMode(for: .inkling2) == .both)
        #expect(HotRodTuning.sigmoidBiasMode(for: .qwen38flash) == .off)
        #expect(HotRodTuning.prefetchGateThreshold(for: .inkling2) == nil)
        #expect(HotRodTuning.prefetchGateThreshold(for: .qwen38flash) == 0.15)
    }

    @Test func qwen4TakesThreePercent() {
        #expect(RealForwardRunner.defaultHotRodBudget(for: .qwen38flash, attentionBits: 8,
                                                      hyperConnections: true) == 0.03)
    }

    @Test func gemma4TakesFourPercent() {
        #expect(RealForwardRunner.defaultHotRodBudget(for: .gemma4, attentionBits: 8) == 0.04)
    }

    @Test func unmeasuredFamiliesStayUnbounded() {
        #expect(RealForwardRunner.defaultHotRodBudget(for: .qwen36, attentionBits: 8) == 1e30)
        // Qwen3.8 Flash itself (no hyper-connections) is not measured.
        #expect(RealForwardRunner.defaultHotRodBudget(for: .qwen38flash, attentionBits: 8) == 1e30)
    }
}
