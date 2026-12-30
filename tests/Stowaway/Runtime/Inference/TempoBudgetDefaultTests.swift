import Testing
@testable import Stowaway

/// The HotRod budget used when none is given is measured per family and, for
/// Inkling 2, per build: the all-4-bit build keeps 0.25, the mixed build
/// (8-bit attention) and the NVFP4 build take 1.0 (recalibrated under
/// `4 * Δ(sigmoid + bias)`); Qwen4 (the hyper-connection Qwen3.8 build) takes
/// 0.02, Gemma 4 takes 0.04, and unmeasured families stay unbounded.
@Suite struct TempoBudgetDefaultTests {
    @Test func inklingFollowsTheAttentionWidth() {
        #expect(RealForwardRunner.defaultTempoBudget(for: .inkling2, attentionBits: 4) == 0.25)
        #expect(RealForwardRunner.defaultTempoBudget(for: .inkling2, attentionBits: 8) == 1)
    }

    @Test func inklingNVFP4BuildTakesOne() {
        #expect(RealForwardRunner.defaultTempoBudget(for: .inkling2, attentionBits: 8, nvfp4Experts: true) == 1.0)
    }

    @Test func inklingUsesCalibratedSigmoidBiasAndNoPrefetchGateByDefault() {
        #expect(TempoTuning.sigmoidBiasMode(for: .inkling2) == .both)
        #expect(TempoTuning.sigmoidBiasMode(for: .qwen38flash) == .off)
        #expect(TempoTuning.prefetchGateThreshold(for: .inkling2) == nil)
        #expect(TempoTuning.prefetchGateThreshold(for: .qwen38flash) == 0.15)
    }

    @Test func qwen4TakesTwoPercent() {
        #expect(RealForwardRunner.defaultTempoBudget(for: .qwen38flash, attentionBits: 8,
                                                      hyperConnections: true) == 0.02)
    }

    @Test func gemma4TakesFourPercent() {
        #expect(RealForwardRunner.defaultTempoBudget(for: .gemma4, attentionBits: 8) == 0.04)
    }

    @Test func unmeasuredFamiliesStayUnbounded() {
        #expect(RealForwardRunner.defaultTempoBudget(for: .qwen36, attentionBits: 8) == 1e30)
        // Qwen3.8 Flash itself (no hyper-connections) is not measured.
        #expect(RealForwardRunner.defaultTempoBudget(for: .qwen38flash, attentionBits: 8) == 1e30)
    }
}
