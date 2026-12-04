import Foundation
import Testing
@testable import TinyTitan

/// The per-family reasoning contract: templates that define only the binary
/// thinking switch reject effort levels instead of faking them, and the
/// Qwen3.8-Flash-Next template's levels resolve with its xhigh default.
@Suite("Reasoning control")
struct ReasoningControlTests {
    @Test("Family capability mapping")
    func familyMapping() {
        #expect(ModelFamily.qwen36.reasoningControl == .binaryThinking)
        #expect(ModelFamily.qwen36MTP.reasoningControl == .binaryThinking)
        #expect(ModelFamily.qwen38flash.reasoningControl
            == .thinkingWithEffortLevels(defaultEffort: .xhigh,
                                         levels: [.low, .medium, .xhigh]))
        #expect(ModelFamily.inkling2.reasoningControl
            == .thinkingWithEffortLevels(defaultEffort: .high,
                                         levels: [.minimal, .low, .medium, .high, .xhigh]))
    }

    /// Inkling 2 renders its own five levels, and "on" is its template's
    /// default, high (0.9): it used to be offered only Qwen3.8's three, so
    /// no setting reached 0.9 and "on" was reported as extra high.
    @Test("Inkling 2 offers its own levels; on means high")
    func inklingLevels() throws {
        #expect(ModelFamily.inkling2.supportedReasoningLevels
            == [.off, .minimal, .low, .medium, .high, .xhigh])
        #expect(ModelFamily.inkling2.reasoningControl.levelWhenOn == .high)
        #expect(ModelFamily.inkling2.effectiveReasoningEffort(thinkingMode: .on, effort: nil) == .high)
        let high = try ModelFamily.inkling2.runtimeReasoning(for: .high)
        #expect(high.thinking == .on && high.effort == .high)
        try ModelFamily.inkling2.validateReasoning(thinkingMode: .on, effort: .minimal)
        #expect(throws: ReasoningLevelError.self) {
            _ = try ModelFamily.inkling2.runtimeReasoning(for: .max)
        }
    }

    /// The levels Inkling gained stay Inkling's: Qwen3.8's template defines
    /// only low, medium and xhigh.
    @Test("Qwen3.8 refuses the levels its template lacks")
    func qwen38RefusesNewLevels() {
        #expect(ModelFamily.qwen38flash.supportedReasoningLevels == [.off, .low, .medium, .xhigh])
        for effort in [ModelReasoningEffort.minimal, .high] {
            #expect(throws: ModelReasoningControlError.effortNotDefined(
                family: .qwen38flash, effort: effort, defined: [.low, .medium, .xhigh])) {
                try ModelFamily.qwen38flash.validateReasoning(thinkingMode: .on, effort: effort)
            }
        }
    }

    @Test("Nil effort always validates")
    func nilEffortPasses() throws {
        for family in [ModelFamily.qwen36, .qwen36MTP, .qwen38flash] {
            try family.validateReasoning(thinkingMode: .off, effort: nil)
            try family.validateReasoning(thinkingMode: .on, effort: nil)
        }
    }

    @Test("Binary families reject every effort level")
    func binaryFamiliesRejectEffort() {
        for effort in ModelReasoningEffort.allCases {
            #expect(throws: ModelReasoningControlError.effortUnsupported(
                family: .qwen36, effort: effort)) {
                try ModelFamily.qwen36.validateReasoning(
                    thinkingMode: .on, effort: effort)
            }
        }
    }

    @Test("Effort families require thinking on")
    func effortRequiresThinking() throws {
        #expect(throws: ModelReasoningControlError.effortRequiresThinkingOn(
            effort: .low)) {
            try ModelFamily.qwen38flash.validateReasoning(
                thinkingMode: .off, effort: .low)
        }
        try ModelFamily.qwen38flash.validateReasoning(
            thinkingMode: .on, effort: .low)
    }

    @Test("Effective effort resolves the template default")
    func effectiveEffort() {
        #expect(ModelFamily.qwen38flash.effectiveReasoningEffort(
            thinkingMode: .on, effort: nil) == .xhigh)
        #expect(ModelFamily.qwen38flash.effectiveReasoningEffort(
            thinkingMode: .on, effort: .medium) == .medium)
        #expect(ModelFamily.qwen38flash.effectiveReasoningEffort(
            thinkingMode: .off, effort: .low) == nil)
        #expect(ModelFamily.qwen36.effectiveReasoningEffort(
            thinkingMode: .on, effort: nil) == nil)
    }

    @Test("Environment resolution accepts only the template's levels")
    func environmentResolution() {
        #expect(ModelReasoningEffort.resolved(environment: [:]) == nil)
        #expect(ModelReasoningEffort.resolved(
            environment: ["TINYTITAN_REASONING_EFFORT": "XHigh"]) == .xhigh)
        // "high" is a level now (Inkling 2's default); whether a family
        // renders it is checked at load, not here.
        #expect(ModelReasoningEffort.resolved(
            environment: ["TINYTITAN_REASONING_EFFORT": "high"]) == .high)
        #expect(ModelReasoningEffort.resolved(
            environment: ["TINYTITAN_REASONING_EFFORT": "max"]) == nil)
    }

    // MARK: Thinking levels

    @Test("Each family offers exactly the levels its template renders")
    func supportedLevels() {
        #expect(ModelFamily.qwen36.supportedReasoningLevels == [.off, .on])
        #expect(ModelFamily.qwen36MTP.supportedReasoningLevels == [.off, .on])
        #expect(ModelFamily.qwen38flash.supportedReasoningLevels
            == [.off, .low, .medium, .xhigh])
        #expect(ModelFamily.qwen38flashMTP.supportedReasoningLevels
            == [.off, .low, .medium, .xhigh])
        #expect(CPUModelFamily.qwen35Dense.supportedReasoningLevels == [.off, .on])
    }

    @Test("Levels map to the thinking switch and effort")
    func runtimeMapping() throws {
        for family in [ModelFamily.qwen36, .qwen36MTP] {
            let off = try family.runtimeReasoning(for: .off)
            #expect(off.thinking == .off && off.effort == nil)
            let on = try family.runtimeReasoning(for: .on)
            #expect(on.thinking == .on && on.effort == nil)
        }
        let off38 = try ModelFamily.qwen38flash.runtimeReasoning(for: .off)
        #expect(off38.thinking == .off && off38.effort == nil)
        let expected: [(ReasoningLevel, ModelReasoningEffort)] =
            [(.low, .low), (.medium, .medium), (.xhigh, .xhigh)]
        for (level, effort) in expected {
            let settings = try ModelFamily.qwen38flash.runtimeReasoning(for: level)
            #expect(settings.thinking == .on && settings.effort == effort)
        }
        let cpuOff = try CPUModelFamily.qwen35Dense.runtimeReasoning(for: .off)
        #expect(cpuOff.thinking == .off && cpuOff.effort == nil)
        let cpuOn = try CPUModelFamily.qwen35Dense.runtimeReasoning(for: .on)
        #expect(cpuOn.thinking == .on && cpuOn.effort == nil)
    }

    @Test("Every supported level yields settings the family validates")
    func mappedSettingsValidate() throws {
        for family in [ModelFamily.qwen36, .qwen36MTP, .qwen38flash, .qwen38flashMTP] {
            for level in family.supportedReasoningLevels {
                let settings = try family.runtimeReasoning(for: level)
                try family.validateReasoning(thinkingMode: settings.thinking,
                                             effort: settings.effort)
            }
        }
    }

    @Test("A level the template does not render throws")
    func unsupportedLevelsThrow() {
        let binary: [ReasoningLevel] = [.off, .on]
        for level in ReasoningLevel.allCases where !binary.contains(level) {
            #expect(throws: ReasoningLevelError.unsupported(
                family: "qwen36", level: level, supported: binary)) {
                try ModelFamily.qwen36.runtimeReasoning(for: level)
            }
            #expect(throws: ReasoningLevelError.unsupported(
                family: "qwen3_5_dense", level: level, supported: binary)) {
                try CPUModelFamily.qwen35Dense.runtimeReasoning(for: level)
            }
        }
        let effort: [ReasoningLevel] = [.off, .low, .medium, .xhigh]
        for level in [ReasoningLevel.on, .minimal, .high, .max] {
            #expect(throws: ReasoningLevelError.unsupported(
                family: "qwen38flash", level: level, supported: effort)) {
                try ModelFamily.qwen38flash.runtimeReasoning(for: level)
            }
        }
    }

    @Test("Display names and wire form")
    func displayNames() throws {
        #expect(ReasoningLevel.allCases
            == [.off, .on, .minimal, .low, .medium, .high, .xhigh, .max])
        #expect(ReasoningLevel.xhigh.displayName == "extra high")
        for level in ReasoningLevel.allCases where level != .xhigh {
            #expect(level.displayName == level.rawValue)
        }
        let data = try JSONEncoder().encode([ReasoningLevel.xhigh])
        #expect(String(decoding: data, as: UTF8.self) == "[\"xhigh\"]")
        let error = ReasoningLevelError.unsupported(
            family: "qwen38flash", level: .high, supported: [.off, .xhigh])
        #expect(error.description.contains("off, extra high"))
    }

    /// `/v1/models` advertises images from this: a family left off the list
    /// is listed as text-only even with its vision pack loaded, and clients
    /// that read the listing hide image input.
    @Test("Families with a vision path accept images")
    func familiesWithVisionAcceptImages() {
        // Qwen4 runs on the Flash-Next family (`qwen38flash`).
        for family in [ModelFamily.qwen36, .qwen35Dense, .gemma4, .inkling2, .qwen38flash] {
            #expect(family.acceptsImages, "\(family.rawValue)")
        }
        for family in [ModelFamily.qwen38flashMTP, .lfm2moe] {
            #expect(!family.acceptsImages, "\(family.rawValue)")
        }
    }

    @Test("CPU family sampling defaults")
    func cpuSamplingDefaults() {
        let sampling = CPUModelFamily.qwen35Dense.samplingDefaults
        #expect(sampling.temperature == 0.6)
        #expect(sampling.topP == 0.95)
        #expect(sampling.topK == GenerationDefaults.topK)
    }
}
