import Foundation
import Testing
@testable import TinyTitan

/// An install's thinking levels come from the template it ships when that
/// template declares efforts: Qwen4 runs on the Flash-Next family but its
/// template accepts xhigh|high|low (default high) and raises on Flash-Next's
/// medium. Anything the reader cannot read keeps the family's list.
@Suite("Install-declared reasoning control")
struct InstallReasoningControlTests {
    /// The two lines of Qwen4-35B-A3B's chat_template.jinja the reader uses.
    static let qwen4Excerpt = """
    {%- set reasoning_effort = reasoning_effort | default(none) -%}
    {%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}
        {{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '.') -}}
    {%- endif -%}
    {%- if enable_thinking is none -%}
        {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
    {%- endif -%}
    """

    static let qwen4Control = ModelReasoningControl.thinkingWithEffortLevels(
        defaultEffort: .high, levels: [.low, .high, .xhigh])

    @Test func readsQwen4sEffortsInLadderOrder() {
        #expect(ModelReasoningControl.declared(byTemplate: Self.qwen4Excerpt) == Self.qwen4Control)
        #expect(Self.qwen4Control.supportedLevels == [.off, .low, .high, .xhigh])
        #expect(Self.qwen4Control.levelWhenOn == .high)
    }

    @Test func flashNextsTemplateKeepsTheFamilyList() throws {
        let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Tokenization/Fixtures/Qwen38ChatMLTokenizer/chat_template.jinja")
        let text = try String(contentsOf: url, encoding: .utf8)
        #expect(ModelReasoningControl.declared(byTemplate: text) == nil)
    }

    @Test func refusesNamesItDoesNotKnowOrADefaultOutsideTheList() {
        let unknown = Self.qwen4Excerpt.replacingOccurrences(of: "'xhigh', 'high'", with: "'max', 'high'")
        #expect(ModelReasoningControl.declared(byTemplate: unknown) == nil)
        let stray = Self.qwen4Excerpt.replacingOccurrences(of: "else 'high'", with: "else 'medium'")
        #expect(ModelReasoningControl.declared(byTemplate: stray) == nil)
        #expect(ModelReasoningControl.declared(byTemplate: "{{ messages }}") == nil)
    }

    @Test func anInstallsTemplateDecidesOnlyForAnEffortFamily() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("install-reasoning-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir.appendingPathComponent("tokenizer"),
                                                withIntermediateDirectories: true)
        // No template: the family's list.
        #expect(ModelFamily.qwen38flash.reasoningControl(forInstall: dir)
            == ModelFamily.qwen38flash.reasoningControl)
        try Self.qwen4Excerpt.write(to: dir.appendingPathComponent("tokenizer/chat_template.jinja"),
                                    atomically: true, encoding: .utf8)
        #expect(ModelFamily.qwen38flash.reasoningControl(forInstall: dir) == Self.qwen4Control)
        // A binary family stays binary whatever its template says.
        #expect(ModelFamily.qwen36.reasoningControl(forInstall: dir) == .binaryThinking)

        #expect(throws: ModelReasoningControlError.self) {
            try ModelFamily.qwen38flash.validateReasoning(thinkingMode: .on, effort: .medium,
                                                          install: dir)
        }
        try ModelFamily.qwen38flash.validateReasoning(thinkingMode: .on, effort: .high, install: dir)
        #expect(throws: ModelReasoningControlError.self) {
            try ModelFamily.qwen38flash.validateReasoning(thinkingMode: .on, effort: .high)
        }
    }
}
