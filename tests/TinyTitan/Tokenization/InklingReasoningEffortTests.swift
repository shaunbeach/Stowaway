import Foundation
import Testing
@testable import TinyTitan

/// Inkling 2's template has no thinking switch: it always writes a
/// `Thinking effort level:` message and defaults it to 0.9 when no
/// `reasoning_effort` is passed. Its lowest level (0) still reasons, so
/// thinking off loads its lowest named level, minimal (0.1), instead.
@Suite("Inkling reasoning effort")
struct InklingReasoningEffortTests {
    @Test("Thinking off becomes minimal for Inkling only")
    func thinkingOffBecomesMinimal() {
        let inklingOff = GFTokenizer.effectiveReasoning(
            thinkingMode: .off, reasoningEffort: nil, dialect: .inkling)
        #expect(inklingOff.thinkingMode == .on)
        #expect(inklingOff.effort == .minimal)

        // An effort sent alongside off is inert, as everywhere else.
        let inklingOffHigh = GFTokenizer.effectiveReasoning(
            thinkingMode: .off, reasoningEffort: .high, dialect: .inkling)
        #expect(inklingOffHigh.effort == .minimal)

        let inklingOnMedium = GFTokenizer.effectiveReasoning(
            thinkingMode: .on, reasoningEffort: .medium, dialect: .inkling)
        #expect(inklingOnMedium.thinkingMode == .on)
        #expect(inklingOnMedium.effort == .medium)

        let inklingOnDefault = GFTokenizer.effectiveReasoning(
            thinkingMode: .on, reasoningEffort: nil, dialect: .inkling)
        #expect(inklingOnDefault.effort == nil)

        // Every other dialect turns off as asked.
        for dialect: GFTokenizer.ChatDialect in [.chatml, .gemma, .lfm, .flint, .maxwell] {
            let off = GFTokenizer.effectiveReasoning(
                thinkingMode: .off, reasoningEffort: nil, dialect: dialect)
            #expect(off.thinkingMode == .off)
            #expect(off.effort == nil)
            #expect(GFTokenizer.honoursThinkingOff(dialect))
        }
        #expect(!GFTokenizer.honoursThinkingOff(.inkling))
    }

    @Test("The template context names an effort only when one is active")
    func contextNamesActiveEffort() {
        let onDefault = GFTokenizer.templateContext(
            thinkingEnabled: true, reasoningEffort: nil, dialect: .inkling)
        #expect(onDefault["reasoning_effort"] == nil)
        let onMinimal = GFTokenizer.templateContext(
            thinkingEnabled: true, reasoningEffort: .minimal, dialect: .inkling)
        #expect(onMinimal["reasoning_effort"] as? String == "minimal")
        let chatmlOff = GFTokenizer.templateContext(
            thinkingEnabled: false, reasoningEffort: nil, dialect: .chatml)
        #expect(chatmlOff["reasoning_effort"] == nil)
    }

    @Test("The installed Inkling template renders minimal with thinking off")
    func installedTemplateRendersMinimalForOff() async throws {
        let dir = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".tinytitan/models/inkling-2-mini_4Bit")
        guard FileManager.default.fileExists(atPath: dir.appendingPathComponent("tokenizer").path) else {
            return
        }
        let user: [GFTokenizer.Message] = [.init(role: .user, content: "Hello there")]

        let off = try await GFTokenizer.load(forModelDirectory: dir, thinkingMode: .off)
        #expect(off.thinkingMode == .on)
        #expect(off.reasoningEffort == .minimal)
        let offText = off.decode(try off.encodeChat(user), skipSpecialTokens: false)
        #expect(offText.hasPrefix(
            "<|message_system|><|content_text|>Thinking effort level: 0.1<|end_message|>"))
        // Exactly what an explicit minimal renders.
        let minimal = try await GFTokenizer.load(forModelDirectory: dir, thinkingMode: .on,
                                                 reasoningEffort: .minimal)
        #expect(offText == minimal.decode(try minimal.encodeChat(user), skipSpecialTokens: false))

        let medium = try await GFTokenizer.load(forModelDirectory: dir, thinkingMode: .on,
                                                reasoningEffort: .medium)
        let mediumText = medium.decode(try medium.encodeChat(user), skipSpecialTokens: false)
        #expect(mediumText.hasPrefix(
            "<|message_system|><|content_text|>Thinking effort level: 0.7<|end_message|>"))
    }

    /// Every level Stowaway offers Inkling renders the number its template
    /// maps it to, and plain "on" renders the template default, 0.9 (high).
    @Test("The installed Inkling template renders every offered level")
    func installedTemplateRendersEveryLevel() async throws {
        let dir = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".tinytitan/models/inkling-2-mini_4Bit")
        guard FileManager.default.fileExists(atPath: dir.appendingPathComponent("tokenizer").path) else {
            return
        }
        let user: [GFTokenizer.Message] = [.init(role: .user, content: "Hello there")]
        let expected: [ReasoningLevel: String] = [
            .off: "0.1", .minimal: "0.1", .low: "0.2", .medium: "0.7", .high: "0.9", .xhigh: "0.99",
        ]
        #expect(Set(expected.keys) == Set(ModelFamily.inkling2.supportedReasoningLevels))
        for level in ModelFamily.inkling2.supportedReasoningLevels {
            let runtime = try ModelFamily.inkling2.runtimeReasoning(for: level)
            let tokenizer = try await GFTokenizer.load(forModelDirectory: dir,
                                                       thinkingMode: runtime.thinking,
                                                       reasoningEffort: runtime.effort)
            let text = tokenizer.decode(try tokenizer.encodeChat(user), skipSpecialTokens: false)
            let value = expected[level] ?? "?"
            #expect(text.hasPrefix(
                "<|message_system|><|content_text|>Thinking effort level: \(value)<|end_message|>"),
                "\(level.rawValue) should render effort \(value)")
        }
        let on = try await GFTokenizer.load(forModelDirectory: dir, thinkingMode: .on)
        let onText = on.decode(try on.encodeChat(user), skipSpecialTokens: false)
        #expect(onText.hasPrefix(
            "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"))
    }
}
