import Foundation
import Testing
@testable import TinyTitan

/// Inkling 2's template has no thinking switch: it always writes a
/// `Thinking effort level:` message and defaults it to 0.9 when no
/// `reasoning_effort` is passed. Thinking off must render level 0.
@Suite("Inkling reasoning effort")
struct InklingReasoningEffortTests {
    @Test("Thinking off passes effort none to the Inkling template only")
    func contextForThinkingOff() {
        let inklingOff = GFTokenizer.templateContext(
            thinkingEnabled: false, reasoningEffort: nil, dialect: .inkling)
        #expect(inklingOff["reasoning_effort"] as? String == "none")

        let inklingOnDefault = GFTokenizer.templateContext(
            thinkingEnabled: true, reasoningEffort: nil, dialect: .inkling)
        #expect(inklingOnDefault["reasoning_effort"] == nil)

        let inklingOnMedium = GFTokenizer.templateContext(
            thinkingEnabled: true, reasoningEffort: .medium, dialect: .inkling)
        #expect(inklingOnMedium["reasoning_effort"] as? String == "medium")

        // Every other dialect keeps the template's own default.
        let chatmlOff = GFTokenizer.templateContext(
            thinkingEnabled: false, reasoningEffort: nil, dialect: .chatml)
        #expect(chatmlOff["reasoning_effort"] == nil)
    }

    @Test("The installed Inkling template renders level 0 with thinking off")
    func installedTemplateRendersLevelZero() async throws {
        let dir = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".tinytitan/models/inkling-2-mini_4Bit")
        guard FileManager.default.fileExists(atPath: dir.appendingPathComponent("tokenizer").path) else {
            return
        }
        let user: [GFTokenizer.Message] = [.init(role: .user, content: "Hello there")]

        let off = try await GFTokenizer.load(forModelDirectory: dir, thinkingMode: .off)
        let offText = off.decode(try off.encodeChat(user), skipSpecialTokens: false)
        #expect(offText.hasPrefix(
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"))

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
            .off: "0", .minimal: "0.1", .low: "0.2", .medium: "0.7", .high: "0.9", .xhigh: "0.99",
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
