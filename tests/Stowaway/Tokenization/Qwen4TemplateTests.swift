import Foundation
import Testing
import Tokenizers
@testable import Stowaway

/// Qwen4-35B-A3B's chat template (a byte copy, md5 1f1e9ecb..., beside the
/// synthetic ChatML vocab in Fixtures/Qwen4ChatMLTokenizer). It names a loop
/// variable `call`, which swift-jinja's lexer reserves, and it writes ChatML
/// the manual renderer does not: a system line on every chat, compact
/// `<think>`, a separate block for the client's own system message, and a
/// `tool` turn for results. Every chat renders through the template, on both
/// the template and the "manual" entry points.
@Suite("Qwen4 chat template")
struct Qwen4TemplateTests {
    private typealias Message = GFTokenizer.Message

    static func folder() throws -> URL {
        try #require(Bundle.module.url(forResource: "Qwen4ChatMLTokenizer", withExtension: nil,
                                       subdirectory: "Fixtures"))
    }

    static func load(_ thinking: ModelThinkingMode, _ effort: ModelReasoningEffort? = nil)
        async throws -> GFTokenizer {
        try await GFTokenizer.load(from: folder(), thinkingMode: thinking, reasoningEffort: effort)
    }

    @Test func everyLevelRendersItsOwnSystemLineOnBothPaths() async throws {
        let expected: [(ModelThinkingMode, ModelReasoningEffort?, String)] = [
            (.off, nil, "off.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>"),
            (.on, nil, "high.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>"),
            (.on, .low, "low.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>"),
            (.on, .high, "high.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>"),
            (.on, .xhigh, "xhigh.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>"),
        ]
        for (thinking, effort, tail) in expected {
            let tok = try await Self.load(thinking, effort)
            #expect(tok.rendersChatThroughTemplate)
            let messages = [Message(role: .user, content: "Hi")]
            let manual = try tok.applyChatTemplate(messages)
            #expect(manual == "<|im_start|>system\nReasoning effort is set to " + tail)
            let chat = tok.tokenizer.decode(tokens: try tok.encodeChat(messages).map(Int.init),
                                            skipSpecialTokens: false)
            let tools = tok.tokenizer.decode(tokens: try tok.encodeToolChat(messages: messages, tools: [])
                .map(Int.init), skipSpecialTokens: false)
            #expect(chat == manual && tools == manual)
        }
    }

    @Test func aToolRoundTripRendersAsTheTemplateWritesIt() async throws {
        let tok = try await Self.load(.off)
        let call = GFTokenizer.HistoricalToolCall(
            id: "call_1", name: "get_weather",
            arguments: .object(["city": .string("Paris")]))
        let messages = [
            Message(role: .system, content: "Be brief."),
            Message(role: .user, content: "Weather in Paris?"),
            Message(role: .assistant, content: "", toolCalls: [call]),
            Message(role: .tool, content: "18 C, clear", toolCallID: "call_1", name: "get_weather"),
        ]
        let weather = GFTokenizer.FunctionDefinition(
            name: "get_weather", description: "Current weather",
            parameters: .object(["type": .string("object")]))
        let text = tok.tokenizer.decode(
            tokens: try tok.encodeToolChat(messages: messages, tools: [weather]).map(Int.init),
            skipSpecialTokens: false)
        #expect(text.hasPrefix("<|im_start|>system\nReasoning effort is set to off.\n\n# Tools\n"))
        #expect(text.contains("<|im_end|>\n<|im_start|>system\nBe brief.<|im_end|>\n"))
        #expect(text.contains("<|im_start|>assistant\n<think></think><tool_call>\n<function=get_weather>\n"
            + "<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call><|im_end|>\n"))
        #expect(text.hasSuffix("<|im_start|>tool\n18 C, clear\n<|im_end|>\n<|im_start|>assistant\n<think></think>"))
    }

    @Test func callIsRenamedOnlyWhereItIsAName() {
        let template = """
        {{- 'You may call one or more functions' -}}
        {%- for call in message.get('tool_calls') or [] -%}{%- if call is mapping and call.get('id') -%}{{ call.id }}{%- endif -%}{%- endfor -%}
        {%- if x == 'call' or tool_call.call -%}{%- endif -%}
        """
        let renamed = GFTokenizer.renamingCallVariable(template)
        #expect(renamed.contains("{%- for stowaway_call in message.get('tool_calls') or [] -%}"))
        #expect(renamed.contains("{%- if stowaway_call is mapping and stowaway_call.get('id') -%}"))
        // Expression tags, strings and attributes keep their text.
        #expect(renamed.contains("{{ call.id }}"))
        #expect(renamed.contains("'You may call one or more functions'"))
        #expect(renamed.contains("x == 'call' or tool_call.call"))
        // A template with a call block of its own means the keyword.
        let block = "{% call render() %}x{% endcall %}{% for call in xs %}{% endfor %}"
        #expect(GFTokenizer.renamingCallVariable(block) == block)
    }

    @Test(arguments: ["ChatMLTokenizer", "AgentWorldChatMLTokenizer", "OrnithChatMLTokenizer",
                      "Qwen38ChatMLTokenizer", "Qwen35ChatMLTokenizer"])
    func theOtherChatMLTemplatesKeepTheManualRenderer(_ fixture: String) async throws {
        let folder = try #require(Bundle.module.url(forResource: fixture, withExtension: nil,
                                                    subdirectory: "Fixtures"))
        let text = try String(contentsOf: folder.appendingPathComponent("chat_template.jinja"),
                              encoding: .utf8)
        #expect(GFTokenizer.renamingCallVariable(text) == text)
        #expect(!GFTokenizer.writesOwnChatMLTurns(text))
        let tok = try await GFTokenizer.load(from: folder)
        #expect(!tok.rendersChatThroughTemplate)
    }
}
