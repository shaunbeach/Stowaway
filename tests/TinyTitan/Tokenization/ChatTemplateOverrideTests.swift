import Foundation
import Testing
@testable import TinyTitan

/// `chatTemplate` overrides: the same tokenizer folder rendered with another
/// model's template (Tiel is Ornith's weights with the Sharp template). The
/// override must reach every render -- tool chat, the derived generation
/// suffix, verified continuations -- and must never leak into a load of the
/// same folder without it.
@Suite("Chat template override")
struct ChatTemplateOverrideTests {
    private typealias Message = GFTokenizer.Message

    /// A small template that marks everything it renders with `OVR:`, so a
    /// render can be traced to it, and uses a distinct generation prompt.
    static let marked = #"""
    {%- for m in messages %}{{ '<|im_start|>' + m.role + '\nOVR:' + m.content + '<|im_end|>\n' }}{%- endfor %}
    {%- if add_generation_prompt %}{%- if enable_thinking %}{{ '<|im_start|>assistant\n<think>\nOVR-GO\n' }}{%- else %}{{ '<|im_start|>assistant\n<think>\n\n</think>\n\nOVR-GO\n' }}{%- endif %}{%- endif %}
    """#

    /// Renders an assistant turn differently when it is the last message --
    /// so the conversation through the turn is not a prefix of the one that
    /// continues it, and a continuation must be refused.
    static let lastTurnDiffers = #"""
    {%- for m in messages %}{%- if m.role == 'assistant' and loop.last %}{{ '<|im_start|>assistant\nLAST:' + m.content + '<|im_end|>\n' }}{%- else %}{{ '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' }}{%- endif %}{%- endfor %}
    {%- if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{%- endif %}
    """#

    private let tools = [GFTokenizer.FunctionDefinition(
        name: "read", description: "Read a file",
        parameters: .object(["type": .string("object")]))]

    private func load(_ template: String?, thinking: ModelThinkingMode = .off) async throws -> GFTokenizer {
        try await GFTokenizer.load(from: ChatMLTemplateTests.fixtureFolder(),
                                   thinkingMode: thinking,
                                   chatTemplate: template)
    }

    private func render(_ tokenizer: GFTokenizer, _ messages: [Message]) throws -> String {
        tokenizer.decode(try tokenizer.encodeToolChat(messages: messages, tools: tools),
                         skipSpecialTokens: false)
    }

    /// A bundled template with Python `tojson` keyword arguments (Inkling's,
    /// as Hugging Face ships it) renders tools instead of throwing mid-render;
    /// one without them still loads with no override.
    @Test("A bundled template with tojson keyword arguments is sanitized at load")
    func bundledTemplateWithTojsonKwargsRenders() async throws {
        let folder = FileManager.default.temporaryDirectory
            .appendingPathComponent("kwargs-template-\(UUID().uuidString)")
        try FileManager.default.copyItem(at: ChatMLTemplateTests.fixtureFolder(), to: folder)
        defer { try? FileManager.default.removeItem(at: folder) }
        let template = #"""
        {%- if tools %}{{ 'TOOLS:' + (tools | tojson(sort_keys=true, separators=(",", ":"))) + '\n' }}{%- endif %}
        {%- for m in messages %}{{ '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' }}{%- endfor %}
        {%- if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{%- endif %}
        """#
        try template.write(to: folder.appendingPathComponent("chat_template.jinja"), atomically: true, encoding: .utf8)
        let tokenizer = try await GFTokenizer.load(from: folder, thinkingMode: .off, chatTemplate: nil)
        let text = try render(tokenizer, [Message(role: .user, content: "hello")])
        #expect(text.hasPrefix("TOOLS:"))
        #expect(text.contains("\"read\""))
        #expect(tokenizer.chatTemplateOverride.map { !$0.contains("sort_keys") } == true)
        let stock = try await load(nil)
        #expect(stock.chatTemplateOverride == nil)
    }

    @Test("The override is what renders, and the folder's own template is untouched")
    func overrideRenders() async throws {
        let overridden = try await load(Self.marked)
        let stock = try await load(nil)
        let messages = [Message(role: .user, content: "hello")]

        let text = try render(overridden, messages)
        #expect(text == "<|im_start|>user\nOVR:hello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nOVR-GO\n")
        #expect(overridden.chatTemplateOverride == Self.marked)

        // Same folder, no override: the bundled template, with its tools block.
        let stockText = try render(stock, messages)
        #expect(!stockText.contains("OVR"))
        #expect(stockText.contains("# Tools"))
        #expect(stock.chatTemplateOverride == nil)
    }

    @Test("Loads with and without an override are cached apart, in either order")
    func cachedApart() async throws {
        let messages = [Message(role: .user, content: "x")]
        let first = try await load(Self.marked)
        let second = try await load(nil)
        let third = try await load(Self.marked)
        #expect(try render(first, messages).contains("OVR:x"))
        #expect(!(try render(second, messages)).contains("OVR"))
        #expect(try render(third, messages).contains("OVR:x"))
        let other = try await load(Self.lastTurnDiffers)
        #expect(!(try render(other, messages)).contains("OVR"))
    }

    @Test("The generation suffix comes from the override, per thinking mode")
    func generationSuffixFromOverride() async throws {
        let off = try await load(Self.marked, thinking: .off)
        let on = try await load(Self.marked, thinking: .on)
        let offBridge = off.decode(try off.encodeTextContinuation(userContent: "q"), skipSpecialTokens: false)
        let onBridge = on.decode(try on.encodeTextContinuation(userContent: "q"), skipSpecialTokens: false)
        #expect(offBridge.hasSuffix("<|im_start|>assistant\n<think>\n\n</think>\n\nOVR-GO\n"))
        #expect(onBridge.hasSuffix("<|im_start|>assistant\n<think>\nOVR-GO\n"))
        // Tool chat honours the same thinking switch.
        #expect(try render(on, [Message(role: .user, content: "q")])
            .hasSuffix("<|im_start|>assistant\n<think>\nOVR-GO\n"))
    }

    @Test("A text continuation is rendered by the override and verified")
    func templateContinuation() async throws {
        let tokenizer = try await load(Self.marked)
        let cached = [Message(role: .user, content: "first")]
        let incoming = cached + [
            Message(role: .assistant, content: "answer"),
            Message(role: .user, content: "second"),
        ]
        let bridge = try tokenizer.encodeTemplateContinuation(
            cachedMessages: cached, incomingMessages: incoming, tools: tools)
        #expect(bridge.first == tokenizer.endOfTurnID)
        #expect(tokenizer.decode(bridge, skipSpecialTokens: false)
            == "<|im_end|>\n<|im_start|>user\nOVR:second<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nOVR-GO\n")
        // The bridge is exactly the full render's tail after the turn closes.
        let full = try tokenizer.encodeToolChat(messages: incoming, tools: tools)
        #expect(Array(full.suffix(bridge.count)) == bridge)
    }

    @Test("A continuation the template renders differently is refused, not approximated")
    func templateContinuationRefusesMismatch() async throws {
        let tokenizer = try await load(Self.lastTurnDiffers)
        let cached = [Message(role: .user, content: "first")]
        let incoming = cached + [
            Message(role: .assistant, content: "answer"),
            Message(role: .user, content: "second"),
        ]
        #expect(throws: GFTokenizerError.self) {
            try tokenizer.encodeTemplateContinuation(
                cachedMessages: cached, incomingMessages: incoming, tools: tools)
        }
        // Nothing after the assistant turn to continue with.
        #expect(throws: GFTokenizerError.self) {
            try tokenizer.encodeTemplateContinuation(
                cachedMessages: cached, incomingMessages: cached + [incoming[1]], tools: tools)
        }
    }

    @Test("The tool-result continuation still requires a tool-call turn")
    func toolResultContinuationStillGuarded() async throws {
        let tokenizer = try await load(Self.marked)
        let cached = [Message(role: .user, content: "first")]
        #expect(throws: GFTokenizerError.self) {
            try tokenizer.encodeToolResultContinuation(
                cachedMessages: cached,
                assistant: Message(role: .assistant, content: "no calls"),
                incomingMessages: cached + [
                    Message(role: .assistant, content: "no calls"),
                    Message(role: .user, content: "second"),
                ],
                tools: tools)
        }
    }
}

/// Tiel's real Sharp template (`qwen3.8-froggeric-v22.5.0`, 30 KB) through
/// TinyTitan's Jinja engine. The template is not ours to vendor, so these run
/// only when `TINYTITAN_TEST_CHAT_TEMPLATE` names a copy of it. When
/// `TINYTITAN_TEST_RENDER_DIR` is set too, each render is written there, so a
/// script can compare it byte for byte with llama.cpp's render of the same
/// conversation.
@Suite("Sharp template renders",
       .enabled(if: ProcessInfo.processInfo.environment["TINYTITAN_TEST_CHAT_TEMPLATE"] != nil))
struct SharpTemplateRenderTests {
    private typealias Message = GFTokenizer.Message
    private let env = ProcessInfo.processInfo.environment

    private func template() throws -> String {
        try String(contentsOfFile: try #require(env["TINYTITAN_TEST_CHAT_TEMPLATE"]), encoding: .utf8)
    }

    private let tools = [GFTokenizer.FunctionDefinition(
        name: "read_file", description: "Read a file",
        parameters: .object([
            "type": .string("object"),
            "properties": .object(["path": .object(["type": .string("string")])]),
            "required": .array([.string("path")]),
        ]))]

    private func renderToFile(_ name: String, _ text: String) throws {
        guard let dir = env["TINYTITAN_TEST_RENDER_DIR"] else { return }
        try text.write(toFile: dir + "/" + name + ".txt", atomically: true, encoding: .utf8)
    }

    private func render(_ name: String, thinking: ModelThinkingMode, messages: [Message],
                        tools: [GFTokenizer.FunctionDefinition]) async throws -> String {
        let tokenizer = try await GFTokenizer.load(from: ChatMLTemplateTests.fixtureFolder(),
                                                   thinkingMode: thinking,
                                                   chatTemplate: try template())
        let text = tokenizer.decode(try tokenizer.encodeToolChat(messages: messages, tools: tools),
                                    skipSpecialTokens: false)
        try renderToFile(name, text)
        return text
    }

    @Test("Plain chat, thinking on and off")
    func plainChat() async throws {
        let messages = [Message(role: .system, content: "Be brief."),
                        Message(role: .user, content: "What is 17 times 23?")]
        let on = try await render("plain-thinking", thinking: .on, messages: messages, tools: [])
        let off = try await render("plain-instruct", thinking: .off, messages: messages, tools: [])
        #expect(on.contains("What is 17 times 23?"))
        #expect(on.hasSuffix("<|im_start|>assistant\n<think>\n"))
        #expect(off.hasSuffix("<|im_start|>assistant\n<think>\n\n</think>\n\n"))
    }

    @Test("Tools with thinking on keep the think block open")
    func toolsThinking() async throws {
        let text = try await render("tools-thinking", thinking: .on,
                                    messages: [Message(role: .user, content: "What port does config.toml set?")],
                                    tools: tools)
        #expect(text.contains("read_file"))
        #expect(text.hasSuffix("<|im_start|>assistant\n<think>\n"))
    }

    @Test("Tools with thinking off close the think block")
    func toolsInstruct() async throws {
        let text = try await render("tools-instruct", thinking: .off,
                                    messages: [Message(role: .user, content: "What port does config.toml set?")],
                                    tools: tools)
        #expect(text.contains("read_file"))
        #expect(text.hasSuffix("<|im_start|>assistant\n<think>\n\n</think>\n\n"))
    }

    @Test("A tool-call turn and its result render")
    func toolLoop() async throws {
        let messages = [
            Message(role: .user, content: "What port does config.toml set?"),
            Message(role: .assistant, content: "", toolCalls: [
                .init(id: "call_1", name: "read_file", arguments: .object(["path": .string("config.toml")])),
            ]),
            Message(role: .tool, content: "port = 9137", toolCallID: "call_1"),
        ]
        let text = try await render("tool-loop", thinking: .on, messages: messages, tools: tools)
        #expect(text.contains("<function=read_file>"))
        #expect(text.contains("port = 9137"))
        #expect(text.hasSuffix("<|im_start|>assistant\n<think>\n"))
    }
}
