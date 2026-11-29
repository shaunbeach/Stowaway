import Foundation
import Testing

@testable import TinyTitan
@testable import TinyTitanServerCore

/// `--chat-template`: parsed as a path, refused where it cannot mean one model,
/// and -- through the prompt cache -- resumed only on a continuation the
/// override template itself renders.
@Suite("Chat template argument")
struct ChatTemplateArgumentTests {
    @Test func parsesThePath() throws {
        let arguments = try ServerArguments.parse(
            ["--model", "/m", "--chat-template", "/t/sharp.jinja", "--model-id", "tiel"],
            environment: [:])
        #expect(arguments.chatTemplatePath == "/t/sharp.jinja")
        #expect(arguments.modelIDOverride == "tiel")
        #expect(try ServerArguments.parse(["--model", "/m"], environment: [:]).chatTemplatePath == nil)
    }

    @Test func parsesTheReasoningBudget() throws {
        let arguments = try ServerArguments.parse(
            ["--model", "/m", "--reasoning-budget", "8192", "--reasoning-budget-message", "Answer now."],
            environment: [:])
        #expect(arguments.reasoningBudget == ReasoningBudget(tokens: 8192, message: "Answer now."))
        #expect(try ServerArguments.parse(["--model", "/m"], environment: [:]).reasoningBudget == nil)
        #expect(try ServerArguments.parse(["--model", "/m", "--reasoning-budget", "-1"],
                                          environment: [:]).reasoningBudget == nil)
        #expect(throws: ServerArgumentError.self) {
            try ServerArguments.parse(["--model", "/m", "--reasoning-budget", "-5"], environment: [:])
        }
    }

    @Test func refusesWhereItCannotMeanOneModel() {
        let cases: [[String]] = [
            ["--model", "/m", "--models-dir", "/d", "--chat-template", "/t"],
            ["--model", "/m", "--cpu", "--chat-template", "/t"],
            ["--model", "/m", "--chat-template", ""],
        ]
        for flags in cases {
            #expect(throws: ServerArgumentError.self, "\(flags)") {
                try ServerArguments.parse(flags, environment: [:])
            }
        }
    }

    @Test func theHelpNamesTheFlag() throws {
        do {
            _ = try ServerArguments.parse(["--help"], environment: [:])
        } catch ServerArgumentError.help {
            #expect(ServerArguments.usage.contains("--chat-template <file>"))
            return
        }
        Issue.record("--help should throw .help")
    }
}

@Suite("Prompt cache under a chat-template override")
struct PromptCacheTemplateOverrideTests {
    private let domain = ServerPromptCacheDomain(
        modelID: "model", sourceSnapshotHash: "snapshot", runtimeProfileHash: "profile",
        maximumContext: 16_384, kvStorage: "fp16", fp16RingEnabled: true, templateSHA256: "t")

    /// Marks its renders, so the bridge can be traced to the override.
    private static let marked = #"""
    {%- for m in messages %}{{ '<|im_start|>' + m.role + '\nOVR:' + m.content + '<|im_end|>\n' }}{%- endfor %}
    {%- if add_generation_prompt %}{{ '<|im_start|>assistant\n<think>\n\n</think>\n\n' }}{%- endif %}
    """#

    private func request(_ messages: [GFTokenizer.Message]) -> ValidatedChatRequest {
        ValidatedChatRequest(messages: messages, tools: [], stream: false, includeUsage: false,
                             generationConfig: GenerationConfig(maxNewTokens: 16, temperature: 0),
                             maximumCompletionTokens: 16)
    }

    @Test func textContinuationResumesThroughTheOverride() async throws {
        let tokenizer = try await GFTokenizer.load(from: TokenizerFixture.folder(),
                                                   chatTemplate: Self.marked)
        let initial = request([GFTokenizer.Message(role: .user, content: "first")])
        let prompt = try tokenizer.encodeToolChat(messages: initial.messages, tools: [])
        let kvBacked = prompt + tokenizer.encode("answer", addBOS: false)
        var cache = ServerPromptCache()
        cache.publish(domain: domain, request: initial, content: "answer", calls: [],
                      result: RawDecodeResult(
                        prefillTokens: prompt.count, cachedPromptTokens: 0,
                        computedPrefillTokens: prompt.count, prefillSeconds: 0, newTokens: 1,
                        decodeSeconds: 0, reason: .endOfTurn, kvPosition: kvBacked.count,
                        kvBackedTokenIDs: kvBacked,
                        uncommittedBoundaryTokenIDs: [tokenizer.endOfTurnID]))

        let next = request(initial.messages + [
            GFTokenizer.Message(role: .assistant, content: "answer"),
            GFTokenizer.Message(role: .user, content: "second"),
        ])
        let rendered = try tokenizer.encodeToolChat(messages: next.messages, tools: [])
        guard case .hit(_, let effective, let cached) = cache.match(
            domain: domain, request: next, renderedPromptIDs: rendered, tokenizer: tokenizer) else {
            Issue.record("expected a continuation hit")
            return
        }
        #expect(cached == kvBacked.count)
        let bridge = tokenizer.decode(Array(effective[cached...]), skipSpecialTokens: false)
        // The override's user turn, not the manual ChatML one.
        #expect(bridge == "<|im_end|>\n<|im_start|>user\nOVR:second<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        // Resuming reproduces the full render from the cached turn on.
        #expect(Array(effective[cached...]) == Array(rendered.suffix(effective.count - cached)))
    }
}
