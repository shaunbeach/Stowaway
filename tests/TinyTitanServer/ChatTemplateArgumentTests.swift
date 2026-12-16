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

    private func published(_ tokenizer: GFTokenizer, generated: String, text: String,
                           domain: ServerPromptCacheDomain) throws
        -> (cache: ServerPromptCache, next: ValidatedChatRequest, rendered: [Int32], tokens: [Int32]) {
        let initial = request([GFTokenizer.Message(role: .user, content: "first")])
        let tokens = try tokenizer.encodeToolChat(messages: initial.messages, tools: [])
            + tokenizer.encode(generated, addBOS: false)
        // The last token was sampled but never fed, as after any decode.
        var cache = ServerPromptCache()
        cache.publish(domain: domain, request: initial, content: text, calls: [],
                      result: RawDecodeResult(
                        prefillTokens: 1, cachedPromptTokens: 0, computedPrefillTokens: 1,
                        prefillSeconds: 0, newTokens: 1, decodeSeconds: 0, reason: .maxTokens,
                        kvPosition: tokens.count - 1, kvBackedTokenIDs: Array(tokens.dropLast()),
                        uncommittedBoundaryTokenIDs: [tokens[tokens.count - 1]]))
        let next = request(initial.messages + [
            GFTokenizer.Message(role: .assistant, content: text),
            GFTokenizer.Message(role: .user, content: "second"),
        ])
        return (cache, next, try tokenizer.encodeToolChat(messages: next.messages, tools: []), tokens)
    }

    /// A reply cut at its token limit resumes too, its last token replayed
    /// first. It used to resume only when its text happened to encode back to
    /// the sampled tokens; the fixture's "OVR:" mark makes sure it does not.
    @Test func aReplyCutAtItsLimitResumesThroughTheOverride() async throws {
        let tokenizer = try await GFTokenizer.load(from: TokenizerFixture.folder(),
                                                   chatTemplate: Self.marked)
        var (cache, next, rendered, tokens) = try published(
            tokenizer, generated: "cut off here", text: "cut off here", domain: domain)
        guard case .hit(_, let effective, let cached) = cache.match(
            domain: domain, request: next, renderedPromptIDs: rendered, tokenizer: tokenizer) else {
            Issue.record("expected a continuation hit")
            return
        }
        #expect(cached == tokens.count - 1)
        #expect(Array(effective.prefix(tokens.count)) == tokens)
        #expect(tokenizer.decode(Array(effective[tokens.count...]), skipSpecialTokens: false)
                == "<|im_end|>\n<|im_start|>user\nOVR:second<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    }

    /// Cut inside its thinking there is no reply, and the open block would
    /// stay in the history the model reads.
    @Test func aReplyCutInsideItsThinkingIsReadAgain() async throws {
        let tokenizer = try await GFTokenizer.load(from: TokenizerFixture.folder(),
                                                   chatTemplate: Self.marked)
        try #require(tokenizer.thinkStartID != nil && tokenizer.thinkEndID != nil)
        var (cache, next, rendered, _) = try published(
            tokenizer, generated: "<think>\nstill going", text: "", domain: domain)
        #expect(cache.match(domain: domain, request: next, renderedPromptIDs: rendered,
                            tokenizer: tokenizer) == .miss)
    }

    /// A conversation at another reasoning level than the session's resumes at
    /// that level, and is never continued by a request at a different one.
    @Test func aReasoningLevelIsItsOwnCacheDomain() async throws {
        let tokenizer = try await GFTokenizer.load(from: TokenizerFixture.folder(),
                                                   chatTemplate: Self.marked)
        let off = domain.at(RequestReasoning(thinkingMode: .off, effort: nil))
        let low = domain.at(RequestReasoning(thinkingMode: .on, effort: .low))
        #expect(Set([domain.reasoning, off.reasoning, low.reasoning]).count == 3)
        var (cache, next, rendered, tokens) = try published(
            tokenizer, generated: "cut off here", text: "cut off here", domain: off)
        for other in [domain, low] {
            #expect(cache.match(domain: other, request: next, renderedPromptIDs: rendered,
                                tokenizer: tokenizer) == .miss)
        }
        guard case .hit(_, _, let cached) = cache.match(
            domain: off, request: next, renderedPromptIDs: rendered, tokenizer: tokenizer) else {
            Issue.record("the same level should resume")
            return
        }
        #expect(cached == tokens.count - 1)
        // A snapshot saved before the field existed is the session's own.
        let old = try JSONEncoder().encode(domain)
        #expect(!String(decoding: old, as: UTF8.self).contains("reasoning"))
        #expect(try JSONDecoder().decode(ServerPromptCacheDomain.self, from: old) == domain)
    }
}
