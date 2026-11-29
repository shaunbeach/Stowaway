import Testing
import Foundation
import Metal
@testable import TinyTitan
import TinyTitanValidationSupport

/// The reasoning budget through the real decode loop: a scripted model that
/// would think forever (it always prefers `x`) and a real ChatML tokenizer
/// whose `<think>`/`</think>` are the markers counted and forced.
@Suite struct ReasoningBudgetLoopTests {
    private struct Run {
        let ids: [Int32]
        let text: String
        let result: RawDecodeResult
    }

    /// unchecked-invariant: the loop publishes from one task and the test reads
    /// after it returns.
    private final class Collector: @unchecked Sendable {
        var ids: [Int32] = []
        var text = ""
    }

    /// `script(tokenizer)` gives the token the model prefers at each generated
    /// position (after that, `x`). The prompt ends with `<think>` unless
    /// `openThought` is false.
    private func run(budget: ReasoningBudget?, maxNew: Int = 12, openThought: Bool = true,
                     script: @escaping @Sendable (GFTokenizer) -> [Int32] = { _ in [] }) async throws -> Run {
        let context = try MetalContext()
        let tokenizer = try await GFTokenizer.load(from: ChatMLTemplateTests.fixtureFolder())
        let think = try #require(tokenizer.thinkStartID)
        let prompt = tokenizer.encode("go", addBOS: true) + (openThought ? [think] : [])
        let x = try #require(tokenizer.encode("x", addBOS: false).first)
        let wanted = script(tokenizer)
        // The first sample reads what the last prefill call wrote.
        let offset = prompt.count - 1
        let producer = ScriptedLogitProducer(vocabSize: tokenizer.vocabSize) { _, call in
            let i = call - offset
            return .argmax(i >= 0 && i < wanted.count ? wanted[i] : x)
        }
        var config = GenerationConfig(maxNewTokens: maxNew, temperature: 0, topK: nil, topP: nil)
        config.reasoningBudget = budget
        let scratch = try RawCompletionScratch(context: context, vocab: tokenizer.vocabSize)
        let box = Collector()
        let result = try await runRawCompletion(producer: producer, tokenizer: tokenizer,
                                                promptIds: prompt, config: config,
                                                context: context, scratch: scratch,
                                                prefillConfig: .off) { progress in
            if case .token(_, let id, let delta) = progress {
                box.ids.append(id)
                box.text += delta
            }
        }
        return Run(ids: box.ids, text: box.text, result: result)
    }

    private func ids(_ text: String) async throws -> [Int32] {
        let tokenizer = try await GFTokenizer.load(from: ChatMLTemplateTests.fixtureFolder())
        return tokenizer.encode(text, addBOS: false)
    }

    private func endID() async throws -> Int32 {
        let tokenizer = try await GFTokenizer.load(from: ChatMLTemplateTests.fixtureFolder())
        return try #require(tokenizer.thinkEndID)
    }

    @Test func withoutABudgetThinkingIsOnlyCounted() async throws {
        let run = try await run(budget: nil, maxNew: 8)
        #expect(run.ids.count == 8)
        #expect(!run.ids.contains(try await endID()))
        #expect(run.result.thinkingTokens == 8)
        #expect(!run.result.reasoningBudgetHit)
    }

    @Test func aSpentBudgetForcesTheMessageThenTheEndTag() async throws {
        let run = try await run(budget: ReasoningBudget(tokens: 5, message: "ok"))
        // The message starts on its own line: a blank line is put before it.
        let x = try await ids("x"), ok = try await ids("\n\nok"), end = try await endID()
        #expect(Array(run.ids.prefix(5)) == Array(repeating: x[0], count: 5))
        #expect(Array(run.ids[5..<(5 + ok.count)]) == ok)
        #expect(run.ids[5 + ok.count] == end)
        // After the close the model goes on (here: more x, now as the answer).
        #expect(run.ids.count == 12)
        #expect(run.result.thinkingTokens == 5)
        #expect(run.result.reasoningBudgetHit)
    }

    @Test func aZeroBudgetClosesTheOpenThoughtAtOnce() async throws {
        // No thought to wrap up, so no message either.
        let run = try await run(budget: ReasoningBudget(tokens: 0, message: "ok"), maxNew: 3)
        #expect(run.ids.first == (try await endID()))
        #expect(run.result.thinkingTokens == 0)
        #expect(run.result.reasoningBudgetHit)
    }

    @Test func aThoughtThatEndsInsideTheBudgetIsLeftAlone() async throws {
        let run = try await run(budget: ReasoningBudget(tokens: 10, message: "ok"), maxNew: 8) { tokenizer in
            let x = tokenizer.encode("x", addBOS: false)[0]
            return [x, x, x, tokenizer.thinkEndID!]
        }
        #expect(run.ids[3] == (try await endID()))
        #expect(run.result.thinkingTokens == 3)
        #expect(!run.result.reasoningBudgetHit)
        #expect(!run.text.contains("ok"))
    }

    @Test func aClosedThoughtCannotBeReopened() async throws {
        // Budget 2: x x [\n\nok </think>]; the model then prefers <think>
        // above everything, and gets the next best token instead.
        let run = try await run(budget: ReasoningBudget(tokens: 2, message: "ok"), maxNew: 10) { tokenizer in
            let x = tokenizer.encode("x", addBOS: false)[0]
            let ok = tokenizer.encode("\n\nok", addBOS: false)
            return [x, x] + ok + [tokenizer.thinkEndID!] + Array(repeating: tokenizer.thinkStartID!, count: 6)
        }
        let tokenizer = try await GFTokenizer.load(from: ChatMLTemplateTests.fixtureFolder())
        let close = try #require(run.ids.firstIndex(of: tokenizer.thinkEndID!))
        #expect(!run.ids[(close + 1)...].contains(tokenizer.thinkStartID!))
        #expect(run.ids.filter { $0 == tokenizer.thinkEndID! }.count == 1)
        #expect(run.result.thinkingTokens == 2)
    }

    @Test func noThoughtMeansNothingIsForced() async throws {
        let run = try await run(budget: ReasoningBudget(tokens: 0, message: "ok"), maxNew: 4, openThought: false)
        #expect(!run.ids.contains(try await endID()))
        #expect(run.result.thinkingTokens == 0)
        #expect(!run.result.reasoningBudgetHit)
    }

    @Test func theForcedMessageStartsOnItsOwnLine() {
        #expect(ReasoningBudget(tokens: 5, message: "Answer now.").forcedMessage == "\n\nAnswer now.")
        #expect(ReasoningBudget(tokens: 5, message: "\nAnswer now.").forcedMessage == "\nAnswer now.")
        #expect(ReasoningBudget(tokens: 0, message: "Answer now.").forcedMessage == nil)
        #expect(ReasoningBudget(tokens: 5, message: "").forcedMessage == nil)
    }

    @Test func anInvalidBudgetIsRefused() {
        var config = GenerationConfig(maxNewTokens: 4)
        config.reasoningBudget = ReasoningBudget(tokens: -2)
        #expect(throws: GeneratorError.self) { try config.validate() }
        config.reasoningBudget = ReasoningBudget(tokens: 10, message: String(repeating: "a", count: 1_001))
        #expect(throws: GeneratorError.self) { try config.validate() }
    }
}
