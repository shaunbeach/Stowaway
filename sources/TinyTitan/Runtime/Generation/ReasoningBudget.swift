import Foundation

/// A hard cap on how many tokens a generation may spend thinking, as llama.cpp
/// spells it: `--reasoning-budget N` / `reasoning_budget_tokens` (-1 no limit,
/// 0 end the thought at once, N > 0 a budget) with an optional
/// `reasoning_budget_message` forced before the end-of-thinking tag once the
/// budget is spent. The model then carries on into its answer or a tool call.
///
/// Thinking is counted from the family's own markers (`<think>`/`</think>`,
/// Gemma 4's `<|channel>`/`<channel|>`, Inkling's `<|content_thinking|>` up to
/// its `<|end_message|>`), over every thought in the generation. Once the
/// budget has closed a thought, the start-of-thinking token is barred for the
/// rest of the generation: a model that reopened thinking would otherwise be
/// closed again and again until `max_tokens` (Inkling does exactly that after
/// an empty forced thought).
public struct ReasoningBudget: Sendable, Equatable {
    /// -1 no limit, 0 close any thought at once, N > 0 thinking tokens.
    public var tokens: Int
    /// Text forced before the end-of-thinking tag when the budget runs out,
    /// on a line of its own (a message that does not begin with whitespace
    /// gets a blank line before it, so it never runs on from a cut-off
    /// sentence). Nil or empty forces the tag alone, and so does a budget of
    /// 0: there is no thought to wrap up.
    public var message: String?

    /// The text actually forced, or nil.
    public var forcedMessage: String? {
        guard tokens > 0, let message, !message.isEmpty else { return nil }
        return message.first!.isWhitespace ? message : "\n\n" + message
    }

    public init(tokens: Int, message: String? = nil) {
        self.tokens = tokens
        self.message = message
    }

    /// Whether this budget can ever force anything.
    public var isActive: Bool { tokens >= 0 }

    /// The longest message accepted, in characters: a nudge, not a document.
    public static let maximumMessageCharacters = 1_000
}

/// Follows one generation's thinking and says when tokens must be forced. The
/// decode loop asks `forcedToken()` before sampling (a non-nil answer replaces
/// the sampled token) and reports every emitted token, forced or sampled, to
/// `observe(_:)`. With no active budget it only counts.
public struct ReasoningBudgetTracker: Sendable {
    public private(set) var thinkingTokens = 0
    public private(set) var budgetHit = false
    private let limit: Int
    private let messageTokens: [Int32]
    private let startID: Int32?
    private let endID: Int32?
    private var inThought: Bool
    private var forced: [Int32] = []
    private var forcedIndex = 0

    public init(budget: ReasoningBudget?, tokenizer: GFTokenizer, promptIDs: [Int32]) {
        self.startID = tokenizer.thinkStartID
        self.endID = tokenizer.thinkEndID
        self.limit = (budget?.isActive == true && tokenizer.thinkEndID != nil) ? budget!.tokens : -1
        if self.limit > 0, let message = budget?.forcedMessage {
            self.messageTokens = tokenizer.encode(message, addBOS: false)
        } else {
            self.messageTokens = []
        }
        self.inThought = StructuredAssistantDecoder.promptLeavesThoughtOpen(promptIDs, tokenizer: tokenizer)
        if inThought { armIfSpent() }
    }

    /// Test seam: the markers and message as ids, no tokenizer.
    init(limit: Int, messageTokens: [Int32], startID: Int32?, endID: Int32?, promptLeavesThoughtOpen: Bool) {
        self.limit = endID == nil ? -1 : limit
        self.messageTokens = limit > 0 ? messageTokens : []
        self.startID = startID
        self.endID = endID
        self.inThought = promptLeavesThoughtOpen
        if inThought { armIfSpent() }
    }

    /// The token the loop must emit next instead of sampling, or nil.
    public func forcedToken() -> Int32? {
        forcedIndex < forced.count ? forced[forcedIndex] : nil
    }

    /// Whether the loop is in the middle of a forced close.
    public var isForcing: Bool { forcedIndex < forced.count }

    /// The token the sampler must not pick next: the start of thinking, once
    /// the budget has closed a thought. Nil otherwise.
    public var barredToken: Int32? {
        budgetHit && !isForcing && !inThought ? startID : nil
    }

    /// Reports the token just emitted (forced or sampled).
    public mutating func observe(_ token: Int32) {
        if forcedIndex < forced.count {
            forcedIndex += 1
            if token == endID { inThought = false }
            if forcedIndex == forced.count { forced = []; forcedIndex = 0 }
            return
        }
        guard let startID, let endID else { return }
        if !inThought {
            if token == startID {
                inThought = true
                armIfSpent()
            }
            return
        }
        if token == endID {
            inThought = false
            return
        }
        thinkingTokens += 1
        armIfSpent()
    }

    /// Queues the close once the thought has used the budget: the message the
    /// first time, the end tag alone after that.
    private mutating func armIfSpent() {
        guard limit >= 0, inThought, forced.isEmpty, let endID, thinkingTokens >= limit else { return }
        forced = (budgetHit ? [] : messageTokens) + [endID]
        forcedIndex = 0
        budgetHit = true
    }
}
