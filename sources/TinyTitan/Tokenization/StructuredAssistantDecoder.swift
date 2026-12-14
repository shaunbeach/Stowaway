import Foundation

public enum StructuredAssistantEvent: Equatable, Sendable {
    case content(String)
    /// Text the model wrote inside `<think>`…`</think>`: its reasoning, which
    /// a client shows apart from the answer, or not at all.
    case reasoning(String)
    case toolCall(ParsedToolCall)

    /// True for the thought channel. The one thing a caller needs to count
    /// reasoning *tokens* rather than parse the text: a token's own batch says
    /// which channel it landed in.
    public var isReasoning: Bool {
        if case .reasoning = self { return true }
        return false
    }
}

/// A tool call the model opened and closed but whose body did not parse.
///
/// A malformed body is the model's mistake, not the server's, and failing the
/// whole request for it (a 500 the client shows as "generation failed") cost
/// an agent its turn and left nothing to recover from: Inkling 2 under Arc's
/// supervise mode wrote ~180 tokens of tool-call JSON that did not decode, and
/// the step died with no trace of what it said. The decoder now hands the body
/// back as visible text, so the client and the model see what was attempted,
/// and keeps it here for the server's log. Nothing runs: an unparsed call is
/// never reported as a call.
public struct UnparsedToolCall: Equatable, Sendable {
    /// The call's body as the model wrote it, without its markers.
    public let text: String
}

/// A tool call that named a tool the request did not offer, returned to the
/// client as an ordinary call.
///
/// The request's tool list says what the client can run, not what the model
/// may write. A name outside it used to fail the whole generation, which cost
/// an agent its turn (upstream TinyTitan saw Goose's turn end in a 500 this
/// way). Returned as a call instead, the client sees the name and refuses it
/// under its own policy, as it would refuse any call it cannot run, and the
/// model can correct itself on the next turn. Nothing runs here either way.
public struct UnknownToolCall: Equatable, Sendable {
    /// The name the model wrote.
    public let name: String
}

/// unchecked-invariant: one decoder per generation, driven only from that
/// generation's task. Its channel/tool-token state is a running parse of a
/// single token stream and would be meaningless shared, so exclusive
/// ownership -- not locking -- is what makes it safe.
public final class StructuredAssistantDecoder: @unchecked Sendable {
    private enum Channel {
        case thought
        case visible
        /// Gemma: just after `<|channel>`, reading the channel's name up to
        /// its newline (`thought`, or `final`/`answer` for visible text).
        case label
    }

    private let tokenizer: GFTokenizer
    private let allowedTools: Set<String>
    private let parsesToolCalls: Bool
    private let idGenerator: @Sendable () -> String
    private var channel: Channel
    /// Set when a thought closes, until the answer's first character. The
    /// templates strip the newlines between `</think>` and the answer when
    /// they render the turn back (`content.split('</think>')[-1].lstrip('\n')`),
    /// so the answer reported here starts where the template's would.
    private var trimsLeadingNewlines = false
    private var toolTokens: [Int32]?
    private var label = ""
    private var emittedCalls = 0
    private var failed = false
    /// Calls whose body did not parse, in order; see `UnparsedToolCall`.
    public private(set) var unparsedToolCalls: [UnparsedToolCall] = []
    /// Calls returned to the client that named a tool the request did not
    /// offer, in order; see `UnknownToolCall`.
    public private(set) var unknownToolCalls: [UnknownToolCall] = []
    private var inklingToolHeader = ""
    private var afterMessageModel = false
    private let inklingMessageModelID: Int32?
    private let inklingContentTextID: Int32?

    /// `startsInThought` is true when the rendered prompt already opened a
    /// `<think>` block: the model's first token is then reasoning, and it
    /// never writes the opening marker itself. `parsesToolCalls` is false for
    /// a prompt rendered without the tool template, where there is no tool to
    /// call; a `<tool_call>` the model writes anyway streams as text, exactly
    /// as it does when no decoder runs at all.
    public init(tokenizer: GFTokenizer,
                allowedTools: Set<String>,
                startsInThought: Bool = false,
                parsesToolCalls: Bool = true,
                idGenerator: @escaping @Sendable () -> String = {
                    "call_" + (0..<24).map { _ in String(format: "%x", UInt8.random(in: 0...15)) }.joined()
                }) {
        self.tokenizer = tokenizer
        self.allowedTools = allowedTools
        self.parsesToolCalls = parsesToolCalls
        self.idGenerator = idGenerator
        self.channel = startsInThought ? .thought : .visible
        if tokenizer.dialect == .inkling {
            self.inklingMessageModelID = tokenizer.specialTokenID("<|message_model|>")
            self.inklingContentTextID = tokenizer.specialTokenID("<|content_text|>")
        } else {
            self.inklingMessageModelID = nil
            self.inklingContentTextID = nil
        }
    }

    /// The decoder a generation's output runs through. Both engines ask this
    /// one question, so the thought split is the same rule wherever a model
    /// runs.
    ///
    /// A tool-templated prompt parses its calls here. Every other prompt gets a
    /// decoder that splits thoughts alone -- `parsesToolCalls: false`, so a
    /// `<tool_call>` a model writes without a tool template still streams as
    /// text.
    ///
    /// Thinking off used to mean *no decoder*, on the reasoning that a prompt
    /// which closes the block cannot produce a thought to split, and the
    /// verbatim path that produced was simpler and byte-stable. Qwen
    /// AgentWorld 35B-A3B 8-bit disproves it: with `--reasoning off` it opens a
    /// `<think>` block of its own, spends the entire token budget inside it,
    /// and that verbatim path streamed the scaffold as the *answer*, so a
    /// client that capped tokens received no answer at all and
    /// `reasoning_content` stayed empty. It is not a decoder: the channel is
    /// decided by the prompt (`startsInThought`), so a generation that opens no
    /// marker still emits exactly the same text, in the same channel, as the
    /// verbatim path did.
    ///
    /// There is no nil case left to return. A loaded tokenizer always resolves
    /// `<think>`/`</think>` -- `resolveChatMLTokens` throws when either is
    /// missing -- so the old `nil` was reachable only through the thinking-off
    /// shortcut this corrects. `allowedTools` is nil when the prompt was
    /// rendered without the tool template.
    public static func forGeneration(tokenizer: GFTokenizer,
                                     promptIDs: [Int32],
                                     allowedTools: Set<String>?) -> StructuredAssistantDecoder {
        let opensThought = promptLeavesThoughtOpen(promptIDs, tokenizer: tokenizer)
        if let allowedTools {
            return StructuredAssistantDecoder(tokenizer: tokenizer,
                                              allowedTools: allowedTools,
                                              startsInThought: opensThought)
        }
        return StructuredAssistantDecoder(tokenizer: tokenizer,
                                          allowedTools: [],
                                          startsInThought: opensThought,
                                          parsesToolCalls: false)
    }

    /// Whether generation begins inside a thought.
    ///
    /// Every supported template's thinking-on generation prompt ends in
    /// `<think>\n`, so the model starts mid-thought and its first `<think>`
    /// is never generated; with thinking off the prompt closes the block
    /// (`<think>\n\n</think>\n\n`). Only the tokens after the last
    /// `<|im_end|>` are read. That is the generation prompt, and an earlier
    /// turn's markers -- a replayed thought, a user quoting the tag -- say
    /// nothing about where this generation starts.
    public static func promptLeavesThoughtOpen(_ promptIDs: [Int32],
                                               tokenizer: GFTokenizer) -> Bool {
        guard let start = tokenizer.thinkStartID, let end = tokenizer.thinkEndID else {
            return false
        }
        let generationPrompt = promptIDs.lastIndex(of: tokenizer.endOfTurnID)
            .map { promptIDs[($0 + 1)...] } ?? promptIDs[...]
        var open = false
        for id in generationPrompt {
            if id == start { open = true } else if id == end { open = false }
        }
        return open
    }

    public func consume(tokenID: Int32, delta: String) throws -> [StructuredAssistantEvent] {
        guard !failed else { throw ToolCallParserError.malformed }
        if tokenizer.dialect == .gemma {
            return try consumeGemma(tokenID: tokenID, delta: delta)
        }
        if tokenizer.dialect == .inkling {
            return try consumeInkling(tokenID: tokenID, delta: delta)
        }
        return try consumeChatML(tokenID: tokenID, delta: delta)
    }

    /// Gemma transitions. Its control tokens are specials: the detokenizer
    /// returns only the text it held back from *before* the token, which is
    /// routed under the channel in effect before the token changes it. Ported
    /// from TurboFieldfare, with the thought channel reported as reasoning.
    private func consumeGemma(tokenID: Int32, delta: String) throws -> [StructuredAssistantEvent] {
        let isControl = tokenID == tokenizer.channelStartID
            || tokenID == tokenizer.channelEndID
            || tokenID == tokenizer.toolCallStartID
            || tokenID == tokenizer.toolCallEndID
            || tokenID == tokenizer.toolResponseID
            || tokenID == tokenizer.toolResponseEndID
        var events: [StructuredAssistantEvent] = []
        if isControl, !delta.isEmpty, toolTokens == nil {
            events = gemmaRoute(delta)
        }
        if tokenID == tokenizer.channelStartID {
            label = ""
            channel = .label
            return events
        }
        if tokenID == tokenizer.channelEndID {
            trimsLeadingNewlines = channel == .thought
            channel = .visible
            return events
        }
        if parsesToolCalls, tokenID == tokenizer.toolCallStartID {
            guard toolTokens == nil else {
                failed = true
                throw ToolCallParserError.malformed
            }
            toolTokens = []
            return events
        }
        if parsesToolCalls, tokenID == tokenizer.toolCallEndID {
            guard let tokens = toolTokens else {
                failed = true
                throw ToolCallParserError.malformed
            }
            toolTokens = nil
            let text = tokenizer.decode(tokens, skipSpecialTokens: false)
            do {
                let call = try parseNamingAnyTool { tools in
                    try GemmaToolCallParser().parse(text, allowedTools: tools, id: idGenerator())
                }
                emittedCalls += 1
                return events + [.toolCall(call)]
            } catch {
                return events + (try unparsed(text, error))
            }
        }
        if tokenID == tokenizer.toolResponseID || tokenID == tokenizer.toolResponseEndID {
            return events
        }
        if toolTokens != nil {
            // In place, for the same reason as the ChatML path below.
            toolTokens?.append(tokenID)
            guard (toolTokens?.count ?? 0) * MemoryLayout<Int32>.size
                    <= GemmaToolCallParser.maximumBytes else {
                failed = true
                throw ToolCallParserError.oversized
            }
            return []
        }
        return gemmaRoute(delta)
    }

    private func gemmaRoute(_ delta: String) -> [StructuredAssistantEvent] {
        guard channel == .label else { return channelEvents(delta) }
        label += delta
        guard let newline = label.firstIndex(of: "\n") else { return [] }
        let name = label[..<newline].trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let rest = String(label[label.index(after: newline)...])
        label = ""
        channel = name == "final" || name == "answer" ? .visible : .thought
        return channelEvents(rest)
    }

    /// ChatML transitions: `<think>`…`</think>` carry reasoning, and
    /// `<tool_call>`…`</tool_call>` buffer tokens for the Qwen parser.
    /// Everything else streams in whichever channel is open.
    private func consumeChatML(tokenID: Int32, delta: String) throws -> [StructuredAssistantEvent] {
        if parsesToolCalls, let events = try consumeToolToken(tokenID: tokenID, delta: delta) {
            return events
        }
        if tokenID == tokenizer.thinkStartID {
            let prefix = try boundaryPrefix(delta, marker: "<think>")
            let events = channelEvents(prefix)
            channel = .thought
            trimsLeadingNewlines = false
            return events
        }
        if tokenID == tokenizer.thinkEndID {
            let prefix = try boundaryPrefix(delta, marker: "</think>")
            let events = channelEvents(prefix)
            trimsLeadingNewlines = channel == .thought
            channel = .visible
            return events
        }
        return channelEvents(delta)
    }

    /// A tool marker, or a token inside an open call; nil for anything else.
    private func consumeToolToken(tokenID: Int32,
                                  delta: String) throws -> [StructuredAssistantEvent]? {
        if tokenID == tokenizer.toolCallStartID {
            guard toolTokens == nil else {
                failed = true
                throw ToolCallParserError.malformed
            }
            let prefix = try boundaryPrefix(delta, marker: tokenizer.toolCallMarkers.start)
            let events = channelEvents(prefix)
            toolTokens = []
            return events
        }
        if tokenID == tokenizer.toolCallEndID {
            guard let tokens = toolTokens else {
                failed = true
                throw ToolCallParserError.malformed
            }
            _ = try boundaryPrefix(delta, marker: tokenizer.toolCallMarkers.end)
            toolTokens = nil
            let text = tokenizer.decode(tokens, skipSpecialTokens: false)
            do {
                if tokenizer.dialect == .lfm {
                    // One LFM2 block can hold several calls: `[f(a=1), g()]`.
                    let calls = try parseNamingAnyTool { tools in
                        try LFMToolCallParser().parse(text, allowedTools: tools, makeID: idGenerator)
                    }
                    emittedCalls += calls.count
                    return calls.map { .toolCall($0) }
                }
                if tokenizer.dialect == .flint {
                    let call = try parseNamingAnyTool { tools in
                        try FlintToolCallParser().parse(text, allowedTools: tools, id: idGenerator())
                    }
                    emittedCalls += 1
                    return [.toolCall(call)]
                }
                let call = try parseNamingAnyTool { tools in
                    try QwenToolCallParser().parse(text, allowedTools: tools, id: idGenerator())
                }
                emittedCalls += 1
                return [.toolCall(call)]
            } catch {
                return try unparsed(text, error)
            }
        }
        // Appended in place: a local copy (`var tokens = toolTokens`) left the
        // stored array sharing its storage, so every append copied the whole
        // body -- quadratic in a long tool call (upstream AUD-0100).
        guard toolTokens != nil else { return nil }
        toolTokens?.append(tokenID)
        guard (toolTokens?.count ?? 0) * MemoryLayout<Int32>.size
                <= max(QwenToolCallParser.maximumBytes,
                       max(LFMToolCallParser.maximumBytes, FlintToolCallParser.maximumBytes)) else {
            failed = true
            throw ToolCallParserError.oversized
        }
        return []
    }

    /// ThinkingMachines Inkling 2 transitions: `<|content_thinking|>`…`<|end_message|>`
    /// carry reasoning, and `<|content_invoke_tool_json|>`…`<|end_message|>` buffer tokens
    /// for the JSON tool-call parser. Special added tokens are swallowed.
    private func consumeInkling(tokenID: Int32, delta: String) throws -> [StructuredAssistantEvent] {
        if parsesToolCalls, let events = try consumeInklingToolToken(tokenID: tokenID, delta: delta) {
            return events
        }
        if tokenID == tokenizer.thinkStartID {
            afterMessageModel = false
            inklingToolHeader = ""
            var events: [StructuredAssistantEvent] = []
            if !delta.isEmpty { events += channelEvents(delta) }
            channel = .thought
            trimsLeadingNewlines = false
            return events
        }
        if channel == .thought && tokenID == tokenizer.thinkEndID {
            var events: [StructuredAssistantEvent] = []
            if !delta.isEmpty { events += channelEvents(delta) }
            channel = .visible
            trimsLeadingNewlines = true
            return events
        }
        if tokenID == inklingMessageModelID {
            var events: [StructuredAssistantEvent] = []
            if !delta.isEmpty { events += channelEvents(delta) }
            if parsesToolCalls {
                afterMessageModel = true
                inklingToolHeader = ""
            }
            return events
        }
        if tokenID == inklingContentTextID {
            var events: [StructuredAssistantEvent] = []
            if afterMessageModel {
                afterMessageModel = false
                if !inklingToolHeader.isEmpty {
                    events += channelEvents(inklingToolHeader)
                    inklingToolHeader = ""
                }
            }
            if !delta.isEmpty { events += channelEvents(delta) }
            return events
        }
        if tokenID == tokenizer.eosID || tokenID == tokenizer.channelEndID {
            var events: [StructuredAssistantEvent] = []
            if afterMessageModel && !inklingToolHeader.isEmpty {
                events += channelEvents(inklingToolHeader)
                inklingToolHeader = ""
                afterMessageModel = false
            }
            if !delta.isEmpty { events += channelEvents(delta) }
            return events
        }
        if afterMessageModel {
            inklingToolHeader += delta
            let couldBeTool = allowedTools.contains { $0.hasPrefix(inklingToolHeader) }
            if !couldBeTool {
                afterMessageModel = false
                let text = inklingToolHeader
                inklingToolHeader = ""
                return channelEvents(text)
            }
            return []
        }
        return channelEvents(delta)
    }

    private func consumeInklingToolToken(tokenID: Int32, delta: String) throws -> [StructuredAssistantEvent]? {
        if tokenID == tokenizer.toolCallStartID {
            guard toolTokens == nil else {
                failed = true
                throw ToolCallParserError.malformed
            }
            afterMessageModel = false
            inklingToolHeader = ""
            toolTokens = []
            return []
        }
        if tokenID == tokenizer.toolCallEndID, let tokens = toolTokens {
            toolTokens = nil
            let text = tokenizer.decode(tokens, skipSpecialTokens: false)
            do {
                let call = try parseNamingAnyTool { tools in
                    try InklingToolCallParser().parse(text, allowedTools: tools, id: idGenerator())
                }
                emittedCalls += 1
                return [.toolCall(call)]
            } catch {
                return try unparsed(text, error)
            }
        }
        guard var tokens = toolTokens else { return nil }
        tokens.append(tokenID)
        guard tokens.count * MemoryLayout<Int32>.size <= InklingToolCallParser.maximumBytes else {
            failed = true
            throw ToolCallParserError.oversized
        }
        toolTokens = tokens
        return []
    }

    /// Routes the detokenizer's final buffered bytes through the current
    /// channel: a thought's tail is reasoning, and an unfinished tool call's
    /// tail never becomes visible.
    public func consumeTail(_ text: String) throws -> [StructuredAssistantEvent] {
        guard !failed else { throw ToolCallParserError.malformed }
        guard toolTokens == nil else { return [] }
        if tokenizer.dialect == .gemma { return gemmaRoute(text) }
        if tokenizer.dialect == .inkling, afterMessageModel, !inklingToolHeader.isEmpty {
            let pending = inklingToolHeader + text
            inklingToolHeader = ""
            afterMessageModel = false
            return channelEvents(pending)
        }
        return channelEvents(text)
    }

    /// Runs one dialect's parser over a closed call, returning a call that
    /// names a tool the request did not offer instead of failing on it (see
    /// `UnknownToolCall`). The parser is run again with the name added, so the
    /// body is checked exactly as an offered tool's would be. A name a client
    /// could not send back in its history (`historyNamePattern`) is treated as
    /// a malformed body, which comes back as text.
    private func parseNamingAnyTool<Result>(
        _ parse: (Set<String>) throws -> Result
    ) throws -> Result {
        var tools = allowedTools
        var surfaced: [UnknownToolCall] = []
        while true {
            do {
                let result = try parse(tools)
                unknownToolCalls += surfaced
                return result
            } catch ToolCallParserError.unknownTool(let name) {
                // One LFM block can name several unknown tools; each pass adds
                // one, and a name already added cannot come back, so this ends.
                guard !tools.contains(name),
                      name.range(of: Self.historyNamePattern, options: .regularExpression) != nil
                else {
                    throw ToolCallParserError.malformed
                }
                tools.insert(name)
                surfaced.append(UnknownToolCall(name: name))
            }
        }
    }

    /// The tool names a request may carry in an assistant turn's history: the
    /// chat validator's rule. A call reported with any other name would make
    /// the client's next request fail.
    static let historyNamePattern = #"^[A-Za-z0-9_-]{1,64}$"#

    /// A closed tool call whose body failed to parse. A malformed body comes
    /// back as visible text and is recorded (`UnparsedToolCall`); an oversized
    /// body still fails the generation, as do the structural errors (a nested
    /// start, an end with no start, an unterminated call), which say the
    /// token stream itself is wrong rather than one call's text. A tool the
    /// request did not offer never reaches here: `parseNamingAnyTool` returns
    /// it as a call.
    private func unparsed(_ text: String, _ error: Error) throws -> [StructuredAssistantEvent] {
        guard let parserError = error as? ToolCallParserError,
              parserError == .malformed else {
            failed = true
            throw error
        }
        unparsedToolCalls.append(UnparsedToolCall(text: text))
        // Visible whatever channel is open: the point is that the client
        // shows it, and a call is never written inside a thought.
        let body = text.trimmingCharacters(in: .whitespacesAndNewlines)
        return body.isEmpty ? [] : [.content(body)]
    }

    private func boundaryPrefix(_ delta: String, marker: String) throws -> String {
        guard delta.hasSuffix(marker) else {
            failed = true
            throw ToolCallParserError.malformed
        }
        return String(delta.dropLast(marker.count))
    }

    private func channelEvents(_ text: String) -> [StructuredAssistantEvent] {
        switch channel {
        case .thought, .label:
            // `.label` never reaches here with text: `gemmaRoute` buffers it
            // until the channel name is known.
            return text.isEmpty ? [] : [.reasoning(text)]
        case .visible:
            var visible = Substring(text)
            if trimsLeadingNewlines {
                visible = visible.drop { $0 == "\n" }
                guard !visible.isEmpty else { return [] }
                trimsLeadingNewlines = false
            }
            return visible.isEmpty ? [] : [.content(String(visible))]
        }
    }

    public func finish() throws {
        guard !failed, toolTokens == nil else {
            throw ToolCallParserError.malformed
        }
    }

    public var hasToolCalls: Bool { emittedCalls > 0 }
}
