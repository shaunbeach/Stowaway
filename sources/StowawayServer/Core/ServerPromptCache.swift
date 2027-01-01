import Foundation
import Stowaway

public enum ServerPromptCacheMode: String, Codable, Sendable, Equatable {
    case off
    case singlePrefix = "single-prefix"
    case multiPrefix = "multi-prefix"
}

struct ServerPromptCacheDomain: Codable, Sendable, Equatable {
    let modelID: String
    let sourceSnapshotHash: String?
    let runtimeProfileHash: String
    let maximumContext: Int
    let kvStorage: String
    let fp16RingEnabled: Bool
    let templateSHA256: String
    /// The reasoning level the turns were rendered at, when a request named
    /// another than the session's; nil at the session's own. A continuation
    /// renders only its tail, so a turn may not continue one of another level,
    /// but a conversation held at its own level resumes like any other.
    var reasoning: String? = nil

    func at(_ reasoning: RequestReasoning?) -> ServerPromptCacheDomain {
        var domain = self
        domain.reasoning = reasoning.map {
            "\($0.thinkingMode.isEnabled ? "on" : "off"):\($0.effort?.rawValue ?? "default")"
        }
        return domain
    }
}

struct CachedAssistantTurn: Codable, Sendable, Equatable {
    let message: GFTokenizer.Message
    let rawStopReason: StopReason
}

struct ServerPromptCacheEntry: Codable, Sendable, Equatable {
    let id: UUID
    let domain: ServerPromptCacheDomain
    let inputMessages: [GFTokenizer.Message]
    let tools: [GFTokenizer.FunctionDefinition]
    let assistantTurn: CachedAssistantTurn
    let kvBackedTokenIDs: [Int32]
    let uncommittedBoundaryTokenIDs: [Int32]
    let kvPosition: Int
    /// SHA-256 of each image in the KV range, in order. The tokens cannot
    /// tell two images apart -- every image's placeholders are the same
    /// token -- so an entry matches only a request that starts with the same
    /// images. Nil for a text-only entry.
    var imageDigests: [String]? = nil
    /// Nil for a finished turn. `.systemPrefix` is a save point taken while a
    /// prompt was read, at (or, on Inkling 2, just before) the end of its
    /// system/developer messages and tools: its KV holds `kvBackedTokenIDs` exactly, with nothing left
    /// uncommitted, and it matches any later prompt that starts with those
    /// tokens -- a new conversation with the same system prompt and tools.
    var kind: ServerPromptCacheEntryKind? = nil
    /// Cached render of `inputMessages + [renderedThroughTurnAssistant]` with
    /// `tools`, populated on the first template-continuation match so repeated
    /// checks avoid re-running full-transcript Jinja + BPE renders.
    var renderedThroughTurnIDs: [Int32]? = nil
    var renderedThroughTurnAssistant: GFTokenizer.Message? = nil

    var isSystemPrefix: Bool { kind == .systemPrefix }
}

enum ServerPromptCacheEntryKind: String, Codable, Sendable, Equatable {
    case systemPrefix = "system-prefix"
}

enum ServerPromptCacheMatch: Sendable, Equatable {
    case miss
    case hit(entryID: UUID, effectivePromptIDs: [Int32], cachedPromptTokens: Int)
}

struct ServerPromptCachePublication: Sendable, Equatable {
    let entry: ServerPromptCacheEntry
    let evictedEntryIDs: [UUID]
}

struct ServerPromptCache: Sendable {
    private let maximumEntries: Int
    private(set) var entries: [ServerPromptCacheEntry]

    init(maximumEntries: Int = 1,
         entries: [ServerPromptCacheEntry] = []) {
        precondition(maximumEntries > 0, "maximumEntries must be positive")
        self.maximumEntries = maximumEntries
        // System-prefix save points are kept beside the turns, not counted
        // against them: a few turns of one conversation must not push out the
        // prefix every new conversation starts from.
        let turns = entries.filter { !$0.isSystemPrefix }.suffix(maximumEntries)
        let prefixes = entries.filter(\.isSystemPrefix).suffix(Self.maximumSystemPrefixEntries)
        self.entries = entries.filter { entry in
            turns.contains { $0.id == entry.id } || prefixes.contains { $0.id == entry.id }
        }
    }

    /// System-prefix save points kept at once, oldest out first.
    static let maximumSystemPrefixEntries = 2

    /// Whether a system-prefix save point for exactly `tokenIDs` is held.
    func hasSystemPrefix(domain: ServerPromptCacheDomain,
                         tools: [GFTokenizer.FunctionDefinition],
                         tokenIDs: [Int32]) -> Bool {
        entries.contains {
            $0.isSystemPrefix && $0.domain == domain && $0.tools == tools
                && $0.kvBackedTokenIDs == tokenIDs
        }
    }

    /// Records a system-prefix save point for a prompt that starts with
    /// `tokenIDs`: `leadingMessages` (its system/developer messages) rendered
    /// with `tools`, whole or (Inkling 2) less its last few tokens. Nil when
    /// one is already held.
    @discardableResult
    mutating func publishSystemPrefix(
        domain: ServerPromptCacheDomain,
        leadingMessages: [GFTokenizer.Message],
        tools: [GFTokenizer.FunctionDefinition],
        tokenIDs: [Int32]
    ) -> ServerPromptCachePublication? {
        guard !tokenIDs.isEmpty,
              !hasSystemPrefix(domain: domain, tools: tools, tokenIDs: tokenIDs) else {
            return nil
        }
        let entry = ServerPromptCacheEntry(
            id: UUID(),
            domain: domain,
            inputMessages: leadingMessages,
            tools: tools,
            // No turn was generated; the empty turn is never compared, because
            // a system prefix matches by its tokens alone.
            assistantTurn: CachedAssistantTurn(
                message: GFTokenizer.Message(role: .assistant, content: ""),
                rawStopReason: .endOfTurn),
            kvBackedTokenIDs: tokenIDs,
            uncommittedBoundaryTokenIDs: [],
            kvPosition: tokenIDs.count,
            kind: .systemPrefix)
        entries.append(entry)
        var evicted: [UUID] = []
        while entries.filter(\.isSystemPrefix).count > Self.maximumSystemPrefixEntries,
              let oldest = entries.firstIndex(where: \.isSystemPrefix) {
            evicted.append(entries.remove(at: oldest).id)
        }
        return ServerPromptCachePublication(entry: entry, evictedEntryIDs: evicted)
    }

    mutating func invalidate() {
        entries.removeAll(keepingCapacity: true)
    }

    mutating func remove(entryIDs: some Sequence<UUID>) {
        let removed = Set(entryIDs)
        guard !removed.isEmpty else { return }
        entries.removeAll { removed.contains($0.id) }
    }

    func entry(id: UUID) -> ServerPromptCacheEntry? {
        entries.first { $0.id == id }
    }

    @discardableResult
    mutating func publish(
        domain: ServerPromptCacheDomain,
        request: ValidatedChatRequest,
        content: String,
        calls: [ParsedToolCall],
        result: RawDecodeResult,
        stopStringFiltered: Bool = false,
        imageDigests: [String] = []
    ) -> ServerPromptCachePublication? {
        guard result.kvPosition == result.kvBackedTokenIDs.count,
              !result.kvBackedTokenIDs.isEmpty,
              result.uncommittedBoundaryTokenIDs.count == 1,
              !stopStringFiltered,
              result.reason == .endOfTurn
                || result.reason == .toolCalls
                || result.reason == .maxTokens else {
            return nil
        }
        let historicalCalls = calls.map {
            GFTokenizer.HistoricalToolCall(
                id: $0.id,
                name: $0.name,
                arguments: $0.arguments)
        }
        // A tool-call turn keeps the prose the model wrote before its calls
        // ("I'll read the file."): clients send it back with the calls, and
        // `assistantMatches` compares it.
        let assistant = GFTokenizer.Message(
            role: .assistant,
            content: content,
            toolCalls: historicalCalls)
        let entry = ServerPromptCacheEntry(
            id: UUID(),
            domain: domain,
            inputMessages: request.messages,
            tools: request.tools,
            assistantTurn: CachedAssistantTurn(
                message: assistant,
                rawStopReason: result.reason),
            kvBackedTokenIDs: result.kvBackedTokenIDs,
            uncommittedBoundaryTokenIDs: result.uncommittedBoundaryTokenIDs,
            kvPosition: result.kvPosition,
            imageDigests: imageDigests.isEmpty ? nil : imageDigests)
        var evicted = entries.filter {
            $0.domain == entry.domain
                && $0.kvBackedTokenIDs == entry.kvBackedTokenIDs
                && $0.tools == entry.tools
        }.map(\.id)
        entries.removeAll { evicted.contains($0.id) }
        entries.append(entry)
        while entries.filter({ !$0.isSystemPrefix }).count > maximumEntries,
              let oldest = entries.firstIndex(where: { !$0.isSystemPrefix }) {
            evicted.append(entries.remove(at: oldest).id)
        }
        return ServerPromptCachePublication(
            entry: entry,
            evictedEntryIDs: evicted)
    }

    mutating func match(
        domain: ServerPromptCacheDomain,
        request: ValidatedChatRequest,
        renderedPromptIDs: [Int32],
        templateRenderedPromptIDs: [Int32]? = nil,
        allowRenderedPromptIDsForTemplate: Bool = true,
        tokenizer: GFTokenizer,
        imageDigests: [String] = [],
        isUsable: (ServerPromptCacheEntry) -> Bool = { _ in true }
    ) -> ServerPromptCacheMatch {
        let resolvedTemplateFull: [Int32]? = templateRenderedPromptIDs
            ?? ((allowRenderedPromptIDsForTemplate && imageDigests.isEmpty) ? renderedPromptIDs : nil)
        var best: (index: Int, effective: [Int32], cached: Int)?
        for index in entries.indices {
            let entryImages = entries[index].imageDigests ?? []
            guard isUsable(entries[index]),
                  entries[index].domain == domain,
                  entries[index].tools == request.tools,
                  imageDigests.starts(with: entryImages),
                  entries[index].kvPosition == entries[index].kvBackedTokenIDs.count,
                  entries[index].kvPosition > 0,
                  entries[index].isSystemPrefix || entries[index].uncommittedBoundaryTokenIDs.count == 1,
                  let candidate = match(
                    entry: &entries[index],
                    request: request,
                    renderedPromptIDs: renderedPromptIDs,
                    templateRenderedPromptIDs: resolvedTemplateFull,
                    tokenizer: tokenizer) else { continue }
            if candidate.cached > (best?.cached ?? -1) {
                best = (index, candidate.effective, candidate.cached)
            }
        }
        guard let best else { return .miss }
        let matched = entries.remove(at: best.index)
        entries.append(matched)
        return .hit(
            entryID: matched.id,
            effectivePromptIDs: best.effective,
            cachedPromptTokens: best.cached)
    }

    private func match(
        entry: inout ServerPromptCacheEntry,
        request: ValidatedChatRequest,
        renderedPromptIDs: [Int32],
        templateRenderedPromptIDs: [Int32]?,
        tokenizer: GFTokenizer
    ) -> (effective: [Int32], cached: Int)? {
        if entry.isSystemPrefix {
            // A save point inside a prompt: every token of it is in the KV, so
            // a prompt that starts with it resumes there -- and must go past
            // it, since nothing would be left to read for the next token.
            guard entry.kvPosition == entry.kvBackedTokenIDs.count,
                  entry.kvPosition > 0,
                  renderedPromptIDs.count > entry.kvPosition,
                  renderedPromptIDs.starts(with: entry.kvBackedTokenIDs) else {
                return nil
            }
            return (renderedPromptIDs, entry.kvPosition)
        }
        guard entry.kvPosition == entry.kvBackedTokenIDs.count,
              entry.kvPosition > 0,
              entry.uncommittedBoundaryTokenIDs.count == 1 else {
            return nil
        }

        // S12: direct prefix hit. `>=` (not `>`) so an identical-prompt
        // replay whose render is exactly the entry's KV-backed prefix also
        // hits; the caller restores the entry state without extending it.
        if renderedPromptIDs.count >= entry.kvPosition,
           renderedPromptIDs.prefix(entry.kvPosition)
            .elementsEqual(entry.kvBackedTokenIDs) {
            return (renderedPromptIDs, entry.kvPosition)
        }

        let inputCount = entry.inputMessages.count
        guard request.messages.count > inputCount + 1,
              request.messages.prefix(inputCount)
                .elementsEqual(entry.inputMessages),
              assistantMatches(
                request.messages[inputCount],
                entry.assistantTurn.message) else {
            return nil
        }
        let continuation = Array(request.messages.dropFirst(inputCount + 1))

        if entry.assistantTurn.message.toolCalls.isEmpty {
            // Gemma has no manual renderer, so like an override it continues
            // through its template.
            if tokenizer.chatTemplateOverride != nil || tokenizer.dialect != .chatml {
                return matchTemplateTextContinuation(
                    entry: &entry,
                    request: request,
                    continuation: continuation,
                    templateRenderedPromptIDs: templateRenderedPromptIDs,
                    tokenizer: tokenizer)
            }
            return matchTextContinuation(
                entry: entry,
                continuation: continuation,
                tokenizer: tokenizer)
        }
        return matchToolContinuation(
            entry: &entry,
            request: request,
            continuation: continuation,
            templateRenderedPromptIDs: templateRenderedPromptIDs,
            tokenizer: tokenizer)
    }

    private func assistantMatches(
        _ incoming: GFTokenizer.Message,
        _ cached: GFTokenizer.Message
    ) -> Bool {
        guard incoming.role == .assistant,
              cached.role == .assistant,
              incoming.toolCalls == cached.toolCalls,
              incoming.toolCallID == cached.toolCallID,
              incoming.name == cached.name else {
            return false
        }
        if !cached.toolCalls.isEmpty {
            // Clients trim or keep the whitespace around the prose before a
            // call; the words are what the KV must agree with.
            let trim = { (text: String?) in
                (text ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            }
            return trim(incoming.content) == trim(cached.content)
        }
        return incoming.content == cached.content
    }

    private func matchTextContinuation(
        entry: ServerPromptCacheEntry,
        continuation: [GFTokenizer.Message],
        tokenizer: GFTokenizer
    ) -> (effective: [Int32], cached: Int)? {
        // S13: support multi-turn continuations by matching on the trailing
        // user message. The whole tail after the cached assistant turn is
        // re-encoded with the same text-only ChatML template used to render
        // the original prompt, so the prefill reproduces the request's render
        // byte-for-byte. Kept conservative: the tail must be plain text-only
        // turns (no tool calls/results or tool ids, which the text template
        // cannot represent) and must end in a user message so the generation
        // suffix applies.
        guard let last = continuation.last,
              last.role == .user,
              continuation.allSatisfy({
                  $0.role != .tool && $0.toolCallID == nil && $0.toolCalls.isEmpty
              }),
              entry.assistantTurn.rawStopReason == .endOfTurn
                || entry.assistantTurn.rawStopReason == .maxTokens,
              let renderedTail = try? tokenizer.encodeChatTail(continuation)
        else {
            return nil
        }
        // The bridge begins with the cached turn's closing <|im_end|>, then
        // the rendered tail (which includes the generation suffix).
        var bridge = [tokenizer.endOfTurnID] + renderedTail
        if entry.assistantTurn.rawStopReason == .maxTokens {
            // S14: the uncommitted boundary token (the last generated token,
            // never committed to KV) must be replayed first — but apply the
            // same first-token dedup as the endOfTurn branch so a bridge that
            // already begins with the boundary token is not doubled.
            if bridge.first != entry.uncommittedBoundaryTokenIDs.first {
                bridge = entry.uncommittedBoundaryTokenIDs + bridge
            }
        } else if bridge.first != entry.uncommittedBoundaryTokenIDs.first {
            return nil
        }
        return (entry.kvBackedTokenIDs + bridge, entry.kvPosition)
    }

    /// A text continuation under a chat-template override. The manual ChatML
    /// bridge `matchTextContinuation` builds mirrors the install's own
    /// template; under an override the tail is rendered by that template and
    /// verified against the full render instead (`encodeTemplateContinuation`),
    /// so a template that renders a user turn differently re-prefills rather
    /// than resuming on a prompt the model was never meant to see.
    /// Returns (and caches on `entry`) the template render of the conversation
    /// through the cached assistant turn when the incoming assistant message
    /// matches byte-for-byte. Avoids re-rendering the full prefix on repeated
    /// continuation checks.
    private func cachedThroughTurnIDs(
        entry: inout ServerPromptCacheEntry,
        request: ValidatedChatRequest,
        tokenizer: GFTokenizer
    ) -> [Int32]? {
        let turnCount = entry.inputMessages.count + 1
        guard request.messages.count >= turnCount else { return nil }
        let incomingAssistant = request.messages[entry.inputMessages.count]
        if let cached = entry.renderedThroughTurnIDs,
           entry.renderedThroughTurnAssistant == incomingAssistant {
            return cached
        }
        guard let rendered = try? tokenizer.encodeToolChat(
            messages: Array(request.messages.prefix(turnCount)),
            tools: request.tools) else {
            return nil
        }
        entry.renderedThroughTurnIDs = rendered
        entry.renderedThroughTurnAssistant = incomingAssistant
        return rendered
    }

    private func matchTemplateTextContinuation(
        entry: inout ServerPromptCacheEntry,
        request: ValidatedChatRequest,
        continuation: [GFTokenizer.Message],
        templateRenderedPromptIDs: [Int32]?,
        tokenizer: GFTokenizer
    ) -> (effective: [Int32], cached: Int)? {
        guard let last = continuation.last,
              last.role == .user,
              let boundary = entry.uncommittedBoundaryTokenIDs.first,
              let throughTurn = cachedThroughTurnIDs(
                entry: &entry, request: request, tokenizer: tokenizer),
              let bridge = try? tokenizer.encodeTemplateContinuation(
                cachedMessages: entry.inputMessages,
                incomingMessages: request.messages,
                tools: request.tools,
                renderedFull: templateRenderedPromptIDs,
                renderedThroughTurn: throughTurn) else {
            return nil
        }
        if bridge.first == boundary { return (entry.kvBackedTokenIDs + bridge, entry.kvPosition) }
        // A reply cut at its token limit: its last token never reached the KV,
        // so it is replayed before the turn is closed. Cut inside its thinking
        // there is no reply to continue, and the KV holds a block the render
        // does not.
        guard entry.assistantTurn.rawStopReason == .maxTokens else { return nil }
        let generated = entry.kvBackedTokenIDs + [boundary]
        if let open = tokenizer.thinkStartID, let close = tokenizer.thinkEndID,
           let lastMark = generated.last(where: { $0 == open || $0 == close }), lastMark == open {
            return nil
        }
        return (generated + bridge, entry.kvPosition)
    }

    private func matchToolContinuation(
        entry: inout ServerPromptCacheEntry,
        request: ValidatedChatRequest,
        continuation: [GFTokenizer.Message],
        templateRenderedPromptIDs: [Int32]?,
        tokenizer: GFTokenizer
    ) -> (effective: [Int32], cached: Int)? {
        // The results come first, in the order of the calls. What follows them
        // (a client's note, a screenshot sent as a user message, a turn the
        // user stopped) is rendered by the template with them, and the bridge
        // is verified against the whole render either way.
        let calls = entry.assistantTurn.message.toolCalls
        guard entry.assistantTurn.rawStopReason == .toolCalls,
              continuation.count >= calls.count,
              continuation.last?.role != .assistant,
              zip(continuation, calls).allSatisfy({ message, call in
                  message.role == .tool
                    && message.toolCallID == call.id
                    && (message.name == nil || message.name == call.name)
                    && message.content != nil
                    && message.toolCalls.isEmpty
              }) else {
            return nil
        }
        let throughTurn = cachedThroughTurnIDs(
            entry: &entry, request: request, tokenizer: tokenizer)
        guard let bridge = try? tokenizer.encodeToolResultContinuation(
            cachedMessages: entry.inputMessages,
            assistant: entry.assistantTurn.message,
            incomingMessages: request.messages,
            tools: request.tools,
            renderedFull: templateRenderedPromptIDs,
            renderedThroughTurn: throughTurn),
              bridge.first == entry.uncommittedBoundaryTokenIDs.first else {
            return nil
        }
        return (entry.kvBackedTokenIDs + bridge, entry.kvPosition)
    }
}
