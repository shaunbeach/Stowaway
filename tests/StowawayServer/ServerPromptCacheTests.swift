import Foundation
import Testing

@testable import Stowaway
@testable import StowawayServerCore

@Suite("Server prompt cache")
struct ServerPromptCacheTests {
    private let domain = ServerPromptCacheDomain(
        modelID: "model",
        sourceSnapshotHash: "snapshot",
        runtimeProfileHash: "profile",
        maximumContext: 16_384,
        kvStorage: "fp16",
        fp16RingEnabled: true,
        templateSHA256: "template")

    @Test func textContinuationUsesActualGeneratedHistoryAndOnlyPrefillsSuffix() async throws {
        let tokenizer = try await GFTokenizer.load(from: TokenizerFixture.folder())
        let initial = request(messages: [
            GFTokenizer.Message(role: .user, content: "first"),
        ])
        let initialPrompt = tokenizer.encode(
            try tokenizer.applyChatTemplate(initial.messages),
            addBOS: false)
        let generated = tokenizer.encode("answer", addBOS: false)
        let kvBacked = initialPrompt + generated
        var cache = ServerPromptCache()
        cache.publish(
            domain: domain,
            request: initial,
            content: "answer",
            calls: [],
            result: rawResult(
                prompt: initialPrompt,
                kvBacked: kvBacked,
                boundary: tokenizer.endOfTurnID,
                reason: .endOfTurn))

        let continuation = request(messages: initial.messages + [
            GFTokenizer.Message(role: .assistant, content: "answer"),
            GFTokenizer.Message(role: .user, content: "second"),
        ])
        let rendered = tokenizer.encode(
            try tokenizer.applyChatTemplate(continuation.messages),
            addBOS: false)
        let match = cache.match(
            domain: domain,
            request: continuation,
            renderedPromptIDs: rendered,
            tokenizer: tokenizer)

        guard case .hit(_, let effective, let cached) = match else {
            Issue.record("expected text continuation hit")
            return
        }
        let bridge = (try tokenizer.encodeTextContinuation(userContent: "second"))
        #expect(cached == kvBacked.count)
        #expect(effective == kvBacked + bridge)
        #expect(!rendered.prefix(kvBacked.count).elementsEqual(kvBacked))
        #expect(effective[cached] == tokenizer.endOfTurnID)
    }

    /// Every image's placeholders are the same tokens, so an entry holding
    /// images matches only a request that starts with the same images, in the
    /// same order: a follow-up about the same picture resumes, a different
    /// picture with an identical prompt does not, and text alone never lands
    /// on an image entry.
    @Test func anEntryWithImagesMatchesOnlyTheSameImages() async throws {
        let tokenizer = try await GFTokenizer.load(from: TokenizerFixture.folder())
        let initial = request(messages: [
            GFTokenizer.Message(role: .user, content: "look"),
        ])
        let prompt = tokenizer.encode(try tokenizer.applyChatTemplate(initial.messages), addBOS: false)
        let kvBacked = prompt + tokenizer.encode("a cat", addBOS: false)
        var cache = ServerPromptCache()
        cache.publish(
            domain: domain, request: initial, content: "a cat", calls: [],
            result: rawResult(prompt: prompt, kvBacked: kvBacked,
                              boundary: tokenizer.endOfTurnID, reason: .endOfTurn),
            imageDigests: ["cat"])
        #expect(cache.entries.first?.imageDigests == ["cat"])

        let followUp = request(messages: initial.messages + [
            GFTokenizer.Message(role: .assistant, content: "a cat"),
            GFTokenizer.Message(role: .user, content: "what colour?"),
        ])
        let rendered = tokenizer.encode(try tokenizer.applyChatTemplate(followUp.messages), addBOS: false)
        func match(_ digests: [String]) -> ServerPromptCacheMatch {
            cache.match(domain: domain, request: followUp, renderedPromptIDs: rendered,
                        tokenizer: tokenizer, imageDigests: digests)
        }
        guard case .hit(_, _, let cached) = match(["cat"]) else {
            Issue.record("the same image should resume")
            return
        }
        #expect(cached == kvBacked.count)
        #expect(match(["cat", "dog"]) != .miss)   // a new image later in the tail
        #expect(match(["dog"]) == .miss)          // another picture, same words
        #expect(match([]) == .miss)               // no image at all
    }

    /// A text entry has no images to disagree with; a request with images
    /// may resume on it (the images then come after the cached prefix).
    @Test func aTextEntryStillMatchesARequestWithLaterImages() async throws {
        let tokenizer = try await GFTokenizer.load(from: TokenizerFixture.folder())
        let initial = request(messages: [GFTokenizer.Message(role: .user, content: "hi")])
        let prompt = tokenizer.encode(try tokenizer.applyChatTemplate(initial.messages), addBOS: false)
        let kvBacked = prompt + tokenizer.encode("hello", addBOS: false)
        var cache = ServerPromptCache()
        cache.publish(
            domain: domain, request: initial, content: "hello", calls: [],
            result: rawResult(prompt: prompt, kvBacked: kvBacked,
                              boundary: tokenizer.endOfTurnID, reason: .endOfTurn))
        #expect(cache.entries.first?.imageDigests == nil)
        let next = request(messages: initial.messages + [
            GFTokenizer.Message(role: .assistant, content: "hello"),
            GFTokenizer.Message(role: .user, content: "see this"),
        ])
        let rendered = tokenizer.encode(try tokenizer.applyChatTemplate(next.messages), addBOS: false)
        #expect(cache.match(domain: domain, request: next, renderedPromptIDs: rendered,
                            tokenizer: tokenizer, imageDigests: ["cat"]) != .miss)
    }

    /// Entries written before images were cached decode as text entries.
    @Test func anEntryWithoutDigestsDecodesAsText() throws {
        let entry = ServerPromptCacheEntry(
            id: UUID(), domain: domain, inputMessages: [], tools: [],
            assistantTurn: CachedAssistantTurn(
                message: GFTokenizer.Message(role: .assistant, content: "x"), rawStopReason: .endOfTurn),
            kvBackedTokenIDs: [1, 2], uncommittedBoundaryTokenIDs: [3], kvPosition: 2)
        let data = try JSONEncoder().encode(entry)
        #expect(!String(decoding: data, as: UTF8.self).contains("imageDigests"))
        let decoded = try JSONDecoder().decode(ServerPromptCacheEntry.self, from: data)
        #expect(decoded.imageDigests == nil)
        #expect(decoded == entry)
    }

    /// A snapshot carries a Qwen image prompt's rotary offset and whether its
    /// KV holds images; one written before that decodes as a text sequence.
    @Test func snapshotDescriptorCarriesImageStateAndReadsOldOnes() throws {
        let image = InferenceStateSnapshotDescriptor(
            position: 10, kvSegmentLengths: [4], gdnSegmentLengths: [], payloadBytes: 4,
            ropePositionOffset: -37, holdsImages: true)
        let roundTrip = try JSONDecoder().decode(
            InferenceStateSnapshotDescriptor.self, from: JSONEncoder().encode(image))
        #expect(roundTrip.ropePositionOffset == -37 && roundTrip.holdsImages == true)
        let text = InferenceStateSnapshotDescriptor(
            position: 10, kvSegmentLengths: [4], gdnSegmentLengths: [], payloadBytes: 4,
            ropePositionOffset: 0, holdsImages: false)
        #expect(text.ropePositionOffset == nil && text.holdsImages == nil)
        let old = #"{"version":1,"position":10,"kvSegmentLengths":[4],"gdnSegmentLengths":[],"payloadBytes":4}"#
        let decoded = try JSONDecoder().decode(InferenceStateSnapshotDescriptor.self, from: Data(old.utf8))
        #expect(decoded == text)
    }

    /// An agent loop: the model writes a line of prose, calls a tool, and the
    /// client sends the turn back (prose included) with the result. The KV
    /// holds the turn as generated -- reasoning and all -- so the request's
    /// render is not a token prefix of it; the tool continuation resumes from
    /// the KV and prefills only the tool response and the generation prompt.
    @Test func toolContinuationResumesAfterAToolCallTurnWithProse() async throws {
        let tokenizer = try await GFTokenizer.load(
            from: TokenizerFixture.folder(), thinkingMode: .on)
        let tools = [GFTokenizer.FunctionDefinition(
            name: "read", description: "Read a file",
            parameters: .object(["type": .string("object")]))]
        let initial = request(messages: [
            GFTokenizer.Message(role: .system, content: "Be brief."),
            GFTokenizer.Message(role: .user, content: "Read a.txt"),
        ], tools: tools)
        let prompt = try tokenizer.encodeToolChat(messages: initial.messages, tools: tools)
        // What the model generated: its reasoning, the prose, the call.
        let generated = tokenizer.encode(
            "long private reasoning</think>\n\nI'll read it.\n\n<tool_call>read</tool_call>",
            addBOS: false)
        let kvBacked = prompt + generated
        var cache = ServerPromptCache()
        cache.publish(
            domain: domain, request: initial,
            content: "I'll read it.\n\n",
            calls: [ParsedToolCall(id: "call_1", name: "read",
                                   arguments: .object(["path": .string("a.txt")]),
                                   argumentsJSON: "{\"path\":\"a.txt\"}")],
            result: rawResult(prompt: prompt, kvBacked: kvBacked,
                              boundary: tokenizer.endOfTurnID, reason: .toolCalls))

        let next = request(messages: initial.messages + [
            GFTokenizer.Message(role: .assistant, content: "I'll read it.", toolCalls: [
                .init(id: "call_1", name: "read", arguments: .object(["path": .string("a.txt")])),
            ]),
            GFTokenizer.Message(role: .tool, content: "hello", toolCallID: "call_1"),
        ], tools: tools)
        let rendered = try tokenizer.encodeToolChat(messages: next.messages, tools: tools)
        let match = cache.match(domain: domain, request: next,
                                renderedPromptIDs: rendered, tokenizer: tokenizer)
        guard case .hit(_, let effective, let cached) = match else {
            Issue.record("expected a tool continuation hit")
            return
        }
        #expect(cached == kvBacked.count)
        #expect(effective.prefix(kvBacked.count).elementsEqual(kvBacked))
        #expect(effective[cached] == tokenizer.endOfTurnID)
        #expect(tokenizer.decode(Array(effective[cached...]), skipSpecialTokens: false)
            .contains("hello"))

        // A client may follow the result with its own messages (a screenshot
        // sent as a user turn, a note). A template that renders the turn the
        // same with them resumes (Inkling 2); Qwen's drops the turn's think
        // block once a user message follows, so the bridge is refused, not
        // spliced onto a KV that holds something else.
        let bridged = request(messages: next.messages + [
            GFTokenizer.Message(role: .assistant, content: "Looking at it."),
            GFTokenizer.Message(role: .user, content: "Here is the picture."),
        ], tools: tools)
        #expect(cache.match(domain: domain, request: bridged,
                            renderedPromptIDs: try tokenizer.encodeToolChat(
                                messages: bridged.messages, tools: tools),
                            tokenizer: tokenizer) == .miss)
        // Not a request for a reply: the last message is the assistant's.
        let unfinished = request(messages: Array(bridged.messages.dropLast()), tools: tools)
        #expect(cache.match(domain: domain, request: unfinished,
                            renderedPromptIDs: try tokenizer.encodeToolChat(
                                messages: unfinished.messages, tools: tools),
                            tokenizer: tokenizer) == .miss)

        // Different prose than the model wrote: the KV does not hold it, so miss.
        let edited = request(messages: initial.messages + [
            GFTokenizer.Message(role: .assistant, content: "Something else.", toolCalls: [
                .init(id: "call_1", name: "read", arguments: .object(["path": .string("a.txt")])),
            ]),
            GFTokenizer.Message(role: .tool, content: "hello", toolCallID: "call_1"),
        ], tools: tools)
        let editedRender = try tokenizer.encodeToolChat(messages: edited.messages, tools: tools)
        #expect(cache.match(domain: domain, request: edited,
                            renderedPromptIDs: editedRender, tokenizer: tokenizer) == .miss)
    }

    @Test func mismatchedLineageDomainAndUnsafeStopsMiss() async throws {
        let tokenizer = try await GFTokenizer.load(from: TokenizerFixture.folder())
        let initial = request(messages: [
            GFTokenizer.Message(role: .user, content: "first"),
        ])
        let prompt = tokenizer.encode(
            try tokenizer.applyChatTemplate(initial.messages),
            addBOS: false)
        var cache = ServerPromptCache()

        for reason in [StopReason.stopString, .eos] {
            let publication = cache.publish(
                domain: domain,
                request: initial,
                content: "answer",
                calls: [],
                result: rawResult(
                    prompt: prompt,
                    kvBacked: prompt,
                    boundary: tokenizer.eosID,
                    reason: reason))
            // Unsafe stop reasons must not publish a cacheable entry
            // (S17). `publish` returns nil when the entry is rejected.
            #expect(publication == nil)
        }

        cache.publish(
            domain: domain,
            request: initial,
            content: "answer",
            calls: [],
            result: rawResult(
                prompt: prompt,
                kvBacked: prompt + tokenizer.encode("answer", addBOS: false),
                boundary: tokenizer.endOfTurnID,
                reason: .endOfTurn))
        let changed = request(messages: [
            GFTokenizer.Message(role: .user, content: "changed"),
            GFTokenizer.Message(role: .assistant, content: "answer"),
            GFTokenizer.Message(role: .user, content: "second"),
        ])
        let rendered = tokenizer.encode(
            try tokenizer.applyChatTemplate(changed.messages),
            addBOS: false)
        #expect(cache.match(
            domain: domain,
            request: changed,
            renderedPromptIDs: rendered,
            tokenizer: tokenizer) == .miss)
    }

    @Test func tailCompletedStopStringDoesNotPublishPrefix() async throws {
        let tokenizer = try await GFTokenizer.load(from: TokenizerFixture.folder())
        let initial = request(messages: [
            GFTokenizer.Message(role: .user, content: "first"),
        ])
        let prompt = tokenizer.encode(
            try tokenizer.applyChatTemplate(initial.messages),
            addBOS: false)
        var matcher = StreamingStopMatcher(stops: ["🌳stop"])
        #expect(matcher.push("answer 🌳") == "answer ")
        #expect(matcher.push("stop") == "")
        #expect(matcher.isStopped)

        var cache = ServerPromptCache()
        let publication = cache.publish(
            domain: domain,
            request: initial,
            content: "answer ",
            calls: [],
            result: rawResult(
                prompt: prompt,
                kvBacked: prompt,
                boundary: tokenizer.endOfTurnID,
                reason: .endOfTurn),
            stopStringFiltered: matcher.isStopped)
        // A stop-string-filtered tail must not be published as a cacheable
        // entry: the cached KV would resume from a partial stop string (S17).
        #expect(publication == nil)
    }

    @Test func multiPrefixChoosesLongestExactPrefixAndUsesLRUEviction() async throws {
        let tokenizer = try await GFTokenizer.load(from: TokenizerFixture.folder())
        let initial = request(messages: [
            GFTokenizer.Message(role: .user, content: "first"),
        ])
        var cache = ServerPromptCache(maximumEntries: 2)
        let shortPublication = cache.publish(
            domain: domain,
            request: initial,
            content: "short",
            calls: [],
            result: rawResult(
                prompt: [1, 2],
                kvBacked: [1, 2],
                boundary: tokenizer.endOfTurnID,
                reason: .endOfTurn))
        let short = try #require(shortPublication)
        let longPublication = cache.publish(
            domain: domain,
            request: initial,
            content: "long",
            calls: [],
            result: rawResult(
                prompt: [1, 2, 3],
                kvBacked: [1, 2, 3],
                boundary: tokenizer.endOfTurnID,
                reason: .endOfTurn))
        let long = try #require(longPublication)

        let match = cache.match(
            domain: domain,
            request: initial,
            renderedPromptIDs: [1, 2, 3, 4],
            tokenizer: tokenizer)
        #expect(match == .hit(
            entryID: long.entry.id,
            effectivePromptIDs: [1, 2, 3, 4],
            cachedPromptTokens: 3))

        let newestPublication = cache.publish(
            domain: domain,
            request: initial,
            content: "newest",
            calls: [],
            result: rawResult(
                prompt: [9],
                kvBacked: [9],
                boundary: tokenizer.endOfTurnID,
                reason: .endOfTurn))
        let newest = try #require(newestPublication)
        #expect(newest.evictedEntryIDs == [short.entry.id])
        #expect(cache.entries.map(\.id) == [long.entry.id, newest.entry.id])
    }

    /// An identical-prompt replay of a published entry reports the ENTIRE
    /// prompt as cached (`cachedPromptTokens == rendered.count`): at the
    /// session layer (S12) that leaves nothing to prefill, which is what
    /// "a prompt-cache hit short-circuits prefill" means. The end-to-end
    /// resume-path half of that contract lives inside `ServerModelSession`
    /// (its private init and hardcoded production-arch load make it
    /// untestable with the synthetic toy); this pins the cache layer's half.
    @Test func identicalReplayReportsEntirePromptAsCached() async throws {
        let tokenizer = try await GFTokenizer.load(from: TokenizerFixture.folder())
        let initial = request(messages: [
            GFTokenizer.Message(role: .user, content: "first"),
        ])
        let prompt = tokenizer.encode(
            try tokenizer.applyChatTemplate(initial.messages),
            addBOS: false)
        var cache = ServerPromptCache()
        let publication = cache.publish(
            domain: domain,
            request: initial,
            content: "answer",
            calls: [],
            result: rawResult(
                prompt: prompt,
                kvBacked: prompt,
                boundary: tokenizer.endOfTurnID,
                reason: .endOfTurn))
        let entry = try #require(publication)

        let match = cache.match(
            domain: domain,
            request: initial,
            renderedPromptIDs: prompt,
            tokenizer: tokenizer)
        #expect(match == .hit(
            entryID: entry.entry.id,
            effectivePromptIDs: prompt,
            cachedPromptTokens: prompt.count))
    }

    /// Regression: the cache keys on the post-strip view of a request, so a
    /// "<model>-fast" continuation re-renders its tail through CLIStrip too.
    /// Keying on the raw request instead produced a bridge that still carried
    /// the CLI's <system-reminder> scaffolding — an unstripped tail spliced
    /// onto a stripped prefix, so the cached turn silently lost the alias's
    /// strip and stopped reproducing a fresh prefill of the same request.
    @Test func strippedContinuationBridgeDropsReminderScaffolding() async throws {
        let tokenizer = try await GFTokenizer.load(from: TokenizerFixture.folder())
        let bloat = GFTokenizer.Message(role: .system, content: "you are an agent")
        let rawFirst = GFTokenizer.Message(
            role: .user,
            content: "first<system-reminder>\ncwd is /tmp\n</system-reminder>")
        let rawSecond = GFTokenizer.Message(
            role: .user,
            content: "second<system-reminder>\nfile changed\n</system-reminder>")

        // Turn 1, exactly as ServerInference composes it: strip, then key the
        // cache on the filtered view that was actually encoded.
        let firstStrip = CLIStrip.filter(messages: [bloat, rawFirst], tools: [])
        let initial = request(messages: [bloat, rawFirst])
            .replacingMessages(firstStrip.messages, tools: firstStrip.tools)
        #expect(initial.messages.map(\.content) == ["first"])

        let initialPrompt = tokenizer.encode(
            try tokenizer.applyChatTemplate(initial.messages),
            addBOS: false)
        let kvBacked = initialPrompt + tokenizer.encode("answer", addBOS: false)
        var cache = ServerPromptCache()
        cache.publish(
            domain: domain,
            request: initial,
            content: "answer",
            calls: [],
            result: rawResult(
                prompt: initialPrompt,
                kvBacked: kvBacked,
                boundary: tokenizer.endOfTurnID,
                reason: .endOfTurn))

        // Turn 2 arrives with the bloat and both reminder blocks intact.
        let rawContinuation = [
            bloat,
            rawFirst,
            GFTokenizer.Message(role: .assistant, content: "answer"),
            rawSecond,
        ]
        let secondStrip = CLIStrip.filter(messages: rawContinuation, tools: [])
        let continuation = request(messages: rawContinuation)
            .replacingMessages(secondStrip.messages, tools: secondStrip.tools)
        let rendered = tokenizer.encode(
            try tokenizer.applyChatTemplate(continuation.messages),
            addBOS: false)
        let match = cache.match(
            domain: domain,
            request: continuation,
            renderedPromptIDs: rendered,
            tokenizer: tokenizer)

        guard case .hit(_, let effective, let cached) = match else {
            Issue.record("expected text continuation hit on the stripped view")
            return
        }
        // The bridge is the *stripped* user turn; the reminder block never
        // reaches the model, and the raw turn would have produced a longer one.
        #expect(cached == kvBacked.count)
        #expect(effective == kvBacked
            + (try tokenizer.encodeTextContinuation(userContent: "second")))
        #expect(effective != kvBacked
            + (try tokenizer.encodeTextContinuation(userContent: rawSecond.content ?? "")))

        // And the shape of the defect this guards: an entry keyed on the raw
        // messages still describes a KV range prefilled from the *stripped*
        // ones, so its continuation bridge carries the reminder block — an
        // unstripped tail on a stripped prefix.
        var rawKeyed = ServerPromptCache()
        rawKeyed.publish(
            domain: domain,
            request: request(messages: [bloat, rawFirst]),
            content: "answer",
            calls: [],
            result: rawResult(
                prompt: initialPrompt,
                kvBacked: kvBacked,
                boundary: tokenizer.endOfTurnID,
                reason: .endOfTurn))
        let rawMatch = rawKeyed.match(
            domain: domain,
            request: request(messages: rawContinuation),
            renderedPromptIDs: rendered,
            tokenizer: tokenizer)
        guard case .hit(_, let rawEffective, _) = rawMatch else {
            Issue.record("expected the raw-keyed cache to still hit")
            return
        }
        #expect(rawEffective == kvBacked
            + (try tokenizer.encodeTextContinuation(userContent: rawSecond.content ?? "")))
        #expect(rawEffective != effective)
    }

    /// The post-strip view swaps only the messages and tools; every other
    /// validated field must survive, or the cached turn would silently change
    /// sampling or streaming behavior.
    /// A system-prefix save point matches by its tokens: any prompt that
    /// starts with them and goes past them resumes there, whatever comes
    /// after; one that stops at them, or differs inside them, does not.
    @Test func aSystemPrefixMatchesAnyLongerPromptThatStartsWithIt() async throws {
        let tokenizer = try await GFTokenizer.load(from: TokenizerFixture.folder())
        let system = [GFTokenizer.Message(role: .system, content: "rules")]
        let prefix: [Int32] = Array(1...40)
        var cache = ServerPromptCache(maximumEntries: 4)
        let published = cache.publishSystemPrefix(domain: domain, leadingMessages: system,
                                                  tools: [], tokenIDs: prefix)
        #expect(published != nil)
        #expect(cache.publishSystemPrefix(domain: domain, leadingMessages: system,
                                          tools: [], tokenIDs: prefix) == nil,
                "the same prefix is not saved twice")
        #expect(cache.hasSystemPrefix(domain: domain, tools: [], tokenIDs: prefix))

        let newChat = request(messages: system + [GFTokenizer.Message(role: .user, content: "hi")])
        let longer = prefix + [500, 501, 502]
        guard case .hit(let id, let effective, let cached) = cache.match(
            domain: domain, request: newChat, renderedPromptIDs: longer,
            tokenizer: tokenizer) else {
            Issue.record("expected a system-prefix hit")
            return
        }
        #expect(id == published?.entry.id)
        #expect(cached == prefix.count)
        #expect(effective == longer)

        // Exactly the prefix leaves nothing to read; a change inside it misses;
        // different tools miss.
        #expect(cache.match(domain: domain, request: newChat, renderedPromptIDs: prefix,
                            tokenizer: tokenizer) == .miss)
        var changed = longer
        changed[10] = 999
        #expect(cache.match(domain: domain, request: newChat, renderedPromptIDs: changed,
                            tokenizer: tokenizer) == .miss)
        let tool = GFTokenizer.FunctionDefinition(name: "t", description: "d",
                                                  parameters: .object([:]))
        #expect(cache.match(domain: domain, request: request(messages: newChat.messages, tools: [tool]),
                            renderedPromptIDs: longer,
                            tokenizer: tokenizer) == .miss)
    }

    /// Inkling 2's save point lands on a query-tile boundary with enough
    /// tokens after it for the matrix projection, whatever prompt follows the
    /// system part. Other families save at the end of it.
    @Test func inklingSystemSavePointsKeepTheOutputOfAOnePieceRead() {
        for shared in ServerModelSession.systemCheckpointMinimumTokens...2_100 {
            let position = ServerModelSession.systemCheckpointPosition(
                sharedTokens: shared, family: .inkling2)
            #expect(position % 8 == 0)
            // The shortest prompt that can resume there is one token longer
            // than the system part.
            #expect(shared + 1 - position >= 32)
            #expect(shared - position <= 39, "no more is read again than the rule needs")
            #expect(ServerModelSession.systemCheckpointIsExact(
                position: position, promptTokens: shared + 1, family: .inkling2))
            #expect(ServerModelSession.systemCheckpointPosition(
                sharedTokens: shared, family: .qwen38flash) == shared)
        }
        #expect(ServerModelSession.systemCheckpointPosition(sharedTokens: 1_502, family: .inkling2) == 1_464)
        #expect(ServerModelSession.systemCheckpointPosition(sharedTokens: 1_504, family: .inkling2) == 1_472)
    }

    /// A save point an older build left on disk is used only where it keeps
    /// the output: on a tile boundary, with 32 tokens or more to read.
    @Test func inklingPassesOverSavePointsThatWouldChangeTheOutput() {
        func exact(_ position: Int, _ prompt: Int, _ family: ModelFamily = .inkling2) -> Bool {
            ServerModelSession.systemCheckpointIsExact(
                position: position, promptTokens: prompt, family: family)
        }
        #expect(exact(1_504, 1_536))
        #expect(!exact(1_504, 1_535))
        #expect(!exact(1_502, 1_806))
        #expect(exact(1_502, 1_503, .qwen38flash))
    }

    /// An entry the caller cannot resume (no snapshot, not live) is passed
    /// over for the next best one instead of being chosen and failing.
    @Test func anUnusableEntryFallsThroughToTheNextBest() async throws {
        let tokenizer = try await GFTokenizer.load(from: TokenizerFixture.folder())
        let system = [GFTokenizer.Message(role: .system, content: "rules")]
        var cache = ServerPromptCache(maximumEntries: 4)
        let short = cache.publishSystemPrefix(domain: domain, leadingMessages: system,
                                              tools: [], tokenIDs: [1, 2, 3])
        let long = cache.publishSystemPrefix(domain: domain, leadingMessages: system,
                                             tools: [], tokenIDs: [1, 2, 3, 4, 5])
        let newChat = request(messages: system + [GFTokenizer.Message(role: .user, content: "hi")])
        let prompt: [Int32] = [1, 2, 3, 4, 5, 6, 7]
        guard case .hit(let first, _, 5) = cache.match(
            domain: domain, request: newChat, renderedPromptIDs: prompt, tokenizer: tokenizer) else {
            Issue.record("expected the longer prefix"); return
        }
        #expect(first == long?.entry.id)
        guard case .hit(let second, _, 3) = cache.match(
            domain: domain, request: newChat, renderedPromptIDs: prompt, tokenizer: tokenizer,
            isUsable: { $0.id != long?.entry.id }) else {
            Issue.record("expected the shorter prefix"); return
        }
        #expect(second == short?.entry.id)
    }

    /// A runner that cannot restore a snapshot (Qwen4 with the DFlash drafter) is
    /// offered only its live entry. Before, a longer, older entry with a
    /// snapshot on disk outranked the live one, its restore was refused, and
    /// the request re-read the whole prompt.
    @Test func aRunnerThatCannotRestoreResumesOnlyFromItsLiveEntry() async throws {
        let tokenizer = try await GFTokenizer.load(from: TokenizerFixture.folder())
        let system = [GFTokenizer.Message(role: .system, content: "rules")]
        var cache = ServerPromptCache(maximumEntries: 4)
        let livePublication = cache.publishSystemPrefix(
            domain: domain, leadingMessages: system, tools: [], tokenIDs: [1, 2, 3])
        let olderPublication = cache.publishSystemPrefix(
            domain: domain, leadingMessages: system, tools: [], tokenIDs: [1, 2, 3, 4, 5])
        let live = try #require(livePublication).entry
        let older = try #require(olderPublication).entry
        let newChat = request(messages: system + [GFTokenizer.Message(role: .user, content: "hi")])
        let prompt: [Int32] = [1, 2, 3, 4, 5, 6, 7]
        func match(restores: Bool, liveID: UUID?, livePosition: Int) -> ServerPromptCacheMatch {
            cache.match(domain: domain, request: newChat, renderedPromptIDs: prompt,
                        tokenizer: tokenizer, isUsable: {
                ServerModelSession.isResumable($0, liveEntryID: liveID, livePosition: livePosition,
                                               restoresSnapshots: restores,
                                               hasSnapshot: { _ in true })
            })
        }

        // A runner that restores takes the longest entry, live or not.
        guard case .hit(let chosen, _, 5) = match(restores: true, liveID: live.id,
                                                   livePosition: 3) else {
            Issue.record("expected the longer saved entry"); return
        }
        #expect(chosen == older.id)
        // One that cannot takes the live entry, though a longer one has a snapshot.
        guard case .hit(let resumed, _, 3) = match(restores: false, liveID: live.id,
                                                    livePosition: 3) else {
            Issue.record("expected the live entry"); return
        }
        #expect(resumed == live.id)
        // And reads from scratch when nothing is live at that entry's position.
        #expect(match(restores: false, liveID: live.id, livePosition: 4) == .miss)
        #expect(match(restores: false, liveID: nil, livePosition: 3) == .miss)
    }

    /// Turns of one conversation do not push out the system prefixes, and the
    /// prefixes keep their own small limit.
    @Test func systemPrefixesAreKeptApartFromTurns() async throws {
        let tokenizer = try await GFTokenizer.load(from: TokenizerFixture.folder())
        var cache = ServerPromptCache(maximumEntries: 2)
        let system = [GFTokenizer.Message(role: .system, content: "rules")]
        let first = cache.publishSystemPrefix(domain: domain, leadingMessages: system,
                                              tools: [], tokenIDs: [1, 2, 3])
        for turn in 0..<5 {
            let turnRequest = request(messages: [GFTokenizer.Message(role: .user, content: "q\(turn)")])
            let prompt = tokenizer.encode(try tokenizer.applyChatTemplate(turnRequest.messages),
                                          addBOS: false)
            cache.publish(domain: domain, request: turnRequest, content: "a", calls: [],
                          result: rawResult(prompt: prompt, kvBacked: prompt + [7],
                                            boundary: tokenizer.endOfTurnID, reason: .endOfTurn))
        }
        #expect(cache.entries.filter { !$0.isSystemPrefix }.count == 2)
        #expect(cache.entries.contains { $0.id == first?.entry.id })

        _ = cache.publishSystemPrefix(domain: domain, leadingMessages: system,
                                      tools: [], tokenIDs: [4, 5, 6])
        let third = cache.publishSystemPrefix(domain: domain, leadingMessages: system,
                                              tools: [], tokenIDs: [7, 8, 9])
        #expect(third?.evictedEntryIDs == [first!.entry.id])
        #expect(cache.entries.filter(\.isSystemPrefix).count
                == ServerPromptCache.maximumSystemPrefixEntries)
    }

    /// The new field decodes as a turn from records written before it.
    @Test func anEntryWithoutAKindDecodesAsATurn() throws {
        var cache = ServerPromptCache(maximumEntries: 2)
        let publication = cache.publishSystemPrefix(
            domain: domain, leadingMessages: [], tools: [], tokenIDs: [1, 2])
        let published = try #require(publication)
        let data = try JSONEncoder().encode(published.entry)
        var object = try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        #expect(object["kind"] as? String == "system-prefix")
        object.removeValue(forKey: "kind")
        let old = try JSONDecoder().decode(ServerPromptCacheEntry.self,
                                           from: JSONSerialization.data(withJSONObject: object))
        #expect(old.kind == nil && !old.isSystemPrefix)
    }

    @Test func replacingMessagesPreservesTheRestOfTheRequest() {
        let original = request(
            messages: [GFTokenizer.Message(role: .user, content: "hi")],
            tools: [])
        let replaced = original.replacingMessages(
            [GFTokenizer.Message(role: .user, content: "stripped")],
            tools: [])

        #expect(replaced.messages.map(\.content) == ["stripped"])
        #expect(replaced.stream == original.stream)
        #expect(replaced.includeUsage == original.includeUsage)
        #expect(replaced.maximumCompletionTokens == original.maximumCompletionTokens)
        #expect(replaced.stripCLIPrompt == original.stripCLIPrompt)
        #expect(replaced.generationConfig.maxNewTokens
            == original.generationConfig.maxNewTokens)
    }

    @Test func toolContinuationCachesThroughTurnAndMatchesCoalescedResponsesTurn() async throws {
        let tokenizer = try await GFTokenizer.load(from: TokenizerFixture.folder())
        let tools = [
            GFTokenizer.FunctionDefinition(
                name: "read",
                description: "Read a file",
                parameters: .object([
                    "type": .string("object"),
                    "properties": .object(["path": .object(["type": .string("string")])]),
                ])),
        ]
        let initial = request(
            messages: [GFTokenizer.Message(role: .user, content: "Inspect both.")],
            tools: tools)
        let prompt = try tokenizer.encodeToolChat(messages: initial.messages, tools: tools)
        let generated = tokenizer.encode(
            "Checking both.\n<tool_call>read</tool_call>", addBOS: false)
        let kvBacked = prompt + generated
        var cache = ServerPromptCache()
        cache.publish(
            domain: domain,
            request: initial,
            content: "Checking both.",
            calls: [
                ParsedToolCall(id: "call_1", name: "read",
                               arguments: .object(["path": .string("a.txt")]),
                               argumentsJSON: "{\"path\":\"a.txt\"}"),
                ParsedToolCall(id: "call_2", name: "read",
                               arguments: .object(["path": .string("b.txt")]),
                               argumentsJSON: "{\"path\":\"b.txt\"}"),
            ],
            result: rawResult(prompt: prompt, kvBacked: kvBacked,
                              boundary: tokenizer.endOfTurnID, reason: .toolCalls))

        // Simulate Codex `/v1/responses` echoing prose + two parallel function_calls.
        let responsesJSON = """
        {
          "model": "m",
          "input": [
            {"type": "message", "role": "user", "content": "Inspect both."},
            {"type": "message", "role": "assistant", "content": "Checking both."},
            {"type": "function_call", "call_id": "call_1", "name": "read",
             "arguments": "{\\"path\\": \\"a.txt\\"}"},
            {"type": "function_call", "call_id": "call_2", "name": "read",
             "arguments": "{\\"path\\": \\"b.txt\\"}"},
            {"type": "function_call_output", "call_id": "call_1", "output": "alpha"},
            {"type": "function_call_output", "call_id": "call_2", "output": "beta"}
          ]
        }
        """
        let decoded = try JSONDecoder().decode(ResponsesAPIRequest.self,
                                               from: Data(responsesJSON.utf8))
        let chatReq = try ResponsesAPIMapper.chatRequest(decoded)
        let validated = try OpenAIRequestValidator.validate(chatReq, modelID: "m")
        let next = validated.replacingMessages(validated.messages, tools: tools)
        let rendered = try tokenizer.encodeToolChat(messages: next.messages, tools: tools)

        #expect(cache.entries.first?.renderedThroughTurnIDs == nil)
        let firstMatch = cache.match(
            domain: domain, request: next, renderedPromptIDs: rendered, tokenizer: tokenizer)
        guard case .hit(_, let eff1, let cached1) = firstMatch else {
            Issue.record("expected prompt-cache hit for coalesced Responses API tool turn")
            return
        }
        #expect(cached1 == kvBacked.count)
        let cachedThrough = try #require(cache.entries.first?.renderedThroughTurnIDs)
        #expect(!cachedThrough.isEmpty)

        // Second match reuses the cached throughTurn tokens and yields the exact same bridge.
        let secondMatch = cache.match(
            domain: domain, request: next, renderedPromptIDs: rendered, tokenizer: tokenizer)
        guard case .hit(_, let eff2, let cached2) = secondMatch else {
            Issue.record("expected repeat hit")
            return
        }
        #expect(cached2 == cached1)
        #expect(eff2 == eff1)
    }

    private func request(
        messages: [GFTokenizer.Message],
        tools: [GFTokenizer.FunctionDefinition] = []
    ) -> ValidatedChatRequest {
        ValidatedChatRequest(
            messages: messages,
            tools: tools,
            stream: false,
            includeUsage: false,
            generationConfig: GenerationConfig(maxNewTokens: 16, temperature: 0),
            maximumCompletionTokens: 16)
    }

    private func rawResult(
        prompt: [Int32],
        kvBacked: [Int32],
        boundary: Int32,
        reason: StopReason
    ) -> RawDecodeResult {
        RawDecodeResult(
            prefillTokens: prompt.count,
            cachedPromptTokens: 0,
            computedPrefillTokens: prompt.count,
            prefillSeconds: 0,
            newTokens: 1,
            decodeSeconds: 0,
            reason: reason,
            kvPosition: kvBacked.count,
            kvBackedTokenIDs: kvBacked,
            uncommittedBoundaryTokenIDs: [boundary])
    }
}
