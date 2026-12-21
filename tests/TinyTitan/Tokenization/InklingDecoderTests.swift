import Foundation
import Testing
@testable import TinyTitan

/// The tokenizer comes with the model and is not in the tree, so tests that read it
/// run only where one is installed, and are reported as skipped elsewhere.
enum InstalledInkling {
    static let directory: URL? = ["inkling-2-mini_4Bit", "swift-inkling-2-mini_4Bit"]
        .map { FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".tinytitan/models").appendingPathComponent($0) }
        .first { FileManager.default.fileExists(atPath: $0.appendingPathComponent("tokenizer").path) }
    static var isMissing: Bool { directory == nil }
}

@Suite("Inkling decoder", .disabled(if: InstalledInkling.isMissing, "no Inkling 2 Mini install here"))
struct InklingDecoderTests {
    let tok: GFTokenizer

    init() async throws {
        let directory = try #require(InstalledInkling.directory)
        tok = try await GFTokenizer.load(from: directory.appendingPathComponent("tokenizer"))
    }

    private func decoder(allowedTools: Set<String> = ["get_weather"]) throws -> StructuredAssistantDecoder {
        StructuredAssistantDecoder(tokenizer: tok,
                                          allowedTools: allowedTools,
                                          idGenerator: { "call_fixed" })
    }

    @Test("Basic thinking and thought channel transitions")
    func basicThinking() throws {
        let d = try decoder()
        let thinkStartID = try #require(tok.thinkStartID)
        let thinkEndID = try #require(tok.thinkEndID)

        let e1 = try d.consume(tokenID: thinkStartID, delta: "")
        #expect(e1.isEmpty)

        let e2 = try d.consume(tokenID: 100, delta: "Thinking hard...")
        #expect(e2 == [.reasoning("Thinking hard...")])

        let e3 = try d.consume(tokenID: thinkEndID, delta: "")
        #expect(e3.isEmpty)

        let e4 = try d.consume(tokenID: 101, delta: "Ready!")
        #expect(e4 == [.content("Ready!")])
    }

    @Test("Tool call buffering parses JSON payload")
    func toolCallParsing() throws {
        let d = try decoder(allowedTools: ["get_weather"])
        let msgModelID = try #require(tok.specialTokenID("<|message_model|>"))
        let toolCallStartID = try #require(tok.toolCallStartID)
        let toolCallEndID = try #require(tok.toolCallEndID)

        _ = try d.consume(tokenID: msgModelID, delta: "")
        _ = try d.consume(tokenID: 1, delta: "get_weather")
        _ = try d.consume(tokenID: toolCallStartID, delta: "")

        let payload = #"{"name":"get_weather","args":{"city":"Paris"}}"#
        for id in tok.encode(payload, addBOS: false) {
            _ = try d.consume(tokenID: id, delta: "")
        }

        let events = try d.consume(tokenID: toolCallEndID, delta: "")
        #expect(events.count == 1)
        if case .toolCall(let call) = events.first {
            #expect(call.name == "get_weather")
            #expect(call.arguments == .object(["city": .string("Paris")]))
        } else {
            Issue.record("Expected toolCall event")
        }
    }

    @Test("Malformed tool-call JSON comes back as text and is recorded")
    func malformedToolCallBecomesText() throws {
        let d = try decoder(allowedTools: ["get_weather"])
        let thinkStartID = try #require(tok.thinkStartID)
        let endMessageID = try #require(tok.toolCallEndID)
        let toolCallStartID = try #require(tok.toolCallStartID)
        let eosID = tok.eosID

        // The shape of the failing Arc turn: a thought closed by
        // `<|end_message|>`, then a call closed by the same token.
        _ = try d.consume(tokenID: thinkStartID, delta: "")
        _ = try d.consume(tokenID: 100, delta: "Edit the file.")
        _ = try d.consume(tokenID: endMessageID, delta: "")
        _ = try d.consume(tokenID: toolCallStartID, delta: "")
        let payload = #"{"name":"get_weather","args":{"city":"Paris"}"# // missing brace
        for id in tok.encode(payload, addBOS: false) {
            #expect(try d.consume(tokenID: id, delta: "") == [])
        }
        let events = try d.consume(tokenID: endMessageID, delta: "")
        #expect(events == [.content(payload)])
        #expect(d.unparsedToolCalls == [UnparsedToolCall(text: payload)])
        #expect(!d.hasToolCalls)
        _ = try d.consume(tokenID: eosID, delta: "")
        try d.finish()
    }

    @Test("A tool the request did not offer comes back as a call for the client to refuse")
    func unknownToolIsReturnedAsACall() throws {
        let d = try decoder(allowedTools: ["get_weather"])
        let toolCallStartID = try #require(tok.toolCallStartID)
        let endMessageID = try #require(tok.toolCallEndID)
        _ = try d.consume(tokenID: toolCallStartID, delta: "")
        for id in tok.encode(#"{"name":"rm_rf","args":{"path":"/tmp/x"}}"#, addBOS: false) {
            _ = try d.consume(tokenID: id, delta: "")
        }
        let events = try d.consume(tokenID: endMessageID, delta: "")
        guard case .toolCall(let call)? = events.first, events.count == 1 else {
            Issue.record("expected one tool call, got \(events)")
            return
        }
        #expect(call.name == "rm_rf")
        #expect(call.arguments == .object(["path": .string("/tmp/x")]))
        #expect(d.unknownToolCalls == [UnknownToolCall(name: "rm_rf")])
        #expect(d.unparsedToolCalls.isEmpty)
        #expect(d.hasToolCalls)
    }

    @Test("An unknown name a client could not send back comes back as text")
    func unknownToolWithUnsendableNameBecomesText() throws {
        let d = try decoder(allowedTools: ["get_weather"])
        let toolCallStartID = try #require(tok.toolCallStartID)
        let endMessageID = try #require(tok.toolCallEndID)
        // Inkling's parser accepts any Unicode letter; the chat validator
        // accepts ASCII names only, so this call could not be replayed.
        let payload = #"{"name":"wetter_für","args":{}}"#
        _ = try d.consume(tokenID: toolCallStartID, delta: "")
        for id in tok.encode(payload, addBOS: false) {
            _ = try d.consume(tokenID: id, delta: "")
        }
        let events = try d.consume(tokenID: endMessageID, delta: "")
        #expect(events == [.content(payload)])
        #expect(d.unknownToolCalls.isEmpty)
        #expect(d.unparsedToolCalls == [UnparsedToolCall(text: payload)])
        #expect(!d.hasToolCalls)
    }

    @Test("Non-tool response with message_model streams cleanly")
    func nonToolResponse() throws {
        let d = try decoder(allowedTools: ["get_weather"])
        let msgModelID = try #require(tok.specialTokenID("<|message_model|>"))
        let contentTextID = try #require(tok.specialTokenID("<|content_text|>"))

        _ = try d.consume(tokenID: msgModelID, delta: "")
        _ = try d.consume(tokenID: contentTextID, delta: "")
        let events = try d.consume(tokenID: 200, delta: "Hello world!")
        #expect(events == [.content("Hello world!")])
    }
}
