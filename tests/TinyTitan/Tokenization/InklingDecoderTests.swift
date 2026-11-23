import Foundation
import Testing
@testable import TinyTitan

@Suite("Inkling decoder")
struct InklingDecoderTests {
    let tok: GFTokenizer?

    init() async throws {
        let path = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".tinytitan/models/inkling-2-mini_4Bit/tokenizer")
        if FileManager.default.fileExists(atPath: path.path) {
            self.tok = try? await GFTokenizer.load(from: path)
        } else {
            self.tok = nil
        }
    }

    private func decoder(allowedTools: Set<String> = ["get_weather"]) throws -> StructuredAssistantDecoder {
        let t = try #require(tok)
        return StructuredAssistantDecoder(tokenizer: t,
                                          allowedTools: allowedTools,
                                          idGenerator: { "call_fixed" })
    }

    @Test("Basic thinking and thought channel transitions")
    func basicThinking() throws {
        guard let tok else { return }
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
        guard let tok else { return }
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

    @Test("Non-tool response with message_model streams cleanly")
    func nonToolResponse() throws {
        guard let tok else { return }
        let d = try decoder(allowedTools: ["get_weather"])
        let msgModelID = try #require(tok.specialTokenID("<|message_model|>"))
        let contentTextID = try #require(tok.specialTokenID("<|content_text|>"))

        _ = try d.consume(tokenID: msgModelID, delta: "")
        _ = try d.consume(tokenID: contentTextID, delta: "")
        let events = try d.consume(tokenID: 200, delta: "Hello world!")
        #expect(events == [.content("Hello world!")])
    }
}
