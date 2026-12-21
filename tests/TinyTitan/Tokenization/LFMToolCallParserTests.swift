import Foundation
import Testing
@testable import TinyTitan

/// LFM2's Pythonic tool calls, as its chat template renders them.
@Suite struct LFMToolCallParserTests {
    private func parse(_ text: String,
                       tools: Set<String> = ["get_weather", "search", "read-file", "noop"])
        throws -> [ParsedToolCall] {
        var n = 0
        return try LFMToolCallParser().parse(text, allowedTools: tools) {
            n += 1
            return "call_\(n)"
        }
    }

    @Test func parsesTheTemplatesOwnFormat() throws {
        let calls = try parse("[get_weather(city='Paris', unit='c')]")
        #expect(calls.count == 1)
        #expect(calls[0].name == "get_weather")
        #expect(calls[0].arguments == .object(["city": .string("Paris"), "unit": .string("c")]))
    }

    @Test func parsesSeveralCallsInOneBlock() throws {
        let calls = try parse(#"[get_weather(city="Paris"), get_weather(city="Tokyo")]"#)
        #expect(calls.map(\.name) == ["get_weather", "get_weather"])
        #expect(calls.map(\.id) == ["call_1", "call_2"])
        #expect(calls[1].arguments == .object(["city": .string("Tokyo")]))
    }

    @Test func readsPythonAndJSONValues() throws {
        let calls = try parse(
            #"[search(query='it\'s "fine"\n', limit=5, ratio=0.5, exact=True, "#
            + #"filters={"site": ["a.com", "b.org"], "safe": false}, page=None, tags=('x', 'y'))]"#)
        guard case .object(let a) = calls[0].arguments else {
            Issue.record("arguments are not an object"); return
        }
        #expect(a["query"] == .string("it's \"fine\"\n"))
        #expect(a["limit"] == .integer(5))
        #expect(a["ratio"] == .number(0.5))
        #expect(a["exact"] == .bool(true))
        #expect(a["page"] == .null)
        #expect(a["tags"] == .array([.string("x"), .string("y")]))
        #expect(a["filters"] == .object(["site": .array([.string("a.com"), .string("b.org")]),
                                         "safe": .bool(false)]))
    }

    @Test func acceptsABareCallHyphenatedNamesAndNoArguments() throws {
        #expect(try parse("noop()").map(\.name) == ["noop"])
        #expect(try parse("[read-file(path='/tmp/a')]").map(\.name) == ["read-file"])
        #expect(try parse("  [ noop( ) , ]  ").count == 1)
    }

    @Test func acceptsTheJSONForm() throws {
        let calls = try parse(#"[{"name": "search", "arguments": {"query": "x"}}]"#)
        #expect(calls.map(\.name) == ["search"])
        #expect(calls[0].arguments == .object(["query": .string("x")]))
    }

    @Test func refusesUnknownToolsAndMalformedBodies() {
        #expect(throws: ToolCallParserError.unknownTool("rm")) { try parse("[rm(path='/')]") }
        #expect(throws: ToolCallParserError.malformed) { try parse("[search('positional')]") }
        #expect(throws: ToolCallParserError.malformed) { try parse("[search(query='unterminated)]") }
        #expect(throws: ToolCallParserError.malformed) { try parse("[search(query=1, query=2)]") }
        #expect(throws: ToolCallParserError.malformed) { try parse("[]") }
    }

    @Test func argumentsJSONIsValidJSON() throws {
        let call = try parse("[search(query='a\\tb', limit=3)]")[0]
        let decoded = try JSONDecoder().decode(JSONValue.self, from: Data(call.argumentsJSON.utf8))
        #expect(decoded == call.arguments)
    }

    private static let installedTokenizer = GFTokenizer.tokenizerFolder(
        forModelDirectory: FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".tinytitan/models/lfm2.5_8B_A1B_4Bit"))

    @Test(.enabled(if: Self.installedTokenizer != nil, "no LFM2.5 8B install here"))
    func encodesToolCallsAndToolResultsInChatTemplate() async throws {
        let tokenizerFolder = try #require(Self.installedTokenizer)
        let tok = try await GFTokenizer.load(from: tokenizerFolder)
        #expect(tok.dialect == .lfm)

        let userMsg = GFTokenizer.Message(role: .user, content: "Please read the file /tmp/hello.txt")
        let toolCall = GFTokenizer.HistoricalToolCall(
            id: "call_123",
            name: "read_file",
            arguments: .object(["path": .string("/tmp/hello.txt")]))
        let asstMsg = GFTokenizer.Message(role: .assistant, content: nil, toolCalls: [toolCall])
        let toolMsg = GFTokenizer.Message(role: .tool, content: "file contents", toolCallID: "call_123")
        let toolDef = GFTokenizer.FunctionDefinition(
            name: "read_file",
            description: "Read file",
            parameters: .object(["type": .string("object")]))

        let tokenIDs = try tok.encodeToolChat(
            messages: [userMsg, asstMsg, toolMsg],
            tools: [toolDef])
        let decoded = tok.decode(tokenIDs, skipSpecialTokens: false)
        #expect(decoded.contains("<|tool_call_start|>[read_file(path='/tmp/hello.txt')]<|tool_call_end|>"))
        #expect(decoded.contains("<|im_start|>tool\nfile contents<|im_end|>"))

        let continuation = try tok.encodeToolResultContinuation(
            cachedMessages: [userMsg],
            assistant: asstMsg,
            incomingMessages: [userMsg, asstMsg, toolMsg],
            tools: [toolDef])
        #expect(!continuation.isEmpty)
        let continuationText = tok.decode(continuation, skipSpecialTokens: false)
        #expect(continuationText.contains("<|im_start|>tool\nfile contents<|im_end|>"))
    }
}
