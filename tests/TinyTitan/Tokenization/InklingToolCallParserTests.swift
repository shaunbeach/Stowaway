import Foundation
import Testing
@testable import TinyTitan

@Suite("Inkling tool call parser")
struct InklingToolCallParserTests {
    private let parser = InklingToolCallParser()
    private let tools: Set<String> = ["get_weather", "run_query", "no_args"]

    private func parse(_ body: String,
                       allowedTools: Set<String>? = nil) throws -> ParsedToolCall {
        try parser.parse(body, allowedTools: allowedTools ?? tools, id: "call_test")
    }

    @Test func parsesStandardJSONCall() throws {
        let call = try parse(#"{"name": "get_weather", "args": {"city": "Paris"}}"#)
        #expect(call.name == "get_weather")
        #expect(call.arguments == .object(["city": .string("Paris")]))
        #expect(call.argumentsJSON == #"{"city":"Paris"}"#)
        #expect(call.id == "call_test")
    }

    @Test func parsesAlternativeArgumentKeys() throws {
        let call = try parse(#"{"name": "get_weather", "arguments": {"city": "London"}}"#)
        #expect(call.name == "get_weather")
        #expect(call.arguments == .object(["city": .string("London")]))
        #expect(call.argumentsJSON == #"{"city":"London"}"#)
    }

    @Test func parsesNestedJSONStringArguments() throws {
        let call = try parse(#"{"name": "run_query", "args": {"limit": 10, "nested": {"key": true}}}"#)
        #expect(call.name == "run_query")
        #expect(call.arguments == .object(["limit": .integer(10), "nested": .object(["key": .bool(true)])]))
    }

    @Test func parsesEmptyArgumentsWhenOmitted() throws {
        let call = try parse(#"{"name": "no_args"}"#)
        #expect(call.name == "no_args")
        #expect(call.arguments == .object([:]))
        #expect(call.argumentsJSON == "{}")
    }

    @Test func unknownToolFailsClosed() {
        #expect(throws: ToolCallParserError.unknownTool("unregistered")) {
            try parse(#"{"name": "unregistered", "args": {}}"#)
        }
    }

    @Test func invalidJSONFailsMalformed() {
        #expect(throws: ToolCallParserError.malformed) {
            try parse(#"{"name": "get_weather", "args": broken}"#)
        }
    }

    @Test func nonObjectArgumentsFailsMalformed() {
        #expect(throws: ToolCallParserError.malformed) {
            try parse(#"{"name": "get_weather", "args": "not an object"}"#)
        }
    }

    @Test func oversizedInputFailsOversized() {
        let large = String(repeating: "a", count: InklingToolCallParser.maximumBytes + 1)
        #expect(throws: ToolCallParserError.oversized) {
            try parse(large)
        }
    }
}
