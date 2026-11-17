import Foundation
import Testing
@testable import TinyTitan

/// Flint's GLM-4.7 XML tool calls between `<tool_call>` and `</tool_call>`.
@Suite struct FlintToolCallParserTests {
    private func parse(
        _ text: String,
        tools: Set<String> = ["get_weather", "search", "read_file", "noop"],
        id: String = "call_1"
    ) throws -> ParsedToolCall {
        try FlintToolCallParser().parse(text, allowedTools: tools, id: id)
    }

    @Test func parsesSimpleToolCallWithArguments() throws {
        let input = """
        get_weather
        <arg_key>location</arg_key>
        <arg_value>Paris</arg_value>
        <arg_key>unit</arg_key>
        <arg_value>celsius</arg_value>
        """
        let call = try parse(input)
        #expect(call.id == "call_1")
        #expect(call.name == "get_weather")
        #expect(call.arguments == .object([
            "location": .string("Paris"),
            "unit": .string("celsius")
        ]))
    }

    @Test func parsesBareCallWithoutArguments() throws {
        let call = try parse("noop")
        #expect(call.name == "noop")
        #expect(call.arguments == .object([:]))
    }

    @Test func parsesStructuredAndTypedArguments() throws {
        let input = """
        search
        <arg_key>query</arg_key>
        <arg_value>apple silicon</arg_value>
        <arg_key>limit</arg_key>
        <arg_value>10</arg_value>
        <arg_key>ratio</arg_key>
        <arg_value>0.75</arg_value>
        <arg_key>exact</arg_key>
        <arg_value>true</arg_value>
        <arg_key>tags</arg_key>
        <arg_value>["m4", "metal"]</arg_value>
        <arg_key>filters</arg_key>
        <arg_value>{"safe": false}</arg_value>
        """
        let call = try parse(input)
        guard case .object(let args) = call.arguments else {
            Issue.record("arguments are not an object")
            return
        }
        #expect(args["query"] == .string("apple silicon"))
        #expect(args["limit"] == .integer(10))
        #expect(args["ratio"] == .decimal(0.75))
        #expect(args["exact"] == .bool(true))
        #expect(args["tags"] == .array([.string("m4"), .string("metal")]))
        #expect(args["filters"] == .object(["safe": .bool(false)]))
    }

    @Test func refusesUnknownToolsAndMalformedSyntax() {
        #expect(throws: ToolCallParserError.unknownTool("rm")) {
            try parse("rm\n<arg_key>path</arg_key><arg_value>/</arg_value>")
        }
        #expect(throws: ToolCallParserError.malformed) {
            try parse("")
        }
        #expect(throws: ToolCallParserError.malformed) {
            try parse("get_weather\n<arg_key>location</arg_key>")
        }
        #expect(throws: ToolCallParserError.malformed) {
            try parse("get_weather\n<arg_value>Paris</arg_value>")
        }
        #expect(throws: ToolCallParserError.malformed) {
            try parse("invalid name with spaces\n<arg_key>k</arg_key><arg_value>v</arg_value>")
        }
    }

    @Test func serializedJSONMatchesDecodedObject() throws {
        let input = """
        search
        <arg_key>query</arg_key>
        <arg_value>flint\\ttokenizer</arg_value>
        <arg_key>page</arg_key>
        <arg_value>2</arg_value>
        """
        let call = try parse(input)
        let decoded = try JSONDecoder().decode(JSONValue.self, from: Data(call.argumentsJSON.utf8))
        #expect(decoded == call.arguments)
    }
}
