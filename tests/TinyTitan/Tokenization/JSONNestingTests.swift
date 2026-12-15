import Foundation
import Testing
@testable import TinyTitan

/// Nesting that used to run a 512 KB thread out of stack. The failure these
/// guard against is not an assertion: it takes the whole test process down.
@Suite("JSON nesting limit")
struct JSONNestingTests {
    private static let limit = JSONValue.maximumDepth

    private static func arrays(_ levels: Int) -> String {
        String(repeating: "[", count: levels) + String(repeating: "]", count: levels)
    }

    private static func objects(_ levels: Int) -> String {
        String(repeating: #"{"a":"#, count: levels) + "1" + String(repeating: "}", count: levels)
    }

    private func decode(_ text: String) throws -> JSONValue {
        try JSONDecoder().decode(JSONValue.self, from: Data(text.utf8))
    }

    @Test func valuesUpToTheLimitDecodeAndRoundTrip() throws {
        for text in [Self.arrays(Self.limit), Self.objects(Self.limit)] {
            #expect(try decode(text).encoded() == text)
        }
    }

    @Test(arguments: [limit + 2, 300, 480, 511])
    func deeperValuesAreRefusedByName(_ levels: Int) {
        #expect(throws: JSONNestingTooDeep.self) { try decode(Self.arrays(levels)) }
        #expect(throws: JSONNestingTooDeep.self) { try decode(Self.objects(levels)) }
    }

    @Test func anArrayThatFailsForAnotherReasonIsStillAnOrdinaryError() {
        #expect(throws: DecodingError.self) { try decode("[1, ") }
    }

    @Test func theTextScanCountsNestingAndNotBracketsInStrings() {
        #expect(!JSONValue.nestsTooDeeply(Data(Self.arrays(Self.limit).utf8)))
        #expect(JSONValue.nestsTooDeeply(Data(Self.arrays(Self.limit + 1).utf8)))
        let brackets = String(repeating: "[{", count: 200)
        #expect(!JSONValue.nestsTooDeeply(Data(#"{"a":"\#(brackets)"}"#.utf8)))
        #expect(!JSONValue.nestsTooDeeply(Data(#"{"a":"\"\#(brackets)\\"}"#.utf8)))
        let siblings = "[" + Array(repeating: "[1]", count: 500).joined(separator: ",") + "]"
        #expect(!JSONValue.nestsTooDeeply(Data(siblings.utf8)))
    }

    @Test(arguments: [300, 480])
    func aDeepQwenArgumentStaysText(_ levels: Int) throws {
        for value in [Self.arrays(levels), Self.objects(levels)] {
            let call = try QwenToolCallParser().parse(
                "\n<function=t>\n<parameter=a>\n\(value)\n</parameter>\n</function>\n",
                allowedTools: ["t"], id: "call")
            #expect(call.arguments == .object(["a": .string(value)]))
        }
    }

    @Test(arguments: [300, 5000])
    func aDeepGemmaArgumentIsMalformed(_ levels: Int) {
        let open = String(repeating: "[", count: levels), close = String(repeating: "]", count: levels)
        let objects = String(repeating: "{a:", count: levels) + "1" + String(repeating: "}", count: levels)
        for value in [open + close, objects] {
            #expect(throws: ToolCallParserError.malformed) {
                try GemmaToolCallParser().parse("call:t{a:\(value)}", allowedTools: ["t"], id: "call")
            }
        }
    }

    @Test func anOrdinaryGemmaArgumentStillParses() throws {
        let call = try GemmaToolCallParser().parse(
            "call:t{a:[[1,2],{b:[3]}]}", allowedTools: ["t"], id: "call")
        #expect(call.argumentsJSON == #"{"a":[[1,2],{"b":[3]}]}"#)
    }
}
