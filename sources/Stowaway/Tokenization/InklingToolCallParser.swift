import Foundation

/// Parses the ThinkingMachines Inkling 2 tool-call body — the text between
/// `<|content_invoke_tool_json|>` and `<|end_message|>`:
///
///     {"name":"FUNCTION_NAME","args":{...}}
public struct InklingToolCallParser: Sendable {
    public static let maximumBytes = 256 * 1024

    public init() {}

    public func parse(_ text: String,
                      allowedTools: Set<String>,
                      id: String) throws -> ParsedToolCall {
        guard text.utf8.count <= Self.maximumBytes else {
            throw ToolCallParserError.oversized
        }
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let data = trimmed.data(using: .utf8),
              let json = try? JSONDecoder().decode(JSONValue.self, from: data) else {
            throw ToolCallParserError.malformed
        }
        guard case .object(let dict) = json,
              let nameVal = dict["name"],
              case .string(let name) = nameVal else {
            throw ToolCallParserError.malformed
        }
        guard isValidFunctionName(name) else {
            throw ToolCallParserError.malformed
        }
        guard allowedTools.contains(name) else {
            throw ToolCallParserError.unknownTool(name)
        }
        let argsVal = dict["args"] ?? dict["arguments"] ?? JSONValue.object([:])
        guard case .object = argsVal else {
            throw ToolCallParserError.malformed
        }
        return ParsedToolCall(id: id,
                              name: name,
                              arguments: argsVal,
                              argumentsJSON: try argsVal.encoded(sortedKeys: true))
    }

    private func isValidFunctionName(_ name: String) -> Bool {
        !name.isEmpty && name.count <= 64 && name.allSatisfy { $0.isLetter || $0.isNumber || $0 == "_" || $0 == "-" }
    }
}
