import Foundation

/// Parses GLM-4.7 XML tool-call bodies emitted by Flint between `<tool_call>`
/// and `</tool_call>`:
///
///     function_name
///     <arg_key>key1</arg_key>
///     <arg_value>val1</arg_value>
///     <arg_key>key2</arg_key>
///     <arg_value>val2</arg_value>
///
public struct FlintToolCallParser: Sendable {
    public static let maximumBytes = 64 * 1024

    public init() {}

    public func parse(
        _ text: String,
        allowedTools: Set<String>,
        id: String
    ) throws -> ParsedToolCall {
        guard text.utf8.count <= Self.maximumBytes else {
            throw ToolCallParserError.oversized
        }
        var body = Substring(text.trimmingCharacters(in: .whitespacesAndNewlines))
        guard !body.isEmpty else { throw ToolCallParserError.malformed }

        // 1. Extract function name: text before the first "<arg_key>" or end
        let functionName: String
        if let keyIndex = body.range(of: "<arg_key>")?.lowerBound {
            functionName = String(body[..<keyIndex]).trimmingCharacters(in: .whitespacesAndNewlines)
            body = body[keyIndex...]
        } else {
            functionName = String(body).trimmingCharacters(in: .whitespacesAndNewlines)
            body = ""[...]
        }

        guard isValidFunctionName(functionName) else {
            throw ToolCallParserError.malformed
        }
        guard allowedTools.contains(functionName) else {
            throw ToolCallParserError.unknownTool(functionName)
        }

        // 2. Parse key-value pairs
        var arguments: [String: JSONValue] = [:]
        while !body.isEmpty {
            while let f = body.first, f.isWhitespace { body.removeFirst() }
            if body.isEmpty { break }

            guard body.hasPrefix("<arg_key>") else {
                throw ToolCallParserError.malformed
            }
            body.removeFirst("<arg_key>".count)

            guard let keyEnd = body.range(of: "</arg_key>") else {
                throw ToolCallParserError.malformed
            }
            let key = String(body[..<keyEnd.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
            guard !key.isEmpty else { throw ToolCallParserError.malformed }
            body = body[keyEnd.upperBound...]

            while let f = body.first, f.isWhitespace { body.removeFirst() }

            guard body.hasPrefix("<arg_value>") else {
                throw ToolCallParserError.malformed
            }
            body.removeFirst("<arg_value>".count)

            guard let valEnd = body.range(of: "</arg_value>") else {
                throw ToolCallParserError.malformed
            }
            let rawValue = String(body[..<valEnd.lowerBound])
            body = body[valEnd.upperBound...]

            arguments[key] = parsedValue(rawValue)
        }

        let argumentsValue = JSONValue.object(arguments)
        return ParsedToolCall(
            id: id,
            name: functionName,
            arguments: argumentsValue,
            argumentsJSON: try argumentsValue.encoded()
        )
    }

    private func isValidFunctionName(_ name: String) -> Bool {
        guard !name.isEmpty, name.count <= 64 else { return false }
        return name.allSatisfy { $0.isLetter || $0.isNumber || $0 == "_" || $0 == "-" }
    }

    private func parsedValue(_ raw: String) -> JSONValue {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let first = trimmed.first,
              "{[-0123456789tfn".contains(first),
              let value = try? JSONDecoder().decode(JSONValue.self,
                                                    from: Data(trimmed.utf8)) else {
            return .string(raw)
        }
        if case .string = value { return .string(raw) }
        return value
    }
}
