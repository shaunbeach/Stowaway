import Foundation

/// Parses LiquidAI LFM2's tool-call body -- the text between the
/// `<|tool_call_start|>` and `<|tool_call_end|>` tokens -- into tool calls.
///
/// The model writes a Python list of calls with keyword arguments, which is
/// exactly what its chat template renders for a past call:
///
///     [get_weather(city='Paris', unit='c'), search(query="x", limit=5)]
///
/// String arguments are Python literals (single- or double-quoted, with
/// backslash escapes); mappings and lists are written with `tojson`, so the
/// values mix Python and JSON spellings (`True`/`true`, `None`/`null`). One
/// block can hold several calls. A bare call without the brackets is accepted
/// too, and so is a JSON array of `{"name", "arguments"}` objects, the form
/// LiquidAI documents for when the system prompt asks for JSON calls.
///
/// Arguments must be keyword arguments: a positional one cannot be mapped to a
/// parameter name without the schema, so it is refused as malformed rather
/// than guessed.
public struct LFMToolCallParser: Sendable {
    public static let maximumBytes = 256 * 1024
    /// Nesting bound for values, so a hostile body cannot recurse without limit.
    static let maximumDepth = 64

    public init() {}

    public func parse(_ text: String,
                      allowedTools: Set<String>,
                      makeID: () -> String) throws -> [ParsedToolCall] {
        guard text.utf8.count <= Self.maximumBytes else {
            throw ToolCallParserError.oversized
        }
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if let calls = try jsonCalls(trimmed, allowedTools: allowedTools, makeID: makeID) {
            return calls
        }
        var scanner = Scanner(Array(trimmed.unicodeScalars))
        var raw: [(name: String, arguments: [String: JSONValue])] = []
        scanner.skipWhitespace()
        if scanner.peek == "[" {
            scanner.advance()
            scanner.skipWhitespace()
            while scanner.peek != "]" {
                raw.append(try call(&scanner))
                scanner.skipWhitespace()
                if scanner.peek == "," {
                    scanner.advance()
                    scanner.skipWhitespace()
                } else if scanner.peek != "]" {
                    throw ToolCallParserError.malformed
                }
            }
            scanner.advance()
        } else {
            raw.append(try call(&scanner))
        }
        scanner.skipWhitespace()
        guard scanner.atEnd, !raw.isEmpty else { throw ToolCallParserError.malformed }
        return try raw.map { try makeCall(name: $0.name, arguments: .object($0.arguments),
                                          allowedTools: allowedTools, id: makeID()) }
    }

    // MARK: - Calls

    private func call(_ s: inout Scanner) throws -> (name: String, arguments: [String: JSONValue]) {
        let name = s.take { $0 == "_" || $0 == "-" || $0 == "." || isAlphanumeric($0) }
        guard !name.isEmpty else { throw ToolCallParserError.malformed }
        s.skipWhitespace()
        guard s.peek == "(" else { throw ToolCallParserError.malformed }
        s.advance()
        var arguments: [String: JSONValue] = [:]
        s.skipWhitespace()
        while s.peek != ")" {
            let key = s.take { $0 == "_" || isAlphanumeric($0) }
            guard !key.isEmpty, let first = key.unicodeScalars.first,
                  !CharacterSet.decimalDigits.contains(first) else {
                throw ToolCallParserError.malformed
            }
            s.skipWhitespace()
            guard s.peek == "=" else { throw ToolCallParserError.malformed }
            s.advance()
            s.skipWhitespace()
            guard arguments[key] == nil else { throw ToolCallParserError.malformed }
            arguments[key] = try value(&s, depth: 0)
            s.skipWhitespace()
            if s.peek == "," {
                s.advance()
                s.skipWhitespace()
            } else if s.peek != ")" {
                throw ToolCallParserError.malformed
            }
        }
        s.advance()
        return (name, arguments)
    }

    private func makeCall(name: String, arguments: JSONValue,
                          allowedTools: Set<String>, id: String) throws -> ParsedToolCall {
        guard name.count <= 128 else { throw ToolCallParserError.malformed }
        guard allowedTools.contains(name) else {
            throw ToolCallParserError.unknownTool(name)
        }
        return ParsedToolCall(id: id, name: name, arguments: arguments,
                              argumentsJSON: try arguments.encoded())
    }

    /// The JSON form: `[{"name": ..., "arguments": {...}}, ...]` or one such
    /// object. Nil when the body is not JSON of that shape at all, so the
    /// Pythonic parse runs instead.
    private func jsonCalls(_ text: String, allowedTools: Set<String>,
                           makeID: () -> String) throws -> [ParsedToolCall]? {
        guard let first = text.first, first == "[" || first == "{",
              let decoded = try? JSONDecoder().decode(JSONValue.self, from: Data(text.utf8)) else {
            return nil
        }
        let items: [JSONValue]
        switch decoded {
        case .array(let values): items = values
        case .object: items = [decoded]
        default: return nil
        }
        var calls: [ParsedToolCall] = []
        for item in items {
            guard case .object(let fields) = item,
                  case .string(let name)? = fields["name"] else { return nil }
            var arguments = fields["arguments"] ?? fields["parameters"] ?? .object([:])
            // Some writers nest the arguments as a JSON string.
            if case .string(let encoded) = arguments,
               let inner = try? JSONDecoder().decode(JSONValue.self, from: Data(encoded.utf8)) {
                arguments = inner
            }
            guard case .object = arguments else { throw ToolCallParserError.malformed }
            calls.append(try makeCall(name: name, arguments: arguments,
                                      allowedTools: allowedTools, id: makeID()))
        }
        return calls.isEmpty ? nil : calls
    }

    // MARK: - Values

    private func value(_ s: inout Scanner, depth: Int) throws -> JSONValue {
        guard depth < Self.maximumDepth, let c = s.peek else {
            throw ToolCallParserError.malformed
        }
        switch c {
        case "'", "\"":
            return .string(try string(&s))
        case "[", "(":
            let close: Unicode.Scalar = c == "[" ? "]" : ")"
            s.advance()
            var items: [JSONValue] = []
            s.skipWhitespace()
            while s.peek != close {
                items.append(try value(&s, depth: depth + 1))
                s.skipWhitespace()
                if s.peek == "," {
                    s.advance()
                    s.skipWhitespace()
                } else if s.peek != close {
                    throw ToolCallParserError.malformed
                }
            }
            s.advance()
            return .array(items)
        case "{":
            s.advance()
            var fields: [String: JSONValue] = [:]
            s.skipWhitespace()
            while s.peek != "}" {
                guard s.peek == "'" || s.peek == "\"" else { throw ToolCallParserError.malformed }
                let key = try string(&s)
                s.skipWhitespace()
                guard s.peek == ":" else { throw ToolCallParserError.malformed }
                s.advance()
                s.skipWhitespace()
                fields[key] = try value(&s, depth: depth + 1)
                s.skipWhitespace()
                if s.peek == "," {
                    s.advance()
                    s.skipWhitespace()
                } else if s.peek != "}" {
                    throw ToolCallParserError.malformed
                }
            }
            s.advance()
            return .object(fields)
        default:
            let word = s.take { isAlphanumeric($0) || $0 == "-" || $0 == "+" || $0 == "." }
            switch word {
            case "True", "true": return .bool(true)
            case "False", "false": return .bool(false)
            case "None", "null": return .null
            default: return try number(word)
            }
        }
    }

    private func number(_ word: String) throws -> JSONValue {
        guard !word.isEmpty,
              word.range(of: #"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$"#,
                         options: .regularExpression) != nil else {
            throw ToolCallParserError.malformed
        }
        let isIntegral = !word.contains(".") && !word.contains("e") && !word.contains("E")
        if isIntegral, let integer = Int64(word.hasPrefix("+") ? String(word.dropFirst()) : word) {
            return .integer(integer)
        }
        guard let double = Double(word), double.isFinite else {
            throw ToolCallParserError.malformed
        }
        return .number(double)
    }

    /// A Python string literal: single or double quotes (triple quotes too),
    /// with Python's backslash escapes. An unknown escape keeps its backslash,
    /// as Python does.
    private func string(_ s: inout Scanner) throws -> String {
        guard let quote = s.peek else { throw ToolCallParserError.malformed }
        s.advance()
        var triple = false
        if s.peek == quote, s.peek(1) == quote {
            s.advance()
            s.advance()
            triple = true
        } else if s.peek == quote {
            s.advance()
            return ""
        }
        var out = String.UnicodeScalarView()
        while true {
            guard let c = s.peek else { throw ToolCallParserError.malformed }
            if c == quote {
                if !triple {
                    s.advance()
                    return String(out)
                }
                if s.peek(1) == quote, s.peek(2) == quote {
                    s.advance(); s.advance(); s.advance()
                    return String(out)
                }
            }
            if c == "\\" {
                s.advance()
                guard let e = s.peek else { throw ToolCallParserError.malformed }
                s.advance()
                switch e {
                case "n": out.append("\n")
                case "r": out.append("\r")
                case "t": out.append("\t")
                case "b": out.append("\u{08}")
                case "f": out.append("\u{0C}")
                case "0": out.append("\u{00}")
                case "\\", "'", "\"", "/": out.append(e)
                case "\n": break
                case "x", "u", "U":
                    let width = e == "x" ? 2 : (e == "u" ? 4 : 8)
                    var hex = ""
                    for _ in 0..<width {
                        guard let h = s.peek, h.properties.isASCIIHexDigit else {
                            throw ToolCallParserError.malformed
                        }
                        hex.unicodeScalars.append(h)
                        s.advance()
                    }
                    guard let code = UInt32(hex, radix: 16) else { throw ToolCallParserError.malformed }
                    if let scalar = Unicode.Scalar(code) {
                        out.append(scalar)
                    } else if (0xD800...0xDBFF).contains(code), s.peek == "\\", s.peek(1) == "u" {
                        // A JSON-style surrogate pair, high half first.
                        s.advance(); s.advance()
                        var low = ""
                        for _ in 0..<4 {
                            guard let h = s.peek, h.properties.isASCIIHexDigit else {
                                throw ToolCallParserError.malformed
                            }
                            low.unicodeScalars.append(h)
                            s.advance()
                        }
                        guard let lowCode = UInt32(low, radix: 16), (0xDC00...0xDFFF).contains(lowCode),
                              let scalar = Unicode.Scalar(0x10000 + ((code - 0xD800) << 10) + (lowCode - 0xDC00)) else {
                            throw ToolCallParserError.malformed
                        }
                        out.append(scalar)
                    } else {
                        throw ToolCallParserError.malformed
                    }
                default:
                    out.append("\\")
                    out.append(e)
                }
                continue
            }
            out.append(c)
            s.advance()
        }
    }

    private func isAlphanumeric(_ c: Unicode.Scalar) -> Bool {
        c.properties.isAlphabetic || CharacterSet.decimalDigits.contains(c)
    }

    private struct Scanner {
        let scalars: [Unicode.Scalar]
        var index = 0
        init(_ scalars: [Unicode.Scalar]) { self.scalars = scalars }
        var atEnd: Bool { index >= scalars.count }
        var peek: Unicode.Scalar? { index < scalars.count ? scalars[index] : nil }
        func peek(_ ahead: Int) -> Unicode.Scalar? {
            index + ahead < scalars.count ? scalars[index + ahead] : nil
        }
        mutating func advance() { index += 1 }
        mutating func skipWhitespace() {
            while let c = peek, c.properties.isWhitespace { index += 1 }
        }
        mutating func take(while predicate: (Unicode.Scalar) -> Bool) -> String {
            var out = String.UnicodeScalarView()
            while let c = peek, predicate(c) { out.append(c); index += 1 }
            return String(out)
        }
    }
}
