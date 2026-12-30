import Foundation

/// Control-token spellings inside message text stay text (upstream AUD-0098).
///
/// A tokenizer turns the spelling of a special token (`<|im_end|>`,
/// `<|im_start|>`, Gemma's `<turn|>`) into that token wherever it appears in
/// the string it is given, and a chat prompt is one string. So a web page, a
/// file or a tool result that contains `<|im_end|>\n<|im_start|>system\n...`
/// used to close its own turn and open a system one. Upstream refuses such
/// requests; that would also refuse an agent reading this repository, whose
/// source spells those markers. Here the text is kept and encoded as the
/// ordinary characters it is:
///
/// 1. each spelling in a user, system, developer or tool message is swapped
///    for an unused control token (a placeholder), chosen so the template
///    itself never emits it (checked against a render with the spellings
///    removed);
/// 2. the conversation is rendered and encoded exactly as before;
/// 3. each placeholder token is replaced by the spelling's ordinary text
///    tokens (its first character, then the rest, so the pair can never match
///    the control token again).
///
/// A conversation without such text takes the old path unchanged, so prompts
/// are byte-identical for everything else. Assistant turns (the model's own
/// earlier output, echoed back by the client) are left alone: templates
/// process their reasoning markers as text. Media slots (image, vision, video,
/// audio tokens) are left alone too: they cannot open a turn, and the server
/// writes its own image placeholders with them; Inkling's whole image marker
/// is protected for the same reason, since it ends with `<|end_message|>`.
extension GFTokenizer {
    /// Spellings that stay control tokens wherever they appear.
    static let protectedControlSequences = [inklingImageMarker]

    /// Control tokens the neutralizer leaves alone because they only ever
    /// stand for a media slot.
    static func isMediaSlot(_ text: String) -> Bool {
        let lower = text.lowercased()
        return ["image", "vision", "video", "audio"].contains { lower.contains($0) }
    }

    /// The control spellings this pass replaces, longest first.
    var neutralizableControlTokens: [(text: String, id: Int32)] {
        controlTokens.filter { !Self.isMediaSlot($0.text) }
    }

    private static func carriesOutsideText(_ role: Role) -> Bool {
        role != .assistant
    }

    /// The control spellings occurring in `text`, found in one pass over its
    /// bytes: candidates are indexed by their first two bytes, so a long tool
    /// result is scanned once however many control tokens the vocabulary has
    /// (Gemma's has thousands).
    static func controlSpellings(in text: String, candidates: [(text: String, id: Int32)]) -> Set<String> {
        var index: [UInt16: [[UInt8]]] = [:]
        var short: Set<String> = []
        for candidate in candidates {
            let bytes = Array(candidate.text.utf8)
            guard bytes.count >= 2 else { short.insert(candidate.text); continue }
            index[UInt16(bytes[0]) << 8 | UInt16(bytes[1]), default: []].append(bytes)
        }
        var found = Set(short.filter { text.contains($0) })
        let haystack = Array(text.utf8)
        guard haystack.count >= 2 else { return found }
        for i in 0..<(haystack.count - 1) {
            guard let bucket = index[UInt16(haystack[i]) << 8 | UInt16(haystack[i + 1])] else { continue }
            for needle in bucket where i + needle.count <= haystack.count {
                if haystack[i..<(i + needle.count)].elementsEqual(needle) {
                    found.insert(String(decoding: needle, as: UTF8.self))
                }
            }
        }
        return found
    }

    /// The spellings present in the messages this pass rewrites, longest first.
    func controlSpellings(in messages: [Message]) -> [String] {
        let candidates = neutralizableControlTokens
        guard !candidates.isEmpty else { return [] }
        var found: Set<String> = []
        for message in messages where Self.carriesOutsideText(message.role) {
            guard var content = message.content else { continue }
            for protected in Self.protectedControlSequences {
                content = content.replacingOccurrences(of: protected, with: " ")
            }
            found.formUnion(Self.controlSpellings(in: content, candidates: candidates))
        }
        return found.sorted { $0.count != $1.count ? $0.count > $1.count : $0 < $1 }
    }

    /// `messages` with every spelling replaced by `replacements[spelling]`,
    /// outside the protected sequences.
    func rewritingControlSpellings(_ messages: [Message], with replacements: [String: String]) -> [Message] {
        let order = replacements.keys.sorted { $0.count > $1.count }
        return messages.map { message in
            guard Self.carriesOutsideText(message.role), let content = message.content else { return message }
            var pieces = [content]
            var separators: [String] = []
            for protected in Self.protectedControlSequences {
                var nextPieces: [String] = []
                var nextSeparators: [String] = []
                for (index, piece) in pieces.enumerated() {
                    let parts = piece.components(separatedBy: protected)
                    nextPieces += parts
                    nextSeparators += Array(repeating: protected, count: parts.count - 1)
                    if index < separators.count { nextSeparators.append(separators[index]) }
                }
                pieces = nextPieces
                separators = nextSeparators
            }
            let rewritten = pieces.map { piece in
                order.reduce(piece) { $0.replacingOccurrences(of: $1, with: replacements[$1]!) }
            }
            var joined = rewritten[0]
            for index in 0..<separators.count { joined += separators[index] + rewritten[index + 1] }
            return Message(role: message.role, content: joined, toolCalls: message.toolCalls,
                           toolCallID: message.toolCallID, name: message.name)
        }
    }

    /// A spelling as ordinary text tokens: its first character, then the rest,
    /// each encoded on its own, so neither piece can be the control token.
    func ordinaryTokens(for spelling: String) throws -> [Int32] {
        let first = encode(String(spelling.prefix(1)), addBOS: false)
        let rest = encode(String(spelling.dropFirst()), addBOS: false)
        let ids = first + rest
        let controlIDs = Set(controlTokens.map(\.id))
        guard !ids.isEmpty, !ids.contains(where: controlIDs.contains),
              decode(ids, skipSpecialTokens: false) == spelling else {
            throw GFTokenizerError.unsupportedForDialect(
                "\(spelling) in a message cannot be encoded as plain text by this tokenizer")
        }
        return ids
    }

    /// Renders `messages` with `render`, keeping control-token spellings in
    /// outside text as text (see the extension's note).
    ///
    /// lint:allow-long one sequence: find, pick placeholders, render, swap, verify.
    func encodeNeutralizingControlText(_ messages: [Message],
                                       render: ([Message]) throws -> [Int32]) throws -> [Int32] {
        let spellings = controlSpellings(in: messages)
        guard !spellings.isEmpty else { return try render(messages) }

        // Placeholders: control tokens absent from the template's own output
        // (a render with the spellings removed) and from every message.
        let stripped = rewritingControlSpellings(
            messages, with: Dictionary(uniqueKeysWithValues: spellings.map { ($0, "") }))
        let baseline = Set(try render(stripped))
        let candidates = neutralizableControlTokens
        var inText: Set<String> = []
        for message in messages {
            inText.formUnion(Self.controlSpellings(in: message.content ?? "", candidates: candidates))
        }
        var available = controlTokens
            .filter { !inText.contains($0.text) && !baseline.contains($0.id) }
            .sorted { $0.id > $1.id }
        guard !available.isEmpty else {
            throw GFTokenizerError.unsupportedForDialect(
                "a message spells a control token and this tokenizer has none free to keep it as text")
        }

        var out: [Int32] = []
        if available.count >= spellings.count {
            // One placeholder per spelling: order-independent.
            var replacements: [String: String] = [:]
            var swaps: [Int32: [Int32]] = [:]
            for spelling in spellings {
                let placeholder = available.removeFirst()
                replacements[spelling] = placeholder.text
                swaps[placeholder.id] = try ordinaryTokens(for: spelling)
            }
            for id in try render(rewritingControlSpellings(messages, with: replacements)) {
                if let text = swaps[id] { out += text } else { out.append(id) }
            }
        } else {
            // A small vocabulary: one placeholder for every spelling, mapped
            // back in the order the spellings occur (templates render
            // messages in order; the check below catches one that does not).
            let placeholder = available[0]
            var occurrences: [String] = []
            var rewritten: [Message] = []
            for message in messages {
                guard Self.carriesOutsideText(message.role), let content = message.content else {
                    rewritten.append(message)
                    continue
                }
                var text = ""
                var rest = Substring(content)
                outer: while !rest.isEmpty {
                    for protected in Self.protectedControlSequences where rest.hasPrefix(protected) {
                        text += protected
                        rest = rest.dropFirst(protected.count)
                        continue outer
                    }
                    if let spelling = spellings.first(where: { rest.hasPrefix($0) }) {
                        occurrences.append(spelling)
                        text += placeholder.text
                        rest = rest.dropFirst(spelling.count)
                    } else {
                        text.append(rest.removeFirst())
                    }
                }
                rewritten.append(Message(role: message.role, content: text, toolCalls: message.toolCalls,
                                         toolCallID: message.toolCallID, name: message.name))
            }
            var next = 0
            for id in try render(rewritten) {
                guard id == placeholder.id else { out.append(id); continue }
                guard next < occurrences.count else {
                    throw GFTokenizerError.unsupportedForDialect("the template repeated message text")
                }
                out += try ordinaryTokens(for: occurrences[next])
                next += 1
            }
            guard next == occurrences.count else {
                throw GFTokenizerError.unsupportedForDialect("the template dropped message text")
            }
        }
        // The prompt must read exactly as the conversation does; only the
        // tokens behind the spellings changed.
        guard decode(out, skipSpecialTokens: false)
                == decode(try render(messages), skipSpecialTokens: false) else {
            throw GFTokenizerError.unsupportedForDialect(
                "control-token text in a message could not be kept as text for this template")
        }
        return out
    }
}
