import Foundation
import Tokenizers

enum GFDetokenizerError: Error, Equatable, CustomStringConvertible {
    case invalidTokenID(Int32)
    case invalidByteLevelToken(id: Int32, token: String)

    var description: String {
        switch self {
        case .invalidTokenID(let id):
            return "tokenizer cannot decode generated token id \(id)"
        case .invalidByteLevelToken(let id, let token):
            return "token \(id) is not valid ByteLevel text: \(token.debugDescription)"
        }
    }
}

/// The small portion of `tokenizer.json` needed by the streaming decoder.
/// Model vocabulary entries are deliberately not decoded here: there are
/// 248K of them, while only the added-token barriers and decoder kind matter.
@usableFromInline
struct GFByteLevelDecoderConfiguration: Sendable {
    struct AddedToken: Sendable {
        let content: String
        let special: Bool
    }

    /// The two decoder families this runtime streams: Hugging Face ByteLevel
    /// (Qwen's ChatML tokenizers), and SentencePiece-style metaspace with byte
    /// fallback (`Sequence[Replace("▁" -> " "), ByteFallback, Fuse]`, Gemma 4).
    enum Kind: Sendable {
        case byteLevel
        case metaspaceByteFallback
    }

    private struct FileMetadata: Decodable {
        struct DecoderMetadata: Decodable {
            let type: String
            let decoders: [DecoderMetadata]?
        }
        struct AddedTokenMetadata: Decodable {
            let id: Int
            let content: String
            let special: Bool
        }

        let decoder: DecoderMetadata
        let addedTokens: [AddedTokenMetadata]

        enum CodingKeys: String, CodingKey {
            case decoder
            case addedTokens = "added_tokens"
        }
    }

    let addedTokens: [Int32: AddedToken]
    var kind: Kind = .byteLevel

    static func load(from tokenizerJSON: URL,
                     tokenizer: any Tokenizer) throws -> Self {
        let data = try Data(contentsOf: tokenizerJSON)
        let metadata = try JSONDecoder().decode(FileMetadata.self, from: data)
        let kind: Kind
        if metadata.decoder.type == "ByteLevel" {
            kind = .byteLevel
        } else if metadata.decoder.type == "Sequence",
                  let parts = metadata.decoder.decoders?.map(\.type),
                  parts.contains("ByteFallback"), parts.contains("Replace") {
            kind = .metaspaceByteFallback
        } else {
            throw GFTokenizerError.unsupportedForDialect(
                "streaming decoder requires a ByteLevel or a metaspace + ByteFallback decoder")
        }

        var result: [Int32: AddedToken] = [:]
        result.reserveCapacity(metadata.addedTokens.count)
        for entry in metadata.addedTokens {
            guard let id = Int32(exactly: entry.id),
                  tokenizer.convertIdToToken(entry.id) == entry.content,
                  result[id] == nil else {
                throw GFTokenizerError.unsupportedForDialect(
                    "tokenizer.json contains inconsistent added-token metadata")
            }
            result[id] = AddedToken(content: entry.content, special: entry.special)
        }
        return Self(addedTokens: result, kind: kind)
    }

    /// The same configuration with the added tokens spelled `contents` read
    /// as text rather than skipped as special (ByteLevel streams only).
    func readingAsLiterals(_ contents: Set<String>) -> Self {
        guard kind == .byteLevel else { return self }
        var tokens = addedTokens
        for (id, token) in tokens where token.special && contents.contains(token.content) {
            tokens[id] = AddedToken(content: token.content, special: false)
        }
        return Self(addedTokens: tokens, kind: kind)
    }

    /// Compatibility initializer for callers that construct `GFTokenizer`
    /// directly instead of loading its sidecar. Production loads always use
    /// `load(from:tokenizer:)`, which validates every added token.
    static func knownChatMLTokens(tokenizer: any Tokenizer) -> Self {
        let special = [
            "<|endoftext|>", "<|im_start|>", "<|im_end|>",
            "<|object_ref_start|>", "<|object_ref_end|>",
            "<|box_start|>", "<|box_end|>",
            "<|quad_start|>", "<|quad_end|>",
            "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>",
            "<|image_pad|>", "<|video_pad|>",
            "<|audio_start|>", "<|audio_end|>", "<|audio_pad|>",
            "<tts_pad>", "<tts_text_bos>", "<tts_text_eod>",
            "<tts_text_bos_single>",
        ]
        let literal = [
            "<tool_call>", "</tool_call>",
            "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>",
            "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>",
            "<tool_response>", "</tool_response>", "<think>", "</think>",
        ]
        var result: [Int32: AddedToken] = [:]
        for token in special {
            if let id = tokenizer.convertTokenToId(token),
               tokenizer.convertIdToToken(id) == token,
               let id32 = Int32(exactly: id) {
                result[id32] = AddedToken(content: token, special: true)
            }
        }
        for token in literal {
            if let id = tokenizer.convertTokenToId(token),
               tokenizer.convertIdToToken(id) == token,
               let id32 = Int32(exactly: id) {
                result[id32] = AddedToken(content: token, special: false)
            }
        }
        return Self(addedTokens: result)
    }
}

/// Incremental Hugging Face ByteLevel decoder used by generation loops.
///
/// Ordinary vocabulary pieces are inverse-mapped directly to bytes. Complete
/// UTF-8 is emitted immediately and at most three bytes of an unfinished scalar
/// remain buffered. Added tokens are decoder barriers; special added tokens are
/// filtered before decoding, matching `skipSpecialTokens: true`.
///
/// Work and retained state are bounded by the newly pushed token rather than
/// the complete generated history. Batch decoding remains on swift-transformers
/// so tests can compare the two independent implementations.
///
/// Public for the CPU engine, whose loop lives outside this module but needs
/// the same per-token deltas: the structured decoder recognises `<think>` and
/// `<tool_call>` by their literal text on the delta.
public struct GFDetokenizer {
    @usableFromInline let tokenizer: any Tokenizer
    @usableFromInline let configuration: GFByteLevelDecoderConfiguration
    @usableFromInline var pendingBytes: [UInt8] = []
    /// Metaspace decoding only: the open `<0xXX>` byte-fallback run, and the
    /// control tokens that close it so text before them is routed under the
    /// channel state that was in effect.
    @usableFromInline var byteRun = ByteFallbackRun()
    @usableFromInline let barrierTokenIDs: Set<Int32>

    public init(tokenizer: GFTokenizer) {
        self.tokenizer = tokenizer.tokenizer
        self.configuration = tokenizer.byteLevelDecoderConfiguration
        self.barrierTokenIDs = [
            tokenizer.channelStartID, tokenizer.channelEndID,
            tokenizer.toolCallStartID, tokenizer.toolCallEndID,
            tokenizer.toolResponseID, tokenizer.toolResponseEndID,
            tokenizer.endOfTurnID, tokenizer.eosID,
        ]
        pendingBytes.reserveCapacity(8)
    }

    public mutating func push(_ id: Int32) throws -> String {
        guard id >= 0, let token = tokenizer.convertIdToToken(Int(id)) else {
            throw GFDetokenizerError.invalidTokenID(id)
        }
        if configuration.kind == .metaspaceByteFallback {
            return pushMetaspace(id, token: token, skipSpecial: true)
        }

        if let added = configuration.addedTokens[id] {
            if added.special {
                // Hugging Face removes special IDs before ByteLevel decoding,
                // so they do not split a UTF-8 byte sequence.
                return ""
            }
            return drain(final: true) + added.content
        }

        for scalar in token.unicodeScalars {
            guard let byte = Self.byteLevelScalarToByte[scalar.value] else {
                throw GFDetokenizerError.invalidByteLevelToken(id: id, token: token)
            }
            pendingBytes.append(byte)
        }
        return drain(final: false)
    }

    public mutating func flush() -> String {
        configuration.kind == .metaspaceByteFallback ? byteRun.commit() : drain(final: true)
    }

    /// One metaspace token. A skipped special contributes nothing of its own;
    /// a barrier also commits the byte run so the held text is returned as
    /// this token's delta. With `skipSpecial` false (batch decoding a tool
    /// call's payload) a special is emitted as its own text.
    mutating func pushMetaspace(_ id: Int32, token: String, skipSpecial: Bool) -> String {
        if let added = configuration.addedTokens[id] {
            if added.special && skipSpecial {
                return barrierTokenIDs.contains(id) ? byteRun.commit() : ""
            }
            return byteRun.commit() + added.content
        }
        if let byte = MetaspaceDecoding.byteValue(token) { return byteRun.push(byte) }
        return byteRun.commit() + MetaspaceDecoding.fragment(token)
    }

    /// Emits all bytes except a valid but incomplete UTF-8 scalar at the end.
    /// `String(decoding:as:)` supplies the reference decoder's replacement
    /// behavior for malformed byte sequences and a truncated final scalar.
    @usableFromInline
    mutating func drain(final: Bool) -> String {
        let boundary = final ? pendingBytes.count : Self.incompleteSuffixStart(pendingBytes)
        guard boundary > 0 else { return "" }
        let result = String(decoding: pendingBytes[..<boundary], as: UTF8.self)
        pendingBytes.removeFirst(boundary)
        return result
    }

    /// Returns the start of the trailing, structurally valid prefix of a UTF-8
    /// scalar. When there is no incomplete suffix the returned index is `count`.
    @usableFromInline
    static func incompleteSuffixStart(_ bytes: [UInt8]) -> Int {
        guard let last = bytes.last, last >= 0x80 else { return bytes.count }
        var lead = bytes.count - 1
        while lead > 0, bytes[lead] & 0xC0 == 0x80,
              bytes.count - lead <= 3 {
            lead -= 1
        }
        let first = bytes[lead]
        let expected: Int
        switch first {
        case 0xC2...0xDF: expected = 2
        case 0xE0...0xEF: expected = 3
        case 0xF0...0xF4: expected = 4
        default: return bytes.count
        }
        let available = bytes.count - lead
        guard available < expected,
              bytes[(lead + 1)...].allSatisfy({ $0 & 0xC0 == 0x80 }) else {
            return bytes.count
        }
        if available >= 2 {
            let second = bytes[lead + 1]
            if first == 0xE0, second < 0xA0 { return bytes.count }
            if first == 0xED, second > 0x9F { return bytes.count }
            if first == 0xF0, second < 0x90 { return bytes.count }
            if first == 0xF4, second > 0x8F { return bytes.count }
        }
        return lead
    }

    /// Inverse GPT-2 / Hugging Face ByteLevel byte-to-Unicode mapping.
    @usableFromInline
    static let byteLevelScalarToByte: [UInt32: UInt8] = {
        var bytes: [Int] = Array(0x21...0x7E) + Array(0xA1...0xAC) + Array(0xAE...0xFF)
        var scalars: [Int] = bytes
        var next = 0
        for byte in 0...255 where !bytes.contains(byte) {
            bytes.append(byte)
            scalars.append(0x100 + next)
            next += 1
        }
        return Dictionary(uniqueKeysWithValues: zip(scalars, bytes).map {
            (UInt32($0.0), UInt8($0.1))
        })
    }()
}

/// The metaspace + byte-fallback decoder sequence (`Replace("▁" -> " "),
/// ByteFallback, Fuse`), without Hugging Face's `clean_up_tokenization_spaces`
/// pass: that pass rewrites text the model produced (`"he said ' ok '"` ->
/// `"he said'ok'"`) and cannot be streamed. Ported from TurboFieldfare.
enum MetaspaceDecoding {
    static func byteValue(_ token: String) -> UInt8? {
        guard token.count == 6, token.hasPrefix("<0x"), token.hasSuffix(">") else { return nil }
        return UInt8(token.dropFirst(3).dropLast(), radix: 16)
    }

    static func fragment(_ token: String) -> String {
        guard token.unicodeScalars.contains(underline) else { return token }
        var scalars = String.UnicodeScalarView()
        for scalar in token.unicodeScalars {
            scalars.append(scalar == underline ? " " : scalar)
        }
        return String(scalars)
    }

    private static let underline: Unicode.Scalar = "\u{2581}"
}

/// A run of `<0xXX>` byte-fallback tokens with the reference ByteFallback
/// semantics: it commits whole -- valid UTF-8 as text, anything else as one
/// U+FFFD per byte -- and once it can no longer become valid it streams
/// replacement characters rather than holding the stream. Ported from
/// TurboFieldfare.
@usableFromInline
struct ByteFallbackRun: Sendable {
    private var bytes: [UInt8] = []
    private var poisoned = false
    private var pendingContinuations = 0
    private var nextContinuation: ClosedRange<UInt8> = 0x80...0xBF

    @usableFromInline init() {}

    mutating func push(_ byte: UInt8) -> String {
        if poisoned { return "\u{FFFD}" }
        bytes.append(byte)
        if accept(byte) { return "" }
        poisoned = true
        defer { bytes.removeAll(keepingCapacity: true) }
        return String(repeating: "\u{FFFD}", count: bytes.count)
    }

    mutating func commit() -> String {
        defer {
            bytes.removeAll(keepingCapacity: true)
            poisoned = false
            pendingContinuations = 0
            nextContinuation = 0x80...0xBF
        }
        guard !poisoned, !bytes.isEmpty else { return "" }
        return String(bytes: bytes, encoding: .utf8)
            ?? String(repeating: "\u{FFFD}", count: bytes.count)
    }

    private mutating func accept(_ byte: UInt8) -> Bool {
        if pendingContinuations > 0 {
            guard nextContinuation.contains(byte) else { return false }
            pendingContinuations -= 1
            nextContinuation = 0x80...0xBF
            return true
        }
        switch byte {
        case 0x00...0x7F: break
        case 0xC2...0xDF: pendingContinuations = 1
        case 0xE0: pendingContinuations = 2; nextContinuation = 0xA0...0xBF
        case 0xE1...0xEC, 0xEE, 0xEF: pendingContinuations = 2
        case 0xED: pendingContinuations = 2; nextContinuation = 0x80...0x9F
        case 0xF0: pendingContinuations = 3; nextContinuation = 0x90...0xBF
        case 0xF1...0xF3: pendingContinuations = 3
        case 0xF4: pendingContinuations = 3; nextContinuation = 0x80...0x8F
        default: return false
        }
        return true
    }
}
