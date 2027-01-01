import Foundation
import Tokenizers

public enum GFTokenizerError: Error, CustomStringConvertible {
    case missingSpecialToken(String)
    case invalidChatTemplate(String)
    case missingToolTemplate
    case unsupportedForDialect(String)
    /// The model path does not exist at all: a typo or a moved install, which
    /// used to be reported as a damaged tokenizer.
    case modelDirectoryNotFound(String)

    public var description: String {
        switch self {
        case .missingSpecialToken(let t): return "tokenizer missing required special token: \(t)"
        case .invalidChatTemplate(let detail): return "invalid chat messages: \(detail)"
        case .missingToolTemplate:
            return "installed tokenizer is missing chat_template.jinja; reinstall the model"
        case .unsupportedForDialect(let operation):
            return "operation is not supported for this tokenizer's chat dialect: \(operation)"
        case .modelDirectoryNotFound(let path):
            return "model directory not found: \(path)"
        }
    }
}

/// The binary reasoning switch exposed by compatible Qwen/Ornith chat
/// templates. Ornith 1.5 accepts `enable_thinking=true|false`; it does not
/// define low/medium/high effort levels or a thinking-token budget.
public enum ModelThinkingMode: String, Codable, CaseIterable, Sendable {
    case off
    case on

    public var isEnabled: Bool { self == .on }

    /// Backwards-compatible resolution for processes that still configure the
    /// runtime through `STOWAWAY_THINKING_MODE`. Unknown values retain the
    /// historical safe default of off.
    public static func resolved(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> ModelThinkingMode {
        switch environment["STOWAWAY_THINKING_MODE"]?.lowercased() {
        case "1", "on", "true", "yes": return .on
        default: return .off
        }
    }
}

/// The reasoning-effort levels defined by chat templates that support them.
/// The Qwen3.8-Flash-Next template accepts `reasoning_effort` while thinking
/// is on and injects an effort-specific instruction into the system block
/// (`xhigh` is its default; `medium` is accepted but injects no text). The
/// set is closed: the template raises on any other value (`minimal`, `high`,
/// `max`), so there is nothing further to add here.
/// Ornith 1.5 and Qwen 3.6 templates define no effort levels, so those
/// families reject these values at the surface instead of faking them.
/// `ReasoningLevel` is the one-picker view over this and `ModelThinkingMode`.
public enum ModelReasoningEffort: String, Codable, CaseIterable, Sendable {
    // Ladder order. Which of these a family renders is its own list
    // (`ModelReasoningControl.thinkingWithEffortLevels`): Qwen3.8-Flash-Next
    // defines low|medium|xhigh, Inkling 2 minimal through xhigh.
    case minimal
    case low
    case medium
    case high
    case xhigh

    /// Environment resolution mirroring `ModelThinkingMode.resolved`:
    /// `STOWAWAY_REASONING_EFFORT` selects a level, and unset or unknown values
    /// keep the safe default of nil (the template's own default applies).
    public static func resolved(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> ModelReasoningEffort? {
        guard let raw = environment["STOWAWAY_REASONING_EFFORT"]?.lowercased() else {
            return nil
        }
        return ModelReasoningEffort(rawValue: raw)
    }
}

/// Tokenizer wrapper for the compatible Qwen3.5-MoE ChatML model family.
///
/// Loads tokenizer sidecars in a completed `.gturbo/tokenizer/` directory.
/// Exposes typed accessors for the IDs the generator actually needs (BOS / EOS /
/// pad / end-of-turn) and adapts encode/decode to Int32 to match the buffer
/// types kernels consume.
///
/// Stowaway owns the minimal chat framing because the upstream
/// `tokenizer_config.json` has no `chat_template`. Literal control-token text in
/// user content is accepted as a trusted-input research-runtime limitation.
/// unchecked-invariant: immutable after `load`. The stored token ids and the
/// underlying swift-transformers tokenizer are never mutated afterwards, so
/// concurrent encode/decode calls only read.
public struct GFTokenizer: @unchecked Sendable {
    /// The prompt format a tokenizer speaks. ChatML is Qwen's (`<|im_start|>`,
    /// `<think>`, `<tool_call>`); Gemma 4's uses `<|turn>`/`<turn|>` turns, a
    /// `<|channel>thought\n…<channel|>` reasoning channel and
    /// `<|tool_call>call:NAME{…}<tool_call|>` calls, with a SentencePiece-style
    /// vocabulary. Chosen from the tokenizer's own decoder and markers.
    public enum ChatDialect: Sendable, Equatable {
        case chatml
        case gemma
        /// LiquidAI LFM2: ChatML turns (`<|im_start|>`, `<|im_end|>`) and
        /// `<think>`, but Pythonic tool calls between `<|tool_call_start|>`
        /// and `<|tool_call_end|>`, tool results as a `tool` role turn, and a
        /// template that writes `<|startoftext|>` itself. Rendered through
        /// its own Jinja template only.
        case lfm
        /// RecursiveSI Flint: ChatML-adjacent turns with `<|begin_of_text|>` (BOS,
        /// never prepended in chat), `<|end_of_text|>` (EOS/turn-end), `<|system|>`,
        /// `<|user|>`, `<|assistant|>`, `<|observation|>`, `<|developer|>`, `<think>`,
        /// and GLM-4.7 XML `<tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>`.
        case flint
        /// Maxwell V1: Turns with `<|maxwell_start|>` and `<|maxwell_end|>`, `<s>` (BOS),
        /// `</s>` (EOS), `<pad>`, `<think>`, `<tool_call>`, `<tool_response>`.
        case maxwell
        /// ThinkingMachines Inkling 2: Turns with `<|message_user|>`, `<|message_model|>`, `<|end_message|>`.
        case inkling
    }

    /// The literal text of the tool-call markers in this dialect.
    public var toolCallMarkers: (start: String, end: String) {
        switch dialect {
        case .lfm: return ("<|tool_call_start|>", "<|tool_call_end|>")
        case .chatml, .flint, .maxwell: return ("<tool_call>", "</tool_call>")
        case .gemma: return ("<|tool_call>", "<tool_call|>")
        case .inkling: return ("<|content_invoke_tool_json|>", "<|end_message|>")
        }
    }

    public let dialect: ChatDialect
    /// Nominal BOS. This is `<|endoftext|>` (the config's unused
    /// `bos_token_id`); it is never prepended — see `encode(_:addBOS:)`.
    public let bosID: Int32
    public let eosID: Int32
    public let padID: Int32
    public let endOfTurnID: Int32
    public let toolCallStartID: Int32
    public let toolCallEndID: Int32
    public let toolResponseID: Int32
    public let toolResponseEndID: Int32
    /// Alias of the `<think>` / `</think>` markers.
    public let channelStartID: Int32
    public let channelEndID: Int32
    /// ChatML `<think>` / `</think>` special-token IDs.
    public let thinkStartID: Int32?
    public let thinkEndID: Int32?
    public let stopTokenIDs: Set<Int32>
    public let vocabSize: Int
    /// Ids the detokenizer can turn into text: the tokenizer's own count,
    /// which can be smaller than `vocabSize` (the head's padded rows; Qwen's
    /// is 248,320 rows for 248,077 tokens). A sampled id past it has no token,
    /// so the sampler is held to this width (upstream AUD-0101).
    public let decodableVocabSize: Int

    /// Tokens that stand for a control marker rather than for text: the ChatML
    /// turn and tool barriers, the channel markers, and every stop token.
    ///
    /// Anything that reads a token as *bytes* -- the JSON grammar's token table
    /// is the one caller -- must skip these. Their `convertIdToToken` text is
    /// the marker's spelling, not a byte string the model emitted, and a
    /// grammar that treated `<|im_end|>` as those nine characters would allow a
    /// marker inside a JSON string, where the streaming decoder would then
    /// swallow it as a barrier.
    public var nonByteTokenIDs: Set<Int32> {
        var ids: Set<Int32> = [
            bosID, eosID, padID, endOfTurnID,
            toolCallStartID, toolCallEndID, toolResponseID, toolResponseEndID,
            channelStartID, channelEndID,
        ]
        if let thinkStartID { ids.insert(thinkStartID) }
        if let thinkEndID { ids.insert(thinkEndID) }
        ids.formUnion(stopTokenIDs)
        if dialect == .flint {
            for token in ["<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>", "<|system|>", "<|assistant|>"] {
                if let tid = Self.specialTokenID(tokenizer, token) {
                    ids.insert(Int32(tid))
                }
            }
        }
        if dialect == .maxwell {
            for token in ["<|maxwell_start|>", "<|maxwell_end|>"] {
                if let tid = Self.specialTokenID(tokenizer, token) {
                    ids.insert(Int32(tid))
                }
            }
        }
        if dialect == .inkling {
            for token in [
                "<|message_user|>", "<|message_model|>", "<|message_system|>",
                "<|message_tool|>", "<|content_text|>", "<|content_image|>",
                "<|content_xml|>", "<|content_tool_error|>", "<|begin_of_text|>",
            ] {
                if let tid = Self.specialTokenID(tokenizer, token) {
                    ids.insert(Int32(tid))
                }
            }
        }
        return ids
    }
    public let thinkingMode: ModelThinkingMode
    /// Requested effort override for effort-aware templates; nil means the
    /// template's own default. Cleared when thinking is off because every
    /// supported template ignores effort without thinking.
    public let reasoningEffort: ModelReasoningEffort?
    /// The instruction the bundled template injects at the head of the system
    /// block for the active thinking/effort context (Qwen3.8-style templates
    /// inject an effort sentence; binary templates inject nothing). Derived
    /// from the template so it owns the wording; the manual ChatML renderer
    /// mirrors it.
    private let effortSystemInstruction: String?

    /// Generation-prompt suffix appended after the last message: derived from
    /// the tokenizer's bundled `chat_template.jinja`
    /// (`add_generation_prompt` with thinking disabled) when available,
    /// falling back to the pinned constant otherwise (R6).
    private let generationSuffix: String

    @usableFromInline
    let tokenizer: any Tokenizer
    let byteLevelDecoderConfiguration: GFByteLevelDecoderConfiguration
    /// Every control token's spelling (added tokens marked special), longest
    /// first: text in a message that spells one is kept as text, not turned
    /// into the token (`encodeNeutralizingControlText`).
    let controlTokens: [(text: String, id: Int32)]
    /// A chat template rendered instead of the tokenizer folder's own; see
    /// `load(from:thinkingMode:reasoningEffort:chatTemplate:)`.
    public let chatTemplateOverride: String?
    /// Every chat goes through the template, not the manual ChatML renderer,
    /// because the template writes turns that renderer does not
    /// (`writesOwnChatMLTurns`; Qwen4).
    public let rendersChatThroughTemplate: Bool

    /// `chatTemplate`, when given, is rendered in place of the folder's
    /// `chat_template.jinja`: the same weights and vocabulary under another
    /// model's prompt format (Tiel is Ornith's weights with the Sharp
    /// template). The folder's own template is never modified, so an install's
    /// manifest and receipt stay valid.
    public static func load(
        from folder: URL,
        thinkingMode: ModelThinkingMode = .off,
        reasoningEffort: ModelReasoningEffort? = nil,
        chatTemplate: String? = nil
    ) async throws -> GFTokenizer {
        try await GFTokenizerLoadCoordinator.shared.load(
            .local(folder.standardizedFileURL.path, thinkingMode, reasoningEffort, chatTemplate))
    }

    public static func load(forModelDirectory modelDirectory: URL,
                            thinkingMode: ModelThinkingMode = .off,
                            reasoningEffort: ModelReasoningEffort? = nil,
                            environment: [String: String] = ProcessInfo.processInfo.environment) async throws -> GFTokenizer {
        try requireModelDirectory(modelDirectory)
        guard let folder = tokenizerFolder(forModelDirectory: modelDirectory, environment: environment) else {
            throw GFTokenizerError.missingToolTemplate
        }
        return try await load(from: folder,
                              thinkingMode: thinkingMode,
                              reasoningEffort: reasoningEffort)
    }

    /// Throws `modelDirectoryNotFound` when nothing exists at `modelDirectory`.
    ///
    /// A path that does not exist is a typo or a moved install, not a damaged
    /// tokenizer, and the user needs to be told which. Call it before looking
    /// for the tokenizer inside the directory. It checks existence only: a
    /// Gemma 4 install is passed as its `.gturbo` path.
    public static func requireModelDirectory(_ modelDirectory: URL,
                                             fileManager: FileManager = .default) throws {
        let resolved = modelDirectory.standardizedFileURL
        guard fileManager.fileExists(atPath: resolved.path) else {
            throw GFTokenizerError.modelDirectoryNotFound(resolved.path)
        }
    }

    public static func tokenizerFolder(forModelDirectory modelDirectory: URL,
                                       environment: [String: String] = ProcessInfo.processInfo.environment,
                                       fileManager: FileManager = .default) -> URL? {
        let sidecar = modelDirectory
            .standardizedFileURL
            .appendingPathComponent("tokenizer", isDirectory: true)
        if hasTokenizerJSON(in: sidecar, fileManager: fileManager) {
            return sidecar
        }

        guard let override = environment["STOWAWAY_TOKENIZER_DIR"], !override.isEmpty else {
            return nil
        }
        let overrideURL = URL(fileURLWithPath: override).standardizedFileURL
        return hasTokenizerJSON(in: overrideURL, fileManager: fileManager) ? overrideURL : nil
    }

    /// The folder to hand to `load(from:)` for a model directory, in either
    /// shape this project ships: a safetensors snapshot keeps `tokenizer.json`
    /// at the directory root, a `.gturbo` install keeps it under `tokenizer/`.
    ///
    /// `tokenizerFolder(forModelDirectory:)` answers only the second shape --
    /// it is about locating a *sidecar* -- so a caller that has a model
    /// directory and needs the folder `load(from:)` can actually read must use
    /// this instead. Passing the model directory to `load(from:)` works for a
    /// snapshot and fails for every install, which is the bug this exists to
    /// keep from being written twice.
    public static func resolvedTokenizerFolder(
        forModelDirectory modelDirectory: URL,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        fileManager: FileManager = .default
    ) -> URL? {
        let root = modelDirectory.standardizedFileURL
        if hasTokenizerJSON(in: root, fileManager: fileManager) {
            return root
        }
        return tokenizerFolder(forModelDirectory: root,
                               environment: environment,
                               fileManager: fileManager)
    }

    static func loadUncached(
        from folder: URL,
        thinkingMode: ModelThinkingMode,
        reasoningEffort: ModelReasoningEffort? = nil,
        chatTemplate: String? = nil
    ) async throws -> GFTokenizer {
        let underlying = try await AutoTokenizer.from(modelFolder: folder)
        let decoder = try GFByteLevelDecoderConfiguration.load(
            from: folder.appendingPathComponent("tokenizer.json"),
            tokenizer: underlying)
        return try GFTokenizer(tokenizer: underlying,
                               byteLevelDecoderConfiguration: decoder,
                               thinkingMode: thinkingMode,
                               reasoningEffort: reasoningEffort,
                               chatTemplate: (chatTemplate ?? bundledTemplateNeedingSanitizing(in: folder))
                                   .map(Self.sanitizeChatTemplate))
    }

    /// The folder's own `chat_template.jinja` when it passes Python keyword
    /// arguments to `tojson` (Inkling's template as downloaded:
    /// `tojson(sort_keys=true, separators=(",", ":"))`), which swift-jinja
    /// rejects mid-render; nil otherwise, so a template that needs nothing
    /// keeps rendering exactly as before. An install written by a route that
    /// copies the template as shipped (a GGUF import) would otherwise fail its
    /// first request with tools.
    ///
    /// Also the template when it writes ChatML turns the manual renderer
    /// cannot (`rendersChatThroughTemplate`), so the tokenizer holds the text
    /// it must render every chat through.
    static func bundledTemplateNeedingSanitizing(in folder: URL) -> String? {
        guard let text = try? String(contentsOf: folder.appendingPathComponent("chat_template.jinja"),
                                     encoding: .utf8),
              sanitizeChatTemplate(text) != text || writesOwnChatMLTurns(text) else { return nil }
        return text
    }

    /// A ChatML template the manual renderer does not reproduce: it gives
    /// tool results a `tool` turn of their own (`<|im_start|>tool`), where
    /// the Qwen 3.5/3.6 templates the manual renderer mirrors wrap them in a
    /// user turn's `<tool_response>`. Qwen4's does, and it also opens every
    /// chat with its own system line ("Reasoning effort is set to off.")
    /// and writes `<think>` with no newlines.
    static func writesOwnChatMLTurns(_ template: String) -> Bool {
        template.contains("<|im_start|>tool")
    }

    /// Sanitizes Jinja chat templates for `swift-jinja` compatibility.
    /// In Python/transformers, templates often use `tojson(sort_keys=true, separators=(",", ":"))`
    /// or `tojson(separators=(",", ":"))`. `swift-jinja` strictly checks parameter names and rejects
    /// any unexpected kwargs with a runtime error. `swift-jinja`'s `tojson` already outputs sorted keys
    /// and compact separators by default.
    public static func sanitizeChatTemplate(_ template: String) -> String {
        var result = template
        // 1. Remove separators=(...) inside tojson
        if let regex = try? NSRegularExpression(pattern: #",\s*separators\s*=\s*\([^)]*\)"#) {
            result = regex.stringByReplacingMatches(
                in: result, range: NSRange(result.startIndex..., in: result), withTemplate: "")
        }
        if let regex = try? NSRegularExpression(pattern: #"separators\s*=\s*\([^)]*\)\s*,?"#) {
            result = regex.stringByReplacingMatches(
                in: result, range: NSRange(result.startIndex..., in: result), withTemplate: "")
        }
        // 2. Remove sort_keys=... inside tojson
        if let regex = try? NSRegularExpression(pattern: #",\s*sort_keys\s*=\s*[^,)\s]+"#) {
            result = regex.stringByReplacingMatches(
                in: result, range: NSRange(result.startIndex..., in: result), withTemplate: "")
        }
        if let regex = try? NSRegularExpression(pattern: #"sort_keys\s*=\s*[^,)\s]+\s*,?"#) {
            result = regex.stringByReplacingMatches(
                in: result, range: NSRange(result.startIndex..., in: result), withTemplate: "")
        }
        // 3. Clean up empty parens: tojson() -> tojson
        if let regex = try? NSRegularExpression(pattern: #"tojson\(\s*\)"#) {
            result = regex.stringByReplacingMatches(
                in: result, range: NSRange(result.startIndex..., in: result), withTemplate: "tojson")
        }
        return stripComments(renamingCallVariable(result))
    }

    /// `call` is a block keyword to swift-jinja's lexer (`{% call %}`), so a
    /// template that names a loop variable `call` -- Qwen4's tool-result
    /// ordering does: `{%- for call in message.get('tool_calls') or [] -%}`
    /// -- fails to parse ("Expected identifier but found call."), though
    /// Python's Jinja reads it as a name. Inside statement tags, and only in
    /// a template with no `{% call %}` block of its own, the name becomes
    /// `stowaway_call`. A `call` touching a quote or a dot is left alone, so a
    /// string or an attribute (`tool_call.call`) keeps its text.
    static func renamingCallVariable(_ template: String) -> String {
        guard template.contains("call"),
              let block = try? NSRegularExpression(pattern: #"\{%-?\s*call\b"#),
              block.firstMatch(in: template, range: NSRange(template.startIndex..., in: template)) == nil,
              let tag = try? NSRegularExpression(pattern: #"\{%.*?%\}"#, options: [.dotMatchesLineSeparators]),
              let name = try? NSRegularExpression(pattern: #"(?<![\w.'"])call(?![\w'"])"#)
        else { return template }
        var result = ""
        var cursor = template.startIndex
        for match in tag.matches(in: template, range: NSRange(template.startIndex..., in: template)) {
            guard let range = Range(match.range, in: template) else { continue }
            result += template[cursor..<range.lowerBound]
            let statement = String(template[range])
            result += name.stringByReplacingMatches(
                in: statement, range: NSRange(statement.startIndex..., in: statement),
                withTemplate: "stowaway_call")
            cursor = range.upperBound
        }
        result += template[cursor...]
        return result
    }

    /// Applies a comment's whitespace control (`{#-` strips the whitespace
    /// before it, `-#}` the whitespace after it) and leaves the comment itself
    /// to swift-jinja, which renders `{# ... #}` as nothing but implements
    /// whitespace control only for `{%- -%}` and `{{- -}}`. Without this the
    /// blank line before Gemma 4's `{#- Pre-scan ... -#}` reached every prompt
    /// as a newline after `<bos>` (and a second one after a system turn) that
    /// neither transformers nor llama.cpp renders. Mirrors swift-jinja's own
    /// handling of `{%-`: a literal `{` before the tag keeps one space, so the
    /// two cannot merge into `{{`.
    static func stripComments(_ template: String) -> String {
        guard template.contains("{#-") || template.contains("-#}") else { return template }
        var result = template
        for (pattern, replacement) in [(#"^\s*\{#-"#, "{#"), (#"\{\s+\{#-"#, "{ {#"),
                                       (#"([^\{\s])\s*\{#-"#, "$1{#"), (#"-#\}\s*"#, "#}")] {
            guard let regex = try? NSRegularExpression(pattern: pattern) else { return template }
            result = regex.stringByReplacingMatches(
                in: result, range: NSRange(result.startIndex..., in: result), withTemplate: replacement)
        }
        return result
    }

    private static func hasTokenizerJSON(in folder: URL, fileManager: FileManager) -> Bool {
        fileManager.fileExists(atPath: folder.appendingPathComponent("tokenizer.json").path)
    }

    public init(
        tokenizer: any Tokenizer,
        thinkingMode: ModelThinkingMode = .off,
        reasoningEffort: ModelReasoningEffort? = nil,
        chatTemplate: String? = nil
    ) throws {
        try self.init(
            tokenizer: tokenizer,
            byteLevelDecoderConfiguration: .knownChatMLTokens(tokenizer: tokenizer),
            thinkingMode: thinkingMode,
            reasoningEffort: reasoningEffort,
            chatTemplate: chatTemplate)
    }

    init(tokenizer: any Tokenizer,
         byteLevelDecoderConfiguration: GFByteLevelDecoderConfiguration,
         thinkingMode: ModelThinkingMode = .off,
         reasoningEffort: ModelReasoningEffort? = nil,
         chatTemplate: String? = nil) throws {
        self.tokenizer = tokenizer
        // Qwen4's tokenizer flags its think and tool markers special, where
        // every earlier ChatML tokenizer has them as plain added tokens. The
        // runtime reads them as text (the reasoning split and the tool-call
        // parsers find them in the decoded stream), so they are read as
        // literals here. A tokenizer that already has them literal is
        // unchanged; Inkling's markers are not ChatML's and are left alone.
        let byteLevelDecoderConfiguration = Self.specialTokenID(tokenizer, "<|message_user|>") == nil
            ? byteLevelDecoderConfiguration.readingAsLiterals(Self.chatMLLiteralMarkers)
            : byteLevelDecoderConfiguration
        self.byteLevelDecoderConfiguration = byteLevelDecoderConfiguration
        self.controlTokens = byteLevelDecoderConfiguration.addedTokens
            .filter { $0.value.special && !$0.value.content.isEmpty }
            .map { (text: $0.value.content, id: $0.key) }
            .sorted { $0.text.count != $1.text.count ? $0.text.count > $1.text.count : $0.id < $1.id }
        self.chatTemplateOverride = chatTemplate.map(Self.sanitizeChatTemplate)

        let resolved: ResolvedSpecialTokens
        if byteLevelDecoderConfiguration.kind == .metaspaceByteFallback,
           Self.specialTokenID(tokenizer, Self.gemmaTurnOpen) != nil {
            self.dialect = .gemma
            resolved = try Self.resolveGemmaTokens(tokenizer)
        } else if Self.specialTokenID(tokenizer, Self.lfmToolCallStart) != nil {
            self.dialect = .lfm
            resolved = try Self.resolveLFMTokens(tokenizer)
            try Self.validateStreamingDecoder(byteLevelDecoderConfiguration,
                                              tokenizer: tokenizer,
                                              resolved: resolved,
                                              toolMarkers: (Self.lfmToolCallStart,
                                                            Self.lfmToolCallEnd),
                                              hasToolResponseMarkers: false)
        } else if Self.specialTokenID(tokenizer, "<|message_user|>") != nil {
            self.dialect = .inkling
            resolved = try Self.resolveInklingTokens(tokenizer)
        } else if Self.specialTokenID(tokenizer, Self.flintBeginOfText) != nil {
            self.dialect = .flint
            resolved = try Self.resolveFlintTokens(tokenizer)
            try Self.validateStreamingDecoder(byteLevelDecoderConfiguration,
                                              tokenizer: tokenizer,
                                              resolved: resolved,
                                              toolMarkers: ("<tool_call>", "</tool_call>"),
                                              hasToolResponseMarkers: true)
        } else if Self.specialTokenID(tokenizer, Self.maxwellStart) != nil {
            self.dialect = .maxwell
            resolved = try Self.resolveMaxwellTokens(tokenizer)
            try Self.validateStreamingDecoder(byteLevelDecoderConfiguration,
                                              tokenizer: tokenizer,
                                              resolved: resolved,
                                              toolMarkers: ("<tool_call>", "</tool_call>"),
                                              hasToolResponseMarkers: true)
        } else {
            self.dialect = .chatml
            resolved = try Self.resolveChatMLTokens(tokenizer)
            try Self.validateStreamingDecoder(byteLevelDecoderConfiguration,
                                              tokenizer: tokenizer,
                                              resolved: resolved)
        }
        self.bosID = resolved.bosID
        self.eosID = resolved.eosID
        self.padID = resolved.padID
        self.endOfTurnID = resolved.endOfTurnID
        self.toolCallStartID = resolved.toolCallStartID
        self.toolCallEndID = resolved.toolCallEndID
        self.toolResponseID = resolved.toolResponseID
        self.toolResponseEndID = resolved.toolResponseEndID
        self.channelStartID = resolved.channelStartID
        self.channelEndID = resolved.channelEndID
        self.thinkStartID = resolved.thinkStartID
        self.thinkEndID = resolved.thinkEndID
        self.stopTokenIDs = resolved.stopTokenIDs
        self.rendersChatThroughTemplate = dialect == .chatml
            && (chatTemplate.map(Self.writesOwnChatMLTurns) ?? false)
        self.vocabSize = resolved.vocabSize
        self.decodableVocabSize = Self.highestDecodableID(tokenizer, below: resolved.vocabSize)
            .map { $0 + 1 } ?? resolved.vocabSize
        let reasoning = Self.effectiveReasoning(thinkingMode: thinkingMode,
                                                reasoningEffort: reasoningEffort,
                                                dialect: dialect)
        let thinkingMode = reasoning.thinkingMode
        self.thinkingMode = thinkingMode
        // Every supported template ignores effort while thinking is off, so
        // an off-mode tokenizer stores none rather than an inert value.
        let activeEffort = thinkingMode.isEnabled ? reasoning.effort : nil
        self.reasoningEffort = activeEffort
        let context = Self.templateContext(thinkingEnabled: thinkingMode.isEnabled,
                                           reasoningEffort: activeEffort,
                                           dialect: dialect)
        let template = chatTemplate.map(ChatTemplateArgument.literal)
        self.generationSuffix = Self.deriveGenerationSuffix(
            tokenizer, thinkingEnabled: thinkingMode.isEnabled, context: context,
            template: template)
        self.effortSystemInstruction = thinkingMode.isEnabled
            ? Self.deriveEffortSystemInstruction(tokenizer, context: context, template: template)
            : nil
    }

    /// The template every render uses: the override when one was given,
    /// otherwise nil, which selects the tokenizer folder's own.
    private var chatTemplateArgument: ChatTemplateArgument? {
        chatTemplateOverride.map(ChatTemplateArgument.literal)
    }

    /// The thinking settings a tokenizer actually renders for a request.
    ///
    /// Inkling 2 cannot turn thinking off. Its template has no switch, and
    /// its lowest level (0) still reasons: the model card says so, and in
    /// practice it wrote its whole answer as reasoning and returned empty
    /// content. So "off" for Inkling means its lowest named level, minimal
    /// (0.1), which reasons briefly and then answers. Doing it here covers
    /// every way off arrives (the CLI's default, `--thinking off`, and a
    /// request that switches thinking off), and the tokenizer then reports
    /// thinking on, so its reasoning is not counted as unrequested.
    public static func effectiveReasoning(
        thinkingMode: ModelThinkingMode,
        reasoningEffort: ModelReasoningEffort?,
        dialect: ChatDialect
    ) -> (thinkingMode: ModelThinkingMode, effort: ModelReasoningEffort?) {
        if dialect == .inkling && !thinkingMode.isEnabled {
            return (.on, .minimal)
        }
        return (thinkingMode, reasoningEffort)
    }

    /// Whether a tokenizer for this dialect renders thinking off as asked.
    public static func honoursThinkingOff(_ dialect: ChatDialect) -> Bool {
        effectiveReasoning(thinkingMode: .off, reasoningEffort: nil, dialect: dialect)
            .thinkingMode == .off
    }

    /// The Jinja context shared by every bundled-template render: the binary
    /// switch always, plus the effort override only when one is active (an
    /// absent key selects the template's own default level).
    static func templateContext(
        thinkingEnabled: Bool,
        reasoningEffort: ModelReasoningEffort?,
        dialect: ChatDialect
    ) -> [String: any Sendable] {
        var context: [String: any Sendable] = ["enable_thinking": thinkingEnabled]
        if let reasoningEffort {
            context["reasoning_effort"] = reasoningEffort.rawValue
        }
        return context
    }

    private var templateContext: [String: any Sendable] {
        Self.templateContext(thinkingEnabled: thinkingMode.isEnabled,
                             reasoningEffort: reasoningEffort,
                             dialect: dialect)
    }

    private struct ResolvedSpecialTokens {
        let bosID: Int32
        let eosID: Int32
        let padID: Int32
        let endOfTurnID: Int32
        let toolCallStartID: Int32
        let toolCallEndID: Int32
        let toolResponseID: Int32
        let toolResponseEndID: Int32
        let channelStartID: Int32
        let channelEndID: Int32
        let thinkStartID: Int32?
        let thinkEndID: Int32?
        let stopTokenIDs: Set<Int32>
        let vocabSize: Int
    }

    /// The markers a ByteLevel ChatML-family stream carries as text.
    static let chatMLLiteralMarkers: Set<String> = [
        "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
    ]

    private static func validateStreamingDecoder(
        _ decoder: GFByteLevelDecoderConfiguration,
        tokenizer: any Tokenizer,
        resolved: ResolvedSpecialTokens,
        toolMarkers: (start: String, end: String) = ("<tool_call>", "</tool_call>"),
        hasToolResponseMarkers: Bool = true
    ) throws {
        var literalMarkers: [(Int32, String)] = [
            (resolved.toolCallStartID, toolMarkers.start),
            (resolved.toolCallEndID, toolMarkers.end),
            (resolved.channelStartID, "<think>"),
            (resolved.channelEndID, "</think>"),
        ]
        if hasToolResponseMarkers {
            literalMarkers += [
                (resolved.toolResponseID, "<tool_response>"),
                (resolved.toolResponseEndID, "</tool_response>"),
            ]
        }
        for (id, content) in literalMarkers {
            guard let added = decoder.addedTokens[id],
                  added.content == content, !added.special else {
                throw GFTokenizerError.unsupportedForDialect(
                    "ChatML control token \(content) must be a literal ByteLevel barrier")
            }
        }

        let filteredMarkers = [resolved.eosID, resolved.endOfTurnID]
        for id in filteredMarkers {
            guard decoder.addedTokens[id]?.special == true else {
                let token = tokenizer.convertIdToToken(Int(id)) ?? "id \(id)"
                throw GFTokenizerError.unsupportedForDialect(
                    "ChatML stop token \(token) must be marked special")
            }
        }
    }

    /// Resolves a token string to its ID, rejecting the unk-token fallback
    /// some tokenizers substitute for out-of-vocabulary strings.
    static func specialTokenID(_ tokenizer: any Tokenizer, _ token: String) -> Int? {
        guard let id = tokenizer.convertTokenToId(token),
              tokenizer.convertIdToToken(id) == token else { return nil }
        return id
    }

    /// Resolves a token string to its 32-bit ID using this tokenizer.
    public func specialTokenID(_ token: String) -> Int32? {
        Self.specialTokenID(tokenizer, token).map(Int32.init)
    }

    /// The model's padded embedding/lm_head row count. The tokenizer's own
    /// vocab (248 077 for Qwen) is smaller; logits buffers and the
    /// embedding/lm_head are sized to the padded rows, and `vocabSize`
    /// reports at least this many.
    private static let paddedLogitsVocabSize = 248_320

    /// Derive the tokenizer's actual vocab by probing `convertIdToToken` for
    /// the first invalid id. Standard vocab files keep ids dense from 0, so
    /// the first nil is the vocab count. Bounded so a pathological tokenizer
    /// cannot make init scan forever; nil means "no reliable derivation".
    /// The highest id below `limit` that has a token, scanning down from the
    /// top: the padded head rows past the tokenizer's end are the only ids it
    /// excludes, so a hole lower in the vocabulary (a synthetic fixture has
    /// one) cannot shrink it.
    private static func highestDecodableID(_ tokenizer: any Tokenizer, below limit: Int) -> Int? {
        var id = limit - 1
        while id >= 0 {
            if tokenizer.convertIdToToken(id) != nil { return id }
            id -= 1
        }
        return nil
    }

    private static func derivedVocabSize(_ tokenizer: any Tokenizer) -> Int? {
        // 2,097,152 — far above any shipping vocab.
        let upperBound = 1 << 21
        for id in 0..<upperBound where tokenizer.convertIdToToken(id) == nil {
            return id
        }
        return nil
    }

    private static let gemmaTurnOpen = "<|turn>"
    private static let gemmaTurnClose = "<turn|>"

    /// Gemma 4's control tokens. The thought channel is `<|channel>` …
    /// `<channel|>`, so those double as the think markers. A tool call ends
    /// the turn with `<|tool_response>` (the model hands over for the result),
    /// which is why that is a stop token here.
    private static func resolveGemmaTokens(
        _ tokenizer: any Tokenizer
    ) throws -> ResolvedSpecialTokens {
        func id(_ token: String) throws -> Int32 {
            guard let value = specialTokenID(tokenizer, token) else {
                throw GFTokenizerError.missingSpecialToken(token)
            }
            return Int32(value)
        }
        let bos = try id("<bos>")
        let eos = try id("<eos>")
        let turnClose = try id(gemmaTurnClose)
        let toolResponse = try id("<|tool_response>")
        let channelStart = try id("<|channel>")
        let channelEnd = try id("<channel|>")
        return ResolvedSpecialTokens(
            bosID: bos,
            eosID: eos,
            padID: try id("<pad>"),
            endOfTurnID: turnClose,
            toolCallStartID: try id("<|tool_call>"),
            toolCallEndID: try id("<tool_call|>"),
            toolResponseID: toolResponse,
            toolResponseEndID: try id("<tool_response|>"),
            channelStartID: channelStart,
            channelEndID: channelEnd,
            thinkStartID: channelStart,
            thinkEndID: channelEnd,
            stopTokenIDs: [eos, turnClose, toolResponse],
            vocabSize: max(Self.derivedVocabSize(tokenizer) ?? 0, 262_144))
    }

    private static func resolveChatMLTokens(
        _ tokenizer: any Tokenizer
    ) throws -> ResolvedSpecialTokens {
        func id(_ token: String) throws -> Int32 {
            guard let value = specialTokenID(tokenizer, token) else {
                throw GFTokenizerError.missingSpecialToken(token)
            }
            return Int32(value)
        }
        // `<|im_start|>` is required even though no stored property holds it;
        // template rendering relies on the tokenizer recognizing its text.
        _ = try id(Self.imStartMark)
        let imEnd = try id(Self.imEndMark)
        let endOfText = try id("<|endoftext|>")
        let toolCallStart = try id("<tool_call>")
        let toolCallEnd = try id("</tool_call>")
        let toolResponse = try id("<tool_response>")
        let toolResponseEnd = try id("</tool_response>")
        let thinkStart = try id("<think>")
        let thinkEnd = try id("</think>")
        return ResolvedSpecialTokens(
            bosID: endOfText,
            eosID: endOfText,
            padID: endOfText,
            endOfTurnID: imEnd,
            toolCallStartID: toolCallStart,
            toolCallEndID: toolCallEnd,
            toolResponseID: toolResponse,
            toolResponseEndID: toolResponseEnd,
            channelStartID: thinkStart,
            channelEndID: thinkEnd,
            thinkStartID: thinkStart,
            thinkEndID: thinkEnd,
            stopTokenIDs: [imEnd, endOfText],
            // At least the model's padded embedding/lm_head rows; larger when
            // the tokenizer's own vocab (derived from `convertIdToToken`)
            // exceeds them.
            vocabSize: max(Self.derivedVocabSize(tokenizer) ?? 0,
                           Self.paddedLogitsVocabSize))
    }

    private static let lfmToolCallStart = "<|tool_call_start|>"
    private static let lfmToolCallEnd = "<|tool_call_end|>"
    /// LFM2 has no tool-response markers (a result is a `tool` role turn).
    /// A value no token id can take stands in for them.
    static let absentMarkerID: Int32 = -1

    /// LiquidAI LFM2's tokens: ChatML turns with `<|im_end|>` as both end of
    /// turn and EOS, `<|startoftext|>` as BOS (written by the template), and
    /// the Pythonic tool-call markers.
    private static func resolveLFMTokens(
        _ tokenizer: any Tokenizer
    ) throws -> ResolvedSpecialTokens {
        func id(_ token: String) throws -> Int32 {
            guard let value = specialTokenID(tokenizer, token) else {
                throw GFTokenizerError.missingSpecialToken(token)
            }
            return Int32(value)
        }
        _ = try id(Self.imStartMark)
        let imEnd = try id(Self.imEndMark)
        let endOfText = try id("<|endoftext|>")
        let thinkStart = try id("<think>")
        let thinkEnd = try id("</think>")
        return ResolvedSpecialTokens(
            bosID: try id("<|startoftext|>"),
            eosID: imEnd,
            padID: try id("<|pad|>"),
            endOfTurnID: imEnd,
            toolCallStartID: try id(lfmToolCallStart),
            toolCallEndID: try id(lfmToolCallEnd),
            toolResponseID: absentMarkerID,
            toolResponseEndID: absentMarkerID,
            channelStartID: thinkStart,
            channelEndID: thinkEnd,
            thinkStartID: thinkStart,
            thinkEndID: thinkEnd,
            stopTokenIDs: [imEnd, endOfText],
            vocabSize: max(Self.derivedVocabSize(tokenizer) ?? 0, 128_000))
    }

    private static let flintBeginOfText = "<|begin_of_text|>"

    /// RecursiveSI Flint's tokens: `<|end_of_text|>` as EOS, `<|begin_of_text|>`
    /// as nominal BOS (never prepended in chat), `<tool_call>` / `</tool_call>`
    /// with XML argument tags, and stop tokens on user/observation/developer roles.
    private static func resolveFlintTokens(
        _ tokenizer: any Tokenizer
    ) throws -> ResolvedSpecialTokens {
        func id(_ token: String) throws -> Int32 {
            guard let value = specialTokenID(tokenizer, token) else {
                throw GFTokenizerError.missingSpecialToken(token)
            }
            return Int32(value)
        }
        let bos = try id("<|begin_of_text|>")
        let eos = try id("<|end_of_text|>")
        let user = try id("<|user|>")
        let observation = try id("<|observation|>")
        let developer = try id("<|developer|>")
        _ = try id("<|assistant|>")
        _ = try id("<|system|>")
        let thinkStart = try id("<think>")
        let thinkEnd = try id("</think>")
        let toolCallStart = try id("<tool_call>")
        let toolCallEnd = try id("</tool_call>")
        let toolResponse = try id("<tool_response>")
        let toolResponseEnd = try id("</tool_response>")
        return ResolvedSpecialTokens(
            bosID: bos,
            eosID: eos,
            padID: eos,
            endOfTurnID: eos,
            toolCallStartID: toolCallStart,
            toolCallEndID: toolCallEnd,
            toolResponseID: toolResponse,
            toolResponseEndID: toolResponseEnd,
            channelStartID: thinkStart,
            channelEndID: thinkEnd,
            thinkStartID: thinkStart,
            thinkEndID: thinkEnd,
            stopTokenIDs: [eos, user, observation, developer],
            vocabSize: max(Self.derivedVocabSize(tokenizer) ?? 0, 150_144))
    }

    private static let maxwellStart = "<|maxwell_start|>"
    private static let maxwellEnd = "<|maxwell_end|>"

    /// Maxwell V1's tokens: `<s>` as BOS, `</s>` as EOS, `<|maxwell_start|>` and
    /// `<|maxwell_end|>` as turn delimiters, `<think>` / `</think>` reasoning tags,
    /// and `<tool_call>` / `<tool_response>` function tags.
    private static func resolveMaxwellTokens(
        _ tokenizer: any Tokenizer
    ) throws -> ResolvedSpecialTokens {
        func id(_ token: String) throws -> Int32 {
            guard let value = specialTokenID(tokenizer, token) else {
                throw GFTokenizerError.missingSpecialToken(token)
            }
            return Int32(value)
        }
        _ = try id(Self.maxwellStart)
        let maxwellEnd = try id(Self.maxwellEnd)
        let bos = try id("<s>")
        let eos = try id("</s>")
        let pad = try id("<pad>")
        let thinkStart = try id("<think>")
        let thinkEnd = try id("</think>")
        let toolCallStart = try id("<tool_call>")
        let toolCallEnd = try id("</tool_call>")
        let toolResponse = try id("<tool_response>")
        let toolResponseEnd = try id("</tool_response>")
        return ResolvedSpecialTokens(
            bosID: bos,
            eosID: eos,
            padID: pad,
            endOfTurnID: maxwellEnd,
            toolCallStartID: toolCallStart,
            toolCallEndID: toolCallEnd,
            toolResponseID: toolResponse,
            toolResponseEndID: toolResponseEnd,
            channelStartID: thinkStart,
            channelEndID: thinkEnd,
            thinkStartID: thinkStart,
            thinkEndID: thinkEnd,
            stopTokenIDs: [eos, maxwellEnd, toolResponse],
            vocabSize: max(Self.derivedVocabSize(tokenizer) ?? 0, 200_704))
    }

    private static func resolveInklingTokens(
        _ tokenizer: any Tokenizer
    ) throws -> ResolvedSpecialTokens {
        func id(_ token: String) throws -> Int32 {
            guard let value = specialTokenID(tokenizer, token) else {
                throw GFTokenizerError.missingSpecialToken(token)
            }
            return Int32(value)
        }
        let bos = (specialTokenID(tokenizer, "<|begin_of_text|>") ?? specialTokenID(tokenizer, "<|endoftext|>")).map(Int32.init) ?? 0
        let eos = try id("<|content_model_end_sampling|>")
        let pad = (specialTokenID(tokenizer, "<|endoftext|>")).map(Int32.init) ?? eos
        let endMessage = try id("<|end_message|>")
        let thinkStart = try id("<|content_thinking|>")
        let toolCallStart = try id("<|content_invoke_tool_json|>")
        let toolResponse = (specialTokenID(tokenizer, "<|message_tool|>")).map(Int32.init) ?? 0
        return ResolvedSpecialTokens(
            bosID: bos,
            eosID: eos,
            padID: pad,
            endOfTurnID: eos,
            toolCallStartID: toolCallStart,
            toolCallEndID: endMessage,
            toolResponseID: toolResponse,
            toolResponseEndID: endMessage,
            channelStartID: thinkStart,
            channelEndID: endMessage,
            thinkStartID: thinkStart,
            thinkEndID: endMessage,
            stopTokenIDs: [eos, pad],
            vocabSize: Self.derivedVocabSize(tokenizer) ?? 200_058)
    }

    /// Encode UTF-8 text to token IDs.
    ///
    /// ChatML has no BOS, so `addBOS` is a no-op there. Gemma expects `<bos>`
    /// at the start of a sequence (its chat template writes it), so a raw
    /// prompt gets one when asked.
    public func encode(_ text: String, addBOS: Bool = true) -> [Int32] {
        let ids = tokenizer.encode(text: text, addSpecialTokens: false).map(Int32.init)
        // Gemma, LFM2, and Maxwell start a sequence with their BOS (each template
        // writes it), so a raw prompt gets one when asked.
        return (dialect == .gemma || dialect == .lfm || dialect == .maxwell) && addBOS ? [bosID] + ids : ids
    }

    /// Decode token IDs to text. `skipSpecialTokens` strips BOS/EOS/turn markers from the output.
    ///
    /// Gemma decodes through the streaming metaspace decoder rather than the
    /// library, whose cleanup pass rewrites model output; batch and streaming
    /// then agree by construction.
    public func decode(_ ids: [Int32], skipSpecialTokens: Bool = true) -> String {
        guard dialect == .gemma else {
            return tokenizer.decode(tokens: ids.map(Int.init), skipSpecialTokens: skipSpecialTokens)
        }
        var detok = GFDetokenizer(tokenizer: self)
        var text = ""
        for id in ids {
            guard let token = tokenizer.convertIdToToken(Int(id)) else { continue }
            text += detok.pushMetaspace(id, token: token, skipSpecial: skipSpecialTokens)
        }
        return text + detok.flush()
    }

    /// A conversation as prompt tokens, in this tokenizer's own format: the
    /// manual ChatML renderer for ChatML, the bundled Jinja template for
    /// Gemma (which has no manual renderer).
    public func encodeChat(_ messages: [Message]) throws -> [Int32] {
        try encodeNeutralizingControlText(messages) { try encodeChatRendered($0) }
    }

    private func encodeChatRendered(_ messages: [Message]) throws -> [Int32] {
        switch dialect {
        case .chatml where rendersChatThroughTemplate:
            return try encodeToolChatRendered(messages: messages, tools: [])
        case .chatml:
            return encode(try applyChatTemplate(messages), addBOS: false)
        case .gemma, .lfm, .flint, .maxwell, .inkling:
            return try encodeToolChatRendered(messages: messages, tools: [])
        }
    }

    // MARK: - Chat template

    public enum Role: String, Codable, Sendable {
        case system, developer, user, assistant, tool

        /// The name a chat template is handed for this role.
        ///
        /// OpenAI's `developer` role is the documented successor of `system`,
        /// and every chat template this project ships (Qwen 3.5/3.6/3.8,
        /// AgentWorld, Ornith, KAT) defines only `system`, `user`, `assistant`
        /// and `tool`. Handing the name through raised the template's own
        /// `raise_exception('Unexpected message role.')`, which the Chat
        /// Completions surface answered as HTTP 500 — for a role the OpenAI API
        /// defines and pi-ai sends on every reasoning request. The protocol
        /// model keeps the role it was given; only the render is normalized.
        public var templateRole: String {
            self == .developer ? Role.system.rawValue : rawValue
        }
    }
    public struct HistoricalToolCall: Codable, Sendable, Equatable {
        public let id: String
        public let name: String
        public let arguments: JSONValue

        public init(id: String, name: String, arguments: JSONValue) {
            self.id = id
            self.name = name
            self.arguments = arguments
        }
    }

    public struct FunctionDefinition: Codable, Sendable, Equatable {
        public let name: String
        public let description: String
        public let parameters: JSONValue

        public init(name: String, description: String, parameters: JSONValue) {
            self.name = name
            self.description = description
            self.parameters = parameters
        }
    }

    public struct Message: Codable, Sendable, Equatable {
        public let role: Role
        public let content: String?
        public let toolCalls: [HistoricalToolCall]
        public let toolCallID: String?
        public let name: String?

        public init(role: Role, content: String) {
            self.role = role
            self.content = content
            self.toolCalls = []
            self.toolCallID = nil
            self.name = nil
        }

        public init(role: Role,
                    content: String?,
                    toolCalls: [HistoricalToolCall] = [],
                    toolCallID: String? = nil,
                    name: String? = nil) {
            self.role = role
            self.content = content
            self.toolCalls = toolCalls
            self.toolCallID = toolCallID
            self.name = name
        }
    }

    /// Text-only, no-tool rendering of the pinned checkpoint's bundled
    /// `chat_template.jinja`, with thinking disabled. Keeping this narrow makes
    /// unsupported tool/media behavior explicit instead of approximating it.
    private static let imStartMark = "<|im_start|>"
    private static let imEndMark   = "<|im_end|>"
    /// Generation prompt with thinking disabled, matching the Jinja template's
    /// `add_generation_prompt` + `enable_thinking=false` branch. Used only
    /// when the tokenizer has no chat template or template rendering fails
    /// (R6); `generationSuffix` carries the template-derived value otherwise.
    private static let fallbackChatMLGenerationSuffix =
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    /// Same as `fallbackChatMLGenerationSuffix`, but for thinking mode ON:
    /// the template's `enable_thinking=true` branch leaves the `<think>`
    /// block open so the model must reason before answering.
    private static let fallbackChatMLGenerationSuffixThinking =
        "<|im_start|>assistant\n<think>\n"

    /// Derive the generation-prompt suffix from the tokenizer's bundled
    /// `chat_template.jinja` (`add_generation_prompt` with thinking per
    /// `thinkingEnabled`), falling back to the pinned constant when no
    /// template is available or rendering fails. The probe renders one empty
    /// user turn both with and without the generation prompt; the generation
    /// prompt is appended after the message loop, so the suffix is the
    /// token-level difference between the two renders.
    private static func deriveGenerationSuffix(_ tokenizer: any Tokenizer,
                                               thinkingEnabled: Bool,
                                               context: [String: any Sendable],
                                               template: ChatTemplateArgument?) -> String {
        let fallback = thinkingEnabled
            ? Self.fallbackChatMLGenerationSuffixThinking
            : Self.fallbackChatMLGenerationSuffix
        guard tokenizer.hasChatTemplate || template != nil else {
            return fallback
        }
        let probe: [Tokenizers.Message] = [["role": "user", "content": ""]]
        do {
            let withPrompt = try tokenizer.applyChatTemplate(
                messages: probe,
                chatTemplate: template,
                addGenerationPrompt: true,
                truncation: false,
                maxLength: nil,
                tools: [],
                additionalContext: context)
            let withoutPrompt = try tokenizer.applyChatTemplate(
                messages: probe,
                chatTemplate: template,
                addGenerationPrompt: false,
                truncation: false,
                maxLength: nil,
                tools: [],
                additionalContext: context)
            guard withPrompt.count > withoutPrompt.count else {
                return fallback
            }
            // The generation prompt is appended after the message loop, so the
            // with-prompt render is the without-prompt render plus the suffix.
            let suffixIDs = Array(withPrompt[withoutPrompt.count...])
            return tokenizer.decode(tokens: suffixIDs, skipSpecialTokens: false)
        } catch {
            return fallback
        }
    }

    /// Derive the instruction the bundled template injects at the head of the
    /// system block for the active context. The probe renders one user turn
    /// with no system message: effort-aware templates open the render with a
    /// synthetic system block holding only the instruction, while binary
    /// templates render no leading system block at all (nil).
    private static func deriveEffortSystemInstruction(
        _ tokenizer: any Tokenizer,
        context: [String: any Sendable],
        template: ChatTemplateArgument?
    ) -> String? {
        guard tokenizer.hasChatTemplate || template != nil else { return nil }
        let probe: [Tokenizers.Message] = [["role": "user", "content": "x"]]
        guard let ids = try? tokenizer.applyChatTemplate(
            messages: probe,
            chatTemplate: template,
            addGenerationPrompt: false,
            truncation: false,
            maxLength: nil,
            tools: [],
            additionalContext: context) else { return nil }
        let text = tokenizer.decode(tokens: ids, skipSpecialTokens: false)
        let blockStart = Self.imStartMark + "system\n"
        guard text.hasPrefix(blockStart),
              let blockEnd = text.range(of: Self.imEndMark) else { return nil }
        let instruction = String(
            text[text.index(text.startIndex, offsetBy: blockStart.count)..<blockEnd.lowerBound])
        return instruction.isEmpty ? nil : instruction
    }


    /// The bundled template's assistant split:
    /// `content.split('</think>')[0] … split('<think>')[-1]` for the reasoning
    /// and `content.split('</think>')[-1].lstrip('\n')` for the answer. The
    /// reasoning is whitespace-trimmed either way (`reasoning_content|trim`).
    static func splitThinking(_ content: String) -> (reasoning: String, answer: String) {
        guard let firstClose = content.range(of: "</think>") else { return ("", content) }
        let beforeFirst = String(content[content.startIndex..<firstClose.lowerBound])
        let afterLast = content.range(of: "</think>", options: .backwards)
            .map { String(content[$0.upperBound...]) } ?? content
        let reasoning = (beforeFirst.components(separatedBy: "<think>").last ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return (reasoning, String(afterLast.drop(while: { $0 == "\n" })))
    }

    public func applyChatTemplate(_ messages: [Message]) throws -> String {
        // Every message is rendered through the ChatML template before
        // encoding; there is no other prompt path. Gemma has no manual
        // renderer: `encodeChat` sends it through its template.
        guard dialect == .chatml else {
            throw GFTokenizerError.unsupportedForDialect("manual chat rendering (use encodeChat)")
        }
        if rendersChatThroughTemplate {
            return tokenizer.decode(
                tokens: try encodeToolChatRendered(messages: messages, tools: []).map(Int.init),
                skipSpecialTokens: false)
        }
        return try chatMLChatTemplate(messages)
    }

    private func chatMLChatTemplate(_ messages: [Message]) throws -> String {
        var s = ""
        // Effort-aware templates open the conversation with the derived
        // instruction: inside the leading system block when the chat has one,
        // otherwise as a synthetic system block of its own. A leading
        // `developer` message *is* that system block (`Role.templateRole`), so
        // it must not also get a synthetic one in front of it.
        let opensWithGuidance = messages.first.map {
            $0.role == .system || $0.role == .developer
        } ?? false
        if let instruction = effortSystemInstruction, !opensWithGuidance {
            s += Self.imStartMark + "system\n" + instruction + Self.imEndMark + "\n"
        }
        // The bundled template's `ns.last_query_index`: the last user turn that
        // is not a `<tool_response>` echo. Everything after it is the turn being
        // *continued* rather than history, which is the distinction the assistant
        // branch below turns on. Default is the final index, so a chat ending on a
        // user turn has nothing after it.
        var lastQueryIndex = messages.count - 1
        for index in stride(from: messages.count - 1, through: 0, by: -1)
        where messages[index].role == .user {
            let trimmed = (messages[index].content ?? "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.hasPrefix("<tool_response>"), trimmed.hasSuffix("</tool_response>") {
                continue
            }
            lastQueryIndex = index
            break
        }
        for (index, message) in messages.enumerated() {
            guard let rawContent = message.content else {
                throw GFTokenizerError.invalidChatTemplate("text-only messages require content")
            }
            // The bundled Jinja template trims every message's rendered
            // content (`render_content(...)|trim`); the manual renderer
            // mirrors that exactly so both paths agree byte-for-byte.
            var content = rawContent.trimmingCharacters(in: .whitespacesAndNewlines)
            // `developer` is `system` in everything but name here
            // (`Role.templateRole`), so it takes the same place rule and the
            // same effort-instruction fold.
            let isGuidance = message.role == .system || message.role == .developer
            if isGuidance && index != 0 {
                throw GFTokenizerError.invalidChatTemplate("system message must be first")
            }
            if index == 0, isGuidance,
               let instruction = effortSystemInstruction {
                content = content.isEmpty ? instruction : instruction + "\n\n" + content
            }
            if message.role == .assistant {
                // Historical assistant turns carry their reasoning *stripped*:
                // the template takes everything after the last `</think>` as the
                // answer and wraps it back in `<think>…</think>` only when the
                // turn comes after the last real user query (the turn being
                // continued). This renderer emitted the raw content, so a
                // previous turn's whole chain of thought stayed in every prompt
                // — context the template exists to remove, and a prompt shape
                // the model was not trained on. `preserve_thinking`, which the
                // template also honours, has no equivalent here.
                let (reasoning, answer) = Self.splitThinking(content)
                content = index > lastQueryIndex
                    ? "<think>\n" + reasoning + "\n</think>\n\n" + answer
                    : answer
            }
            s += Self.imStartMark + message.role.templateRole + "\n" + content + Self.imEndMark + "\n"
        }
        s += generationSuffix
        return s
    }

    /// What an image leaves in an Inkling 2 message's text. The template
    /// renders a message's text and images as separate parts, each under its
    /// own role header, so `templateContent` splits on this marker.
    public static let inklingImageToken = "<|unused_200054|>"
    public static let inklingImageMarker = "<|content_image|>" + inklingImageToken + "<|end_message|>"

    /// An Inkling 2 message's content as the template's parts, or nil when it
    /// carries no image (the template takes the plain string then).
    static func inklingContentParts(_ content: String?) -> [[String: any Sendable]]? {
        guard let content, content.contains(inklingImageMarker) else { return nil }
        var parts: [[String: any Sendable]] = []
        for (index, text) in content.components(separatedBy: inklingImageMarker).enumerated() {
            if index > 0 { parts.append(["type": "image"]) }
            if !text.isEmpty { parts.append(["type": "text", "text": text]) }
        }
        return parts
    }

    public func encodeToolChat(messages: [Message],
                               tools: [FunctionDefinition]) throws -> [Int32] {
        try encodeNeutralizingControlText(messages) {
            try encodeToolChatRendered(messages: $0, tools: tools)
        }
    }

    private func encodeToolChatRendered(messages: [Message],
                                        tools: [FunctionDefinition]) throws -> [Int32] {
        guard tokenizer.hasChatTemplate || chatTemplateOverride != nil else {
            throw GFTokenizerError.missingToolTemplate
        }
        let upstreamMessages: [Tokenizers.Message] = try messages.map { message in
            let roleStr = (dialect == .flint && message.role == .developer)
                ? "developer"
                : message.role.templateRole
            var value: Tokenizers.Message = [
                "role": roleStr,
                "content": message.content,
            ]
            if dialect == .inkling, let parts = Self.inklingContentParts(message.content) {
                value["content"] = parts
            }
            if !message.toolCalls.isEmpty {
                value["tool_calls"] = try message.toolCalls.map { call -> [String: any Sendable] in
                    [
                        "id": call.id,
                        "type": "function",
                        "function": [
                            "name": call.name,
                            "arguments": try call.arguments.jinjaSendableValue(),
                        ] as [String: any Sendable],
                    ]
                }
            }
            if let toolCallID = message.toolCallID { value["tool_call_id"] = toolCallID }
            if let name = message.name { value["name"] = name }
            return value
        }
        let upstreamTools: [ToolSpec] = try tools.map { tool in
            [
                "type": "function",
                "function": [
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": try tool.parameters.jinjaSendableValue(),
                ] as [String: any Sendable],
            ]
        }
        return try tokenizer.applyChatTemplate(
            messages: upstreamMessages,
            chatTemplate: chatTemplateArgument,
            addGenerationPrompt: true,
            truncation: false,
            maxLength: nil,
            tools: upstreamTools,
            additionalContext: templateContext
        ).map(Int32.init)
    }

    public func encodeTextContinuation(userContent: String) throws -> [Int32] {
        try encodeNeutralizingControlText([Message(role: .user, content: userContent)]) {
            encodeTextContinuationRendered(userContent: $0[0].content ?? "")
        }
    }

    /// The ChatML tail after a cached assistant turn: `"\n"` plus the manual
    /// render of `continuation`, encoded, with control spellings in its text
    /// kept as text. The prompt cache's text-continuation bridge.
    public func encodeChatTail(_ continuation: [Message]) throws -> [Int32] {
        try encodeNeutralizingControlText(continuation) {
            encode("\n" + (try applyChatTemplate($0)), addBOS: false)
        }
    }

    private func encodeTextContinuationRendered(userContent: String) -> [Int32] {
        // The template trims user content (`render_content(...)|trim`), so the
        // continuation bridge mirrors it; see `chatMLChatTemplate`.
        let content = userContent.trimmingCharacters(in: .whitespacesAndNewlines)
        if dialect == .gemma {
            return [endOfTurnID] + encode(
                "\n\(Self.gemmaTurnOpen)user\n\(content)\(Self.gemmaTurnClose)\n"
                    + generationSuffix,
                addBOS: false)
        }
        if dialect == .flint {
            return [endOfTurnID] + encode(
                "<|user|>\n\(content)<|assistant|>\n",
                addBOS: false)
        }
        if dialect == .maxwell {
            return [endOfTurnID] + encode(
                "<|maxwell_start|>user\n\(content)<|maxwell_end|>\n"
                    + generationSuffix,
                addBOS: false)
        }
        if dialect == .inkling {
            return [endOfTurnID] + encode(
                "<|message_user|><|content_text|>\(content)<|end_message|>\n"
                    + "<|message_model|>",
                addBOS: false)
        }
        return [endOfTurnID] + encode(
            "\n\(Self.imStartMark)user\n\(content)\(Self.imEndMark)\n"
                + generationSuffix,
            addBOS: false)
    }

    public func encodeToolResultContinuation(
        cachedMessages: [Message],
        assistant: Message,
        incomingMessages: [Message],
        tools: [FunctionDefinition],
        renderedFull: [Int32]? = nil,
        renderedThroughTurn: [Int32]? = nil
    ) throws -> [Int32] {
        // The KV holds the assistant turn as it was *generated*, reasoning
        // included; a re-render cannot reproduce that (the request carries no
        // reasoning), so only the tail after the turn is rendered here. The
        // template renders the tail -- the tool responses and the generation
        // prompt -- so this derives it from two renders instead of spelling
        // ChatML out by hand: the conversation through the assistant turn,
        // and the whole incoming one. The first must be a token prefix of the
        // second up to the turn's closing `<|im_end|>`; anything else (the
        // `<think>` stripping moving because of the tail, say) is refused, and
        // the caller re-prefills.
        guard cachedMessages.count < incomingMessages.count,
              !incomingMessages[cachedMessages.count].toolCalls.isEmpty else {
            throw GFTokenizerError.unsupportedForDialect("tool-result KV continuation")
        }
        if dialect == .lfm {
            // LFM2's template renders tool results as their own turn; the
            // verified template continuation below covers it.
            return try encodeTemplateContinuation(cachedMessages: cachedMessages,
                                                  incomingMessages: incomingMessages,
                                                  tools: tools,
                                                  renderedFull: renderedFull,
                                                  renderedThroughTurn: renderedThroughTurn)
        }
        if dialect == .gemma {
            return try encodeGemmaToolResultContinuation(cachedMessages: cachedMessages,
                                                         incomingMessages: incomingMessages,
                                                         tools: tools,
                                                         renderedFull: renderedFull,
                                                         renderedThroughTurn: renderedThroughTurn)
        }
        return try encodeTemplateContinuation(cachedMessages: cachedMessages,
                                              incomingMessages: incomingMessages,
                                              tools: tools,
                                              renderedFull: renderedFull,
                                              renderedThroughTurn: renderedThroughTurn)
    }

    /// Gemma keeps the tool responses inside the model's turn: the KV holds the
    /// turn through its last `<tool_call|>`, and the generation stopped on
    /// `<|tool_response>`. The tail is everything the template renders from
    /// that token on -- the responses and the next model prompt -- verified by
    /// requiring the render through the call block to be a prefix of the
    /// whole one. Ported from TurboFieldfare.
    private func encodeGemmaToolResultContinuation(
        cachedMessages: [Message],
        incomingMessages: [Message],
        tools: [FunctionDefinition],
        renderedFull: [Int32]? = nil,
        renderedThroughTurn: [Int32]? = nil
    ) throws -> [Int32] {
        let turnCount = cachedMessages.count + 1
        let throughTurn = try renderedThroughTurn ?? encodeToolChat(
            messages: Array(incomingMessages.prefix(turnCount)), tools: tools)
        let full = try renderedFull ?? encodeToolChat(messages: incomingMessages, tools: tools)
        guard let callEnd = throughTurn.lastIndex(of: toolCallEndID),
              full.count > callEnd + 1,
              full[...callEnd].elementsEqual(throughTurn[...callEnd]),
              full[callEnd + 1] == toolResponseID else {
            throw GFTokenizerError.unsupportedForDialect("template KV continuation")
        }
        return Array(full[(callEnd + 1)...])
    }

    /// The tail after a cached assistant turn, rendered by the chat template
    /// itself and verified: the conversation through the turn must be a token
    /// prefix of the whole incoming one up to the turn's closing `<|im_end|>`,
    /// or this throws and the caller re-prefills. Used for tool results, and
    /// for every continuation under a chat-template override, where the manual
    /// ChatML renderer is not the template the prompt was rendered with.
    public func encodeTemplateContinuation(
        cachedMessages: [Message],
        incomingMessages: [Message],
        tools: [FunctionDefinition],
        renderedFull: [Int32]? = nil,
        renderedThroughTurn: [Int32]? = nil
    ) throws -> [Int32] {
        let turnCount = cachedMessages.count + 1
        guard incomingMessages.count > turnCount,
              incomingMessages[cachedMessages.count].role == .assistant else {
            throw GFTokenizerError.unsupportedForDialect("template KV continuation")
        }
        let throughTurn = try renderedThroughTurn ?? encodeToolChat(
            messages: Array(incomingMessages.prefix(turnCount)), tools: tools)
        let full = try renderedFull ?? encodeToolChat(messages: incomingMessages, tools: tools)
        guard let close = throughTurn.lastIndex(of: endOfTurnID),
              close < full.count,
              full[close] == endOfTurnID,
              full[..<close].elementsEqual(throughTurn[..<close]) else {
            throw GFTokenizerError.unsupportedForDialect("template KV continuation")
        }
        return Array(full[close...])
    }
}

private enum GFTokenizerLoadSource: Hashable {
    /// The chat-template override is part of the key: the same folder under
    /// another template is a different tokenizer.
    case local(String, ModelThinkingMode, ModelReasoningEffort?, String?)
}

private actor GFTokenizerLoadCoordinator {
    static let shared = GFTokenizerLoadCoordinator()

    private var tasks: [GFTokenizerLoadSource: Task<GFTokenizer, Error>] = [:]

    func load(_ source: GFTokenizerLoadSource) async throws -> GFTokenizer {
        if let task = tasks[source] {
            return try await task.value
        }

        // Keep the CPU-heavy tokenizer build off the coordinator actor; callers
        // share the task result instead of owning its cancellation.
        let task = Task.detached(priority: .userInitiated) { () throws -> GFTokenizer in
            switch source {
            case .local(let path, let thinkingMode, let reasoningEffort, let chatTemplate):
                return try await GFTokenizer.loadUncached(
                    from: URL(fileURLWithPath: path),
                    thinkingMode: thinkingMode,
                    reasoningEffort: reasoningEffort,
                    chatTemplate: chatTemplate)
            }
        }
        tasks[source] = task

        do {
            return try await task.value
        } catch {
            tasks[source] = nil
            throw error
        }
    }
}
