import Foundation

/// Which reasoning controls a family's chat template truthfully defines.
/// TinyTitan exposes exactly what the installed template implements: Ornith 1.5
/// and Qwen 3.6 define only the binary `enable_thinking` switch, while the
/// Qwen3.8-Flash-Next template additionally defines `reasoning_effort`
/// low|medium|xhigh (default xhigh) while thinking is on, and Inkling 2's
/// `reasoning_effort` maps minimal|low|medium|high|xhigh to 0.1|0.2|0.7|0.9|
/// 0.99 (default 0.9, high; its `max` is 0.99 again and is not offered).
/// Qwen3.8 verified against
/// the pinned upstream `chat_template.jinja` on 2026-08-27; see
/// docs/studies/qwen38-flash-next-port.md. Re-verified 2026-09-11 against every
/// installed template (Qwen 3.6, AgentWorld, Ornith 1.5, Qwen3.8, and the
/// CPU engine's Qwen3.5): ReasoningLevelTemplateTests renders each one.
public enum ModelReasoningControl: Sendable, Equatable {
    case binaryThinking
    /// `levels`: the efforts the template renders differently, in ladder
    /// order; `defaultEffort`: the one it applies when none is named.
    case thinkingWithEffortLevels(defaultEffort: ModelReasoningEffort,
                                  levels: [ModelReasoningEffort])
}

public enum ModelReasoningControlError: Error, Equatable, CustomStringConvertible {
    case effortUnsupported(family: ModelFamily, effort: ModelReasoningEffort)
    case effortRequiresThinkingOn(effort: ModelReasoningEffort)
    case effortNotDefined(family: ModelFamily, effort: ModelReasoningEffort,
                          defined: [ModelReasoningEffort])

    public var description: String {
        switch self {
        case .effortUnsupported(let family, let effort):
            return "reasoning effort \(effort.rawValue) is not supported: the "
                + "\(family.rawValue) chat template defines only the binary "
                + "thinking off|on switch"
        case .effortRequiresThinkingOn(let effort):
            return "reasoning effort \(effort.rawValue) requires thinking on; "
                + "the chat template ignores effort while thinking is off"
        case .effortNotDefined(let family, let effort, let defined):
            return "reasoning effort \(effort.rawValue) is not defined by the "
                + "\(family.rawValue) chat template, which renders "
                + defined.map(\.rawValue).joined(separator: ", ")
        }
    }
}

extension ModelFamily {
    /// Whether this family has a vision path at all. A server with a vision
    /// pack installed still must not advertise images for a text-only model:
    /// clients turn image input on from that list.
    public var acceptsImages: Bool {
        switch self {
        // Inkling 2 reads images through its own mmproj (`inkling2v`).
        // Qwen4 runs on the Flash-Next family; a text-only Flash-Next has no
        // vision tokens in its config, so no mmproj loads for it.
        case .qwen36, .qwen35Dense, .gemma4, .inkling2, .qwen38flash: return true
        case .qwen36MTP, .qwen38flashMTP, .lfm2moe, .flint, .maxwell: return false
        }
    }

    /// The control an install really has: the efforts its own
    /// `tokenizer/chat_template.jinja` declares, where it declares them, else
    /// the family's. One architecture can ship with different templates --
    /// Qwen4 runs on the Flash-Next family but accepts xhigh|high|low
    /// (default high) where Flash-Next took low|medium|xhigh (default xhigh)
    /// -- and a level its template raises on must not be offered.
    public func reasoningControl(forInstall directory: URL) -> ModelReasoningControl {
        let family = reasoningControl
        guard case .thinkingWithEffortLevels = family else { return family }
        let url = directory.appendingPathComponent("tokenizer/chat_template.jinja")
        guard let text = try? String(contentsOf: url, encoding: .utf8),
              let declared = ModelReasoningControl.declared(byTemplate: text)
        else { return family }
        return declared
    }

    public var reasoningControl: ModelReasoningControl {
        switch self {
        case .qwen36, .qwen36MTP, .qwen35Dense, .gemma4, .flint, .maxwell:
            return .binaryThinking
        // LFM2.5's template always opens `<think>`; it defines no switch and
        // no effort levels, so the binary control is the closest truthful
        // description and an "off" request cannot stop it thinking.
        case .lfm2moe:
            return .binaryThinking
        case .qwen38flash, .qwen38flashMTP:
            return .thinkingWithEffortLevels(defaultEffort: .xhigh,
                                             levels: [.low, .medium, .xhigh])
        // Inkling 2 was given Qwen3.8's three levels, which left out its own
        // default (high, 0.9): "on" said extra high and no setting reached
        // 0.9. Its template writes 0.9 whenever no effort is named.
        case .inkling2:
            return .thinkingWithEffortLevels(defaultEffort: .high,
                                             levels: [.minimal, .low, .medium, .high, .xhigh])
        }
    }

    /// The effort a template applies for this family under the given
    /// settings: the explicit override, else the template default, else nil
    /// for binary families or while thinking is off.
    public func effectiveReasoningEffort(
        thinkingMode: ModelThinkingMode,
        effort: ModelReasoningEffort?
    ) -> ModelReasoningEffort? {
        reasoningControl.effectiveEffort(thinkingMode: thinkingMode, effort: effort)
    }

    /// Rejects a reasoning-effort request this family's template does not
    /// define. A nil effort always passes: it means the binary control, or
    /// the template's own default level for effort-aware families.
    public func validateReasoning(thinkingMode: ModelThinkingMode,
                                  effort: ModelReasoningEffort?) throws {
        try reasoningControl.validate(thinkingMode: thinkingMode, effort: effort,
                                      family: self)
    }

    /// `validateReasoning` against what the install's own template declares.
    public func validateReasoning(thinkingMode: ModelThinkingMode,
                                  effort: ModelReasoningEffort?,
                                  install directory: URL) throws {
        guard effort != nil else { return }
        try reasoningControl(forInstall: directory)
            .validate(thinkingMode: thinkingMode, effort: effort, family: self)
    }

    /// Levels this family's chat template actually honours, `.off` first.
    public var supportedReasoningLevels: [ReasoningLevel] {
        reasoningControl.supportedLevels
    }

    /// Runtime settings for a level; throws for a level the family does not
    /// support.
    public func runtimeReasoning(for level: ReasoningLevel) throws
        -> (thinking: ModelThinkingMode, effort: ModelReasoningEffort?) {
        try reasoningControl.runtimeReasoning(for: level, family: rawValue)
    }
}

/// One vocabulary of thinking levels for every family, so a configurator can
/// offer a single picker. Each family answers which of these its template
/// renders differently; the others are refused rather than mapped to a
/// neighbour, because a level that does not change the prompt does not
/// change the model's behaviour either.
///
/// That refusal is right for a *configurator*, where a mistyped level should
/// be caught. It is wrong for a *request*: a coding agent that asks for
/// `xhigh` on a model with no effort levels must still get an answer. So the
/// request path maps a level to the nearest one the model renders, through
/// `ReasoningFallback.effectiveLevel` on the server, and `requested(_:)`
/// below is what turns a client's free-text spelling into a level.
public enum ReasoningLevel: String, CaseIterable, Sendable, Codable {
    case off, on, minimal, low, medium, high, xhigh, max

    public var displayName: String {
        self == .xhigh ? "extra high" : rawValue
    }

    init(effort: ModelReasoningEffort) {
        // Exhaustive on purpose: a new effort case must be given its level
        // here before it can compile.
        switch effort {
        case .minimal: self = .minimal
        case .low: self = .low
        case .medium: self = .medium
        case .high: self = .high
        case .xhigh: self = .xhigh
        }
    }

    /// Position on the one effort ladder, `off` lowest. Used to choose the
    /// nearest level a model does support.
    var rank: Int {
        switch self {
        case .off: return 0
        case .on, .minimal: return 1
        case .low: return 2
        case .medium: return 3
        case .high: return 4
        case .xhigh: return 5
        case .max: return 6
        }
    }
}

extension ReasoningLevel {
    /// The level a client asked for, as free text.
    ///
    /// Coding agents send vocabulary this project never defined (`ultra`,
    /// `none`, `extra-high`, `x-high`, `thinking`, `auto`). They all mean
    /// something on the ladder, so they are mapped rather than rejected, and
    /// an unknown word is reported instead of failing the request.
    public static func requested(_ raw: String) -> ReasoningLevel? {
        let word = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        switch word {
        case "": return nil
        case "0", "off", "false", "no", "none", "disabled", "nothink", "no_think":
            return .off
        case "1", "on", "true", "yes", "enabled", "think", "thinking", "auto", "adaptive", "default":
            return .on
        case "minimal", "min", "least", "tiny":
            return .minimal
        case "low", "light":
            return .low
        case "medium", "med", "moderate", "normal", "standard", "balanced":
            return .medium
        case "high", "hard":
            return .high
        case "xhigh", "extra-high", "extra_high", "extra high", "x-high", "very-high", "highest":
            return .xhigh
        case "max", "maximum", "ultra", "extreme", "unlimited":
            return .max
        default:
            return ReasoningLevel(rawValue: word)
        }
    }

    /// The template effort this level names, if it names one.
    public var effort: ModelReasoningEffort? {
        ModelReasoningEffort(rawValue: rawValue)
    }
}

public enum ReasoningLevelError: Error, Equatable, CustomStringConvertible {
    case unsupported(family: String, level: ReasoningLevel,
                     supported: [ReasoningLevel])

    public var description: String {
        switch self {
        case .unsupported(let family, let level, let supported):
            return "thinking level \(level.displayName) is not supported: the "
                + "\(family) chat template renders only "
                + supported.map(\.displayName).joined(separator: ", ")
        }
    }
}

extension ModelReasoningControl {
    /// The effort a template with this control applies: the explicit
    /// override, else its default, else nil (binary, or thinking off).
    public func effectiveEffort(thinkingMode: ModelThinkingMode,
                                effort: ModelReasoningEffort?) -> ModelReasoningEffort? {
        guard thinkingMode.isEnabled,
              case .thinkingWithEffortLevels(let defaultEffort, _) = self else {
            return nil
        }
        return effort ?? defaultEffort
    }

    /// Rejects an effort this control does not define. A nil effort always
    /// passes: the binary switch, or the template's own default level.
    public func validate(thinkingMode: ModelThinkingMode,
                         effort: ModelReasoningEffort?,
                         family: ModelFamily) throws {
        guard let effort else { return }
        switch self {
        case .binaryThinking:
            throw ModelReasoningControlError.effortUnsupported(
                family: family, effort: effort)
        case .thinkingWithEffortLevels(_, let levels):
            guard thinkingMode.isEnabled else {
                throw ModelReasoningControlError.effortRequiresThinkingOn(
                    effort: effort)
            }
            guard levels.contains(effort) else {
                throw ModelReasoningControlError.effortNotDefined(
                    family: family, effort: effort, defined: levels)
            }
        }
    }

    /// The efforts a chat template declares, read from the two lines every
    /// effort template here writes: the guard that raises on anything else,
    /// `reasoning_effort not in ('xhigh', 'high', 'low', 'off')`, and the
    /// default, `reasoning_effort if reasoning_effort is not none else 'high'`.
    /// Nil unless both are there and every name is one this runtime knows
    /// (`off` is the thinking switch, not an effort): a template it cannot
    /// read keeps the family's list rather than a guessed one.
    public static func declared(byTemplate text: String) -> ModelReasoningControl? {
        guard let list = firstCapture(#"reasoning_effort\s+not\s+in\s*[\(\[]([^\)\]]*)[\)\]]"#, in: text),
              let defaultName = firstCapture(
                #"reasoning_effort\s+if\s+reasoning_effort\s+is\s+not\s+none\s+else\s+['"]([a-z]+)['"]"#,
                in: text)
        else { return nil }
        var efforts: [ModelReasoningEffort] = []
        for raw in list.split(separator: ",") {
            let name = raw.trimmingCharacters(in: CharacterSet(charactersIn: " '\"\n\t"))
            if name == "off" { continue }
            guard let effort = ModelReasoningEffort(rawValue: name) else { return nil }
            efforts.append(effort)
        }
        let ladder = ModelReasoningEffort.allCases
        let levels = ladder.filter(efforts.contains)
        guard !levels.isEmpty,
              let defaultEffort = ModelReasoningEffort(rawValue: defaultName),
              levels.contains(defaultEffort) else { return nil }
        return .thinkingWithEffortLevels(defaultEffort: defaultEffort, levels: levels)
    }

    private static func firstCapture(_ pattern: String, in text: String) -> String? {
        guard let regex = try? NSRegularExpression(pattern: pattern),
              let match = regex.firstMatch(in: text, range: NSRange(text.startIndex..., in: text)),
              match.numberOfRanges > 1,
              let range = Range(match.range(at: 1), in: text) else { return nil }
        return String(text[range])
    }

    /// A binary template renders two prompts: the closed and the open think
    /// block. An effort template renders off plus one prompt per effort it
    /// accepts. Plain `.on` is not a level there: it selects the template's
    /// default effort and renders byte-identically to naming that effort, so
    /// offering both would put two entries on one prompt.
    ///
    /// `ModelReasoningEffort` enumerates exactly what the one effort
    /// template here (Qwen3.8) accepts; it raises on any other value. A
    /// second effort family with a different set would need its own list in
    /// the control case.
    /// Public because the server's request path maps a client's level to the
    /// nearest one the served model renders, and names the set it chose from
    /// in its log line.
    public var supportedLevels: [ReasoningLevel] {
        switch self {
        case .binaryThinking:
            return [.off, .on]
        case .thinkingWithEffortLevels(_, let levels):
            return [.off] + levels.map(ReasoningLevel.init(effort:))
        }
    }

    /// What plain "thinking on" loads: the switch itself for a binary
    /// template, the template's default effort for one with levels. The
    /// router maps a server-wide `on` through this so it means the same as
    /// `--thinking on` on a single-model server.
    public var levelWhenOn: ReasoningLevel {
        switch self {
        case .binaryThinking:
            return .on
        case .thinkingWithEffortLevels(let defaultEffort, _):
            return ReasoningLevel(effort: defaultEffort)
        }
    }

    /// Shared by the GPU and CPU families so the two cannot disagree on what
    /// a level means.
    public func runtimeReasoning(for level: ReasoningLevel, family: String) throws
        -> (thinking: ModelThinkingMode, effort: ModelReasoningEffort?) {
        let supported = supportedLevels
        guard supported.contains(level) else {
            throw ReasoningLevelError.unsupported(
                family: family, level: level, supported: supported)
        }
        switch level {
        case .off: return (.off, nil)
        case .on: return (.on, nil)
        default:
            // Every supported level other than off/on is an effort level by
            // construction of `supportedLevels`, and shares its raw value.
            return (.on, ModelReasoningEffort(rawValue: level.rawValue))
        }
    }
}

/// The reasoning a single request asks the model to render at.
///
/// Distinct from the server's `ServerReasoningProfile`, which describes what
/// the model was loaded with. When the two agree a session reuses its own
/// tokenizer; when they differ this is a mid-session switch and the session
/// resolves a tokenizer for it. `off` is a real request: turning thinking
/// off inside a session is the case a coding agent reaches for when a model
/// starts over-thinking a simple turn.
public struct RequestReasoning: Sendable, Equatable {
    public let thinkingMode: ModelThinkingMode
    public let effort: ModelReasoningEffort?

    public init(thinkingMode: ModelThinkingMode, effort: ModelReasoningEffort?) {
        self.thinkingMode = thinkingMode
        // Effort is inert while thinking is off, and every template ignores
        // it there; dropping it here keeps "off" equal to "off" whatever
        // effort came alongside it, so a switch to off is a cache hit.
        self.effort = thinkingMode.isEnabled ? effort : nil
    }

    /// Whether a session loaded at `loaded` can serve this request without
    /// resolving a different tokenizer.
    public func matches(_ loaded: RequestReasoning) -> Bool { self == loaded }

    /// What a tokenizer of this dialect actually renders for these settings
    /// (`GFTokenizer.effectiveReasoning`): Inkling 2's "off" is minimal.
    public func rendered(by dialect: GFTokenizer.ChatDialect) -> RequestReasoning {
        let resolved = GFTokenizer.effectiveReasoning(thinkingMode: thinkingMode,
                                                      reasoningEffort: effort,
                                                      dialect: dialect)
        return RequestReasoning(thinkingMode: resolved.thinkingMode, effort: resolved.effort)
    }

    /// Whether this request renders exactly as `loaded` does under one
    /// dialect, so the loaded tokenizer and its cached prefix still serve it.
    public func rendersLike(_ loaded: RequestReasoning,
                            dialect: GFTokenizer.ChatDialect) -> Bool {
        rendered(by: dialect).matches(loaded.rendered(by: dialect))
    }
}
