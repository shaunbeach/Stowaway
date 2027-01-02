import Foundation
import Stowaway

/// The facts a caller needs before a model is resident.
///
/// All three are derivable from `manifest.json`, which the installer writes
/// next to the weights — so the startup banner reports real values even when
/// the load has been deferred, instead of placeholders that resolve later.
public struct ModelSessionFacts: Sendable, Equatable {
    public let modelID: String
    public let prefillChunkTokens: Int
    public let promptCacheMode: ServerPromptCacheMode
    /// Routed-expert slots per layer in force, so the banner can state the
    /// streaming budget instead of leaving the user to infer it from a flag they
    /// may not have passed.
    public let expertCacheSlots: Int

    public init(modelID: String,
                prefillChunkTokens: Int,
                promptCacheMode: ServerPromptCacheMode,
                expertCacheSlots: Int = 0) {
        self.modelID = modelID
        self.prefillChunkTokens = prefillChunkTokens
        self.promptCacheMode = promptCacheMode
        self.expertCacheSlots = expertCacheSlots
    }
}

enum ServerModelIdentity {
    /// The advertised id, which always ends in the quantization.
    ///
    /// Two installs of the same weights at different widths are different
    /// models to anyone choosing between them, and an id that hides which one
    /// is loaded makes `/v1/models` useless for telling them apart. The width
    /// comes from the manifest's routed-expert slot rather than from parsing
    /// the id, so it is right even when the id says nothing.
    static func apiModelID(manifestModelID: String,
                           family: ModelFamily,
                           weightBits: Int) -> String {
        base(manifestModelID: manifestModelID, family: family)
            + "_\(weightBits)-Bit"
    }

    /// The id with any quantization the manifest already spelled removed, so
    /// the suffix is added exactly once. The catalog names installs by it.
    static func base(manifestModelID: String,
                             family: ModelFamily) -> String {
        // A Hugging Face repo id (`mlx-community/gemma-4-26b-a4b-it-4bit`)
        // names the model by its last component; the organisation is where it
        // was downloaded from, not part of the API name.
        let name = manifestModelID == "unknown/snapshot"
            ? manifestModelID
            : String(manifestModelID.split(separator: "/").last ?? Substring(manifestModelID))
        for suffix in ["-4bit", "-8bit", "-6bit"]
        where name.hasSuffix(suffix) {
            return String(name.dropLast(suffix.count))
        }
        if name != "unknown/snapshot" {
            return name
        }
        switch family {
        case .qwen36: return "qwen3.6-35b-a3b"
        case .qwen36MTP: return "qwen3.6-35b-a3b-mtp"
        case .qwen38flash: return "qwen3.8-flash-next"
        case .qwen38flashMTP: return "qwen3.8-flash-next-mtp"
        // Reached only for an install whose manifest carries no model id; the
        // dense converter always writes one.
        case .qwen35Dense: return "qwen3.5-dense"
        case .gemma4: return "gemma-4-26b-a4b-it"
        case .lfm2moe: return "lfm2.5-24b-a2b"
        case .flint: return "flint-40b-a2.5b"
        case .maxwell: return "maxwell-v1-flash"
        case .inkling2: return "inkling-2-mini"
        }
    }
}

/// Everything needed to build a `ServerModelSession`, in one place.
///
/// Both the eager path and the deferred path construct sessions through
/// `makeSession`, so a parameter added to `ServerModelSession.load` cannot be
/// wired into one path and forgotten in the other.
public struct ModelSessionPlan: Sendable {
    public let modelDirectory: URL
    public let maxContext: Int
    /// How many sequences the session's runner and per-slot scratch support.
    /// One is the historical single-generation server; the coordinator's width
    /// is kept equal to it.
    public let slots: Int
    public let promptCacheMode: ServerPromptCacheMode
    public let promptCacheMaximumEntries: Int
    public let promptCacheMemoryLimitBytes: Int
    public let promptCacheDiskDirectory: URL?
    public let promptCacheDiskLimitBytes: Int
    public let prefillChunkTokens: Int?
    public let kvCacheKeyPrecision: KVCachePrecision
    public let kvCacheValuePrecision: KVCachePrecision
    public var kvCachePrecision: KVCachePrecision { kvCacheKeyPrecision }
    public let gdnSnapshotPrecision: GDNSnapshotPrecision
    public let ropeScalingMode: RuntimeRoPEScalingMode
    public let thinkingMode: ModelThinkingMode
    /// Reasoning-effort override for effort-aware families; nil keeps the
    /// template default. Family support is validated on load and preview.
    public let reasoningEffort: ModelReasoningEffort?
    public let expertCacheSlots: Int?
    /// Bytes the routed-expert cache may use; slots are derived from it.
    public let expertCacheBudgetBytes: Int?
    public let mtpModelDirectory: URL?
    public let mtpMemoryMiB: Int
    /// A chat template rendered instead of the install's own (`--chat-template`),
    /// as its text; nil renders the install's.
    public let chatTemplate: String?
    /// The vision tower (`--mmproj`); nil serves text only.
    public let vision: ServerVisionOptions?
    public let tempo: Bool
    public let tempoMinRank: Int?
    public let tempoBudget: Float?
    public let tempoRollback: Bool
    public let tempoRollbackP: Float?
    public let slotLayout: String?
    /// The thinking cap a request gets when it names none.
    public let reasoningBudget: ReasoningBudget?
    /// The conversation length a `--ram-budget` target holds K/V for: the
    /// explicit `--max-context`, else `RuntimeConfiguration.ramCoveredContextTokens`.
    public let ramCoveredContext: Int?
    /// The prompt cache's RAM size may shrink under a small `--ram` target.
    public let promptCacheRAMIsAdjustable: Bool
    /// The API model id advertised to clients (`--model-id` or catalog entry
    /// id); nil defaults to the install's derived id.
    public let advertisedModelID: String?

    public init(modelDirectory: URL,
                maxContext: Int,
                slots: Int = 1,
                promptCacheMode: ServerPromptCacheMode,
                promptCacheMaximumEntries: Int,
                promptCacheMemoryLimitBytes: Int,
                promptCacheDiskDirectory: URL?,
                promptCacheDiskLimitBytes: Int,
                prefillChunkTokens: Int?,
                kvCachePrecision: KVCachePrecision = .int8,
                kvCacheKeyPrecision: KVCachePrecision? = nil,
                kvCacheValuePrecision: KVCachePrecision? = nil,
                gdnSnapshotPrecision: GDNSnapshotPrecision = .fp32,
                ropeScalingMode: RuntimeRoPEScalingMode = .none,
                thinkingMode: ModelThinkingMode = .off,
                reasoningEffort: ModelReasoningEffort? = nil,
                expertCacheSlots: Int?,
                expertCacheBudgetBytes: Int? = nil,
                mtpModelDirectory: URL?,
                mtpMemoryMiB: Int,
                chatTemplate: String? = nil,
                vision: ServerVisionOptions? = nil,
                tempo: Bool = false,
                tempoMinRank: Int? = nil,
                tempoBudget: Float? = nil,
                tempoRollback: Bool = false,
                tempoRollbackP: Float? = nil,
                slotLayout: String? = nil,
                reasoningBudget: ReasoningBudget? = nil,
                ramCoveredContext: Int? = nil,
                promptCacheRAMIsAdjustable: Bool = false,
                advertisedModelID: String? = nil) {
        self.modelDirectory = modelDirectory
        self.maxContext = maxContext
        self.slots = slots
        self.promptCacheMode = promptCacheMode
        self.promptCacheMaximumEntries = promptCacheMaximumEntries
        self.promptCacheMemoryLimitBytes = promptCacheMemoryLimitBytes
        self.promptCacheDiskDirectory = promptCacheDiskDirectory
        self.promptCacheDiskLimitBytes = promptCacheDiskLimitBytes
        self.prefillChunkTokens = prefillChunkTokens
        self.kvCacheKeyPrecision = kvCacheKeyPrecision ?? kvCachePrecision
        self.kvCacheValuePrecision = kvCacheValuePrecision ?? kvCachePrecision
        self.gdnSnapshotPrecision = gdnSnapshotPrecision
        self.ropeScalingMode = ropeScalingMode
        self.thinkingMode = thinkingMode
        self.reasoningEffort = reasoningEffort
        self.expertCacheSlots = expertCacheSlots
        self.expertCacheBudgetBytes = expertCacheBudgetBytes
        self.mtpModelDirectory = mtpModelDirectory
        self.mtpMemoryMiB = mtpMemoryMiB
        self.chatTemplate = chatTemplate
        self.vision = vision
        self.tempo = tempo
        self.tempoMinRank = tempoMinRank
        self.tempoBudget = tempoBudget
        self.tempoRollback = tempoRollback
        self.tempoRollbackP = tempoRollbackP
        self.slotLayout = slotLayout
        self.reasoningBudget = reasoningBudget
        self.ramCoveredContext = ramCoveredContext
        self.promptCacheRAMIsAdjustable = promptCacheRAMIsAdjustable
        self.advertisedModelID = advertisedModelID
    }

    /// The one place a plan is built from the server's arguments.
    ///
    /// Both the single-model path and the catalog loader go through it, so a
    /// parameter added for one cannot be forgotten by the other. That is not
    /// hypothetical: the catalog loader once built its own plan and dropped
    /// `slots`, so `--models-dir` sessions ran one sequence while the
    /// coordinator admitted four, and the four silently serialized.
    public static func from(arguments: ServerArguments,
                            modelDirectory: URL,
                            thinking: ModelThinkingMode,
                            reasoningEffort: ModelReasoningEffort?,
                            mtpModelDirectory: URL?,
                            chatTemplate: String? = nil,
                            advertisedModelID: String? = nil) -> ModelSessionPlan {
        ModelSessionPlan(
            modelDirectory: modelDirectory,
            maxContext: arguments.maxContext,
            // MTP overrides the requested width inside `sessionSlots`.
            slots: arguments.sessionSlots,
            promptCacheMode: arguments.promptCacheMode,
            promptCacheMaximumEntries: arguments.promptCacheMaximumEntries,
            promptCacheMemoryLimitBytes: arguments.promptCacheMemoryMiB * 1_048_576,
            promptCacheDiskDirectory: arguments.promptCacheDiskDirectory.map {
                URL(fileURLWithPath: $0).standardizedFileURL
            },
            promptCacheDiskLimitBytes: arguments.promptCacheDiskMiB * 1_048_576,
            prefillChunkTokens: arguments.prefillChunkTokens,
            kvCacheKeyPrecision: arguments.kvCacheKeyPrecision,
            kvCacheValuePrecision: arguments.kvCacheValuePrecision,
            gdnSnapshotPrecision: arguments.gdnSnapshotPrecision,
            ropeScalingMode: arguments.ropeScalingMode,
            thinkingMode: thinking,
            reasoningEffort: reasoningEffort,
            expertCacheSlots: arguments.expertCacheSlots,
            expertCacheBudgetBytes: arguments.expertCacheBudgetBytes,
            mtpModelDirectory: mtpModelDirectory,
            mtpMemoryMiB: arguments.mtpMemoryMiB,
            chatTemplate: chatTemplate,
            vision: arguments.visionSource.map {
                ServerVisionOptions(source: $0,
                                    maxImageTokens: arguments.imageMaxTokens,
                                    minImageTokens: arguments.imageMinTokens,
                                    maxImageTokensWasSet: arguments.imageMaxTokensWasSet)
            },
            tempo: arguments.tempo,
            tempoMinRank: arguments.tempoMinRank,
            tempoBudget: arguments.tempoBudget,
            tempoRollback: arguments.tempoRollback,
            tempoRollbackP: arguments.tempoRollbackP,
            slotLayout: arguments.slotLayout,
            reasoningBudget: arguments.reasoningBudget,
            ramCoveredContext: arguments.ramCoveredContext,
            promptCacheRAMIsAdjustable: arguments.promptCacheRAMIsAdjustable,
            advertisedModelID: advertisedModelID ?? arguments.modelIDOverride)
    }

    public func makeSession(
        reusingContext: MetalContext? = nil
    ) async throws -> ServerModelSession {
        try await ServerModelSession.load(
            modelDirectory: modelDirectory,
            maxContext: maxContext,
            slots: slots,
            promptCacheMode: promptCacheMode,
            promptCacheMaximumEntries: promptCacheMaximumEntries,
            promptCacheMemoryLimitBytes: promptCacheMemoryLimitBytes,
            promptCacheDiskDirectory: promptCacheDiskDirectory,
            promptCacheDiskLimitBytes: promptCacheDiskLimitBytes,
            prefillChunkTokens: prefillChunkTokens,
            kvCacheKeyPrecision: kvCacheKeyPrecision,
            kvCacheValuePrecision: kvCacheValuePrecision,
            gdnSnapshotPrecision: gdnSnapshotPrecision,
            ropeScalingMode: ropeScalingMode,
            thinkingMode: thinkingMode,
            reasoningEffort: reasoningEffort,
            expertCacheSlots: expertCacheSlots,
            expertCacheBudgetBytes: expertCacheBudgetBytes,
            mtpModelDirectory: mtpModelDirectory,
            mtpMemoryMiB: mtpMemoryMiB,
            chatTemplate: chatTemplate,
            vision: vision,
            tempo: tempo,
            tempoMinRank: tempoMinRank,
            tempoBudget: tempoBudget,
            tempoRollback: tempoRollback,
            tempoRollbackP: tempoRollbackP,
            slotLayout: slotLayout,
            reasoningBudget: reasoningBudget,
            ramCoveredContext: ramCoveredContext,
            promptCacheRAMIsAdjustable: promptCacheRAMIsAdjustable,
            advertisedModelID: advertisedModelID,
            reusingContext: reusingContext)
    }

    /// Resolve the banner facts by reading `manifest.json` only — no weights
    /// are mapped and no Metal device is created.
    ///
    /// Throwing here also preserves the eager path's behaviour that a bad
    /// `--model` fails at launch rather than on the first request.
    /// The per-family reasoning profile the HTTP layer validates requests
    /// against. Reads `manifest.json` only.
    public func reasoningProfile() throws -> ServerReasoningProfile {
        let family = try ManifestReader.peekIdentity(directoryURL: modelDirectory).family
        return ServerReasoningProfile(family: family,
                                      thinkingMode: thinkingMode,
                                      reasoningEffort: reasoningEffort,
                                      control: family.reasoningControl(forInstall: modelDirectory))
    }

    public func previewFacts(modelIDOverride: String? = nil) throws -> ModelSessionFacts {
        let identity = try ManifestReader.peekIdentity(directoryURL: modelDirectory)
        let family = identity.family
        // Fail a lazy-load server at launch, not on the first request, when
        // the installed family's template defines no effort levels.
        try family.validateReasoning(thinkingMode: thinkingMode,
                                     effort: reasoningEffort,
                                     install: modelDirectory)
        let defaultModelID = ServerModelIdentity.apiModelID(
            manifestModelID: identity.modelID,
            family: family,
            weightBits: identity.weightBits)
        // Mirrors the precedence in ServerModelSession.load: an explicit
        // --prefill-chunk wins, otherwise qwen36 takes the long-prefill chunk
        // and anything else takes the runtime default. Family is the only
        // input, and family comes from the manifest.
        let resolvedChunk = prefillChunkTokens
            ?? ModelProfile.resolve(identity: identity).prefillChunkTokens
            ?? (family == .qwen36
                ? RuntimeConfiguration.qwenLongPrefillChunkTokens
                : RuntimeConfiguration.production.prefillChunkTokens)
        return ModelSessionFacts(
            modelID: modelIDOverride ?? defaultModelID,
            prefillChunkTokens: resolvedChunk,
            promptCacheMode: ServerModelSession.effectivePromptCacheMode(
                requested: promptCacheMode,
                mtpEnabled: mtpModelDirectory != nil,
                slots: mtpModelDirectory == nil ? slots : 1))
    }
}
