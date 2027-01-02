import CryptoKit
import Foundation
import Stowaway

/// A model the server was asked to load but this build cannot run.
enum ServerInferenceError: Error, CustomStringConvertible {
    case unsupportedModel(String)

    var description: String {
        switch self {
        case .unsupportedModel(let detail): return detail
        }
    }
}

/// Prefill chunk size when the caller has not asked for one. Both families
/// with a long-chunk default want it for the same reason -- routed experts are
/// what prefill spends itself on, and a longer chunk amortizes them.
func defaultPrefillChunkTokens(family: ModelFamily, fallback: Int) -> Int {
    switch family {
    case .qwen36: return RuntimeConfiguration.qwenLongPrefillChunkTokens
    // 4,096 for Qwen3.8 too. Prefill's expert cache is inert -- a chunk routes
    // essentially every expert in a layer against 96 slots, so the hit rate is
    // 0.6% and each chunk re-streams what the last evicted. The cost is
    // therefore proportional to the chunk *count*: an 8k prompt is 5 chunks at
    // 2,048 and 3 at 4,096, measured at 167.5 -> 111.0 GiB of expert reads and
    // 506.4 -> 450.5 s of prefill (-11%), with identical output on a
    // multi-chunk prompt. The 2,048 here predates that measurement.
    //
    // It is a trade, not free. A/B/A on one machine state, 0.4% drift
    // between the repeated arms: decode 6.97 / 7.19 / 7.00 tok/s at
    // 4096 / 2048 / 4096, so 2,048 decodes ~3% faster -- the KV ring is
    // sized from the chunk and this machine feels the reservation.
    // 4,096 still wins for the long-prompt case it is chosen for: 56 s
    // of prefill on a 10k prompt against ~2 s of a 512-token generation.
    // A short-prompt, long-generation workload would want 2,048 back.
    case .qwen38flash: return RuntimeConfiguration.qwenLongPrefillChunkTokens
    // Gemma 4 on the 128 fallback read a 7k prompt at 29 tok/s: 18 chunks per
    // 2k tokens, each re-streaming a layer's experts (5,647 routed-tile
    // dispatches for one 2,224-token prompt). TurboFieldfare runs it at 4,096.
    case .gemma4: return RuntimeConfiguration.qwenLongPrefillChunkTokens
    // LFM2 at the 128 fallback read a 1,774-token prompt at 44 tok/s: each
    // chunk routes ~52 of a layer's 64 experts and re-streams them.
    case .lfm2moe: return RuntimeConfiguration.qwenLongPrefillChunkTokens
    case .flint, .maxwell, .inkling2: return RuntimeConfiguration.qwenLongPrefillChunkTokens
    default: return fallback
    }
}

public enum ServerInferenceEvent: Equatable, Sendable {
    case content(String)
    /// Thought text from inside the model's `<think>` block. Kept apart from
    /// `content` so each surface can put it where its clients look for
    /// reasoning, and so nothing that judges the answer ever reads it.
    case reasoning(String)
    case toolCall(ParsedToolCall)
}

public struct ServerCompletion: Equatable, Sendable {
    public let content: String
    /// Everything the model thought, in order; empty with thinking off.
    /// `usage.completionTokens` already counts these tokens, as it always
    /// has -- only where the text goes has changed.
    public let reasoning: String
    /// Characters of `reasoning` the model wrote although this request's
    /// render had thinking off.
    ///
    /// Not a fault of the runtime -- some installs think with the switch off,
    /// measured on Qwen AgentWorld 35B-A3B 8-bit -- but not something to leave
    /// silent either: the operator asked for no thought, paid tokens for one,
    /// and a client that caps tokens gets an empty answer rather than a short
    /// one. Carried as a count, like the watchdog trips, so the HTTP layer can
    /// log it where generated text does not belong.
    public let unrequestedReasoning: Int
    public let toolCalls: [ParsedToolCall]
    public let finishReason: String
    public let usage: OpenAIUsage
    /// What the watchdogs saw, empty when they are off. Carried on the
    /// completion so the HTTP layer, which owns the request id, can log them
    /// on the one line that already reports how the request ended.
    public let watchdogTrips: [WatchdogSet.Trip]
    /// The client stop string that ended generation, when one did. OpenAI
    /// folds this into finish_reason "stop"; the Anthropic Messages API
    /// distinguishes it as stop_reason "stop_sequence" and names the string.
    public let stopSequence: String?
    /// Where the session's time went, for `timings` and `/metrics`; nil from
    /// a backend that does not measure (the CPU engine, test doubles).
    public let timings: GenerationTimings?

    public init(content: String,
                toolCalls: [ParsedToolCall],
                finishReason: String,
                usage: OpenAIUsage,
                watchdogTrips: [WatchdogSet.Trip] = [],
                stopSequence: String? = nil,
                reasoning: String = "",
                unrequestedReasoning: Int = 0,
                timings: GenerationTimings? = nil) {
        self.timings = timings
        self.content = content
        self.reasoning = reasoning
        self.unrequestedReasoning = unrequestedReasoning
        self.toolCalls = toolCalls
        self.finishReason = finishReason
        self.usage = usage
        self.watchdogTrips = watchdogTrips
        self.stopSequence = stopSequence
    }
}

/// A backend that can count the prompt tokens a request would occupy
/// without generating. Kept apart from `ServerInferenceBackend` so wrappers
/// and test doubles that cannot count are not forced to pretend; the
/// Anthropic `count_tokens` endpoint answers 501 when the backend lacks it.
public protocol PromptTokenCounting: Sendable {
    func countPromptTokens(_ request: ValidatedChatRequest) async throws -> Int
}

/// A backend that can say which prompt-cache mode it is really running.
///
/// Kept apart from `ServerInferenceBackend` for the same reason
/// `PromptTokenCounting` is: an engine with no prompt cache (the CPU backend)
/// and the test doubles should not have to answer for a cache they do not have.
/// One resident slot serves a whole catalog, so a residency line that named the
/// mode from the server's flags rather than from the backend that just loaded
/// would report the previous model's cache after a switch.
public protocol PromptCacheDescribing: Sendable {
    /// The mode in force for this backend, never the one requested.
    var promptCacheMode: ServerPromptCacheMode { get }
}

public protocol ServerInferenceBackend: Sendable {
    /// The backend's configured context window, used to validate
    /// max_tokens/max_completion_tokens against the session's maxContext (S11).
    var maximumContext: Int { get }
    /// Sampling values used for whatever the request omits. A family whose
    /// model card differs from the house settings reports its own here, so a
    /// client that sends no temperature gets what the model was tuned for
    /// rather than what the last family to need tuning wanted.
    var samplingDefaults: GenerationDefaults.Sampling { get }
    func generate(_ request: ValidatedChatRequest,
                  onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void) async throws -> ServerCompletion
}

public extension ServerInferenceBackend {
    var maximumContext: Int {
        RuntimeConfiguration.supportedContextTokens.max() ?? 262_144
    }
    var samplingDefaults: GenerationDefaults.Sampling { GenerationDefaults.house }
}

/// A backend that owns the model's residency and can release it on demand.
///
/// Kept separate from `ServerInferenceBackend` rather than added to it with a
/// `false`-returning default: exactly one backend manages residency, and the
/// wrapper design exists so the HTTP layer stays unaware of loading at all.
/// Folding it into the inference protocol would make every conforming type —
/// including the plain session and every test stub — carry a member that only
/// answers "not me".
public protocol ResidencyManaging: Sendable {
    /// Releases the model's memory, waiting for in-flight requests to drain
    /// first. Returns true when a resident model was actually released.
    func unload() async -> Bool
}

/// Whether a client generation is running, readable without awaiting the
/// coordinator.
///
/// The CPU side-engine needs this before every token it produces, from
/// whatever thread it happens to be on, and `await`ing an actor to decide
/// how wide to run a GEMV would cost more than the decision is worth.
///
/// unchecked-invariant: `depth` is only ever read or written under `lock`.
public final class GenerationSignal: @unchecked Sendable {
    private let lock = NSLock()
    private var depth = 0

    public init() {}

    /// True while at least one client generation is in flight.
    public var isBusy: Bool { lock.withLock { depth > 0 } }

    func enter() { lock.withLock { depth += 1 } }
    func leave() { lock.withLock { depth = max(0, depth - 1) } }
}

public actor ServerCoordinator {
    private struct Waiter {
        let id: UUID
        let slot: SuspensionSlot
    }

    private let queueLimit: Int
    /// How many generations may run at once. One is the historical
    /// single-generation server; more lets the batched slots through while the
    /// excess still queues. The engine's `ForwardStepGate` keeps their forward
    /// passes from interleaving.
    private let width: Int
    private var admittedCount = 0
    private var activeCount = 0
    private var waiters: [Waiter] = []
    private var shuttingDown = false
    /// Raised for the duration of every client generation. The side-engine
    /// reads it to choose its width: one thread while a person is waiting,
    /// four in the gaps.
    public nonisolated let generating = GenerationSignal()

    public init(queueLimit: Int, width: Int = 1) {
        self.queueLimit = queueLimit
        self.width = max(1, width)
    }

    public func run<T: Sendable>(
        onQueued: @escaping @Sendable () -> Void = {},
        _ operation: @escaping @Sendable () async throws -> T
    ) async throws -> T {
        try await runPreparing(
            onQueued: onQueued,
            prepare: { () },
            operation: { _ in try await operation() })
    }

    func runPreparing<Prepared: Sendable, T: Sendable>(
        onQueued: @escaping @Sendable () -> Void = {},
        prepare: @escaping @Sendable () async throws -> Prepared,
        operation: @escaping @Sendable (Prepared) async throws -> T
    ) async throws -> T {
        try Task.checkCancellation()
        guard !shuttingDown else { throw CancellationError() }
        // S6: at most `width` running and `queueLimit` queued behind them, so
        // `width + queueLimit` admitted. Width 1 reproduces the original
        // single-generation bound exactly.
        guard admittedCount < width + queueLimit else {
            // Shed load rather than queue without bound.
            throw ServerRequestError.queueFull
        }
        admittedCount += 1
        defer { admittedCount -= 1 }

        let prepared = try await prepare()
        try Task.checkCancellation()
        try await acquire(onQueued: onQueued)
        defer { release() }
        generating.enter()
        defer { generating.leave() }
        return try await operation(prepared)
    }

    private func acquire(onQueued: @escaping @Sendable () -> Void) async throws {
        try Task.checkCancellation()
        guard !shuttingDown else { throw CancellationError() }
        if activeCount < width {
            activeCount += 1
            return
        }
        guard waiters.count < queueLimit else { throw ServerRequestError.queueFull }
        onQueued()
        let id = UUID()
        // Registered here, on the actor, before suspending: the continuation
        // closure touches only the slot (upstream AUD-143).
        let slot = SuspensionSlot()
        waiters.append(Waiter(id: id, slot: slot))
        await withTaskCancellationHandler {
            await slot.wait()
        } onCancel: {
            Task { await self.cancelWaiter(id) }
        }
        if slot.received == .cancel { throw CancellationError() }
        if Task.isCancelled {
            release()
            throw CancellationError()
        }
    }

    private func cancelWaiter(_ id: UUID) {
        guard let index = waiters.firstIndex(where: { $0.id == id }) else { return }
        waiters.remove(at: index).slot.signal(.cancel)
    }

    private func release() {
        if waiters.isEmpty {
            activeCount = max(0, activeCount - 1)
        } else {
            waiters.removeFirst().slot.signal(.wake)
        }
    }

    public func shutdown() {
        shuttingDown = true
        let queued = waiters
        waiters.removeAll()
        for waiter in queued {
            waiter.slot.signal(.cancel)
        }
    }

    public var queuedCount: Int { waiters.count }
    public var isActive: Bool { activeCount > 0 }
    /// Running generations, for tests and the readiness view.
    public var runningCount: Int { activeCount }
    /// The admission width this coordinator was built with.
    public var concurrencyWidth: Int { width }
}

/// Snapshot of the runner's lifetime stage counters at request start, so the
/// STOWAWAY_RUNNER_STATS footer can report this request's per-stage deltas.
private struct RunnerCounterSnapshot {
    let cb1: UInt64
    let io: UInt64
    let cb2: UInt64
    let head: UInt64
    let headFused: UInt64
    let rdadvise: UInt64
    let rdadviseCalls: UInt64
    let rdadviseBytes: UInt64
    let wait: UInt64
    let body: UInt64
    let prefetchIssued: UInt64
    let prefetchAdopted: UInt64
    let preamble: UInt64
    let preambleRelease: UInt64
    let preamblePin: UInt64
    let preambleReserve: UInt64
    let embed: UInt64
    let gather: UInt64
    let loopSample: UInt64
    let loopProgress: UInt64
    let loopOther: UInt64
    let missIo: UInt64
    let exposedIo: UInt64
    let hitFixupLayers: UInt64
    let routerReadback: UInt64
    let cachePlan: UInt64
    let ioQueue: UInt64
    let ioCompletionToFixup: UInt64
    let ioHostWaits: UInt64
    let ioHostWaitsAvoided: UInt64
    let gpuClassifiedHits: UInt64
    let gpuClassifiedMisses: UInt64
    let gpuAllHitLayers: UInt64
    let expertStreaming: ExpertStreamingStatistics
    let tempoSubstitutions: UInt64
    let layers: [LayerTelemetrySnapshot]
    let loaded: LoadedModelTelemetry?
    let causalCursor: UInt64
}

/// Per-generation decode state that `runRawCompletion`'s progress closure
/// mutates. Boxed so the closure captures a reference the compiler can send
/// into the nonisolated call; Swift 6.4 rejects sending the captured mutable
/// struct itself.
///
/// unchecked-invariant: one box per generation, and the coordinator plus the
/// session's slot pool guarantee one generation per occurrence, so exactly one
/// task ever touches a given box.
private final class GenerationDecodeState: @unchecked Sendable {
    /// The decoder is per-generation state too, and holding it here is what
    /// lets the progress closure capture only this box: a closure that also
    /// captured the decoder directly is not Sendable, and Swift 6.4 refuses to
    /// send it into the nonisolated completion call.
    let decoder: StructuredAssistantDecoder
    var output: AssistantOutput
    var decodingError: Error?
    var shouldStop = false

    init(decoder: StructuredAssistantDecoder, output: AssistantOutput) {
        self.decoder = decoder
        self.output = output
    }
}

public actor ServerModelSession: ServerInferenceBackend, PromptTokenCounting, PromptCacheDescribing {
    /// Manifest-derived API model identifier used when --model-id is absent.
    public nonisolated let defaultModelID: String
    /// The session's configured context window; the HTTP layer validates
    /// max_tokens against it (S11).
    public nonisolated var maximumContext: Int { maxContext }
    public nonisolated var samplingDefaults: GenerationDefaults.Sampling {
        profileSampling
    }
    private nonisolated let profileSampling: GenerationDefaults.Sampling
    private nonisolated let modelFamily: ModelFamily

    private let context: MetalContext
    private let model: Model
    private let tokenizer: GFTokenizer
    /// The tokenizer's vocabulary as byte strings, built the first time a
    /// request asks for structured output and kept for the life of the model.
    /// The bytes of a token id do not change with the reasoning level a request
    /// re-renders at, so one table serves every request this session handles.
    private var jsonTokenTable: JSONTokenTable?
    /// Where the tokenizer came from and the reasoning it was rendered at.
    ///
    /// Kept so a request that asks for a different thinking mode or effort can
    /// resolve its own tokenizer through the shared
    /// `(folder, thinking, effort)` cache, instead of being pinned to whatever
    /// the model was loaded with. `nil` reasoning means the session's own.
    private let tokenizerFolder: URL
    private nonisolated let loadedReasoning: RequestReasoning
    private let runner: RealForwardRunner
    /// Where this model's warm-start list is saved on release (see
    /// `ServerExpertWarmList`); nil when warm start or the disk cache is off.
    private nonisolated let warmStartURL: URL?
    /// Stops the post-load warm-up when the first request arrives.
    private nonisolated let warmStartControl = ServerWarmStartControl()
    private nonisolated let warmIdentity: (id: String, hash: String?)
    private let mtpDecoder: StreamingMTPDecoder?
    /// `--reasoning-budget` and its message: what a request that names no
    /// budget of its own is held to. Nil is no limit.
    private nonisolated let defaultReasoningBudget: ReasoningBudget?
    /// One raw-completion scratch per slot: its own logits/probs/token buffers
    /// and its own sampler, so concurrent slots cannot sample from each other's
    /// logits.
    private let scratches: [RawCompletionScratch]
    /// Slots not currently held by a generation. Bounded by the coordinator's
    /// width; the waiter queue is a safety net if width ever exceeds slots.
    private var freeSlots: [Int]
    private var slotWaiters: [SlotWaiter] = []
    private let prefillConfig: PrefillRuntimeConfig
    // Long prompts are prefilled chunk by chunk — small enough to keep expert
    // reads tight.
    public nonisolated let prefillChunkTokens: Int
    /// Routed-expert slots per layer actually in force, so the ready banner can
    /// report the streaming budget rather than leaving the user to infer it.
    public nonisolated let expertCacheSlots: Int
    /// How many sequences this session runs at once.
    public nonisolated let slots: Int
    private let maxContext: Int
    public nonisolated let promptCacheMode: ServerPromptCacheMode
    private let promptCacheDomain: ServerPromptCacheDomain
    private var promptCache: ServerPromptCache
    private let promptStateStore: ServerPromptStateStore?
    private var activePromptCacheEntryID: UUID?
    /// The live conversation, when its snapshot is too large for the RAM tier:
    /// saved once the session has been quiet, or as it is released, instead of
    /// after every reply (see `deferSnapshot`).
    private var deferredSnapshot: ServerPromptCacheEntry?
    /// The turn before the newest one in the active conversation, kept as a
    /// save point so an edited or regenerated last message resumes there
    /// instead of re-reading the conversation (`dropSuperseded`).
    private var editCheckpointEntryID: UUID?
    /// `STOWAWAY_EDIT_CHECKPOINT=0` drops the turn before the newest, as
    /// before; `STOWAWAY_SYSTEM_CHECKPOINT=0` takes no system-prefix save
    /// points.
    private static let editCheckpointsEnabled =
        ProcessInfo.processInfo.environment["STOWAWAY_EDIT_CHECKPOINT"] != "0"
    private static let systemCheckpointsEnabled =
        ProcessInfo.processInfo.environment["STOWAWAY_SYSTEM_CHECKPOINT"] != "0"
    /// A system prefix shorter than this costs little to read again, so no
    /// save point is taken for it.
    static let systemCheckpointMinimumTokens = 1_024

    /// Where to take the save point for a system part of `sharedTokens`
    /// tokens: at its end, except on Inkling 2, whose prefill gives the same
    /// output as a one-piece read only when the split is a multiple of its
    /// attention's query tile and the tokens after it are enough for the
    /// matrix projection. There it goes up to 39 tokens earlier. The distance
    /// is taken from the end of the system part, not of this prompt, so it
    /// also holds for every later, shorter prompt that resumes there.
    static func systemCheckpointPosition(sharedTokens: Int, family: ModelFamily) -> Int {
        guard family == .inkling2 else { return sharedTokens }
        let tile = RealForwardRunner.inklingPrefillQueryTile
        let latest = max(0, sharedTokens - RealForwardRunner.prefillMatrixProjectionMinimumTokens)
        return latest / tile * tile
    }

    /// Whether a prompt of `promptTokens` may resume from a system-prefix save
    /// point at `position`: always, except on Inkling 2 when the split would
    /// break the rule of `systemCheckpointPosition`. Save points written to
    /// disk before that rule are passed over and replaced.
    static func systemCheckpointIsExact(position: Int, promptTokens: Int,
                                        family: ModelFamily) -> Bool {
        guard family == .inkling2 else { return true }
        return position.isMultiple(of: RealForwardRunner.inklingPrefillQueryTile)
            && promptTokens - position >= RealForwardRunner.prefillMatrixProjectionMinimumTokens
    }
    private static let deferredSnapshotDelay: Duration = .seconds(20)
    /// Concise-mode system prompt injected into every completion, or nil when
    /// concise mode is off. Selected per quantization (see ConcisePrompt).
    private nonisolated let concisePrompt: String?
    /// The vision tower (`--mmproj`), or nil for a text-only session.
    private let vision: ServerVision?
    /// Whether this session takes images.
    public nonisolated let acceptsImages: Bool

    private struct SlotWaiter {
        let id: UUID
        let slot: SuspensionSlot
    }

    /// A pure function of its arguments, so a caller can reproduce the
    /// effective cache mode for the startup banner without loading a model.
    public static func effectivePromptCacheMode(
        requested: ServerPromptCacheMode,
        mtpEnabled: Bool,
        slots: Int = 1
    ) -> ServerPromptCacheMode {
        // A target-only snapshot cannot restore the draft stream. Keeping a
        // cache allocated while MTP is active would spend memory on entries
        // that must never be consumed or published.
        guard !mtpEnabled else { return .off }
        // The cache holds one sequence's KV prefix, and its snapshot/restore and
        // `activePromptCacheEntryID` are session-wide. With more than one slot
        // that entry could be restored into the wrong sequence, which produces
        // plausible wrong output rather than an error, so batching runs with the
        // cache off and re-prefills each turn until it is slot-keyed.
        return slots > 1 ? .off : requested
    }

    /// The prompt cache a catalog server's *initial* model will really run,
    /// which is what the routing banner states beside `engine=`.
    ///
    /// The extra input over `effectivePromptCacheMode` is the engine: a CPU
    /// entry has no cache at all, so it reports `.off` rather than a mode the
    /// server asked for that could never exist. The catalog loader never
    /// attaches MTP, so the engine and the width are the whole rule. Kept here
    /// rather than in the executable so both arms are testable without a
    /// catalog on disk.
    public static func initialPromptCacheMode(
        backend: ModelCatalog.Backend,
        requested: ServerPromptCacheMode,
        maxConcurrentSequences: Int
    ) -> ServerPromptCacheMode {
        guard backend != .cpu else { return .off }
        return effectivePromptCacheMode(requested: requested, mtpEnabled: false,
                                        slots: maxConcurrentSequences)
    }

    /// lint:allow-long a sequential construction pipeline: tokenizer, Metal
    /// context, runtime config, model, optional MTP sidecar, runner, scratch.
    /// Each step consumes the last, so extracting any of them would return a
    /// tuple straight back into the next -- the same shape as Model.load.
    public static func load(modelDirectory: URL,
                            maxContext: Int,
                            slots: Int = 1,
                            promptCacheMode: ServerPromptCacheMode = .multiPrefix,
                            promptCacheMaximumEntries: Int = 4,
                            promptCacheMemoryLimitBytes: Int = 256 * 1_048_576,
                            promptCacheDiskDirectory: URL? = nil,
                            promptCacheDiskLimitBytes: Int = 8_192 * 1_048_576,
                            prefillChunkTokens requestedPrefillChunkTokens: Int? = nil,
                            kvCachePrecision: KVCachePrecision = .int8,
                            kvCacheKeyPrecision: KVCachePrecision? = nil,
                            kvCacheValuePrecision: KVCachePrecision? = nil,
                            gdnSnapshotPrecision: GDNSnapshotPrecision = .fp32,
                            ropeScalingMode: RuntimeRoPEScalingMode = .none,
                            thinkingMode: ModelThinkingMode = .off,
                            reasoningEffort: ModelReasoningEffort? = nil,
                            expertCacheSlots requestedExpertCacheSlots: Int? = nil,
                            expertCacheBudgetBytes: Int? = nil,
                            mtpModelDirectory: URL? = nil,
                            mtpMemoryMiB: Int = StreamingMTPMemoryPlan.defaultBudgetMiB,
                            chatTemplate: String? = nil,
                            vision visionOptions: ServerVisionOptions? = nil,
                            tempo: Bool = false,
                            tempoMinRank: Int? = nil,
                            tempoBudget: Float? = nil,
                            tempoRollback: Bool = false,
                            tempoRollbackP: Float? = nil,
                            slotLayout: String? = nil,
                            reasoningBudget: ReasoningBudget? = nil,
                            ramCoveredContext: Int? = nil,
                            promptCacheRAMIsAdjustable: Bool = false,
                            advertisedModelID: String? = nil,
                            reusingContext: MetalContext? = nil) async throws -> ServerModelSession {
        try GFTokenizer.requireModelDirectory(modelDirectory)
        let tokenizerFolder = GFTokenizer.tokenizerFolder(forModelDirectory: modelDirectory)
        guard let tokenizerFolder else {
            throw GFTokenizerError.missingToolTemplate
        }
        let templateURL = tokenizerFolder.appendingPathComponent("chat_template.jinja")
        guard FileManager.default.fileExists(atPath: templateURL.path) else {
            throw GFTokenizerError.missingToolTemplate
        }
        // Reasoning effort is defined per family; reject it before the
        // tokenizer bakes an unsupported control into its rendering. An
        // unreadable manifest is left for Model.load, which reports it better.
        if reasoningEffort != nil,
           let family = try? ManifestReader.peekFamily(directoryURL: modelDirectory) {
            try family.validateReasoning(thinkingMode: thinkingMode,
                                         effort: reasoningEffort,
                                         install: modelDirectory)
        }
        let tokenizer = try await GFTokenizer.load(
            from: tokenizerFolder,
            thinkingMode: thinkingMode,
            reasoningEffort: reasoningEffort,
            chatTemplate: chatTemplate)
        if !thinkingMode.isEnabled && tokenizer.thinkingMode.isEnabled {
            ServerLog.thinkingOffSubstituted(effort: tokenizer.reasoningEffort)
        }
        // A caller managing model residency supplies its own context so one
        // MTLCommandQueue and one compiled shader library survive across
        // unload/reload cycles (MetalContext.deinit documents that queue
        // teardown is not deinit-safe). Nil for every ordinary caller.
        let context = try reusingContext ?? MetalContext()
        let requestedKVPrecision = try KVCachePrecisionPair(
            key: kvCacheKeyPrecision ?? kvCachePrecision,
            value: kvCacheValuePrecision ?? kvCachePrecision)
        let loadRuntime = try RuntimeConfiguration(
            forceLogitsHead: true,
            decodeExpertExecution: try RuntimeDecodeExpertExecution.environmentValue(),
            expertIOSynchronization: try RuntimeExpertIOSynchronization.environmentValue(),
            expertIOSubmission: try RuntimeExpertIOSubmission.environmentValue(),
            tempoMode: tempo ? true : nil,
            tempoMinRank: tempoMinRank,
            tempoBudget: tempoBudget,
            tempoRollback: tempoRollback ? true : nil,
            tempoRollbackP: tempoRollbackP)
        let slotOverride = ProcessInfo.processInfo.environment["STOWAWAY_EXPERT_CACHE_SLOTS"]
            .flatMap(Int.init)
        // Precedence: --expert-cache-slots flag, then the env override, then a
        // count derived from the model's own expert stride against a 1 GiB budget.
        //
        // Derived rather than fixed because the right count depends on the
        // quantisation: 1 GiB is 16 slots at 4-bit and 8 at 8-bit, which are the
        // measured optima for each. The previous fixed default of 64 was slower
        // *and* larger than either -- benchmarked at the shipped 262144 context,
        // 4-bit managed 9.85 tok/s at 64 slots against 13.61 at 16.
        // The architecture comes from the manifest rather than being assumed,
        // exactly as the CLI resolves it: a payload of any other family should
        // load, not fail on a dimension mismatch.
        let modelFamily = try ManifestReader.peekFamily(directoryURL: modelDirectory)
        let expectedArch: ArchConfig
        do {
            // The family's preset, or -- for a family with more than one
            // geometry, like the dense Qwen 3.5 models -- the manifest's own
            // declaration. `ServerInferenceError` keeps the shape callers
            // expect; the reason travels in the message.
            expectedArch = try ArchConfig.resolved(forFamily: modelFamily,
                                                   directoryURL: modelDirectory)
        } catch {
            throw ServerInferenceError.unsupportedModel("\(error)")
        }
        let derivedSlots: Int
        // An explicit --ram-budget names what the whole server may hold; this
        // only supplies the cache default, and it is clamped so a family tuned
        // on a 24 GiB machine cannot hand a smaller one a budget it has no room
        // for.
        let tunedBudget: Int
        if let identity = try? ManifestReader.peekIdentity(directoryURL: modelDirectory) {
            tunedBudget = RuntimeConfiguration.affordableExpertCacheBudget(
                ModelProfile.resolve(identity: identity).expertCacheBudgetBytes)
        } else {
            tunedBudget = RuntimeConfiguration.defaultExpertCacheBudgetBytes
        }
        let loadedManifest = try? ManifestReader.load(directoryURL: modelDirectory,
                                                      expecting: expectedArch)
        // Layers that stream experts: all of them except a family's leading
        // dense-FFN layers (LFM2's two), which hold no cache.
        let routedLayers = { (manifest: Manifest) in
            max(0, manifest.arch.numLayers - expectedArch.numDenseLayers)
        }
        // Bytes one expert occupies in the cache, across every routed layer.
        let cachePerSlotBytes = loadedManifest.map {
            Double($0.cacheExpertStride) * Double(routedLayers($0))
        } ?? 0
        // The embedding table stays on disk where the model allows it, so its
        // bytes go to the expert cache. An MTP adapter reads the whole table.
        let offRAMEmbedding = mtpModelDirectory == nil
            ? OffRAMEmbedding.plannedBytes(modelDirectory: modelDirectory, config: expectedArch) : 0
        let residentWeightBytes = (loadedManifest?.files["model_weights.bin"]
            .map { Int($0.size) } ?? 0) - offRAMEmbedding
        let residentFloor = RuntimeConfiguration.residentFloorBytes(
            residentWeightBytes: residentWeightBytes)
        let gib = { (bytes: Double) in bytes / 1_073_741_824 }
        let slotsGib = { (slots: Int) in gib(Double(slots) * cachePerSlotBytes) }
        var ledger = ServerMemoryLedger()
        ledger.residentWeightBytes = max(0, residentWeightBytes)
        ledger.runtimeReserveBytes = RuntimeConfiguration.residentRuntimeReserveBytes
        // MTP owns the target's runner and is single-sequence, so it cannot
        // batch. The prompt cache is decided from the width asked for, before
        // anything is planned: batching (and MTP) run without it, so its RAM
        // tier must not be taken out of the expert cache or reported as a
        // limit. The banner's `ModelSessionPlan` and the catalog's
        // `initialPromptCacheMode` read the same requested width.
        let requestedSlots = mtpModelDirectory == nil ? slots : 1
        let servedPromptCacheMode = Self.effectivePromptCacheMode(
            requested: promptCacheMode,
            mtpEnabled: mtpModelDirectory != nil,
            slots: requestedSlots)
        ledger.promptCacheRAMLimitBytes = servedPromptCacheMode == .off ? 0 : promptCacheMemoryLimitBytes
        ledger.visionBytes = ServerVision.plannedResidentBytes(
            options: visionOptions, modelID: loadedManifest?.modelID ?? "", install: modelDirectory)
        let minimumSlots = RuntimeConfiguration.minimumExpertCacheSlots(
            topK: expectedArch.topKExperts)
        var plannedPromptCacheRAM = promptCacheMemoryLimitBytes
        var plannedPrefillChunk: Int?
        if let explicitTarget = expertCacheBudgetBytes {
            // The flag is a target for the whole process, not just the cache:
            // the weights, the runtime, the K/V of the conversation it covers
            // and the prompt cache's RAM tier are resident either way, so the
            // cache is what is left, and the slot count steps down to stay
            // inside the number the user named.
            let identity = try? ManifestReader.peekIdentity(directoryURL: modelDirectory)
            let planChunk = requestedPrefillChunkTokens
                ?? identity.flatMap { ModelProfile.resolve(identity: $0).prefillChunkTokens }
                ?? defaultPrefillChunkTokens(family: expectedArch.family,
                                             fallback: loadRuntime.prefillChunkTokens)
            let precision = KVCachePrecisionPair.effective(
                requested: requestedKVPrecision, family: expectedArch.family)
            let plan = try Self.planRAMTarget(RAMTargetPlan.Inputs(
                targetBytes: explicitTarget,
                residentFloorBytes: residentFloor,
                visionBytes: ledger.visionBytes,
                cachePerSlotBytes: cachePerSlotBytes,
                minimumSlots: minimumSlots,
                coveredContextTokens: min(maxContext, ramCoveredContext
                    ?? RuntimeConfiguration.ramCoveredContextTokens),
                coveredContextIsExplicit: ramCoveredContext != nil,
                promptCacheRAMBytes: ledger.promptCacheRAMLimitBytes,
                promptCacheRAMIsAdjustable: promptCacheRAMIsAdjustable,
                prefillChunkTokens: planChunk,
                prefillChunkIsExplicit: requestedPrefillChunkTokens != nil,
                prefillScratchBytes: { chunk in
                    PrefillScratchEstimate.bytes(config: expectedArch, chunkTokens: chunk)
                },
                // The target covers every sequence served at once, so each
                // slot's K/V is planned inside it, plus the sparse indexer's
                // key caches (one set, for slot 0) for the same tokens.
                kvBytes: { tokens, chunk in
                    requestedSlots * BatchedMemoryBudget.perSlotBytes(
                        config: expectedArch, maxContext: tokens,
                        keyPrecision: precision.key, valuePrecision: precision.value,
                        fp16RingEnabled: true, slidingWindow: expectedArch.slidingWindow,
                        maxPrefillChunkTokens: chunk, vocab: expectedArch.vocabSize)
                        + QSAIndexer.plannedBytes(config: expectedArch, tokens: tokens,
                                                  maxContext: maxContext)
                }), modelID: loadedManifest?.modelID ?? modelDirectory.lastPathComponent)
            if plan.prefillChunkTokens != planChunk { plannedPrefillChunk = plan.prefillChunkTokens }
            ledger.runtimeReserveBytes += plan.prefillScratchBytes
            ledger.targetBytes = explicitTarget
            ledger.coveredContextTokens = plan.coveredContextTokens
            ledger.kvAllowanceBytes = plan.kvAllowanceBytes
            ledger.promptCacheRAMLimitBytes = plan.promptCacheRAMBytes
            if servedPromptCacheMode != .off { plannedPromptCacheRAM = plan.promptCacheRAMBytes }
            derivedSlots = RuntimeConfiguration.expertCacheSlotsFitting(
                expertStrideBytes: loadedManifest?.cacheExpertStride ?? 0,
                layers: loadedManifest.map(routedLayers) ?? 0,
                cacheBytes: plan.cacheBytes,
                minimumSlots: minimumSlots)
            Self.printRAMTarget(ledger, residentFloor: residentFloor + plan.prefillScratchBytes,
                                cacheBytes: Int(Double(derivedSlots) * cachePerSlotBytes),
                                slots: derivedSlots)
            for adjustment in plan.adjustments {
                print("Stowaway ram low target: \(adjustment)")
            }
        } else if let manifest = loadedManifest {
            derivedSlots = max(minimumSlots, RuntimeConfiguration.expertCacheSlots(
                expertStrideBytes: manifest.cacheExpertStride,
                layers: routedLayers(manifest),
                budgetBytes: tunedBudget))
            let floorGib = gib(Double(residentFloor))
            print(String(format: "Stowaway ram profile cache=%.2fG slots=%d "
                         + "resident_floor=%.2fG estimate=%.2fG (cache budget, not a "
                         + "process target)",
                         slotsGib(derivedSlots), derivedSlots, floorGib,
                         floorGib + slotsGib(derivedSlots)))
        } else {
            // Unreadable manifest means the load below will fail with a better
            // message than anything this could throw, so pick the safe small end.
            derivedSlots = minimumSlots
        }
        let loadSlots = requestedExpertCacheSlots ?? slotOverride ?? derivedSlots
        guard loadSlots >= minimumSlots else {
            throw ServerInferenceError.unsupportedModel(
                "--expert-cache-slots \(loadSlots) is below this model's smallest cache: it "
                + "routes each token to \(expectedArch.topKExperts) experts a layer, so it "
                + "needs at least \(minimumSlots) slots")
        }
        let model = try Model.load(
            directoryURL: modelDirectory,
            device: context.device,
            expecting: expectedArch,
            streamingMode: .pread(slotCount: loadSlots),
            expertCachePolicy: loadRuntime.modelExpertCachePolicy,
            integrityPolicy: .resolved(directoryURL: modelDirectory),
            slotLayoutOverride: slotLayout)
        let effectiveKVPrecision = KVCachePrecisionPair.effective(
            requested: requestedKVPrecision, family: model.config.family)
        if effectiveKVPrecision != requestedKVPrecision {
            print("Stowaway kv: \(model.config.family.rawValue) stores its KV cache at "
                  + "\(effectiveKVPrecision.label); requested \(requestedKVPrecision.label) "
                  + "does not apply to it.")
        }
        let runtime = try RuntimeConfiguration(
            expertCacheSlots: loadSlots,
            expertCachePolicy: loadRuntime.expertCachePolicy,
            rdadvisePolicy: ProcessInfo.processInfo.environment["STOWAWAY_RDADVISE_POLICY"]
                .map(RDAdvicePolicyMode.parse)
                ?? loadRuntime.rdadvisePolicy,
            prefillChunkTokens: requestedPrefillChunkTokens ?? plannedPrefillChunk
                ?? ModelProfile.resolve(modelID: model.modelID, family: model.config.family,
                                        weightBits: model.routedExpertWeightBits).prefillChunkTokens
                ?? defaultPrefillChunkTokens(family: model.config.family,
                                             fallback: loadRuntime.prefillChunkTokens),
            prefillAttentionPath: loadRuntime.prefillAttentionPath,
            forceLogitsHead: true,
            decodeExpertExecution: loadRuntime.decodeExpertExecution,
            expertIOSynchronization: loadRuntime.expertIOSynchronization,
            expertIOSubmission: loadRuntime.expertIOSubmission,
            // The precision the runner will actually allocate, so the memory
            // budget, the runtime digest and the prompt-cache domain below all
            // describe the cache that exists.
            kvCacheKeyPrecision: effectiveKVPrecision.key,
            kvCacheValuePrecision: effectiveKVPrecision.value,
            gdnSnapshotPrecision: gdnSnapshotPrecision,
            ropeScalingMode: ropeScalingMode,
            yarnContextTokens: ropeScalingMode == .yarn
                ? maxContext : RuntimeConfiguration.defaultYaRNContextTokens,
            tempoMode: tempo ? true : nil,
            tempoMinRank: tempoMinRank,
            tempoBudget: tempoBudget,
            tempoRollback: tempoRollback ? true : nil,
            tempoRollbackP: tempoRollbackP)
        // The requested width is capped by what the worst-case per-slot stores
        // can hold beside the wired expert cache: the whole point of the cap is
        // that the cache cannot be paged out to rescue an over-commit. The
        // clamp is per load, so a catalog switch re-evaluates it against the
        // model actually being loaded.
        let perSlotBytes = BatchedMemoryBudget.perSlotBytes(
            config: model.config,
            maxContext: maxContext,
            keyPrecision: runtime.kvCacheKeyPrecision,
            valuePrecision: runtime.kvCacheValuePrecision,
            fp16RingEnabled: runtime.fp16RingEnabled,
            slidingWindow: model.config.slidingWindow,
            maxPrefillChunkTokens: runtime.prefillChunkTokens,
            vocab: model.config.vocabSize)
        let slotBudget = BatchedMemoryBudget.slotBudgetBytes(
            physicalMemory: ProcessInfo.processInfo.physicalMemory,
            // The cache this load wires, not the budget flag: an explicit
            // `--ram-budget` is a target for the whole process, so holding it
            // back as if it were the cache zeroed the headroom on any Mac
            // whose target passed half its memory. A dense family has no
            // routed experts, so it has no expert cache to hold back; see
            // `expertCacheHeldBack`.
            expertCacheBudgetBytes: BatchedMemoryBudget.expertCacheHeldBack(
                numExperts: model.config.numExperts,
                configured: cachePerSlotBytes > 0
                    ? Int(Double(loadSlots) * cachePerSlotBytes)
                    : (expertCacheBudgetBytes ?? tunedBudget)))
        let effectiveSlots = BatchedMemoryBudget.effectiveSlots(
            requested: requestedSlots,
            perSlotBytes: perSlotBytes,
            budgetBytes: slotBudget)
        if effectiveSlots < requestedSlots {
            StandardError.write(Data(
                ("Stowaway batch width \(requestedSlots) exceeds the memory budget "
                    + "(per-slot \(perSlotBytes / 1_048_576) MiB, budget "
                    + "\(slotBudget / 1_048_576) MiB); serving \(effectiveSlots) at once, "
                    + "prompt cache still off as for width \(requestedSlots)\n").utf8))
        }
        let mtpDecoder: StreamingMTPDecoder?
        let runner: RealForwardRunner
        if let mtpModelDirectory {
            let sidecarFamily = try ManifestReader.peekFamily(
                directoryURL: mtpModelDirectory)
            guard let sidecarArch = ArchConfig.knownArchitectures[sidecarFamily] else {
                throw ServerInferenceError.unsupportedModel(
                    "MTP sidecar declares family \(sidecarFamily.rawValue), "
                        + "which this runtime does not implement")
            }
            let sidecar = try Model.load(
                directoryURL: mtpModelDirectory,
                device: context.device,
                expecting: sidecarArch,
                streamingMode: .pread(slotCount: StreamingMTPMemoryPlan.expertSlots),
                expertCachePolicy: runtime.modelExpertCachePolicy,
                integrityPolicy: .resolved(directoryURL: mtpModelDirectory))
            let decoder = try StreamingMTPDecoder(
                targetModel: model,
                mtpSidecar: sidecar,
                context: context,
                maxContext: maxContext,
                memoryBudgetMiB: mtpMemoryMiB,
                runtimeConfiguration: runtime)
            mtpDecoder = decoder
            runner = decoder.target
        } else {
            mtpDecoder = nil
            runner = try RealForwardRunner(model: model,
                                           context: context,
                                           maxContext: maxContext,
                                           slots: effectiveSlots,
                                           runtimeConfiguration: runtime)
        }
        let scratches = try (0..<effectiveSlots).map { _ in
            try RawCompletionScratch(context: context, vocab: model.config.unpaddedVocabSize,
                                     samplingVocab: tokenizer.decodableVocabSize,
                                     logitSoftcap: Float(model.config.finalLogitSoftcap))
        }
        let vision = try ServerVision.resolve(options: visionOptions,
                                              modelID: model.modelID,
                                              tokenizerFolder: tokenizerFolder,
                                              tokenizer: tokenizer,
                                              runner: runner,
                                              hiddenSize: model.config.hiddenSize,
                                              context: context)
        // The template the prompts are actually rendered with: an override's
        // text, so a cached prefix is never offered across templates.
        let templateBytes = try chatTemplate.map { Data($0.utf8) } ?? Data(contentsOf: templateURL)
        let templateDigest = SHA256.hash(data: templateBytes)
            .map { String(format: "%02x", $0) }
            .joined()
        let runtimeDigest = Self.runtimeProfileHash(for: runtime)
        let promptCacheDomain = ServerPromptCacheDomain(
            modelID: model.modelID,
            sourceSnapshotHash: model.sourceSnapshotHash,
            runtimeProfileHash: runtimeDigest,
            maximumContext: maxContext,
            kvStorage: runtime.kvCachePrecisionPair.label,
            fp16RingEnabled: runtime.fp16RingEnabled,
            templateSHA256: templateDigest)
        // Decided before the plan, from the width asked for: a width the
        // budget clamps keeps the cache off rather than running a cache whose
        // RAM was never planned.
        let effectivePromptCacheMode = servedPromptCacheMode
        let promptStateStore: ServerPromptStateStore?
        let promptCache: ServerPromptCache
        if effectivePromptCacheMode == .multiPrefix {
            let store = try ServerPromptStateStore(
                configuration: ServerPromptCacheStorageConfiguration(
                    memoryLimitBytes: plannedPromptCacheRAM,
                    diskDirectory: promptCacheDiskDirectory,
                    diskLimitBytes: promptCacheDiskLimitBytes))
            var persisted = store.loadEntries(domain: promptCacheDomain)
            if !runner.canRestoreInferenceState, !persisted.isEmpty {
                // Snapshots an earlier session saved for this model, which no
                // request can restore: kept, they are entries that are never
                // chosen and SSD space under the disk limit.
                store.remove(entryIDs: persisted.map(\.id))
                persisted = []
            }
            if persisted.count > promptCacheMaximumEntries {
                store.remove(entryIDs: persisted
                    .dropLast(promptCacheMaximumEntries)
                    .map(\.id))
            }
            promptStateStore = store
            promptCache = ServerPromptCache(
                maximumEntries: promptCacheMaximumEntries,
                entries: persisted)
        } else {
            promptStateStore = nil
            promptCache = ServerPromptCache(maximumEntries: 1)
        }
        let warmStartURL = (ServerExpertWarmList.enabled && effectivePromptCacheMode != .off)
            ? promptCacheDiskDirectory.map {
                ServerExpertWarmList.fileURL(directory: $0, modelID: model.modelID)
            } : nil
        let warmIdentity = (id: model.modelID, hash: model.sourceSnapshotHash)
        let resolvedWarmStart: ServerExpertWarmList.ResolvedWarmStart? =
            ServerExpertWarmList.enabled
            ? ServerExpertWarmList.resolveStartup(
                from: warmStartURL,
                modelID: warmIdentity.id,
                sourceSnapshotHash: warmIdentity.hash,
                layerCount: model.config.numLayers,
                slotCounts: model.expertSlotCounts,
                hotnessTable: model.config.numExperts > 0 ? model.expertHotness : nil,
                routerNormFallback: { model.routerNormWarmList() })
            : nil
        // Read before the session takes the model over.
        let details = LoadedModelDetails(
            manifestSHA256: LoadedModelDetails.manifestDigest(modelDirectory: modelDirectory),
            sourceSnapshotHash: model.sourceSnapshotHash,
            family: model.config.family.rawValue,
            expertFormats: model.config.numExperts == 0 ? [] : model.routedExpertFormatNames(),
            kvBits: runtime.kvCachePrecision.rawValue,
            promptCacheMode: effectivePromptCacheMode.rawValue,
            thinking: thinkingMode.rawValue,
            reasoningEffort: reasoningEffort?.rawValue,
            tempo: runner.isTempoActive,
            tempoMinRank: runner.activeTempoMinRank,
            sequences: effectiveSlots,
            slotLayout: model.config.numExperts == 0 ? nil : model.expertSlotLayoutName,
            baseExpertSlots: model.config.numExperts == 0 ? nil : model.baseExpertCacheSlots,
            tempoFlags: model.config.numExperts == 0 ? nil : runner.tempoTelemetryFlags)
        let session = ServerModelSession(context: context,
                                  model: model,
                                  tokenizer: tokenizer,
                                  tokenizerFolder: tokenizerFolder,
                                  loadedReasoning: RequestReasoning(
                                      thinkingMode: thinkingMode,
                                      effort: reasoningEffort),
                                  runner: runner,
                                  mtpDecoder: mtpDecoder,
                                  scratches: scratches,
                                  prefillConfig: runtime.prefillConfig,
                                  expertCacheSlots: loadSlots,
                                  slots: effectiveSlots,
                                  maxContext: maxContext,
                                  promptCacheMode: effectivePromptCacheMode,
                                  promptCacheDomain: promptCacheDomain,
                                  promptCache: promptCache,
                                  promptStateStore: promptStateStore,
                                  concisePrompt: conciseModeEnabled()
                                    ? ConcisePrompt.standard : nil,
                                  vision: vision,
                                  warmStartURL: warmStartURL,
                                  warmIdentity: warmIdentity,
                                  defaultReasoningBudget: reasoningBudget)
        // Warm start: read back what the last session had cached while the
        // user is still on their way to the first message. A request that
        // triggered this load stops it at once (`generate`), so an on-demand
        // reload is no slower than before.
        if let warmStart = resolvedWarmStart {
            let control = session.warmStartControl
            let lists = warmStart.layers
            let source = warmStart.source.rawValue
            Task.detached(priority: .utility) {
                let started = ContinuousClock.now
                let read = await runner.warmExpertCache(lists, shouldStop: { control.isStopped })
                let seconds = Double((ContinuousClock.now - started).components.attoseconds) / 1e18
                    + Double((ContinuousClock.now - started).components.seconds)
                let why = control.hasServed ? " (stopped by a request)"
                    : control.isStopped ? " (stopped as the model was released)" : ""
                ServerLog.residency(String(
                    format: "warm start (%@) read %d experts in %.1f s%@",
                    source, read, seconds, why))
            }
        }
        ledger.expertCacheBytes = Int(Double(loadSlots) * cachePerSlotBytes)
        ledger.expertCacheSlots = loadSlots
        ledger.expertCacheSlotBytes = cachePerSlotBytes
        // Elastic expert slots (STOWAWAY_ELASTIC_SLOTS=1): past the context
        // the target covered, the cache pays for the K/V it did not plan
        // (RealForwardRunner+ElasticSlots). Needs a target to keep and one
        // sequence: a batched runner's K/V is planned per sequence.
        if PreadExpertStreamer.elasticSlotsEnabled, ledger.targetBytes != nil,
           effectiveSlots == 1, mtpModelDirectory == nil {
            // STOWAWAY_ELASTIC_COVERED_TOKENS moves the point slots start
            // going back, for tests that need it inside a short prompt.
            let covered = ProcessInfo.processInfo.environment["STOWAWAY_ELASTIC_COVERED_TOKENS"]
                .flatMap { Int($0) } ?? ledger.coveredContextTokens
            runner.enableElasticExpertSlots(coveredTokens: covered, minimumSlots: minimumSlots)
            print("Stowaway elastic_slots on: \(loadSlots) slots up to "
                  + "\(covered) tokens, then one fewer per "
                  + String(format: "%.0f", cachePerSlotBytes / 1_048_576)
                  + " MiB of K/V past them (at least \(minimumSlots))")
            fflush(stdout)
        }
        ledger.kvBytes = runner.kvAllocatedBytes
        ServerMemoryLedger.publish(ledger)
        LoadedModelTelemetry.publish(
            name: advertisedModelID ?? session.defaultModelID, arch: model.config,
            slotsPerLayer: model.telemetry.layers.map(\.snapshot.activeSlots),
            maxContext: maxContext, runner: runner, ledger: ledger, counters: model.telemetry,
            details: details)
        return session
    }

    /// Refreshes the parts of the memory ledger that move (the K/V cache and
    /// the prompt cache's RAM tier) and says so when the process has gone
    /// past its `--ram-budget` target.
    private func updateMemoryLedger() {
        let kv = runner.kvAllocatedBytes
        let promptRAM = promptStateStore?.memoryBytesInUse ?? 0
        let retired = runner.retiredExpertSlots
        let ledger = ServerMemoryLedger.update { ledger in
            ledger.kvBytes = kv
            ledger.promptCacheRAMBytes = promptRAM
            if ledger.expertCacheSlots > 0 {
                ledger.expertCacheBytes = Int(Double(max(0, ledger.expertCacheSlots - retired))
                                              * ledger.expertCacheSlotBytes)
            }
        }
        guard let target = ledger.targetBytes else { return }
        let footprint = ProcessMemory.physFootprintMiB() * 1_048_576
        if footprint > Double(target) * 1.05 {
            print(String(format: "Stowaway ram over target: footprint %.2fG against %.2fG "
                         + "(K/V %.2fG of %.2fG planned, prompt-cache RAM %.2fG)",
                         footprint / 1_073_741_824, Double(target) / 1_073_741_824,
                         Double(kv) / 1_073_741_824,
                         Double(ledger.kvAllowanceBytes) / 1_073_741_824,
                         Double(promptRAM) / 1_073_741_824))
        }
    }

    /// Saves the warm-start list as the model is released (if a request ran;
    /// see `ServerExpertWarmList.saveOnRelease`), and stops a warm-up still
    /// running so its reads end with the session.
    deinit {
        warmStartControl.stop()
        if let warmStartURL {
            // A local, so the autoclosure below captures it rather than `self`
            // (a deinit cannot read its stored properties once `self` escapes).
            let runner = runner
            _ = try? ServerExpertWarmList.saveOnRelease(
                served: warmStartControl.hasServed,
                layers: runner.expertWarmListFromHotness(),
                hotness: runner.exportExpertHotnessSnapshot(),
                modelID: warmIdentity.id,
                sourceSnapshotHash: warmIdentity.hash,
                to: warmStartURL)
        }
        if let entry = deferredSnapshot, let promptStateStore,
           entry.id == activePromptCacheEntryID,
           runner.continuationPosition == entry.kvPosition {
            if promptStateStore.memoryLimitBytes == 0
                || runner.inferenceStateBytes() > promptStateStore.memoryLimitBytes {
                _ = promptStateStore.saveStreaming(entry: entry, from: runner, touch: false)
            } else if let snapshot = try? runner.captureInferenceState(
                maximumBytes: promptStateStore.maximumSnapshotBytes) {
                promptStateStore.saveNow(entry: entry, snapshot: snapshot)
            }
        }
    }

    /// Profile digest for prompt-cache compatibility. Deliberately omits
    /// `expertCacheSlots`: changing cache capacity (or `--ram-budget`) never
    /// changes KV/GDN numerics, so saved snapshots stay reusable across slot
    /// counts.
    static func runtimeProfileHash(for runtime: RuntimeConfiguration) -> String {
        let identity = [
            runtime.expertCachePolicy.rawValue,
            runtime.rdadvisePolicy.rawValue,
            runtime.prefillPolicy.rawValue,
            String(runtime.prefillChunkTokens),
            runtime.headPath.rawValue,
            runtime.kvCachePrecisionPair.digestToken,
            runtime.ropeScalingMode.rawValue,
            String(runtime.yarnContextTokens),
        ].joined(separator: ":")
        return SHA256.hash(data: Data(identity.utf8))
            .map { String(format: "%02x", $0) }
            .joined()
    }

    private init(context: MetalContext,
                 model: Model,
                 tokenizer: GFTokenizer,
                 tokenizerFolder: URL,
                 loadedReasoning: RequestReasoning,
                 runner: RealForwardRunner,
                 mtpDecoder: StreamingMTPDecoder?,
                 scratches: [RawCompletionScratch],
                 prefillConfig: PrefillRuntimeConfig,
                 expertCacheSlots: Int,
                 slots: Int,
                 maxContext: Int,
                 promptCacheMode: ServerPromptCacheMode,
                 promptCacheDomain: ServerPromptCacheDomain,
                 promptCache: ServerPromptCache,
                 promptStateStore: ServerPromptStateStore?,
                 concisePrompt: String?,
                 vision: ServerVision?,
                 warmStartURL: URL? = nil,
                 warmIdentity: (id: String, hash: String?) = ("", nil),
                 defaultReasoningBudget: ReasoningBudget? = nil) {
        self.defaultReasoningBudget = defaultReasoningBudget
        self.warmStartURL = warmStartURL
        self.warmIdentity = warmIdentity
        self.context = context
        self.vision = vision
        self.acceptsImages = vision != nil
        self.model = model
        self.tokenizer = tokenizer
        self.tokenizerFolder = tokenizerFolder
        self.loadedReasoning = loadedReasoning
        self.modelFamily = model.config.family
        self.profileSampling = ModelProfile.resolve(
            modelID: model.modelID, family: model.config.family,
            weightBits: model.routedExpertWeightBits).sampling
        self.defaultModelID = ServerModelIdentity.apiModelID(
            manifestModelID: model.modelID,
            family: model.config.family,
            weightBits: model.routedExpertWeightBits)
        self.runner = runner
        self.mtpDecoder = mtpDecoder
        self.scratches = scratches
        self.slots = max(1, slots)
        self.freeSlots = Array(0..<max(1, slots))
        self.prefillConfig = prefillConfig
        self.prefillChunkTokens = prefillConfig.chunkTokens
        self.expertCacheSlots = expertCacheSlots
        self.maxContext = maxContext
        self.promptCacheMode = promptCacheMode
        self.promptCacheDomain = promptCacheDomain
        self.promptCache = promptCache
        self.promptStateStore = promptStateStore
        self.concisePrompt = concisePrompt
    }

    /// Take a slot for one generation. Actor-isolated, so the free list and the
    /// waiter queue never race; the coordinator's width normally keeps a slot
    /// free, and the wait exists only so a wider coordinator degrades to
    /// queueing instead of failing.
    private func acquireSlot() async throws -> Int {
        if let slot = freeSlots.popLast() { return slot }
        let id = UUID()
        // Registered on the actor before suspending (upstream AUD-143).
        let suspension = SuspensionSlot()
        slotWaiters.append(SlotWaiter(id: id, slot: suspension))
        await withTaskCancellationHandler {
            await suspension.wait()
        } onCancel: {
            Task { await self.cancelSlotWaiter(id) }
        }
        if suspension.received == .cancel || Task.isCancelled {
            // A wake that raced the cancellation leaves a free slot behind
            // for the next waiter.
            if suspension.received == .wake, let next = slotWaiters.first {
                slotWaiters.removeFirst()
                next.slot.signal(.wake)
            }
            throw CancellationError()
        }
        guard let slot = freeSlots.popLast() else {
            throw ServerRequestError.queueFull
        }
        return slot
    }

    private func cancelSlotWaiter(_ id: UUID) {
        guard let index = slotWaiters.firstIndex(where: { $0.id == id }) else { return }
        slotWaiters.remove(at: index).slot.signal(.cancel)
    }

    private func releaseSlot(_ slot: Int) {
        freeSlots.append(slot)
        if !slotWaiters.isEmpty {
            slotWaiters.removeFirst().slot.signal(.wake)
        }
    }

    /// STOWAWAY_CONCISE_MODE=1 (or "on") enables concise mode; the per-quant
    /// system prompt is then injected into every completion.
    private static func conciseModeEnabled() -> Bool {
        switch ProcessInfo.processInfo.environment["STOWAWAY_CONCISE_MODE"]?.lowercased() {
        case "1", "on", "true", "yes": return true
        default: return false
        }
    }

    /// Render a validated request into prompt tokens.
    ///
    /// STOWAWAY_STRIP_CLI_PROMPT: drop the coding-CLI's system/developer guidance,
    /// tool definitions, tool-call history, and in-message <system-reminder>
    /// scaffolding, keeping only the real user/assistant conversation (see
    /// CLIStrip). Guards ensure the real prompt can never be stripped into an
    /// empty turn or an empty request. Runs when the request names the
    /// "<model>-fast" alias or STOWAWAY_STRIP_CLI_PROMPT is set.
    ///
    /// Returns the encoded prompt alongside the `cacheRequest` — the post-strip
    /// view the prompt cache must key on. Cache entries describe a KV range
    /// prefilled from the filtered messages, and the cache's text-continuation
    /// path re-renders the tail with the same template, so matching or
    /// publishing against the raw request would splice an unstripped tail onto
    /// a stripped prefix, silently losing the "-fast" alias's strip on every
    /// cached continuation turn.
    ///
    /// `renderTokenizer` is the one this request's reasoning resolves to, so a
    /// mid-session switch renders through the right template instead of the
    /// one the model happened to load with.
    private func preparePrompt(
        _ request: ValidatedChatRequest,
        renderTokenizer: GFTokenizer
    ) throws -> (promptIDs: [Int32],
                 cacheRequest: ValidatedChatRequest,
                 needsToolTemplate: Bool,
                 renderMessages: [GFTokenizer.Message],
                 renderTools: [GFTokenizer.FunctionDefinition]) {
        let filteredMessages: [GFTokenizer.Message]
        let filteredTools: [GFTokenizer.FunctionDefinition]
        var stripStats: CLIStrip.Stats?
        if request.stripCLIPrompt || CLIStrip.isEnabled() {
            let filtered = CLIStrip.filter(
                messages: request.messages,
                tools: request.tools)
            filteredMessages = filtered.messages
            filteredTools = filtered.tools
            stripStats = filtered.stats
        } else {
            filteredMessages = request.messages
            filteredTools = request.tools
        }
        // A Gemma template marks an image with its own token; swap it in
        // before the cache request is taken, so the cache's re-rendered
        // continuations carry the same marker the prompt does.
        let placeholderMessages = Self.imagePlaceholders(filteredMessages,
                                                         dialect: renderTokenizer.dialect,
                                                         miniCPM: vision?.isMiniCPM ?? false)
        let cacheRequest = request.replacingMessages(
            placeholderMessages,
            tools: filteredTools)
        let needsToolTemplate = usesToolTemplate(
            messages: filteredMessages,
            tools: filteredTools)
        let effectiveMessages = concisePrompt.map {
            ConcisePrompt.appendingSystemPrompt($0, to: placeholderMessages)
        } ?? placeholderMessages
        let promptIDs = try encodePrompt(
            with: renderTokenizer,
            messages: effectiveMessages,
            tools: filteredTools,
            usesToolTemplate: needsToolTemplate)
        if let stats = stripStats {
            ServerLog.strip(stats: stats,
                            promptTokens: promptIDs.count)
        }
        guard promptIDs.count < maxContext else {
            throw ServerRequestError.invalid(
                message: "prompt exceeds the configured context",
                param: "messages",
                code: "context_length_exceeded")
        }
        return (promptIDs, cacheRequest, needsToolTemplate, effectiveMessages, filteredTools)
    }

    /// The request validator writes Qwen's image placeholder; a Gemma 4
    /// or Inkling 2 template marks an image with its own tokens, and MiniCPM-V
    /// 4.7 wraps each image in its own numbered markers
    /// (`ServerVision.miniCPMPlaceholder`).
    static func imagePlaceholders(_ messages: [GFTokenizer.Message],
                                  dialect: GFTokenizer.ChatDialect,
                                  miniCPM: Bool) -> [GFTokenizer.Message] {
        if miniCPM {
            var next = 0
            return messages.map { message in
                guard let content = message.content, content.contains(RequestImage.placeholder) else {
                    return message
                }
                let pieces = content.components(separatedBy: RequestImage.placeholder)
                var rewritten = pieces[0]
                for piece in pieces.dropFirst() {
                    rewritten += ServerVision.miniCPMPlaceholder(index: next) + piece
                    next += 1
                }
                return GFTokenizer.Message(role: message.role, content: rewritten,
                                           toolCalls: message.toolCalls, toolCallID: message.toolCallID,
                                           name: message.name)
            }
        }
        let marker: String
        switch dialect {
        case .gemma: marker = ServerVision.gemmaPlaceholder
        case .inkling: marker = GFTokenizer.inklingImageMarker
        default: return messages
        }
        return messages.map { message in
            GFTokenizer.Message(
                role: message.role,
                content: message.content?.replacingOccurrences(
                    of: RequestImage.placeholder, with: marker),
                toolCalls: message.toolCalls, toolCallID: message.toolCallID, name: message.name)
        }
    }

    /// Expand a request's image placeholders from the images' sizes alone,
    /// or nil for a text-only request. Nothing is encoded yet: the prompt
    /// cache decides first which images a cached prefix already holds.
    private func planVision(_ request: ValidatedChatRequest,
                            promptIDs: [Int32],
                            slot: Int) throws -> VisionPlan? {
        guard !request.images.isEmpty else { return nil }
        guard let vision else {
            throw ServerRequestError.invalid(
                message: "this server takes text only; start it with --mmproj <file> to accept images",
                param: "messages", code: "unsupported_content")
        }
        guard slot == 0 else {
            throw ServerRequestError.invalid(
                message: "images are served one request at a time; start the server with --max-concurrent-sequences 1",
                param: "messages", code: "unsupported_content")
        }
        let markers = ImagePlaceholders.slots(messages: request.messages, tools: request.tools,
                                              images: request.images, literal: vision.markerText)
        let prepared = try vision.expand(promptIDs, images: request.images[...], markers: markers)
        guard prepared.ids.count < maxContext else {
            throw ServerRequestError.invalid(
                message: "prompt exceeds the configured context",
                param: "messages",
                code: "context_length_exceeded")
        }
        return VisionPlan(ids: prepared.ids, spans: prepared.spans, markers: markers)
    }

    /// An image request's expanded prompt, and which of the conversation's image
    /// markers are images (`ImagePlaceholders.slots`).
    private struct VisionPlan {
        let ids: [Int32]
        let spans: [VisionImageSpan]
        let markers: [Bool]

        /// How many images the first `cached` tokens of `ids` hold, where the
        /// rest still has bare markers. Nil when no text spells a marker, so
        /// counting the runs is enough.
        func covered(by cached: Int, of ids: [Int32], imageTokenID: Int32) -> Int? {
            guard markers.contains(false) else { return nil }
            if ids == self.ids { return spans.filter { $0.tokenStart < cached }.count }
            let tail = ids[cached...].filter { $0 == imageTokenID }.count
            return markers.filter { $0 }.count - markers.suffix(tail).filter { $0 }.count
        }
    }

    /// Settle what an image request prefills once the cache has answered:
    /// the images a cached prefix already holds are skipped, the rest are
    /// encoded. A new image after a cached prefix is prefilled as a
    /// continuation: Qwen's mRoPE positions are planned from where the prefix
    /// left them. The whole prompt is prefilled instead only when the cache
    /// cannot be continued (the runner refuses the start, or an image's frame
    /// would begin inside the prefix).
    private func settleVision(
        _ request: ValidatedChatRequest,
        plan: VisionPlan,
        resolved: (effectivePromptIDs: [Int32], start: RawCompletionStart)
    ) throws -> (resolved: (effectivePromptIDs: [Int32], start: RawCompletionStart),
                 input: VisionPrefillInput?) {
        guard let vision else { return (resolved, nil) }
        let started = Date()
        var resolved = resolved
        var first = 0
        var spans = plan.spans
        if case .resume(let cached) = resolved.start {
            let covered = plan.covered(by: cached, of: resolved.effectivePromptIDs,
                                       imageTokenID: vision.imageTokenID)
                ?? vision.imageRuns(in: resolved.effectivePromptIDs.prefix(cached))
            // A direct prefix hit resumes on the expanded render itself; a
            // continuation's re-rendered tail still holds bare placeholders.
            let tail: (ids: [Int32], spans: [VisionImageSpan])? =
                resolved.effectivePromptIDs == plan.ids
                    ? (plan.ids, plan.spans.filter { $0.tokenStart >= cached })
                    : covered <= request.images.count
                        ? try? vision.expand(resolved.effectivePromptIDs, from: cached,
                                             images: request.images[covered...],
                                             markers: plan.markers)
                        : nil
            if let tail,
               covered + tail.spans.count == request.images.count,
               tail.spans.isEmpty || imagesCanContinue(tail, at: cached, vision: vision),
               tail.ids.count < maxContext {
                resolved.effectivePromptIDs = tail.ids
                first = covered
                spans = tail.spans
            } else {
                // The live KV is about to be overwritten.
                if promptCacheMode != .multiPrefix { promptCache.invalidate() }
                activePromptCacheEntryID = nil
                resolved = (plan.ids, .reset)
            }
        }
        let input = spans.isEmpty ? nil : try vision.encode(request.images[first...], spans: spans)
        StandardError.write(Data(String(
            format: "Stowaway vision images=%d cached=%d encoded=%d image_tokens=%d encode_s=%.2f prompt_tokens=%d\n",
            request.images.count, first, spans.count, spans.reduce(0) { $0 + $1.tokenCount },
            Date().timeIntervalSince(started), resolved.effectivePromptIDs.count).utf8))
        return (resolved, input)
    }

    /// Whether `tail`'s new images can be prefilled after its first `cached`
    /// tokens. The prefix may not end inside an image's run, each new image
    /// starts after the prefix with a token to spare, since a frame may open
    /// one token before its run (MiniCPM-V's `<image>`), and the runner
    /// accepts the start.
    private func imagesCanContinue(_ tail: (ids: [Int32], spans: [VisionImageSpan]),
                                   at cached: Int, vision: ServerVision) -> Bool {
        guard cached > 0, cached <= tail.ids.count,
              tail.ids[cached - 1] != vision.imageTokenID,
              tail.spans.allSatisfy({ $0.tokenStart > cached }) else { return false }
        return runner.visionCanContinue(cachedPrefix: tail.ids[..<cached],
                                        imageTokenID: vision.imageTokenID)
    }

    /// Decide where this request's prefill starts: from scratch, or resumed on
    /// a cache entry whose KV is live or restorable.
    ///
    /// Mutates the cache and `activePromptCacheEntryID`, so it must run on the
    /// actor and before any generation begins.
    /// The cache domain of a request: the session's, or one of its own for a
    /// request rendered at another reasoning level.
    ///
    /// A request must not splice onto a KV range rendered at a different level,
    /// and this is what makes the claim on `ValidatedChatRequest.reasoning`
    /// true.
    ///
    /// Comparing rendered token IDs is enough for the direct-prefix path, which
    /// is what that claim was written against: a level change renders different
    /// IDs, so it misses. It is *not* enough for a text continuation, which
    /// re-renders only the tail -- `matchTextContinuation` calls
    /// `applyChatTemplate` again -- and that used to happen with the session's
    /// tokenizer. The model then saw a generation prompt built for the loaded
    /// level while the decoder was built for the requested one, so either
    /// chain-of-thought leaked into `content` or the whole answer was reported
    /// as reasoning with `content` empty.
    ///
    /// Re-prefilling is the correct cost of a switch: the cached KV belongs to a
    /// different render, and the honest outcome is a miss. It is the cost of the
    /// switch only. The next turn at that level finds this one in its domain;
    /// refusing every request at another level re-read a whole conversation on
    /// each of its turns (2026-12-14: four in a row in one Arc chat).
    private func cacheDomain(for requested: RequestReasoning?) -> ServerPromptCacheDomain {
        guard let requested, !rendersAsLoaded(requested) else { return promptCacheDomain }
        return promptCacheDomain.at(requested.rendered(by: tokenizer.dialect))
    }

    /// Whether a request's reasoning renders exactly as the loaded one does.
    /// Compared after the tokenizer's own substitution, so for Inkling 2,
    /// which cannot turn thinking off, "off" and "minimal" are the same
    /// render and switching between them neither reloads nor misses.
    private func rendersAsLoaded(_ requested: RequestReasoning) -> Bool {
        requested.rendersLike(loadedReasoning, dialect: tokenizer.dialect)
    }

    private func resolveCacheStart(
        cacheRequest: ValidatedChatRequest,
        promptIDs: [Int32],
        templatePromptIDs: [Int32]? = nil,
        renderTokenizer: GFTokenizer,
        imageDigests: [String] = [],
        tier: inout String?
    ) async throws -> (effectivePromptIDs: [Int32], start: RawCompletionStart) {
        let domain = cacheDomain(for: cacheRequest.reasoning)
        let effectivePromptIDs: [Int32]
        var completionStart: RawCompletionStart
        if promptCacheMode == .singlePrefix {
            switch promptCache.match(
                domain: domain,
                request: cacheRequest,
                renderedPromptIDs: promptIDs,
                templateRenderedPromptIDs: templatePromptIDs,
                allowRenderedPromptIDsForTemplate: false,
                tokenizer: renderTokenizer,
                imageDigests: imageDigests) {
            case .miss:
                promptCache.invalidate()
                effectivePromptIDs = promptIDs
                completionStart = .reset
            case .hit(_, let effective, let cached):
                if runner.continuationPosition != cached {
                    // S15: the live KV no longer sits at the cached entry's
                    // position; re-prefill instead of resuming from a stale
                    // or mismatched in-memory state.
                    promptCache.invalidate()
                    effectivePromptIDs = promptIDs
                    completionStart = .reset
                } else {
                    tier = "live"
                    effectivePromptIDs = effective
                    completionStart = .resume(cachedPromptTokens: cached)
                }
            }
        } else if promptCacheMode == .multiPrefix {
            switch promptCache.match(
                domain: domain,
                request: cacheRequest,
                renderedPromptIDs: promptIDs,
                templateRenderedPromptIDs: templatePromptIDs,
                allowRenderedPromptIDsForTemplate: false,
                tokenizer: renderTokenizer,
                imageDigests: imageDigests,
                isUsable: resumableEntryFilter(promptTokens: promptIDs.count)) {
            case .miss:
                activePromptCacheEntryID = nil
                effectivePromptIDs = promptIDs
                completionStart = .reset
            case .hit(let entryID, let effective, let cached):
                if entryID == activePromptCacheEntryID,
                   runner.continuationPosition == cached {
                    // S15: tier=live is only trusted when the in-memory KV
                    // still matches the entry (same entry id and the KV
                    // cursor sits exactly at the request's expected
                    // position). Anything else falls through to a snapshot
                    // restore or a full prefill instead of resuming from a
                    // stale or mismatched KV.
                    tier = "live"
                    print(
                        "Stowaway prompt_cache hit tier=live "
                            + "cached_tokens=\(cached) entry=\(entryID.uuidString.lowercased())")
                } else {
                    do {
                        guard let promptStateStore else {
                            throw ServerPromptStateStoreError.missing(entryID)
                        }
                        let restoredTier = try await promptStateStore.restore(
                            entryID: entryID,
                            into: runner)
                        tier = restoredTier
                        print(
                            "Stowaway prompt_cache hit tier=\(restoredTier) "
                                + "cached_tokens=\(cached) entry=\(entryID.uuidString.lowercased())")
                    } catch {
                        // Drop the stale entry and prefill from scratch rather
                        // than trust it.
                        StandardError.write(Data(
                            ("Stowaway prompt_cache restore_failed "
                                + "entry=\(entryID.uuidString.lowercased()) error=\(error)\n").utf8))
                        promptStateStore?.remove(entryIDs: [entryID])
                        promptCache.remove(entryIDs: [entryID])
                        activePromptCacheEntryID = nil
                        effectivePromptIDs = promptIDs
                        completionStart = .reset
                        break
                    }
                }
                activePromptCacheEntryID = entryID
                effectivePromptIDs = effective
                completionStart = .resume(cachedPromptTokens: cached)
            }
        } else {
            promptCache.invalidate()
            activePromptCacheEntryID = nil
            effectivePromptIDs = promptIDs
            completionStart = .reset
        }
        // S12: an identical-prompt replay whose render equals the entry's
        // KV-backed prefix has nothing to prefill (cached == prompt count).
        // The continuation API requires cached < prompt count (it must
        // prefill at least one token), so resume as a full prefill; the
        // entry stays active for later extending requests.
        if case .resume(let cached) = completionStart,
           cached >= effectivePromptIDs.count {
            completionStart = .reset
        }
        guard effectivePromptIDs.count < maxContext else {
            throw ServerRequestError.invalid(
                message: "effective prompt exceeds the configured context",
                param: "messages",
                code: "context_length_exceeded")
        }
        return (effectivePromptIDs, completionStart)
    }

    /// lint:allow-long the request orchestrator: prompt preparation, cache
    /// resolution, decode, publish, and the completion. Each of those is its
    /// own method; what remains is the sequence plus a nested failure builder
    /// that closes over eight locals -- hoisting it would mean an
    /// eight-parameter signature for a twenty-line body.
    public func generate(
        _ request: ValidatedChatRequest,
        onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
    ) async throws -> ServerCompletion {
        let sessionStartedAt = ContinuousClock.now
        // Real work takes the GPU and the SSD from here on: end any warm-up,
        // and let the release save this session's cache as the next list.
        warmStartControl.beginServing()
        // One slot per in-flight generation. The coordinator bounds concurrency
        // to this session's width, so a slot is normally free immediately; the
        // wait is a safety net if the two ever disagree.
        let slot = try await acquireSlot()
        defer { releaseSlot(slot) }
        // Stage-split measurement (STOWAWAY_RUNNER_STATS): snapshot the runner's
        // lifetime counters so the footer can report this request's delta.
        let runnerSnapshot = RunnerCounterSnapshot(
            cb1: runner.totalCb1Nanos,
            io: runner.totalIoNanos,
            cb2: runner.totalCb2Nanos,
            head: runner.totalHeadNanos,
            headFused: runner.totalHeadFusedNanos,
            rdadvise: runner.totalRDAdviseNanos,
            rdadviseCalls: runner.totalRDAdviseCalls,
            rdadviseBytes: runner.totalRDAdviseBytes,
            wait: runner.totalWaitNanos,
            body: runner.totalBodyNanos,
            prefetchIssued: runner.totalPrefetchIssued,
            prefetchAdopted: runner.totalPrefetchAdopted,
            preamble: runner.totalPreambleNanos,
            preambleRelease: runner.totalPreambleReleaseNanos,
            preamblePin: runner.totalPreamblePinNanos,
            preambleReserve: runner.totalPreambleReserveNanos,
            embed: runner.totalEmbedNanos,
            gather: runner.totalGatherNanos,
            loopSample: runner.totalLoopSampleNanos,
            loopProgress: runner.totalLoopProgressNanos,
            loopOther: runner.totalLoopOtherNanos,
            missIo: runner.totalMissIoNanos,
            exposedIo: runner.totalExposedIoNanos,
            hitFixupLayers: runner.totalHitFixupLayers,
            routerReadback: runner.totalRouterReadbackNanos,
            cachePlan: runner.totalCachePlanNanos,
            ioQueue: runner.totalIOQueueNanos,
            ioCompletionToFixup: runner.totalIOCompletionToFixupSubmitNanos,
            ioHostWaits: runner.totalExpertIOHostWaits,
            ioHostWaitsAvoided: runner.totalExpertIOHostWaitsAvoided,
            gpuClassifiedHits: runner.totalGPUClassifiedHits,
            gpuClassifiedMisses: runner.totalGPUClassifiedMisses,
            gpuAllHitLayers: runner.totalGPUResidencyAllHitLayers,
            expertStreaming: runner.expertStreamingStatistics(),
            tempoSubstitutions: runner.totalTempoSubstitutions,
            layers: runner.telemetry.layers.map(\.snapshot),
            loaded: LoadedModelTelemetry.current.loaded,
            causalCursor: CausalProfiler.shared?.cursor ?? 0)
        runner.resetKernelGPUTimings()
        if slots == 1 { runner.resetRouteUsage() }
        // Read here, on the request's task: the token callback runs inside the
        // nonisolated completion call and captures the object itself.
        let progress = GenerationProgress.current
        var completed = false
        defer {
            // However the request ends: a failed one cost the engine too.
            progress?.noteEngine(engineUsage(since: runnerSnapshot))
            if !completed {
                if promptCacheMode == .singlePrefix {
                    promptCache.invalidate()
                }
                activePromptCacheEntryID = nil
                // One sequence failed; only its slot's KV/GDN is suspect. A
                // whole-runner reset would wipe the other slots' live state.
                if slots > 1 {
                    runner.reset(slot: slot)
                } else {
                    runner.reset()
                }
                mtpDecoder?.reset()
            }
        }
        // B6: an engine-internal generation is never watched. Everything
        // else gets the configured set, which is inert unless the operator
        // turned watchdogs on.
        let watchdogs = request.isEngineInternal
            ? WatchdogSupervisor.inert
            : WatchdogSupervisor(configuration: WatchdogConfiguration.shared)
        let watchdogTicker = watchdogs.startTicker()
        defer { watchdogTicker?.cancel() }
        // B2: a tool loop shows up in the incoming message history, not in
        // the output stream, so it is judged before anything is generated.
        if !request.isEngineInternal {
            watchdogs.record(pingPong: PingPongWatchdog.inspect(
                request.messages, configuration: watchdogs.configuration))
        }
        // There is no safe intervention from here -- withholding the tools
        // leaves a tool-templated prompt with a decoder that allows none,
        // which fails the request outright. `WatchdogKind.canAct` carries the
        // reasoning; ping-pong observes, and the client, which owns the loop,
        // decides.
        // A request that names a different thinking mode or effort than the
        // session loaded at is a mid-session switch: resolve the tokenizer for
        // it here, so the render, the special tokens and the decoder all
        // follow the switch. `nil` (the common case) reuses the session's.
        let prepareStart = ContinuousClock.now
        let renderTokenizer = try await resolvedTokenizer(for: request.reasoning)
        let prepared = try preparePrompt(request, renderTokenizer: renderTokenizer)
        let prepareSeconds = RequestTimings.seconds(prepareStart.duration(to: .now))
        let cacheRequest = prepared.cacheRequest
        let needsToolTemplate = prepared.needsToolTemplate
        // Images are sized into the prompt from their headers; the cache,
        // keyed on their digests as well as the tokens, then says which of
        // them a cached prefix already holds, and only the rest are encoded.
        let planStart = ContinuousClock.now
        let imagePlan = try planVision(request, promptIDs: prepared.promptIDs, slot: slot)
        let imageDigests = imagePlan == nil ? [] : ServerVision.digests(request.images)
        let promptIDs = imagePlan?.ids ?? prepared.promptIDs
        var visionSeconds = RequestTimings.seconds(planStart.duration(to: .now))

        let lookupStart = ContinuousClock.now
        var cacheTier: String?
        let reusableTemplatePromptIDs: [Int32]? = (
            concisePrompt == nil
            && (needsToolTemplate
                || renderTokenizer.chatTemplateOverride != nil
                || renderTokenizer.dialect != .chatml)
        ) ? prepared.promptIDs : nil
        var resolved = try await resolveCacheStart(
            cacheRequest: cacheRequest,
            promptIDs: promptIDs,
            templatePromptIDs: reusableTemplatePromptIDs,
            renderTokenizer: renderTokenizer,
            imageDigests: imageDigests,
            tier: &cacheTier)
        let cacheLookupSeconds = RequestTimings.seconds(lookupStart.duration(to: .now))
        var visionInput: VisionPrefillInput?
        if let imagePlan {
            let settleStart = ContinuousClock.now
            (resolved, visionInput) = try settleVision(request, plan: imagePlan, resolved: resolved)
            visionSeconds += RequestTimings.seconds(settleStart.duration(to: .now))
        }
        let effectivePromptIDs = resolved.effectivePromptIDs
        let completionStart = resolved.start

        var config = request.generationConfig
        config.maxNewTokens = min(
            request.maximumCompletionTokens,
            maxContext - effectivePromptIDs.count)
        config.stopStrings = []
        // The request's own budget and message win over the server's, each
        // on its own, as in llama.cpp; -1 from either side is no limit.
        let budgetTokens = request.reasoningBudgetTokens ?? defaultReasoningBudget?.tokens ?? -1
        config.reasoningBudget = budgetTokens >= 0
            ? ReasoningBudget(tokens: budgetTokens,
                              message: request.reasoningBudgetMessage ?? defaultReasoningBudget?.message)
            : nil
        // Structured output is a per-request grammar: a fresh constraint per
        // request (its state is the document parsed so far), over a table that
        // is built once per model.
        if let node = request.jsonSchema {
            config.constraint = JSONConstraint(table: structuredOutputTable(), node: node,
                                               vocab: model.config.unpaddedVocabSize)
        }

        // The full render, not the cache-trimmed suffix, decides whether the
        // generation prompt left a thought open; both end in the same
        // generation prompt, but only the render is always whole. The decoder
        // runs for every generation, so a thought the *model* opens while the
        // switch is off is still split out of the answer rather than streamed
        // as it.
        let decoder = StructuredAssistantDecoder.forGeneration(
            tokenizer: renderTokenizer,
            promptIDs: promptIDs,
            allowedTools: needsToolTemplate ? Set(request.tools.map(\.name)) : nil)
        // The stall clock starts at the first visible token, so a long
        // thought before the answer cannot trip it. Reasoning is watched for
        // loops alone, in a window of its own.
        let marks = GenerationMarks()
        let state = GenerationDecodeState(decoder: decoder, output: AssistantOutput(
            stops: request.generationConfig.stopStrings,
            onEvent: { event in
                marks.note(event)
                onEvent(event)
            },
            observeVisible: { watchdogs.observe($0) },
            observeReasoning: { watchdogs.observeReasoning($0) }))

        // MTP drafts several tokens ahead of the sampler and never consults a
        // grammar, so a constrained request takes the ordinary decode path
        // (`runRawCompletion` refuses the MTP producer outright).
        // Images go through the runner's chunked prefill; the MTP decoder
        // prefills its own way and never sees them.
        // A reasoning budget replaces tokens as it closes a thought, which a
        // draft decoder running several tokens ahead cannot honour either.
        let activeProducer: any LogitProducer = if config.isPureGreedy,
                                                   config.constraint == nil,
                                                   config.reasoningBudget == nil,
                                                   request.images.isEmpty,
                                                   let mtpDecoder,
                                                   promptIDs.count + config.maxNewTokens
                                                    <= mtpDecoder.draftMaxContext {
            mtpDecoder
        } else {
            runner
        }
        let activeStart: RawCompletionStart = activeProducer is StreamingMTPDecoder
            ? .reset : completionStart
        let activePromptIDs = activeProducer is StreamingMTPDecoder
            ? promptIDs : effectivePromptIDs
        // `@Sendable`: `runRawCompletion` is @concurrent, so a progress closure
        // that is still actor-isolated cannot be sent into it (Swift 6.4).
        // Everything these touch lives in the Sendable box above.
        let publish: @Sendable ([StructuredAssistantEvent], Bool) -> Void = { events, isToken in
            state.output.publish(events, isToken: isToken)
            if state.output.isStopped { state.shouldStop = true }
        }
        // `renderTokenizer` is the one this request's reasoning resolves to, and
        // it is already what rendered the prompt and what the assistant decoder
        // was built with. `tokenizer` is the session's -- the level the model was
        // *loaded* at -- so a mid-session reasoning switch had the decoder on one
        // tokenizer and the detokenizer plus the stop-id check on another. Their
        // stop ids and special tokens coincide across a loaded folder today,
        // which is why this looked harmless; it is not guaranteed, and the
        // generation loop is the wrong place to rely on it.
        if let visionInput {
            try runner.attachVision(visionInput)
        }
        // A fresh read of a prompt with a long system part stops at its end
        // once, so a later conversation with the same system prompt and tools
        // starts from there.
        let systemCheckpoint = planSystemCheckpoint(
            start: activeStart,
            producer: activeProducer,
            promptIDs: activePromptIDs,
            renderTokenizer: renderTokenizer,
            renderMessages: prepared.renderMessages,
            renderTools: prepared.renderTools,
            usesToolTemplate: needsToolTemplate,
            cacheRequest: cacheRequest,
            hasImages: !request.images.isEmpty)
        let generationStartedAt = ContinuousClock.now
        if case .resume(let cached) = activeStart {
            progress?.beginPrefill(cached: cached)
        } else {
            progress?.beginPrefill(cached: 0)
        }
        let result = try await runRawCompletion(
            producer: activeProducer,
            tokenizer: renderTokenizer,
            promptIds: activePromptIDs,
            config: config,
            context: context,
            scratch: scratches[slot],
            prefillConfig: prefillConfig,
            start: activeStart,
            slot: slot,
            checkpoint: systemCheckpoint,
            // A watchdog stop is polled here, between tokens, alongside the
            // stop-string matcher's own flag.
            shouldStop: { @Sendable in state.shouldStop || watchdogs.wantsStop }) { @Sendable update in
                guard state.decodingError == nil else { return }
                do {
                    switch update {
                    case .prefill(let done, let total):
                        progress?.notePrefill(done: done, total: total)
                    case .token(_, let tokenID, let delta):
                        marks.noteToken()
                        let events = try state.decoder.consume(tokenID: tokenID, delta: delta)
                        progress?.noteToken(reasoning: events.contains(where: \.isReasoning))
                        publish(events, true)
                    case .tail(let text):
                        publish(try state.decoder.consumeTail(text), false)
                    }
                } catch {
                    state.decodingError = error
                    state.shouldStop = true
                }
        }
        let finishedAt = ContinuousClock.now
        emitGenerationDiagnostics(activeProducer: activeProducer,
                                  result: result,
                                  reasoningBudget: config.reasoningBudget,
                                  snapshot: runnerSnapshot)
        let experts = runner.expertStreamingStatistics()
            .subtracting(runnerSnapshot.expertStreaming)
        let standIns = runner.totalTempoSubstitutions &- runnerSnapshot.tempoSubstitutions
        let mtpStatistics = (activeProducer as? StreamingMTPDecoder)?.statistics
        updateMemoryLedger()
        let timings = GenerationTimings(
            sessionStartedAt: sessionStartedAt,
            generationStartedAt: generationStartedAt,
            firstTokenAt: marks.firstToken,
            firstContentAt: marks.firstContent,
            finishedAt: finishedAt,
            prepareSeconds: prepareSeconds,
            cacheLookupSeconds: cacheLookupSeconds,
            visionSeconds: visionSeconds,
            prefillSeconds: result.prefillSeconds,
            decodeSeconds: result.decodeSeconds,
            promptTokens: result.prefillTokens,
            cachedTokens: result.cachedPromptTokens,
            prefilledTokens: result.computedPrefillTokens,
            generatedTokens: result.newTokens,
            // The MTP producer always prefills from scratch, so a cache hit
            // the lookup found was not used.
            cacheTier: result.cachedPromptTokens > 0 ? cacheTier : nil,
            expertHits: experts.hits,
            expertMisses: experts.misses,
            expertBytesRead: experts.bytesRead,
            expertStandIns: standIns,
            draftedTokens: mtpStatistics?.draftedTokens,
            acceptedDraftTokens: mtpStatistics?.acceptedTokens)
        func structuredFailure(
            kind: StructuredOutputFailureKind,
            cause: StructuredOutputFailureCause
        ) -> StructuredOutputFailure {
            StructuredOutputFailure(
                kind: kind,
                cause: cause,
                diagnostics: StructuredOutputFailureDiagnostics(
                    renderedPromptIDs: promptIDs,
                    effectivePromptIDs: effectivePromptIDs,
                    result: result,
                    maxCompletionTokens: config.maxNewTokens,
                    decodedCalls: state.output.calls.count,
                    visibleBytes: state.output.content.utf8.count,
                    stopStringMatched: state.output.isStopped,
                    toolStartID: tokenizer.toolCallStartID,
                    toolEndID: tokenizer.toolCallEndID,
                    toolResponseID: tokenizer.toolResponseID,
                    toolResponseEndID: tokenizer.toolResponseEndID))
        }
        if let decodingError = state.decodingError {
            throw structuredFailure(
                kind: .decoderConsume,
                cause: .classify(decodingError))
        }
        do {
            try decoder.finish()
        } catch {
            throw structuredFailure(
                kind: .decoderFinish,
                cause: .classify(error))
        }
        // A malformed call came back as text (`UnparsedToolCall`): the turn
        // closed its markers, so the stop reason says tool call, and the empty
        // call list is explained rather than an orphan.
        let unparsedCalls = state.decoder.unparsedToolCalls
        for (index, call) in unparsedCalls.enumerated() {
            StandardError.write(Data((UnparsedToolCallLog.line(
                call, index: index, dialect: "\(renderTokenizer.dialect)") + "\n").utf8))
        }
        for (index, call) in state.decoder.unknownToolCalls.enumerated() {
            StandardError.write(Data((UnknownToolCallLog.line(
                call, index: index, dialect: "\(renderTokenizer.dialect)") + "\n").utf8))
        }
        if needsToolTemplate, result.reason == .toolCalls, state.output.calls.isEmpty,
           unparsedCalls.isEmpty {
            throw structuredFailure(kind: .orphanToolResponse, cause: .none)
        }
        state.output.finish()
        var content = state.output.content
        let calls = state.output.calls
        var reason: String
        if !calls.isEmpty {
            reason = "tool_calls"
        } else if result.reason == .maxTokens {
            reason = "length"
        } else {
            reason = "stop"
        }
        // The *last user message*, not the whole prompt: a long system
        // prompt in front of "hi" is still a short question, and an agent
        // harness puts a long system prompt in front of everything.
        let asked = request.messages.last { $0.role == .user }?.content?.utf8.count ?? 0
        watchdogs.finish(visibleBytes: content.utf8.count,
                         requestBytes: asked,
                         finishReason: reason)
        // B4: neither protocol has an honest reason for "the server stopped
        // this", and inventing one breaks clients. The mapping and the note
        // live in `WatchdogSet.resolve`, which is testable without a model.
        let outcome = watchdogs.resolve(content: content, finishReason: reason)
        // The cache entry must carry what was GENERATED. The note is written
        // by the server after the fact and has no tokens behind it in the KV
        // range, so publishing it would leave an entry whose text and KV
        // disagree, and a later continuation would splice the difference in.
        let generated = content
        if let note = outcome.note {
            content = outcome.content
            reason = outcome.finishReason
            onEvent(.content(note))
        }
        publishCacheEntry(
            cacheRequest: cacheRequest,
            content: generated,
            calls: calls,
            result: result,
            stopStringFiltered: state.output.isStopped,
            imageDigests: imageDigests,
            // The KV holds the call's marker tokens, the reported content only
            // its body: an entry would describe a turn the client never sees
            // and cannot send back, so this one is not kept.
            publishable: unparsedCalls.isEmpty)
        completed = true
        return ServerCompletion(
            content: content,
            toolCalls: calls,
            finishReason: reason,
            // S26: completion_tokens reports the number of GENERATED tokens,
            // matching OpenAI's "completion_tokens = tokens in the generated
            // completion". A stop-string-hidden suffix is therefore counted as
            // generated even though it is filtered from the visible content.
            usage: OpenAIUsage(promptTokens: result.prefillTokens,
                               completionTokens: result.newTokens,
                               totalTokens: result.prefillTokens + result.newTokens,
                               cachedTokens: result.cachedPromptTokens,
                               reasoningTokens: state.output.reasoningTokens),
            watchdogTrips: watchdogs.trips,
            stopSequence: state.output.matchedStop,
            reasoning: state.output.reasoning,
            // The render's mode, not the loaded session's: a request that
            // switched thinking off per request is the one whose thought is
            // unrequested.
            unrequestedReasoning: renderTokenizer.thinkingMode.isEnabled
                ? 0 : state.output.reasoning.count,
            timings: timings)
    }

    /// Publish this turn's KV range to the prompt cache, and persist a snapshot
    /// so a later request can resume from it without re-prefilling.
    ///
    /// Every failure path here degrades to "no cache entry" rather than to a
    /// broken one: an entry whose snapshot cannot be captured or verified is
    /// removed again, so the next hit re-prefills instead of attempting a
    /// doomed restore.
    private func publishCacheEntry(
        cacheRequest: ValidatedChatRequest,
        content: String,
        calls: [ParsedToolCall],
        result: RawDecodeResult,
        stopStringFiltered: Bool,
        imageDigests: [String] = [],
        publishable: Bool = true
    ) {
        if mtpDecoder != nil {
            // Native MTP keeps a second KV stream. Until both states are
            // persisted atomically, do not publish target-only cache entries.
            promptCache.invalidate()
            activePromptCacheEntryID = nil
        } else if promptCacheMode == .singlePrefix {
            let publication = !publishable ? nil : promptCache.publish(
                domain: cacheDomain(for: cacheRequest.reasoning),
                request: cacheRequest,
                content: content,
                calls: calls,
                result: result,
                stopStringFiltered: stopStringFiltered,
                imageDigests: imageDigests)
            if publication == nil { promptCache.invalidate() }
        } else if promptCacheMode == .multiPrefix {
            let previousActive = activePromptCacheEntryID
            if publishable, let publication = promptCache.publish(
                domain: cacheDomain(for: cacheRequest.reasoning),
                request: cacheRequest,
                content: content,
                calls: calls,
                result: result,
                stopStringFiltered: stopStringFiltered,
                imageDigests: imageDigests) {
                promptStateStore?.remove(entryIDs: publication.evictedEntryIDs)
                if !runner.canRestoreInferenceState {
                    // The entry serves the live KV, the next turn of this
                    // conversation; a snapshot could never be restored (Qwen4
                    // wrote 150-400 MB a turn to the SSD for nothing). The
                    // turn it continues is no longer live, so it goes too.
                    deferredSnapshot = nil
                    if let previousActive, previousActive != publication.entry.id {
                        promptCache.remove(entryIDs: [previousActive])
                        promptStateStore?.remove(entryIDs: [previousActive])
                    }
                    activePromptCacheEntryID = publication.entry.id
                    return
                }
                do {
                    guard let promptStateStore else {
                        throw ServerPromptStateStoreError.missing(
                            publication.entry.id)
                    }
                    deferredSnapshot = nil
                    if runner.snapshotsAreLarge {
                        // This turn continues the one before it: the older
                        // state is superseded, and leaving it to be pushed out
                        // of RAM would write it to the SSD for nothing.
                        dropSuperseded(by: publication.entry, previous: previousActive)
                        if runner.inferenceStateBytes() > promptStateStore.memoryLimitBytes {
                            deferSnapshot(publication.entry)
                            activePromptCacheEntryID = publication.entry.id
                            return
                        }
                    }
                    try persistSnapshot(
                        entry: publication.entry,
                        into: promptStateStore,
                        event: "stored",
                        logDiskError: true)
                } catch {
                    // S24: a snapshot that cannot be captured or verified is
                    // never left published without backing; drop the entry so
                    // the next hit re-prefills instead of a doomed restore.
                    StandardError.write(Data(
                        ("Stowaway prompt_cache snapshot_failed error=\(error)\n").utf8))
                    promptCache.remove(entryIDs: [publication.entry.id])
                    activePromptCacheEntryID = nil
                }
                if let previousActive,
                   previousActive != publication.entry.id,
                   promptStateStore?.contains(previousActive) != true {
                    promptCache.remove(entryIDs: [previousActive])
                }
                activePromptCacheEntryID = publication.entry.id
            } else {
                activePromptCacheEntryID = nil
            }
        }
    }

    /// Which entries a multi-prefix lookup may choose: the live one, or one
    /// whose snapshot the store still holds. An entry whose snapshot was
    /// dropped (the edit save point pushed out of RAM, or any snapshot a
    /// RAM-only store evicted) would fail its restore and cost a full read,
    /// when a shorter usable entry was there. Nor a system-prefix save point
    /// that would change this prompt's output (`systemCheckpointIsExact`).
    private func resumableEntryFilter(promptTokens: Int) -> (ServerPromptCacheEntry) -> Bool {
        let liveEntryID = activePromptCacheEntryID
        let livePosition = runner.continuationPosition
        let restoresSnapshots = runner.canRestoreInferenceState
        let store = promptStateStore
        let family = modelFamily
        return { entry in
            guard !entry.isSystemPrefix
                    || Self.systemCheckpointIsExact(position: entry.kvPosition,
                                                    promptTokens: promptTokens,
                                                    family: family) else { return false }
            return Self.isResumable(entry, liveEntryID: liveEntryID, livePosition: livePosition,
                             restoresSnapshots: restoresSnapshots,
                             hasSnapshot: { store?.contains($0) == true })
        }
    }

    /// The rule behind `resumableEntryFilter`. A runner that cannot restore a
    /// snapshot resumes only from its live KV. Offering it a saved entry let
    /// a longer, older turn of the same conversation outrank the live one.
    /// Its restore was refused, and the request re-read the whole prompt
    /// while the live KV that matched was thrown away. On Qwen4, after a
    /// screenshot (2026-12-07), four turns in a row re-read ~26k tokens
    /// (~300 s each), once per older entry.
    static func isResumable(_ entry: ServerPromptCacheEntry,
                            liveEntryID: UUID?,
                            livePosition: Int,
                            restoresSnapshots: Bool,
                            hasSnapshot: (UUID) -> Bool) -> Bool {
        if entry.id == liveEntryID && entry.kvPosition == livePosition { return true }
        return restoresSnapshots && hasSnapshot(entry.id)
    }

    /// Called when `entry` (a new turn) continues `previous`. A model with
    /// large snapshots keeps only the newest state of a conversation, so the
    /// older one goes -- except the turn just before the newest, when its
    /// snapshot already exists: that is the state an edited or regenerated
    /// last message resumes from. Keeping it adds no SSD write: one already on
    /// disk stays there, and one in RAM is dropped rather than written out if
    /// it is pushed out of RAM. Whichever save point it replaces goes.
    private func dropSuperseded(by entry: ServerPromptCacheEntry, previous: UUID?) {
        guard let previous, previous != entry.id,
              let older = promptCache.entry(id: previous),
              !older.isSystemPrefix,
              older.domain == entry.domain,
              entry.kvBackedTokenIDs.starts(with: older.kvBackedTokenIDs) else { return }
        // The save point two turns back is no longer what an edit needs.
        if let earlier = editCheckpointEntryID, earlier != previous,
           let earlierEntry = promptCache.entry(id: earlier),
           older.kvBackedTokenIDs.starts(with: earlierEntry.kvBackedTokenIDs) {
            promptCache.remove(entryIDs: [earlier])
            promptStateStore?.removeAfterPendingSaves(entryIDs: [earlier])
            editCheckpointEntryID = nil
        }
        if Self.editCheckpointsEnabled, let promptStateStore, promptStateStore.contains(previous) {
            promptStateStore.markDiscardOnEviction(previous)
            editCheckpointEntryID = previous
            print("Stowaway prompt_cache edit_checkpoint tokens=\(older.kvPosition) "
                  + "entry=\(previous.uuidString.lowercased())")
            return
        }
        promptCache.remove(entryIDs: [previous])
        promptStateStore?.removeAfterPendingSaves(entryIDs: [previous])
    }

    /// The split of a `--ram-budget` target, or an error naming this model's
    /// floor when the target is below it.
    static func planRAMTarget(_ inputs: RAMTargetPlan.Inputs, modelID: String) throws
        -> RAMTargetPlan {
        if let plan = RAMTargetPlan.plan(inputs) { return plan }
        let gib = { (bytes: Int) in String(format: "%.2f", Double(bytes) / 1_073_741_824) }
        let floor = RAMTargetPlan.floorBytes(inputs)
        let minimumCache = Int(Double(inputs.minimumSlots) * inputs.cachePerSlotBytes)
        let context = inputs.coveredContextIsExplicit
            ? inputs.coveredContextTokens
            : min(inputs.coveredContextTokens, RAMTargetPlan.minimumCoveredContextTokens)
        let chunk = RAMTargetPlan.smallestChunk(inputs)
        var parts = ["\(gib(inputs.residentFloorBytes + inputs.prefillScratchBytes(chunk)))G "
                     + "weights and runtime",
                     "\(gib(minimumCache))G for the \(inputs.minimumSlots)-slot minimum cache",
                     "\(gib(inputs.kvBytes(context, chunk)))G of K/V for \(context) tokens"]
        if inputs.visionBytes > 0 { parts.append("\(gib(inputs.visionBytes))G vision encoder") }
        if !inputs.promptCacheRAMIsAdjustable, inputs.promptCacheRAMBytes > 0 {
            parts.append("\(gib(inputs.promptCacheRAMBytes))G prompt-cache RAM you set")
        }
        let wholeGB = Int((Double(floor) / 1_073_741_824 * 10).rounded(.up))
        throw ServerInferenceError.unsupportedModel(
            "--ram-budget \(gib(inputs.targetBytes))G is below \(modelID)'s floor of "
            + "\(gib(floor))G (\(parts.joined(separator: ", "))). Use at least "
            + "\(wholeGB / 10).\(wholeGB % 10)G"
            + (inputs.visionBytes > 0 ? ", or start without the vision encoder (--no-mmproj)." : "."))
    }

    /// The `--ram-budget` plan, one line: what the target holds, and a warning
    /// when even the smallest cache leaves it short.
    private static func printRAMTarget(_ ledger: ServerMemoryLedger, residentFloor: Int,
                                       cacheBytes: Int, slots: Int) {
        let gib = { (bytes: Int) in Double(bytes) / 1_073_741_824 }
        let target = ledger.targetBytes ?? 0
        let estimate = residentFloor + cacheBytes + ledger.kvAllowanceBytes
            + ledger.promptCacheRAMLimitBytes + ledger.visionBytes
        print(String(format: "Stowaway ram target=%.2fG cache=%.2fG slots=%d "
                     + "resident_floor=%.2fG estimate=%.2fG kv=%.2fG@%d prompt_cache_ram=%.2fG "
                     + "vision=%.2fG",
                     gib(target), gib(cacheBytes), slots, gib(residentFloor), gib(estimate),
                     gib(ledger.kvAllowanceBytes), ledger.coveredContextTokens,
                     gib(ledger.promptCacheRAMLimitBytes), gib(ledger.visionBytes)))
        if target < estimate {
            print(String(format: "Stowaway ram warning: %.2fG is below this install's "
                         + "%.2fG floor (%.2fG resident, %.2fG of K/V for %d tokens, "
                         + "%.2fG of prompt-cache RAM and the %d-slot minimum cache); "
                         + "the cache is already at its smallest.",
                         gib(target), gib(estimate), gib(residentFloor),
                         gib(ledger.kvAllowanceBytes), ledger.coveredContextTokens,
                         gib(ledger.promptCacheRAMLimitBytes), slots))
        }
    }

    /// Where the system part of a prompt ends: the tokens its leading
    /// system/developer messages and tools render to, up to where the first
    /// other message's content begins. Found by rendering that prefix with two
    /// different stand-in user messages and taking the tokens they share, so
    /// it holds for any chat template; then checked against `promptIDs`. Nil
    /// when the prompt has no message after its system part or the shared
    /// part is shorter than `systemCheckpointMinimumTokens`. On Inkling 2 the
    /// save point goes a little before that end (`systemCheckpointPosition`).
    private func systemPrefixLength(
        renderTokenizer: GFTokenizer,
        messages: [GFTokenizer.Message],
        tools: [GFTokenizer.FunctionDefinition],
        usesToolTemplate: Bool,
        promptIDs: [Int32]
    ) -> Int? {
        let leading = Array(messages.prefix { $0.role == .system || $0.role == .developer })
        guard leading.count < messages.count else { return nil }
        func probe(_ text: String) -> [Int32]? {
            try? encodePrompt(with: renderTokenizer,
                              messages: leading + [GFTokenizer.Message(role: .user, content: text)],
                              tools: tools,
                              usesToolTemplate: usesToolTemplate)
        }
        guard let first = probe("a"), let second = probe("b") else { return nil }
        var shared = 0
        let limit = min(first.count, second.count, promptIDs.count)
        while shared < limit, first[shared] == second[shared], first[shared] == promptIDs[shared] {
            shared += 1
        }
        guard shared >= Self.systemCheckpointMinimumTokens, shared < promptIDs.count else { return nil }
        return Self.systemCheckpointPosition(sharedTokens: shared, family: modelFamily)
    }

    /// The system-prefix save point a request should take while its prompt is
    /// read, or nil: only on a fresh read (nothing restored) by the runner, of
    /// a text prompt, with the multi-prefix cache and a store to keep it in,
    /// when the system part is long enough and not already saved.
    private func planSystemCheckpoint(
        start: RawCompletionStart,
        producer: any LogitProducer,
        promptIDs: [Int32],
        renderTokenizer: GFTokenizer,
        renderMessages: [GFTokenizer.Message],
        renderTools: [GFTokenizer.FunctionDefinition],
        usesToolTemplate: Bool,
        cacheRequest: ValidatedChatRequest,
        hasImages: Bool
    ) -> RawCompletionCheckpoint? {
        // A save point is only ever used by a restore, which a runner with a
        // sparse indexer cannot do: it would stop the read and write the SSD
        // for nothing.
        guard Self.systemCheckpointsEnabled, start == .reset, !hasImages,
              runner.canRestoreInferenceState,
              producer is RealForwardRunner, mtpDecoder == nil,
              promptCacheMode == .multiPrefix, promptStateStore != nil,
              let length = systemPrefixLength(renderTokenizer: renderTokenizer,
                                              messages: renderMessages,
                                              tools: renderTools,
                                              usesToolTemplate: usesToolTemplate,
                                              promptIDs: promptIDs) else { return nil }
        let tokens = Array(promptIDs.prefix(length))
        let tools = cacheRequest.tools
        let domain = cacheDomain(for: cacheRequest.reasoning)
        guard !promptCache.hasSystemPrefix(domain: domain, tools: tools,
                                           tokenIDs: tokens) else { return nil }
        let leading = Array(cacheRequest.messages.prefix {
            $0.role == .system || $0.role == .developer
        })
        return RawCompletionCheckpoint(position: length) { [weak self] in
            await self?.storeSystemPrefixCheckpoint(domain: domain, tokenIDs: tokens,
                                                    leadingMessages: leading,
                                                    tools: tools)
        }
    }

    /// Captures the runner's state, which holds exactly `tokenIDs` (the system
    /// part of the prompt being read), as a system-prefix save point.
    private func storeSystemPrefixCheckpoint(
        domain: ServerPromptCacheDomain,
        tokenIDs: [Int32],
        leadingMessages: [GFTokenizer.Message],
        tools: [GFTokenizer.FunctionDefinition]
    ) {
        guard let promptStateStore,
              runner.continuationPosition == tokenIDs.count,
              let publication = promptCache.publishSystemPrefix(
                domain: domain,
                leadingMessages: leadingMessages,
                tools: tools,
                tokenIDs: tokenIDs) else { return }
        promptStateStore.remove(entryIDs: publication.evictedEntryIDs)
        let entry = publication.entry
        do {
            try persistSnapshot(
                entry: entry,
                into: promptStateStore,
                event: "system_checkpoint",
                logDiskError: false)
        } catch {
            StandardError.write(Data(
                ("Stowaway prompt_cache system_checkpoint_failed error=\(error)\n").utf8))
            promptCache.remove(entryIDs: [entry.id])
        }
    }

    /// Saves `entry`'s live runner state: streams straight to disk (`F_NOCACHE`
    /// chunks + running SHA-256) when it bypasses the RAM tier, or copies into
    /// RAM and dispatches spill/eviction off the actor when it fits.
    private func persistSnapshot(
        entry: ServerPromptCacheEntry,
        into promptStateStore: ServerPromptStateStore,
        event: String,
        logDiskError: Bool
    ) throws {
        let estimatedBytes = runner.inferenceStateBytes()
        if promptStateStore.memoryLimitBytes == 0
            || estimatedBytes > promptStateStore.memoryLimitBytes {
            let saved = promptStateStore.saveStreaming(entry: entry, from: runner)
            if logDiskError, let diskError = saved.diskError {
                StandardError.write(Data(
                    ("Stowaway prompt_cache disk_write_failed error=\(diskError)\n").utf8))
            }
            if saved.unbackedEntryIDs.contains(entry.id) {
                promptCache.remove(entryIDs: [entry.id])
            } else {
                print("Stowaway prompt_cache \(event) tokens=\(entry.kvPosition) "
                      + "state_bytes=\(estimatedBytes) ram_bytes=\(saved.memoryBytes) "
                      + "disk_bytes=\(saved.diskBytes) entry=\(entry.id.uuidString.lowercased())")
            }
            return
        }
        let snapshot = try runner.captureInferenceState(
            maximumBytes: promptStateStore.maximumSnapshotBytes)
        guard snapshot.descriptor.position == entry.kvPosition else {
            throw InferenceStateSnapshotError.invalidPosition(snapshot.descriptor.position)
        }
        PromptCacheWrites.shared.enter()
        Task.detached(priority: .utility) { [promptStateStore] in
            defer { PromptCacheWrites.shared.leave() }
            let saved = await promptStateStore.save(entry: entry, snapshot: snapshot)
            if logDiskError, let diskError = saved.diskError {
                StandardError.write(Data(
                    ("Stowaway prompt_cache disk_write_failed error=\(diskError)\n").utf8))
            }
            print("Stowaway prompt_cache \(event) tokens=\(entry.kvPosition) "
                  + "state_bytes=\(snapshot.payload.count) ram_bytes=\(saved.memoryBytes) "
                  + "disk_bytes=\(saved.diskBytes) entry=\(entry.id.uuidString.lowercased())")
        }
    }

    /// Saves `entry`'s snapshot once nothing has run for a while. Until then
    /// the live KV serves the conversation's next turn, which is what an agent
    /// loop sends; one that replaces it first costs a re-prefill.
    private func deferSnapshot(_ entry: ServerPromptCacheEntry) {
        deferredSnapshot = entry
        Task { [weak self] in
            try? await Task.sleep(for: Self.deferredSnapshotDelay)
            await self?.saveDeferredSnapshot(entryID: entry.id)
        }
    }

    private func saveDeferredSnapshot(entryID: UUID) {
        guard let entry = deferredSnapshot, entry.id == entryID, let promptStateStore,
              freeSlots.count == slots, entryID == activePromptCacheEntryID,
              runner.continuationPosition == entry.kvPosition else { return }
        deferredSnapshot = nil
        if promptStateStore.memoryLimitBytes == 0
            || runner.inferenceStateBytes() > promptStateStore.memoryLimitBytes {
            _ = promptStateStore.saveStreaming(entry: entry, from: runner)
            return
        }
        guard let snapshot = try? runner.captureInferenceState(
            maximumBytes: promptStateStore.maximumSnapshotBytes) else { return }
        PromptCacheWrites.shared.enter()
        Task.detached(priority: .utility) { [promptStateStore] in
            defer { PromptCacheWrites.shared.leave() }
            _ = await promptStateStore.save(entry: entry, snapshot: snapshot)
        }
    }

    private func usesToolTemplate(
        messages: [GFTokenizer.Message],
        tools: [GFTokenizer.FunctionDefinition]
    ) -> Bool {
        Self.usesToolTemplate(messages: messages, tools: tools)
    }

    private static func usesToolTemplate(
        messages: [GFTokenizer.Message],
        tools: [GFTokenizer.FunctionDefinition]
    ) -> Bool {
        !tools.isEmpty || messages.contains {
            $0.role == .developer || $0.role == .tool || !$0.toolCalls.isEmpty
        }
    }

    /// Prompt tokens of a request as generation would render it — the same
    /// encoding, minus the generation.
    ///
    /// The tokenizer is resolved per request for the same reason `generate`
    /// resolves one: a request that names a different thinking mode or effort is
    /// rendered at that level, and an effort sentence is tens of tokens on a model
    /// that has levels. Counting with the session's tokenizer reported the loaded
    /// level's number for a request that would not be rendered at it.
    public func countPromptTokens(_ request: ValidatedChatRequest) async throws -> Int {
        let text = try Self.promptTokenCount(
            request,
            tokenizer: try await resolvedTokenizer(for: request.reasoning),
            concisePrompt: concisePrompt)
        // Each image's placeholder is one token of `text` and expands to its
        // grid, sized from the image's dimensions without encoding it.
        guard let vision else { return text }
        return request.images.reduce(text) { total, image in
            total + max(0, (vision.tokenCount(for: image) ?? 1) - 1)
        }
    }

    /// The count from a tokenizer alone, which is how the router answers for a
    /// GPU model that is not the one loaded.
    ///
    /// `concisePrompt` is passed in rather than read because it is a property of a
    /// *loaded session*; the router's path has no session, so it counts without
    /// one and is the one case that can differ from what a concise-mode server
    /// would spend.
    static func promptTokenCount(_ request: ValidatedChatRequest,
                                 tokenizer: GFTokenizer,
                                 concisePrompt: String? = nil) throws -> Int {
        // The same two transformations `preparePrompt` applies, in the same order.
        // This used to encode the request verbatim, so the count was inflated for
        // the `<model>-fast` alias and whenever `STOWAWAY_STRIP_CLI_PROMPT` is set,
        // and under-reported in concise mode — the opposite direction in each case,
        // which is why neither showed up as a single discrepancy.
        let filteredMessages: [GFTokenizer.Message]
        let filteredTools: [GFTokenizer.FunctionDefinition]
        if request.stripCLIPrompt || CLIStrip.isEnabled() {
            let filtered = CLIStrip.filter(messages: request.messages,
                                           tools: request.tools)
            filteredMessages = filtered.messages
            filteredTools = filtered.tools
        } else {
            filteredMessages = request.messages
            filteredTools = request.tools
        }
        let messages = concisePrompt.map {
            ConcisePrompt.appendingSystemPrompt($0, to: filteredMessages)
        } ?? filteredMessages
        return try Self.encodePrompt(
            tokenizer: tokenizer, messages: messages, tools: filteredTools,
            usesToolTemplate: usesToolTemplate(messages: filteredMessages,
                                               tools: filteredTools),
            // No session here, so no tower: a MiniCPM image's markers count a
            // few tokens short, inside this estimate's purpose.
            miniCPMImages: false).count
    }

    /// The vocabulary-as-bytes table, built on first use.
    private func structuredOutputTable() -> JSONTokenTable {
        if let jsonTokenTable { return jsonTokenTable }
        let table = JSONTokenTable(tokenizer: tokenizer)
        jsonTokenTable = table
        return table
    }

    /// The tokenizer this request should be rendered with.
    ///
    /// Almost every request takes the session's own, which keeps the render,
    /// the special tokens and the prompt cache exactly as they were. A request
    /// that named a different thinking mode or effort -- a mid-session switch,
    /// including turning thinking off -- gets a tokenizer for that
    /// configuration. The load coordinator caches by
    /// `(folder, thinking, effort)`, so this is a dictionary lookup once a
    /// level has been used, and a real load the first time.
    ///
    /// The returned tokenizer carries the think-block and stop token IDs for
    /// its own mode, so decode and the assistant decoder follow the switch
    /// rather than only the prompt text.
    private func resolvedTokenizer(
        for reasoning: RequestReasoning?
    ) async throws -> GFTokenizer {
        guard let reasoning, !rendersAsLoaded(reasoning) else {
            return tokenizer
        }
        // The session's own template: a request at another reasoning level is
        // rendered with the same override as the loaded one.
        return try await GFTokenizer.load(
            from: tokenizerFolder,
            thinkingMode: reasoning.thinkingMode,
            reasoningEffort: reasoning.effort,
            chatTemplate: tokenizer.chatTemplateOverride)
    }

    private func encodePrompt(
        with renderTokenizer: GFTokenizer,
        messages: [GFTokenizer.Message],
        tools: [GFTokenizer.FunctionDefinition],
        usesToolTemplate: Bool
    ) throws -> [Int32] {
        try Self.encodePrompt(tokenizer: renderTokenizer, messages: messages, tools: tools,
                              usesToolTemplate: usesToolTemplate,
                              miniCPMImages: vision?.isMiniCPM ?? false)
    }

    private static func encodePrompt(
        tokenizer: GFTokenizer,
        messages: [GFTokenizer.Message],
        tools: [GFTokenizer.FunctionDefinition],
        usesToolTemplate: Bool,
        miniCPMImages: Bool
    ) throws -> [Int32] {
        // Under a chat-template override every prompt goes through that
        // template: the manual ChatML renderer mirrors the install's own
        // template, not the override (the Sharp template adds its own system
        // instruction, for one).
        let messages = imagePlaceholders(messages, dialect: tokenizer.dialect, miniCPM: miniCPMImages)
        if usesToolTemplate || tokenizer.chatTemplateOverride != nil {
            return try tokenizer.encodeToolChat(messages: messages, tools: tools)
        }
        // `encodeChat` is the manual ChatML renderer for ChatML and the
        // bundled template for Gemma, which has no manual renderer.
        return try tokenizer.encodeChat(messages)
    }

    /// Optional per-request diagnostics: MTP acceptance, the STOWAWAY_RUNNER_STATS
    /// stage split, and the STOWAWAY_KERNEL_STATS GPU breakdown. All three are
    /// env-gated and read-only, so they stay out of the generation path proper.
    private func emitGenerationDiagnostics(
        activeProducer: any LogitProducer,
        result: RawDecodeResult,
        reasoningBudget: ReasoningBudget?,
        snapshot runnerSnapshot: RunnerCounterSnapshot
    ) {
        if let activeMTP = activeProducer as? StreamingMTPDecoder {
            let stats = activeMTP.statistics
            let decodeRate = result.decodeSeconds > 0
                ? Double(result.newTokens) / result.decodeSeconds : 0
            print(String(format:
                "Stowaway mtp drafted=%d accepted=%d acceptance=%.1f%% "
                    + "target_passes=%d emitted_per_pass=%.3f "
                    + "prefill_s=%.3f decode_s=%.3f decode_tok_s=%.3f "
                    + "memory_required_mib=%.1f memory_budget_mib=%.1f "
                    + "new_tokens=%d thinking_tokens=%d",
                stats.draftedTokens,
                stats.acceptedTokens,
                stats.acceptanceRate * 100,
                stats.targetBackbonePasses,
                stats.emittedTokensPerTargetPass,
                result.prefillSeconds,
                result.decodeSeconds,
                decodeRate,
                Double(activeMTP.memoryPlan.requiredBytes) / 1_048_576,
                Double(activeMTP.memoryPlan.budgetBytes) / 1_048_576,
                result.newTokens,
                result.thinkingTokens))
            if ProcessInfo.processInfo.environment["STOWAWAY_RUNNER_STATS"] != nil,
               stats.targetBackbonePasses > 0 {
                // Per-pass phase attribution for the Track B1 investigation:
                // where a verify pass's wall time actually goes. Milliseconds
                // averaged over the request's target passes.
                let passes = Double(stats.targetBackbonePasses)
                let ms: (UInt64) -> Double = { Double($0) / passes / 1_000_000 }
                print(String(format:
                    "Stowaway mtp-phases per_pass_ms proposal=%.3f checkpoint=%.3f "
                        + "verify=%.3f verify_backbone=%.3f verify_head=%.3f "
                        + "verify_argmax=%.3f commit=%.3f rollback=%.3f passes=%d",
                    ms(stats.proposalNanos),
                    ms(stats.checkpointNanos),
                    ms(stats.verifyNanos),
                    ms(stats.verifyBackboneNanos),
                    ms(stats.verifyHeadNanos),
                    ms(stats.verifyArgmaxNanos),
                    ms(stats.commitNanos),
                    ms(stats.rollbackNanos),
                    stats.targetBackbonePasses))
            }
        } else {
            let decodeRate = result.decodeSeconds > 0
                ? Double(result.newTokens) / result.decodeSeconds : 0
            print(String(format:
                "Stowaway generation prefill_s=%.3f decode_s=%.3f decode_tok_s=%.3f "
                    + "new_tokens=%d thinking_tokens=%d reasoning_budget=%d budget_hit=%d",
                result.prefillSeconds,
                result.decodeSeconds,
                decodeRate,
                result.newTokens,
                result.thinkingTokens,
                reasoningBudget?.tokens ?? -1,
                result.reasoningBudgetHit ? 1 : 0))
        }
        if ProcessInfo.processInfo.environment["STOWAWAY_RUNNER_STATS"] != nil {
            emitRunnerDiagnostics(result: result, snapshot: runnerSnapshot)
        }
        if ProcessInfo.processInfo.environment["STOWAWAY_KERNEL_STATS"] != nil {
            emitKernelDiagnostics(result: result)
        }
        if CausalProfiler.isEnabled, let profiler = CausalProfiler.shared {
            print(profiler.formatSummary(sinceCursor: runnerSnapshot.causalCursor))
            if let path = CausalProfiler.traceOutputPath {
                if let written = try? profiler.dumpBinary(
                    to: path, sinceCursor: runnerSnapshot.causalCursor) {
                    print("Stowaway causal_dump path=\(path) events=\(written)")
                }
            }
        }
    }

    /// What the engine did since `snapshot`, for the request's telemetry record.
    private func engineUsage(since snapshot: RunnerCounterSnapshot) -> EngineUsage {
        func ms(_ now: UInt64, _ before: UInt64) -> Double {
            RequestTimings.ms(Double(now >= before ? now - before : 0) / 1e9)
        }
        let telemetry = runner.telemetry
        return EngineUsage(
            loaded: snapshot.loaded,
            layers: zip(telemetry.layers, snapshot.layers).map { $0.snapshot.subtracting($1) },
            routes: slots == 1 ? runner.routeUsage.layers : nil,
            streaming: runner.expertStreamingStatistics().subtracting(snapshot.expertStreaming),
            prefetchIssued: runner.totalPrefetchIssued &- snapshot.prefetchIssued,
            prefetchUsed: runner.totalPrefetchAdopted &- snapshot.prefetchAdopted,
            stageMilliseconds: [
                "layer_body": ms(runner.totalBodyNanos, snapshot.body),
                "attention_encode": ms(runner.totalCb1Nanos, snapshot.cb1),
                "router_wait": ms(runner.totalWaitNanos, snapshot.wait),
                "router_readback": ms(runner.totalRouterReadbackNanos, snapshot.routerReadback),
                "cache_plan": ms(runner.totalCachePlanNanos, snapshot.cachePlan),
                "ssd_queue": ms(runner.totalIOQueueNanos, snapshot.ioQueue),
                "ssd_load": ms(runner.totalMissIoNanos, snapshot.missIo),
                "experts_encode": ms(runner.totalCb2Nanos, snapshot.cb2),
                "head": ms(runner.totalHeadNanos, snapshot.head),
                "head_fused": ms(runner.totalHeadFusedNanos, snapshot.headFused),
                "step_setup": ms(runner.totalPreambleNanos, snapshot.preamble),
                "embed": ms(runner.totalEmbedNanos, snapshot.embed),
                "ngram_gather": ms(runner.totalGatherNanos, snapshot.gather),
                "sampling": ms(runner.totalLoopSampleNanos, snapshot.loopSample),
                "token_callback": ms(runner.totalLoopProgressNanos, snapshot.loopProgress),
                "loop_other": ms(runner.totalLoopOtherNanos, snapshot.loopOther),
            ],
            // Only this switch times what the GPU left uncovered.
            exposedLoadMilliseconds: ProcessInfo.processInfo.environment["STOWAWAY_RUNNER_STATS"] == nil
                ? nil : ms(runner.totalExposedIoNanos, snapshot.exposedIo),
            kvBytes: telemetry.kvBytes,
            expertCacheBytes: telemetry.expertCacheBytes)
    }

    private func emitRunnerDiagnostics(
        result: RawDecodeResult,
        snapshot: RunnerCounterSnapshot
    ) {
        let tokens = max(1, result.newTokens)
        let ms: (UInt64, UInt64) -> Double = { delta, base in
            Double(delta > base ? delta - base : 0) / Double(tokens) / 1_000_000
        }
        let missIoNanos = runner.totalMissIoNanos - snapshot.missIo
        let exposedIoNanos = runner.totalExposedIoNanos - snapshot.exposedIo
        let hiddenPercent = missIoNanos == 0 ? 100.0
            : 100 * (1 - Double(exposedIoNanos) / Double(missIoNanos))
        let expert = runner.expertStreamingStatistics()
            .subtracting(snapshot.expertStreaming)
        let gpuHits = runner.totalGPUClassifiedHits - snapshot.gpuClassifiedHits
        let gpuMisses = runner.totalGPUClassifiedMisses - snapshot.gpuClassifiedMisses
        let gpuAllHit = runner.totalGPUResidencyAllHitLayers - snapshot.gpuAllHitLayers
        print(String(
            format: "Stowaway runner cb1_ms=%.3f io_ms=%.3f cb2_ms=%.3f "
                + "head_ms=%.3f head_fused_ms=%.3f rdadvise_ms=%.3f "
                + "wait_ms=%.3f body_ms=%.3f rdadvise_calls=%llu rdadvise_mib=%.1f "
                + "expert_hit_rate=%.4f expert_hits=%llu expert_misses=%llu "
                + "expert_evictions=%llu expert_reloads=%llu expert_read_mib=%.1f "
                + "expert_load_p50_ms=%.3f expert_load_p95_ms=%.3f "
                + "expert_load_p99_ms=%.3f io_hidden_pct=%.2f hit_fixup_layers=%llu "
                + "router_readback_ms=%.4f cache_plan_ms=%.4f io_queue_ms=%.4f "
                + "io_completion_to_fixup_ms=%.4f io_host_waits=%llu "
                + "io_host_waits_avoided=%llu gpu_classified_hits=%llu "
                + "gpu_classified_misses=%llu gpu_all_hit_layers=%llu "
                + "prefetch_issued_per_token=%.2f prefetch_adopted_per_token=%.2f "
                + "pre_ms=%.3f pre_release_ms=%.3f pre_pin_ms=%.3f pre_reserve_ms=%.3f "
                + "embed_ms=%.3f gather_ms=%.3f loop_sample_ms=%.3f "
                + "loop_progress_ms=%.3f loop_other_ms=%.3f",
            ms(runner.totalCb1Nanos, snapshot.cb1),
            ms(runner.totalIoNanos, snapshot.io),
            ms(runner.totalCb2Nanos, snapshot.cb2),
            ms(runner.totalHeadNanos, snapshot.head),
            ms(runner.totalHeadFusedNanos, snapshot.headFused),
            ms(runner.totalRDAdviseNanos, snapshot.rdadvise),
            ms(runner.totalWaitNanos, snapshot.wait),
            ms(runner.totalBodyNanos, snapshot.body),
            runner.totalRDAdviseCalls - snapshot.rdadviseCalls,
            Double(runner.totalRDAdviseBytes - snapshot.rdadviseBytes) / 1_048_576,
            expert.hitRate, expert.hits, expert.misses, expert.evictions,
            expert.reloads, Double(expert.bytesRead) / 1_048_576,
            Double(expert.loadLatencyPercentile(0.50)) / 1_000_000,
            Double(expert.loadLatencyPercentile(0.95)) / 1_000_000,
            Double(expert.loadLatencyPercentile(0.99)) / 1_000_000,
            hiddenPercent, runner.totalHitFixupLayers - snapshot.hitFixupLayers,
            ms(runner.totalRouterReadbackNanos, snapshot.routerReadback),
            ms(runner.totalCachePlanNanos, snapshot.cachePlan),
            ms(runner.totalIOQueueNanos, snapshot.ioQueue),
            ms(runner.totalIOCompletionToFixupSubmitNanos, snapshot.ioCompletionToFixup),
            runner.totalExpertIOHostWaits - snapshot.ioHostWaits,
            runner.totalExpertIOHostWaitsAvoided - snapshot.ioHostWaitsAvoided,
            gpuHits, gpuMisses, gpuAllHit,
            Double(runner.totalPrefetchIssued &- snapshot.prefetchIssued) / Double(tokens),
            Double(runner.totalPrefetchAdopted &- snapshot.prefetchAdopted) / Double(tokens),
            ms(runner.totalPreambleNanos, snapshot.preamble),
            ms(runner.totalPreambleReleaseNanos, snapshot.preambleRelease),
            ms(runner.totalPreamblePinNanos, snapshot.preamblePin),
            ms(runner.totalPreambleReserveNanos, snapshot.preambleReserve),
            ms(runner.totalEmbedNanos, snapshot.embed),
            ms(runner.totalGatherNanos, snapshot.gather),
            ms(runner.totalLoopSampleNanos, snapshot.loopSample),
            ms(runner.totalLoopProgressNanos, snapshot.loopProgress),
            ms(runner.totalLoopOtherNanos, snapshot.loopOther)))
        if let ring = runner.prefetchRingSummary { print("Stowaway \(ring)") }
    }

    private func emitKernelDiagnostics(result: RawDecodeResult) {
        let tokens = max(1, result.newTokens)
        let summary = runner.kernelGPUTimingSummary()
        let totalGPU = summary.reduce(0) { $0 + $1.millis }
        for entry in summary {
            print(String(
                format: "Stowaway kernel role=%@ gpu_ms=%.3f per_token_ms=%.3f count=%d",
                entry.role, entry.millis, entry.millis / Double(tokens), entry.count))
        }
        // Role sums overlap by design. Merged busy/span is the actual queue
        // occupancy and distinguishes useful concurrency from idle gaps.
        let occupancy = runner.kernelGPUOccupancy()
        print(String(format: "Stowaway kernel total_gpu_ms=%.3f gpu_share_of_decode=%.1f%%",
            totalGPU,
            result.decodeSeconds > 0
                ? totalGPU / (result.decodeSeconds * 1000) * 100 : 0))
        for gap in runner.kernelGPUGaps().prefix(8) {
            print(String(
                format: "Stowaway gap %@ total_ms=%.1f per_token_ms=%.3f count=%d",
                gap.transition, gap.millis, gap.millis / Double(tokens), gap.count))
        }
        print(String(format: "Stowaway kernel busy_ms=%.3f span_ms=%.3f "
            + "occupancy=%.1f%% busy_share_of_decode=%.1f%% busy_per_token_ms=%.3f",
            occupancy.busyMillis, occupancy.spanMillis,
            occupancy.spanMillis > 0
                ? occupancy.busyMillis / occupancy.spanMillis * 100 : 0,
            result.decodeSeconds > 0
                ? occupancy.busyMillis / (result.decodeSeconds * 1000) * 100 : 0,
            occupancy.busyMillis / Double(tokens)))
    }
}
