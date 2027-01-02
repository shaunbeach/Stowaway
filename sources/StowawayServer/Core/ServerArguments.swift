import Foundation
import Stowaway

public struct ServerArguments: Equatable, Sendable {
    public let model: String
    public let mtpModel: String?
    public let mtpMemoryMiB: Int
    public let port: Int
    /// Explicit --model-id value; nil derives the API ID from the installed
    /// manifest (for example qwen3.6-35b-a3b or ornith-1.5-35b-a3b).
    public let modelIDOverride: String?
    /// --chat-template: a Jinja chat template rendered instead of the install's
    /// own `chat_template.jinja`. The install is not modified, so its manifest
    /// and receipt stay valid. Tiel is Ornith's weights with the Sharp template:
    /// the Ornith install plus the template file is Tiel.
    public let chatTemplatePath: String?
    /// --mmproj: a Qwen3-VL merger vision tower (the mmproj GGUF llama.cpp and
    /// the model publishers ship). With it the server takes images; without
    /// it, image parts are refused.
    public let mmprojPath: String?
    /// Where a session's vision tower comes from: the `--mmproj` file, else
    /// discovery in `~/.stowaway/mmproj` (`STOWAWAY_MMPROJ_DIR`), else nil --
    /// `--no-mmproj`, or the CPU engine, which takes text only.
    public let visionSource: ServerVisionOptions.Source?
    /// --image-max-tokens: most prompt tokens one image may take.
    public let imageMaxTokens: Int
    /// --image-min-tokens: fewest prompt tokens one image is given.
    public let imageMinTokens: Int
    /// Whether --image-max-tokens was given. A Gemma 4 tower keeps its own
    /// default budget (280 tokens) unless the operator names one.
    public let imageMaxTokensWasSet: Bool
    public let maxContext: Int
    public let queueLimit: Int
    /// Generations that may run at once through the batched engine. One is the
    /// historical single-generation server and the default; the excess still
    /// queues. Above one, each sequence holds its own KV cache and scratch, and
    /// the prompt cache is switched off (it is session-wide, so a prefix could
    /// otherwise be restored into the wrong sequence).
    public let maxConcurrentSequences: Int

    /// The width a session's runner and scratch may actually be built with.
    /// MTP is single-sequence, so it pins the width to one; every plan factory
    /// reads this rather than re-deriving it, so the single-model path and the
    /// catalog loader cannot disagree.
    public var sessionSlots: Int {
        mtpModel == nil ? maxConcurrentSequences : 1
    }
    public let promptCacheMode: ServerPromptCacheMode
    public let promptCacheMaximumEntries: Int
    public let promptCacheMemoryMiB: Int
    public let promptCacheDiskDirectory: String?
    public let promptCacheDiskMiB: Int
    public let prefillChunkTokens: Int?
    public let kvCachePrecisionPair: KVCachePrecisionPair
    /// Symmetric shorthand (equal to `kvCacheKeyPrecision`).
    public var kvCachePrecision: KVCachePrecision { kvCachePrecisionPair.key }
    public var kvCacheKeyPrecision: KVCachePrecision { kvCachePrecisionPair.key }
    public var kvCacheValuePrecision: KVCachePrecision { kvCachePrecisionPair.value }
    public let gdnSnapshotPrecision: GDNSnapshotPrecision
    public let ropeScalingMode: RuntimeRoPEScalingMode
    public let thinkingMode: ModelThinkingMode
    /// Reasoning-effort override for effort-aware model families; nil keeps
    /// the template default. Family support is validated at startup against
    /// the installed manifest.
    public let reasoningEffort: ModelReasoningEffort?
    /// Serve on the CPU instead of the GPU, from an affine snapshot rather
    /// than an install.
    ///
    /// For models small enough that a GPU is not the point: a 2B reads about
    /// 1.9 GB per token, which the CPU does at twenty tokens a second on
    /// four performance cores. It leaves the GPU entirely free, which is why
    /// the same engine can run a side model beside a 35B.
    public let cpu: Bool
    /// Keep the whole snapshot faulted into memory rather than leaving
    /// residency to the page cache. On by default with `--cpu`, because a
    /// model that gets evicted between requests pays to fault itself back in.
    public let cpuResident: Bool
    public let expertCacheSlots: Int?
    /// Bytes the routed-expert cache may use. Slots are derived from it and the
    /// model's own expert stride, so this is the knob and the slot count is the
    /// outcome. `--expert-cache-slots` still wins if both are given.
    public let expertCacheBudgetBytes: Int?
    /// With `--ram-budget`: the conversation length its target holds K/V for,
    /// when `--max-context` was given (the session otherwise plans for
    /// `RuntimeConfiguration.ramCoveredContextTokens`).
    public var ramCoveredContext: Int? = nil
    /// `--reasoning-budget` / `--reasoning-budget-message`: the thinking cap a
    /// request gets when it names none (llama.cpp's flags). Nil is no limit.
    public var reasoningBudget: ReasoningBudget? = nil
    /// The prompt cache's RAM size came from the `--ram` default, so a small
    /// target may shrink it; a size the user named is kept.
    public var promptCacheRAMIsAdjustable = false
    /// Defer the model load to the first inference request.
    public let lazyLoad: Bool
    /// Release the weights after this many idle seconds; 0 disables unloading.
    public let idleUnloadSeconds: Int
    /// Serve every model under this directory, one resident at a time, with
    /// `model` naming the one loaded first. Nil keeps the single-model server
    /// exactly as it was, which the benchmark harness depends on.
    public let modelsDirectory: String?
    /// Print the catalog of `modelsDirectory` as JSON and exit.
    public let catalogOnly: Bool
    /// Serve a simulated `/v1/telemetry` without loading a model.
    public var mockTelemetry = false
    /// Where telemetry records go; nil writes none.
    public var telemetryRecordsDirectory: String?
    public var telemetryRecordsLimitMiB = RecordStore.defaultTotalLimit / 1_048_576
    public let tempo: Bool
    public let tempoMinRank: Int?
    public let tempoBudget: Float?
    public var tempoRollback: Bool = false
    public var tempoRollbackP: Float? = nil
    /// `--slot-layout`: built-in layout name, saved layout under
    /// `~/.stowaway/slot-layouts/<name>.json`, or explicit `.json` file path.
    public var slotLayout: String? = nil
    /// The explicit `--reasoning` level; nil when the older flags were used.
    public let reasoningLevel: ReasoningLevel?

    /// The server-wide level, however it was spelled: `--reasoning` wins,
    /// otherwise `--thinking` and `--reasoning-effort` say the same thing.
    public var requestedReasoningLevel: ReasoningLevel {
        if let reasoningLevel { return reasoningLevel }
        guard thinkingMode.isEnabled else { return .off }
        return reasoningEffort.flatMap { ReasoningLevel(rawValue: $0.rawValue) } ?? .on
    }

    /// Unloading implies deferring the first load — loading at boot only to
    /// drop it moments later is incoherent. Derived rather than folded into
    /// `lazyLoad` so the struct stays a faithful record of what was typed.
    public var managesResidency: Bool { lazyLoad || idleUnloadSeconds > 0 }

    /// Idle unloading discards the in-memory prefix cache with the session.
    /// With a disk cache configured the entries rehydrate on reload; without
    /// one, every unload costs a full cold prefill on the next request.
    public var unloadDiscardsWarmCache: Bool {
        idleUnloadSeconds > 0
            && promptCacheMode != .off
            && promptCacheDiskDirectory == nil
    }

    /// The accepted slot counts, spelled from the validator that enforces them.
    ///
    /// The help text used to list them by hand and had already drifted: it
    /// stopped at 128 while `RuntimeConfiguration.allowedExpertCacheSlots`
    /// accepts 40, 48, 112, 160, 192 and 256 as well. Spelled from the source
    /// of truth so it cannot drift again.
    static var expertCacheSlotsHelp: String {
        let range = RuntimeConfiguration.allowedExpertCacheSlotsRange
        return "\(range.lowerBound)...\(range.upperBound)"
    }

    public static let usage = """
    usage: StowawayServer --model <completed .gturbo directory> [options]
           StowawayServer --models-dir <dir> --model <id or dir> [options]
           StowawayServer --catalog --models-dir <dir>

      --model <dir>          Required model directory. With --models-dir, the
                             model loaded first: a catalog id or a directory.
      --models-dir <dir>     Serve every model under dir -- GPU installs and
                             CPU snapshots alike -- keeping one resident. A
                             request naming another catalog model waits for
                             in-flight generations, unloads the resident model
                             and loads the named one. /v1/models lists them.
      --catalog              With --models-dir: print the catalog as JSON and
                             exit without loading anything.
      --reasoning <level>    Server-wide reasoning level: off, on, minimal, low,
                             medium, high, xhigh or max, applied to whichever
                             model is loaded. A model without that level gets
                             the closest it has: an effort on an on/off model
                             is on, on for an effort model is its template's
                             default effort (extra high for Qwen3.8), off is
                             always off. Replaces --thinking and
                             --reasoning-effort, which keep working.
      --mtp-model <dir>      Optional native Qwen/Ornith MTP sidecar directory.
      --mtp-memory-mib <MiB> Strict incremental MTP budget, 256...512
                             (default 384).
      --port <1...65535>     Loopback port (default 8080).
      --model-id <id>        API model identifier (default derived from the
                             installed model manifest).
      --chat-template <file> Jinja chat template to render prompts with,
                             instead of the install's own. The install is not
                             changed. Pair it with --model-id, since the same
                             weights under another template are another model.
                             Not with --models-dir or --cpu.
      --mmproj <file>        Vision projector (mmproj GGUF, F32/F16/BF16) for
                             the installed model: the server then accepts
                             images (image_url / input_image / image blocks,
                             inline base64). Qwen 3.5/3.6-family installs.
                             Not with --models-dir or --cpu. Without it, each
                             model looks for ~/.stowaway/mmproj/<model-id>.gguf
                             (with or without its -4bit/-8bit suffix;
                             STOWAWAY_MMPROJ_DIR moves the folder) and takes
                             images when one is there.
      --no-mmproj            Text only: skip that lookup.
      --image-max-tokens <n> Most prompt tokens one image may take, 64...16384
                             (default 1024, about one megapixel); larger
                             images are scaled down. Gemma 4 takes 70...1120
                             (default 280) and scales every image to it.
                             Inkling 2 defaults to 1296 (1920x1080) and
                             never scales an image up.
      --image-min-tokens <n> Fewest prompt tokens one image is given, 64...16384
                             (default 1024); smaller images are scaled up,
                             because the vision tower misreads fine detail
                             such as text below about 1024. Capped at
                             --image-max-tokens.
      --max-context <tokens> Native: 4096...262144 (default 262144).
                             With YaRN: 524288 or 1048576 (default 1048576).
      --rope-scaling <mode>  Context scaling: none or yarn (default none).
      --queue-limit <count>  Maximum queued requests (default 4).
      --max-concurrent-sequences <count>
                             Generations served at once: a power of two from 1
                             to 256 (default 1). Requests beyond this plus
                             --queue-limit are shed with 429. Above 1 each
                             sequence holds its own KV cache (so memory use
                             rises) and answers take longer, because one GPU is
                             shared; the prompt cache is off above 1. The width
                             actually built is clamped to what memory allows,
                             and the log says so when it is.
      --prompt-cache-mode <off|single-prefix|multi-prefix>
                             Prompt KV reuse mode (default multi-prefix).
      --prompt-cache-entries <count>
                             Maximum retained prefixes, 1...64 (default 4).
      --prompt-cache-memory-mib <MiB>
                             RAM snapshot budget, 0...4096 (default 1024).
      --prompt-cache-disk <dir|off>
                             SSD directory that snapshots spill to when they
                             leave RAM (default ~/.stowaway/prompt-cache);
                             off keeps the cache in RAM only.
      --prompt-cache-disk-mib <MiB>
                             SSD snapshot budget, 0...65536 (default 8192).
      --prefill-chunk <tokens>
                             Prefill chunk size: 32, 64, 128, 256, 512,
                             1024, 2048, or 4096 (default 4096 for supported
                             35B-A3B text models).
      --kv-bits <4|8|16>     KV-cache storage precision for both K and V
                             (default 8).
      --kv-k-bits <4|8|16>   Override K-cache precision (supported pairs:
                             K16/V16, K16/V8, K8/V8, K4/V4, K8/V4).
      --kv-v-bits <4|8|16>   Override V-cache precision (e.g. --kv-k-bits 8
                             --kv-v-bits 4).
      --gdn-snapshot-bits <32|8>
                             GDN recurrent-state precision inside prompt-cache
                             snapshots only (default 32; 8 stores Q8_0 blocks
                             and unpacks to FP32 on restore; live state stays
                             FP32).
      --thinking <off|on>    Ornith/Qwen reasoning mode (default off, or
                             STOWAWAY_THINKING_MODE). The model does not expose
                             low/medium/high effort levels.
      --reasoning-effort <minimal|low|medium|high|xhigh>
                             Reasoning-effort level (default unset, or
                             STOWAWAY_REASONING_EFFORT). Requires --thinking on
                             and a model family whose chat template defines
                             that level (Qwen3.8-Flash-Next: low, medium,
                             xhigh; Inkling 2: minimal to xhigh); Ornith 1.5
                             and Qwen 3.6 reject it.
      --reasoning-budget <tokens>
                             Thinking-token cap per request: -1 no limit
                             (default), 0 end thinking at once, N a budget.
                             When it runs out the end-of-thinking tag is
                             forced and the model goes on to answer. A request
                             overrides it with reasoning_budget_tokens (or
                             thinking_budget_tokens), as in llama.cpp.
      --reasoning-budget-message <text>
                             Text forced on its own line before the
                             end-of-thinking tag when the budget runs out
                             (default none; not used with a budget of 0); a
                             request overrides it with reasoning_budget_message.
      --expert-cache-slots <count>
                             Routed-expert cache slots per layer:
                             \(ServerArguments.expertCacheSlotsHelp).
                             The default is derived from the model
                             profile's tuned budget, not fixed.
                             Environment override:
                             STOWAWAY_EXPERT_CACHE_SLOTS.
      --ram-budget <size>    Resident-memory target for the whole server, e.g.
                             2.5G, 4G, 8G. The routed-expert cache gets what
                             is left after the resident weights, the runtime,
                             the K/V of a conversation as long as
                             --max-context (32768 tokens when it is not given)
                             and the prompt cache's RAM tier (512 MiB under a
                             target unless --prompt-cache-memory-mib says
                             otherwise), and the slot count is the largest
                             supported rung that fits, so the process stays
                             under the number given; a longer conversation
                             grows past it, and the server says so. A small
                             target first gives up the prompt cache's RAM tier
                             (snapshots still go to disk), then plans K/V for a
                             shorter conversation (down to 8192 tokens), unless
                             you named those sizes, and the prefill chunk steps
                             down to 1024 before the planned context shrinks.
                             Each model has a floor -- its weights, runtime and
                             prefill scratch plus the smallest cache that holds
                             one token's experts: about 1.9G for LFM2.5 8B,
                             2.6G for Ornith without its vision encoder, 6.2G
                             for Qwen3.8 -- and a target below it is refused
                             with that number.
                             With no flag the install's profile names the *cache*
                             budget instead -- the measured optimum, which is not
                             a process target. --expert-cache-slots overrides
                             both. Expert reads bypass the page cache and have
                             no fallback, so a smaller cache is markedly slower.
      --lazy-load            Bind the port immediately and defer the model load
                             to the first inference request (default off).
      --idle-unload-seconds <n>
                             Release the model weights after n seconds with no
                             requests, 0...86400 (default 0, disabled); the
                             server keeps running and the next request reloads
                             transparently, in single- and multi-model mode.
                             Implies --lazy-load. The prompt cache's RAM
                             snapshots are written to --prompt-cache-disk on
                             unload, so conversations resume after a reload.
      --cpu                  Serve on the CPU from an affine snapshot instead
                             of the GPU from an install. --model then points at
                             a snapshot directory. For models small enough that
                             a GPU is not the point: a 2B runs at about twenty
                             tokens a second on the performance cores and
                             leaves the GPU entirely free.
      --no-cpu-resident      With --cpu, leave residency to the page cache
                             instead of faulting the snapshot in at startup.
                             Only worth it on a machine too small to hold the
                             model, where the alternative is swapping.
      --telemetry-records <dir|off>
                             Where a record of each run and request is kept, as
                             JSON lines: speeds, sizes, counts and settings,
                             never a prompt or a reply. Default
                             ~/.stowaway/telemetry; STOWAWAY_TELEMETRY_RECORDS
                             sets the same.
      --telemetry-records-mib <MiB>
                             Size cap, 8...65536 (default 256); the oldest
                             records are deleted first.
      --mock-telemetry       Load no model: GET /v1/telemetry streams a
                             simulated 40-layer run, for building a dashboard.
                             Needs no --model; generation requests get an error.
      --help                 Show this help.
    """

    /// 1 GiB of RAM holds one ~80k-token conversation (a snapshot is ~64 MB
    /// plus ~11 KB a token). Anything that does not fit, or is pushed out,
    /// spills to `defaultPromptCacheDiskDirectory` instead of being dropped
    /// and re-read from scratch; `--prompt-cache-disk off` keeps it RAM-only.
    public static let defaultPromptCacheMemoryMiB = 1_024
    public static let defaultTelemetryRecordsDirectory = NSHomeDirectory() + "/.stowaway/telemetry"
    /// The prompt cache's RAM tier under `--ram-budget` when no size is
    /// given: the target counts it, and snapshots that do not fit go to the
    /// SSD tier instead, so half the usual tier leaves more for the experts.
    public static let ramTargetPromptCacheMemoryMiB = 512

    /// Where prompt-cache snapshots spill when they leave RAM. Beside the
    /// models, binaries and mmproj files the install already keeps there.
    public static let defaultPromptCacheDiskDirectory =
        NSHomeDirectory() + "/.stowaway/prompt-cache"

    /// lint:allow-long a flag table: one `case` per option plus its
    /// validation. Splitting it into per-group parsers would hide the
    /// exhaustive switch that makes an unhandled flag a compile-visible gap.
    public static func parse(
        _ input: [String],
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws -> ServerArguments {
        var model: String?
        var mtpModel: String?
        var mtpMemoryMiB = StreamingMTPMemoryPlan.defaultBudgetMiB
        var port = 8080
        var modelIDOverride: String?
        var chatTemplatePath: String?
        var mmprojPath: String?
        var noMmproj = false
        var imageMaxTokens = ServerVisionOptions.defaultMaxImageTokens
        var imageMaxTokensWasSet = false
        var imageMinTokens = ServerVisionOptions.defaultMinImageTokens
        var maxContext = 262_144
        var maxContextWasSet = false
        var queueLimit = 4
        // One generation at a time unless the operator asks for more: the
        // batched path holds one KV cache and scratch buffer per sequence, so
        // the memory bill and the per-answer slowdown are opt-in, not a
        // surprise on a default launch.
        var maxConcurrentSequences = 1
        var promptCacheMode: ServerPromptCacheMode = .multiPrefix
        var promptCacheMaximumEntries = 4
        var promptCacheMemoryMiB = Self.defaultPromptCacheMemoryMiB
        var promptCacheMemoryWasSet = false
        var promptCacheDiskDirectory: String? = Self.defaultPromptCacheDiskDirectory
        var promptCacheDiskMiB = 8_192
        var prefillChunkTokens: Int?
        var sharedKVPrecision: KVCachePrecision?
        var keyKVPrecision: KVCachePrecision?
        var valueKVPrecision: KVCachePrecision?
        var gdnSnapshotPrecision: GDNSnapshotPrecision = .fp32
        var ropeScalingMode: RuntimeRoPEScalingMode = .none
        var thinkingMode = ModelThinkingMode.resolved(environment: environment)
        var reasoningEffort = ModelReasoningEffort.resolved(environment: environment)
        var expertCacheSlots: Int?
        var cpu = false
        var cpuResident = true
        var expertCacheBudgetBytes: Int?
        var lazyLoad = false
        var idleUnloadSeconds = 0
        var modelsDirectory: String?
        var catalogOnly = false
        var mockTelemetry = false
        var telemetryRecords = environment["STOWAWAY_TELEMETRY_RECORDS"].flatMap { $0.isEmpty ? nil : $0 }
            ?? defaultTelemetryRecordsDirectory
        var telemetryRecordsLimitMiB = RecordStore.defaultTotalLimit / 1_048_576
        var tempo = false
        var tempoMinRank: Int?
        var tempoBudget: Float?
        var tempoRollback = false
        var tempoRollbackP: Float?
        var slotLayout: String?
        var reasoningBudgetTokens = -1
        var reasoningBudgetMessage: String?
        var reasoningLevel: ReasoningLevel?
        // Tracked apart from the values, which the environment can also set:
        // only flags typed next to --reasoning conflict with it.
        var thinkingWasSet = false
        var effortWasSet = false
        var index = 0
        while index < input.count {
            let flag = input[index]
            if flag == "--help" || flag == "-h" { throw ServerArgumentError.help }
            if flag == "--catalog" {
                catalogOnly = true
                index += 1
                continue
            }
            if flag == "--mock-telemetry" {
                mockTelemetry = true
                index += 1
                continue
            }
            if flag == "--tempo" {
                tempo = true
                index += 1
                continue
            }
            if flag == "--tempo-rollback" {
                tempo = true
                tempoRollback = true
                index += 1
                continue
            }
            // Valueless flags are consumed before the "requires a value" guard
            // below; otherwise `--lazy-load --port 9999` would swallow --port
            // as this flag's value and then reject it as unknown.
            if flag == "--lazy-load" {
                lazyLoad = true
                index += 1
                continue
            }
            if flag == "--cpu" {
                cpu = true
                index += 1
                continue
            }
            if flag == "--no-mmproj" {
                noMmproj = true
                index += 1
                continue
            }
            if flag == "--no-cpu-resident" {
                cpuResident = false
                index += 1
                continue
            }
            guard index + 1 < input.count else {
                throw ServerArgumentError.invalid("\(flag) requires a value")
            }
            let value = input[index + 1]
            index += 2
            switch flag {
            case "--model":
                model = value
            case "--mtp-model":
                guard !value.isEmpty else {
                    throw ServerArgumentError.invalid("--mtp-model must not be empty")
                }
                mtpModel = value
            case "--mtp-memory-mib":
                guard let parsed = Int(value),
                      StreamingMTPMemoryPlan.allowedBudgetMiB.contains(parsed) else {
                    throw ServerArgumentError.invalid(
                        "--mtp-memory-mib must be between 256 and 512")
                }
                mtpMemoryMiB = parsed
            case "--port":
                guard let parsed = Int(value), (1...65_535).contains(parsed) else {
                    throw ServerArgumentError.invalid("--port must be between 1 and 65535")
                }
                port = parsed
            case "--model-id":
                guard !value.isEmpty else {
                    throw ServerArgumentError.invalid("--model-id must not be empty")
                }
                modelIDOverride = value
            case "--chat-template":
                guard !value.isEmpty else {
                    throw ServerArgumentError.invalid("--chat-template must name a file")
                }
                chatTemplatePath = value
            case "--mmproj":
                guard !value.isEmpty else {
                    throw ServerArgumentError.invalid("--mmproj must name a file")
                }
                mmprojPath = value
            case "--image-max-tokens":
                guard let parsed = Int(value), (64...16_384).contains(parsed) else {
                    throw ServerArgumentError.invalid("--image-max-tokens must be 64...16384")
                }
                imageMaxTokens = parsed
                imageMaxTokensWasSet = true
            case "--image-min-tokens":
                guard let parsed = Int(value), (64...16_384).contains(parsed) else {
                    throw ServerArgumentError.invalid("--image-min-tokens must be 64...16384")
                }
                imageMinTokens = parsed
            case "--max-context":
                guard let parsed = Int(value),
                      (1...RuntimeConfiguration.maximumContextTokens).contains(parsed) else {
                    throw ServerArgumentError.invalid("--max-context is not supported")
                }
                maxContext = parsed
                maxContextWasSet = true
            case "--rope-scaling":
                guard let parsed = RuntimeRoPEScalingMode(rawValue: value) else {
                    throw ServerArgumentError.invalid("--rope-scaling must be none or yarn")
                }
                ropeScalingMode = parsed
            case "--queue-limit":
                guard let parsed = Int(value), (1...64).contains(parsed) else {
                    throw ServerArgumentError.invalid("--queue-limit must be between 1 and 64")
                }
                queueLimit = parsed
            case "--max-concurrent-sequences":
                // A power of two, up to the engine's slot ceiling. The old bound
                // of 4 was a policy limit, not an engineering one: the batched
                // stores are sized per slot and `BatchedMemoryBudget` clamps the
                // width to what the machine can actually hold at load, logging
                // what it built. So the argument may ask for more than a given
                // Mac will run — that is the operator's call, and the clamp is
                // what keeps it honest.
                guard let parsed = Int(value), parsed >= 1,
                      parsed <= KVCacheManager.maximumSlots,
                      parsed & (parsed - 1) == 0 else {
                    throw ServerArgumentError.invalid(
                        "--max-concurrent-sequences must be a power of two between 1 and "
                            + "\(KVCacheManager.maximumSlots)")
                }
                maxConcurrentSequences = parsed
            case "--prompt-cache-mode":
                guard let parsed = ServerPromptCacheMode(rawValue: value) else {
                    throw ServerArgumentError.invalid(
                        "--prompt-cache-mode must be off, single-prefix, or multi-prefix")
                }
                promptCacheMode = parsed
            case "--prompt-cache-entries":
                guard let parsed = Int(value), (1...64).contains(parsed) else {
                    throw ServerArgumentError.invalid(
                        "--prompt-cache-entries must be between 1 and 64")
                }
                promptCacheMaximumEntries = parsed
            case "--prompt-cache-memory-mib":
                guard let parsed = Int(value), (0...4_096).contains(parsed) else {
                    throw ServerArgumentError.invalid(
                        "--prompt-cache-memory-mib must be between 0 and 4096")
                }
                promptCacheMemoryMiB = parsed
                promptCacheMemoryWasSet = true
            case "--prompt-cache-disk":
                guard !value.isEmpty else {
                    throw ServerArgumentError.invalid(
                        "--prompt-cache-disk must not be empty")
                }
                promptCacheDiskDirectory = value == "off" ? nil : value
            case "--telemetry-records":
                guard !value.isEmpty else {
                    throw ServerArgumentError.invalid("--telemetry-records must not be empty")
                }
                telemetryRecords = value
            case "--telemetry-records-mib":
                guard let parsed = Int(value), (8...65_536).contains(parsed) else {
                    throw ServerArgumentError.invalid(
                        "--telemetry-records-mib must be between 8 and 65536")
                }
                telemetryRecordsLimitMiB = parsed
            case "--prompt-cache-disk-mib":
                guard let parsed = Int(value), (0...65_536).contains(parsed) else {
                    throw ServerArgumentError.invalid(
                        "--prompt-cache-disk-mib must be between 0 and 65536")
                }
                promptCacheDiskMiB = parsed
            case "--prefill-chunk":
                guard let parsed = Int(value),
                      RuntimeConfiguration.allowedPrefillChunkTokens.contains(parsed) else {
                    throw ServerArgumentError.invalid("--prefill-chunk is not supported")
                }
                prefillChunkTokens = parsed
            case "--kv-bits":
                guard let bits = Int(value),
                      let parsed = KVCachePrecision(rawValue: bits) else {
                    throw ServerArgumentError.invalid("--kv-bits must be 4, 8, or 16")
                }
                sharedKVPrecision = parsed
            case "--kv-k-bits":
                guard let bits = Int(value),
                      let parsed = KVCachePrecision(rawValue: bits) else {
                    throw ServerArgumentError.invalid("--kv-k-bits must be 4, 8, or 16")
                }
                keyKVPrecision = parsed
            case "--kv-v-bits":
                guard let bits = Int(value),
                      let parsed = KVCachePrecision(rawValue: bits) else {
                    throw ServerArgumentError.invalid("--kv-v-bits must be 4, 8, or 16")
                }
                valueKVPrecision = parsed
            case "--gdn-snapshot-bits":
                guard let bits = Int(value),
                      let parsed = GDNSnapshotPrecision(rawValue: bits) else {
                    throw ServerArgumentError.invalid("--gdn-snapshot-bits must be 32 or 8")
                }
                gdnSnapshotPrecision = parsed
            case "--thinking":
                guard let parsed = ModelThinkingMode(rawValue: value) else {
                    throw ServerArgumentError.invalid("--thinking must be off or on")
                }
                thinkingMode = parsed
                thinkingWasSet = true
            case "--reasoning-effort":
                guard let parsed = ModelReasoningEffort(rawValue: value) else {
                    throw ServerArgumentError.invalid(
                        "--reasoning-effort must be minimal, low, medium, high, or xhigh")
                }
                reasoningEffort = parsed
                effortWasSet = true
            case "--reasoning":
                guard let parsed = ReasoningLevel(rawValue: value) else {
                    throw ServerArgumentError.invalid(
                        "--reasoning must be one of "
                        + ReasoningLevel.allCases.map(\.rawValue).joined(separator: ", "))
                }
                reasoningLevel = parsed
            case "--models-dir":
                guard !value.isEmpty else {
                    throw ServerArgumentError.invalid("--models-dir must not be empty")
                }
                modelsDirectory = value
            case "--expert-cache-slots":
                guard let parsed = Int(value),
                      RuntimeConfiguration.allowedExpertCacheSlots.contains(parsed) else {
                    throw ServerArgumentError.invalid(
                        "--expert-cache-slots must be an integer in \(RuntimeConfiguration.allowedExpertCacheSlotsRange)")
                }
                expertCacheSlots = parsed
            case "--ram-budget":
                guard let parsed = RuntimeConfiguration.parseBudgetBytes(value) else {
                    throw ServerArgumentError.invalid(
                        "--ram-budget must be a positive size such as 4G, 512M or a byte count")
                }
                // Each model's own floor is checked at load, where its weights
                // and minimum cache are known; this only refuses what no install
                // can meet.
                guard parsed >= RuntimeConfiguration.minimumProcessTargetBytes else {
                    throw ServerArgumentError.invalid(
                        "--ram-budget must be at least "
                        + "\(RuntimeConfiguration.minimumProcessTargetBytes >> 30)G: a "
                        + "streaming install holds its weights plus a minimum expert cache "
                        + "beside them, about 1.9G for the smallest model")
                }
                expertCacheBudgetBytes = parsed
            case "--idle-unload-seconds":
                guard let parsed = Int(value), (0...86_400).contains(parsed) else {
                    throw ServerArgumentError.invalid(
                        "--idle-unload-seconds must be between 0 and 86400")
                }
                idleUnloadSeconds = parsed
            case "--tempo-min-rank":
                guard let parsed = Int(value), parsed >= 0 else {
                    throw ServerArgumentError.invalid("--tempo-min-rank must be non-negative")
                }
                tempo = true
                tempoMinRank = parsed
            case "--tempo-budget":
                guard let parsed = Float(value), parsed.isFinite, parsed >= 0 else {
                    throw ServerArgumentError.invalid("--tempo-budget must be a finite non-negative number")
                }
                tempo = true
                tempoBudget = parsed
            case "--tempo-rollback-p":
                guard let parsed = Float(value), parsed.isFinite, parsed > 0, parsed <= 1 else {
                    throw ServerArgumentError.invalid("--tempo-rollback-p must be a finite number in (0, 1]")
                }
                tempo = true
                tempoRollback = true
                tempoRollbackP = parsed
            case "--slot-layout":
                let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !trimmed.isEmpty else {
                    throw ServerArgumentError.invalid("--slot-layout cannot be empty")
                }
                slotLayout = trimmed
            case "--reasoning-budget":
                guard let parsed = Int(value), parsed >= -1 else {
                    throw ServerArgumentError.invalid(
                        "--reasoning-budget must be -1 (no limit), 0 (end thinking at once) or a token count")
                }
                reasoningBudgetTokens = parsed
            case "--reasoning-budget-message":
                guard value.count <= ReasoningBudget.maximumMessageCharacters else {
                    throw ServerArgumentError.invalid(
                        "--reasoning-budget-message is longer than \(ReasoningBudget.maximumMessageCharacters) characters")
                }
                reasoningBudgetMessage = value
            default:
                throw ServerArgumentError.invalid("unknown flag: \(flag)")
            }
        }
        if catalogOnly, modelsDirectory == nil {
            throw ServerArgumentError.invalid("--catalog requires --models-dir")
        }
        // Listing the catalog and mock telemetry load nothing, so they need no
        // initial model.
        guard let model = model ?? (catalogOnly || mockTelemetry ? "" : nil) else {
            throw ServerArgumentError.invalid("--model is required")
        }
        if reasoningLevel != nil, thinkingWasSet || effortWasSet {
            throw ServerArgumentError.invalid(
                "--reasoning replaces --thinking and --reasoning-effort; pass one or the other")
        }
        if modelsDirectory != nil, !catalogOnly {
            // Each of these configures one model; with a catalog there is no
            // single model for it to mean.
            let conflicts: [(present: Bool, why: String)] = [
                (modelIDOverride != nil, "--model-id: every catalog model keeps its own id"),
                (mmprojPath != nil, "--mmproj: a vision tower belongs to one model"),
                (chatTemplatePath != nil,
                 "--chat-template: every catalog model renders with its own template"),
                (mtpModel != nil, "--mtp-model: a draft head belongs to one model"),
                (cpu, "--cpu: the catalog knows which engine each model uses"),
            ]
            if let conflict = conflicts.first(where: \.present) {
                throw ServerArgumentError.invalid(
                    "--models-dir cannot be combined with \(conflict.why)")
            }
        }
        if noMmproj, mmprojPath != nil {
            throw ServerArgumentError.invalid("--mmproj and --no-mmproj contradict each other")
        }
        if cpu, mmprojPath != nil {
            throw ServerArgumentError.invalid(
                "--mmproj applies to GPU installs; the CPU engine takes text only")
        }
        if cpu, chatTemplatePath != nil {
            throw ServerArgumentError.invalid(
                "--chat-template applies to GPU installs; the CPU engine renders its snapshot's template")
        }
        if ropeScalingMode == .yarn {
            if !maxContextWasSet {
                maxContext = RuntimeConfiguration.defaultYaRNContextTokens
            }
            guard RuntimeConfiguration.supportedYaRNContextTokens.contains(maxContext) else {
                throw ServerArgumentError.invalid(
                    "YaRN --max-context must be 524288 or 1048576")
            }
        } else {
            guard RuntimeConfiguration.supportedContextTokens.contains(maxContext) else {
                throw ServerArgumentError.invalid("--max-context is not supported")
            }
        }
        if ropeScalingMode == .yarn, mtpModel != nil {
            throw ServerArgumentError.invalid(
                "--mtp-model cannot be combined with --rope-scaling yarn")
        }
        if let effort = reasoningEffort, !thinkingMode.isEnabled {
            throw ServerArgumentError.invalid(
                "--reasoning-effort \(effort.rawValue) requires --thinking on; "
                + "the chat template ignores effort while thinking is off")
        }
        let kvCachePrecisionPair: KVCachePrecisionPair
        do {
            kvCachePrecisionPair = try KVCachePrecisionPair(
                key: keyKVPrecision ?? sharedKVPrecision ?? .int8,
                value: valueKVPrecision ?? sharedKVPrecision ?? .int8)
        } catch {
            throw ServerArgumentError.invalid("\(error)")
        }
        if expertCacheBudgetBytes != nil, !promptCacheMemoryWasSet {
            promptCacheMemoryMiB = Self.ramTargetPromptCacheMemoryMiB
        }
        var arguments = ServerArguments(model: model,
                               mtpModel: mtpModel,
                               mtpMemoryMiB: mtpMemoryMiB,
                               port: port,
                               modelIDOverride: modelIDOverride,
                               chatTemplatePath: chatTemplatePath,
                               mmprojPath: mmprojPath,
                               visionSource: cpu || noMmproj ? nil
                                   : mmprojPath.map { .file(URL(fileURLWithPath: $0).standardizedFileURL) }
                                   ?? .discover(ServerVisionOptions.defaultDiscoveryDirectory(
                                       environment: environment)),
                               imageMaxTokens: imageMaxTokens,
                               imageMinTokens: min(imageMinTokens, imageMaxTokens),
                               imageMaxTokensWasSet: imageMaxTokensWasSet,
                               maxContext: maxContext,
                               queueLimit: queueLimit,
                               maxConcurrentSequences: maxConcurrentSequences,
                               promptCacheMode: promptCacheMode,
                               promptCacheMaximumEntries: promptCacheMaximumEntries,
                               promptCacheMemoryMiB: promptCacheMemoryMiB,
                               promptCacheDiskDirectory: promptCacheDiskDirectory,
                               promptCacheDiskMiB: promptCacheDiskMiB,
                               prefillChunkTokens: prefillChunkTokens,
                               kvCachePrecisionPair: kvCachePrecisionPair,
                               gdnSnapshotPrecision: gdnSnapshotPrecision,
                               ropeScalingMode: ropeScalingMode,
                               thinkingMode: thinkingMode,
                               reasoningEffort: reasoningEffort,
                               cpu: cpu,
                cpuResident: cpuResident,
                expertCacheSlots: expertCacheSlots,
                               expertCacheBudgetBytes: expertCacheBudgetBytes,
                               lazyLoad: lazyLoad,
                               idleUnloadSeconds: idleUnloadSeconds,
                               modelsDirectory: modelsDirectory,
                               catalogOnly: catalogOnly,
                               tempo: tempo,
                               tempoMinRank: tempoMinRank,
                               tempoBudget: tempoBudget,
                               reasoningLevel: reasoningLevel)
        arguments.mockTelemetry = mockTelemetry
        arguments.tempoRollback = tempoRollback
        arguments.tempoRollbackP = tempoRollbackP
        arguments.slotLayout = slotLayout
        // "0" as well: it is how the other STOWAWAY_ switches are turned off.
        arguments.telemetryRecordsDirectory = ["off", "0"].contains(telemetryRecords)
            ? nil : NSString(string: telemetryRecords).expandingTildeInPath
        arguments.telemetryRecordsLimitMiB = telemetryRecordsLimitMiB
        if expertCacheBudgetBytes != nil, maxContextWasSet {
            arguments.ramCoveredContext = maxContext
        }
        // The message is kept even without a server budget: a request that
        // sets only reasoning_budget_tokens still gets the server's wording.
        if reasoningBudgetTokens >= 0 || reasoningBudgetMessage != nil {
            arguments.reasoningBudget = ReasoningBudget(tokens: reasoningBudgetTokens,
                                                        message: reasoningBudgetMessage)
        }
        arguments.promptCacheRAMIsAdjustable = expertCacheBudgetBytes != nil
            && !promptCacheMemoryWasSet
        return arguments
    }
}

public enum ServerArgumentError: Error, Equatable, CustomStringConvertible {
    case help
    case invalid(String)

    public var description: String {
        switch self {
        case .help: "help"
        case .invalid(let message): message
        }
    }
}
