import Foundation
import Metal
import Stowaway

private struct MessageJSON: Decodable {
    let role: String
    let content: String?

    enum CodingKeys: String, CodingKey { case role, content }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        role = try container.decode(String.self, forKey: .role)
        if let value = try container.decodeIfPresent(JSONValue.self, forKey: .content) {
            content = Self.text(value)
        } else {
            content = nil
        }
    }

    private static func text(_ value: JSONValue) -> String? {
        switch value {
        case .string(let s):
            return s
        case .null:
            return nil
        case .array(let parts):
            var out = ""
            for part in parts {
                guard case .object(let dict) = part,
                      case .string(let type)? = dict["type"], type == "input_text",
                      case .string(let text)? = dict["text"] else { continue }
                out += text
            }
            return out
        default:
            return nil
        }
    }
}

public struct RunResult: Equatable, Sendable {
    public let exitCode: Int32
    public init(exitCode: Int32) { self.exitCode = exitCode }
}

/// lint:allow-long the CLI driver: parse messages, load the model, run one
/// completion, print the timing footer. It is the top-level script for a
/// one-shot tool, and its steps have no other caller.
public func run(args: Args,
                stdout: FileHandle = .standardOutput,
                stderr: FileHandle = .standardError) async -> RunResult {
    do {
        let modelURL = URL(fileURLWithPath: args.model)
        // Reasoning effort is defined per family; check it against the
        // installed manifest before any heavier work. An unreadable manifest
        // is left for the model load below, which reports it better.
        if args.reasoningEffort != nil,
           let family = try? ManifestReader.peekFamily(directoryURL: modelURL) {
            try family.validateReasoning(thinkingMode: args.thinkingMode,
                                         effort: args.reasoningEffort,
                                         install: modelURL)
        }
        let tokenizer = try await GFTokenizer.load(
            forModelDirectory: modelURL,
            thinkingMode: args.thinkingMode,
            reasoningEffort: args.reasoningEffort)
        // Concise mode injects one system prompt for every quantization; there
        // is no width-dependent variant to select (see `ConcisePrompt`). The
        // manifest read that used to sit here computed a value nothing consumed,
        // and named a single family, so it reported 4 bits for every other one.
        let concisePrompt: String? = args.concise ? ConcisePrompt.standard : nil
        let promptIds: [Int32]
        if let rawPrompt = args.prompt {
            if let concisePrompt {
                let messages = ConcisePrompt.appendingSystemPrompt(
                    concisePrompt,
                    to: [GFTokenizer.Message(role: .user, content: rawPrompt)])
                promptIds = try tokenizer.encodeChat(messages)
            } else {
                promptIds = tokenizer.encode(rawPrompt, addBOS: true)
            }
        } else if let messagesFile = args.messagesFile {
            let data = try Data(contentsOf: URL(fileURLWithPath: messagesFile),
                                options: [.mappedIfSafe])
            let rows = try JSONDecoder().decode([MessageJSON].self, from: data)
            var messages = try rows.map { row -> GFTokenizer.Message in
                guard let role = GFTokenizer.Role(rawValue: row.role) else {
                    throw GFTokenizerError.invalidChatTemplate("unsupported role \(row.role)")
                }
                return GFTokenizer.Message(role: role, content: row.content)
            }
            if let concisePrompt {
                messages = ConcisePrompt.appendingSystemPrompt(concisePrompt, to: messages)
            }
            promptIds = try tokenizer.encodeChat(messages)
        } else {
            return errored(stderr, "one of --prompt or --messages-file is required", 2)
        }
        guard !promptIds.isEmpty else { return errored(stderr, "empty prompt", 2) }
        guard promptIds.count < args.maxContext else {
            return errored(
                stderr,
                "context overflow: prompt \(promptIds.count) reaches maxContext \(args.maxContext)",
                2)
        }
        let effectiveMaxNew = min(args.maxNew, args.maxContext - promptIds.count)
        // A family whose model card specifies its own sampling gets it here,
        // where the manifest has been read. Anything the caller named on the
        // command line wins; this only fills what they left alone.
        let peekedIdentity = try? ManifestReader.peekIdentity(directoryURL: modelURL)
        let profileSampling = peekedIdentity
            .map { ModelProfile.resolve(identity: $0).sampling }
            ?? GenerationDefaults.forFamily(.qwen36)
        // Qwen3.8 publishes two rows and the profile carries only the thinking
        // one, so the mode picks between them here -- the same choice the server
        // makes during validation.
        let familySampling: GenerationDefaults.Sampling
        if let family = peekedIdentity?.family,
           family == .qwen38flash || family == .qwen38flashMTP {
            familySampling = GenerationDefaults.forFamily(
                family, thinking: args.thinkingMode == .on)
        } else {
            familySampling = profileSampling
        }
        let config = GenerationConfig(
            maxNewTokens: effectiveMaxNew,
            temperature: args.temperatureWasSet
                ? args.temperature : familySampling.temperature,
            topK: args.topKWasSet ? args.topK : familySampling.topK,
            topP: args.topPWasSet ? args.topP : familySampling.topP,
            presencePenalty: args.presencePenaltyWasSet
                ? args.presencePenalty : familySampling.presencePenalty,
            minP: familySampling.minP,
            repetitionPenalty: args.repetitionPenalty,
            seed: args.seed,
            stopStrings: args.stops,
            extraStopTokens: [])
        // Select the architecture the manifest declares rather than assuming
        // the Qwen3.5-MoE baseline; otherwise a payload of any other family
        // fails on a dimension mismatch instead of loading.
        let identity = try ManifestReader.peekIdentity(directoryURL: modelURL)
        let family = identity.family
        let expectedArch: ArchConfig
        do {
            // The family's preset, or -- for a family with more than one
            // geometry, like the dense Qwen 3.5 models -- the manifest's own
            // declaration.
            expectedArch = try ArchConfig.resolved(forFamily: family, directoryURL: modelURL)
        } catch {
            return errored(stderr, "\(error)", 2)
        }
        // Without an explicit --expert-cache-slots, take the same tuned budget
        // the server uses, so the two front ends do not disagree about what
        // this machine should run.
        let resolvedSlots: Int
        if let requested = args.expertCacheSlots {
            resolvedSlots = requested
        } else if let manifest = try? ManifestReader.load(directoryURL: modelURL,
                                                          expecting: expectedArch) {
            resolvedSlots = max(
                RuntimeConfiguration.minimumExpertCacheSlots(topK: expectedArch.topKExperts),
                RuntimeConfiguration.expertCacheSlots(
                    expertStrideBytes: manifest.cacheExpertStride,
                    layers: manifest.arch.numLayers,
                    budgetBytes: RuntimeConfiguration.affordableExpertCacheBudget(
                        ModelProfile.resolve(identity: identity).expertCacheBudgetBytes)))
        } else {
            resolvedSlots = 64
        }
        let loadRuntime = try RuntimeConfiguration(
            expertCacheSlots: resolvedSlots,
            rdadvisePolicy: RDAdvicePolicyMode.parse(args.rdadvise),
            forceLogitsHead: !config.isPureGreedy || args.tempoRollback,
            decodeExpertExecution: try RuntimeDecodeExpertExecution.environmentValue(),
            expertIOSynchronization: try RuntimeExpertIOSynchronization.environmentValue(),
            expertIOSubmission: try RuntimeExpertIOSubmission.environmentValue(),
            tempoMode: args.tempo ? true : nil,
            tempoMinRank: args.tempoMinRank,
            tempoBudget: args.tempoBudget,
            tempoRollback: args.tempoRollback ? true : nil,
            tempoRollbackP: args.tempoRollbackP)

        guard MTLCreateSystemDefaultDevice() != nil else {
            return errored(stderr, "no Metal device", 1)
        }
        let minimumSlots = RuntimeConfiguration.minimumExpertCacheSlots(
            topK: expectedArch.topKExperts)
        guard loadRuntime.expertCacheSlots >= minimumSlots else {
            return errored(stderr, "--expert-cache-slots \(loadRuntime.expertCacheSlots) is "
                           + "below this model's smallest cache: it routes each token to "
                           + "\(expectedArch.topKExperts) experts a layer, so it needs at "
                           + "least \(minimumSlots) slots", 2)
        }
        let context = try MetalContext()
        let model = try Model.load(
            directoryURL: modelURL,
            device: context.device,
            expecting: expectedArch,
            streamingMode: .pread(slotCount: loadRuntime.expertCacheSlots),
            expertCachePolicy: loadRuntime.modelExpertCachePolicy,
            integrityPolicy: .resolved(directoryURL: modelURL),
            slotLayoutOverride: args.slotLayout)
        let prefillChunkTokens: Int
        switch args.prefillChunk {
        case .fixed(let tokens):
            prefillChunkTokens = tokens
        case .auto:
            prefillChunkTokens = RuntimeConfiguration.allowedPrefillChunkTokens
                .first(where: { $0 >= promptIds.count })
                ?? PrefillRuntimeConfig.maxChunkTokens
        case nil:
            // The (model, width) row first, so the CLI loads what the server
            // loads; the family switch below is the fallback for rows that
            // leave the chunk to the front end.
            if let tabled = ModelProfile.resolve(identity: identity).prefillChunkTokens {
                prefillChunkTokens = tabled
                break
            }
            switch model.config.family {
            case .qwen36, .qwen35Dense:
                // The ANE sidecar is a fixed 4,096-token program and
                // `eligibleChunk` routes a chunk to it only when the configured
                // chunk is exactly that size, so a family left on the 128
                // default can never reach the ANE at all — which is why the
                // dense Qwen 3.5 installs saw no ANE prefill despite shipping a
                // default-on switch. Measured on the dense 2B: chunk size does
                // not change the GPU path's output (byte-identical greedy text
                // at 128 and at 4,096) and prefill time is flat, so this is a
                // scheduling choice that makes the ANE reachable, not a
                // numerics change.
                prefillChunkTokens = RuntimeConfiguration.qwenLongPrefillChunkTokens
            case .qwen38flash:
                // Measured on a 1,761-token prompt, interleaved A/B/B/A:
                // 129.9 s at the 128 default against 75.2 s at 2,048, with the
                // repeats agreeing to 0.6%. Routed experts are what prefill
                // spends its time on, and a longer chunk is what amortizes
                // them.
                //
                // That reasoning then stopped at 2,048, "because the
                // sparse-attention gate caps this model's context at 2,051
                // anyway, so a larger chunk would only cost scratch". True of
                // attention and wrong about the experts. Prefill's expert cache
                // is inert -- a chunk routes essentially every expert in a
                // layer against 96 slots, so the hit rate is 0.6% and each
                // chunk re-streams what the last one evicted. The cost tracks
                // the chunk *count*, which the attention argument never
                // considered: an 8k prompt is 5 chunks at 2,048 and 3 at 4,096,
                // measured at 167.5 -> 111.0 GiB of expert reads and
                // 506.4 -> 450.5 s of prefill (-11%), identical output.
                prefillChunkTokens = RuntimeConfiguration.qwenLongPrefillChunkTokens
            case .gemma4, .lfm2moe, .flint, .maxwell, .inkling2:
                // Same reason as the server's default: at the 128 fallback a
                // Gemma or LFM2 prompt re-streams every layer's experts per chunk.
                prefillChunkTokens = RuntimeConfiguration.qwenLongPrefillChunkTokens
            default:
                prefillChunkTokens = loadRuntime.prefillChunkTokens
            }
        }
        let runtime = try RuntimeConfiguration(
            expertCacheSlots: loadRuntime.expertCacheSlots,
            expertCachePolicy: loadRuntime.expertCachePolicy,
            rdadvisePolicy: loadRuntime.rdadvisePolicy,
            prefillChunkTokens: prefillChunkTokens,
            prefillAttentionPath: loadRuntime.prefillAttentionPath,
            forceLogitsHead: !config.isPureGreedy || args.tempoRollback,
            decodeExpertExecution: loadRuntime.decodeExpertExecution,
            expertIOSynchronization: loadRuntime.expertIOSynchronization,
            expertIOSubmission: loadRuntime.expertIOSubmission,
            kvCacheKeyPrecision: args.kvCacheKeyPrecision,
            kvCacheValuePrecision: args.kvCacheValuePrecision,
            gdnSnapshotPrecision: args.gdnSnapshotPrecision,
            ropeScalingMode: args.ropeScalingMode,
            yarnContextTokens: args.ropeScalingMode == .yarn
                ? args.maxContext : RuntimeConfiguration.defaultYaRNContextTokens,
            tempoMode: args.tempo ? true : nil,
            tempoMinRank: args.tempoMinRank,
            tempoBudget: args.tempoBudget,
            tempoRollback: args.tempoRollback ? true : nil,
            tempoRollbackP: args.tempoRollbackP)
        let runner = try RealForwardRunner(
            model: model,
            context: context,
            maxContext: args.maxContext,
            runtimeConfiguration: runtime)
        let scratch = try RawCompletionScratch(context: context,
                                               vocab: model.config.unpaddedVocabSize,
                                               logitSoftcap: Float(model.config.finalLogitSoftcap))
        let stats = try await runRawCompletion(
            producer: runner,
            tokenizer: tokenizer,
            promptIds: promptIds,
            config: config,
            context: context,
            scratch: scratch,
            prefillConfig: runtime.prefillConfig) { progress in
                switch progress {
                case .prefill:
                    break
                case .token(_, _, let delta):
                    if !delta.isEmpty { stdout.write(Data(delta.utf8)) }
                case .tail(let tail):
                    stdout.write(Data(tail.utf8))
                }
            }

        if ProcessInfo.processInfo.environment["STOWAWAY_KERNEL_STATS"] != nil {
            // Per-role GPU milliseconds, plus the occupancy that says whether
            // the gaps are the problem or the kernels are. The runner has
            // collected both all along and nothing printed them.
            let summary = runner.kernelGPUTimingSummary()
            let occupancy = runner.kernelGPUOccupancy()
            var lines = "\n[gpu by role over \(stats.newTokens) tokens]\n"
            // STOWAWAY_KERNEL_STATS=all lists every role, not the top 14.
            let roleCount = ProcessInfo.processInfo.environment["STOWAWAY_KERNEL_STATS"] == "all" ? summary.count : 14
            for entry in summary.prefix(roleCount) {
                lines += String(format: "  %-24s %8.1f ms  x%d\n",
                                (entry.role as NSString).utf8String!,
                                entry.millis, entry.count)
            }
            lines += String(format: "  busy %.0f ms of %.0f ms span (%.0f%% occupied)\n",
                            occupancy.busyMillis, occupancy.spanMillis,
                            occupancy.spanMillis > 0
                                ? 100 * occupancy.busyMillis / occupancy.spanMillis : 0)
            // Where the idle sits, by the pair of roles each gap separates
            // (the server prints the same table).
            for gap in runner.kernelGPUGaps().prefix(8) {
                lines += String(format: "  gap %-48s %8.1f ms  x%d\n",
                                (gap.transition as NSString).utf8String!,
                                gap.millis, gap.count)
            }
            stderr.write(Data(lines.utf8))
        }
        if ProcessInfo.processInfo.environment["STOWAWAY_PREFILL_PHASES"] == "1" {
            let ms = { (n: UInt64) in String(format: "%.1f", Double(n) / 1e6) }
            let total = stats.decodeSeconds * 1000
            let accounted = Double(runner.totalCb1Nanos + runner.totalIoNanos
                                   + runner.totalCb2Nanos) / 1e6
            var lines = "\n[phases over \(stats.newTokens) tokens, decode "
            lines += String(format: "%.0f", total) + " ms]\n"
            lines += "  cb1 encode+commit: " + ms(runner.totalCb1Nanos) + " ms\n"
            lines += "  expert io await:   " + ms(runner.totalIoNanos) + " ms\n"
            lines += "  cb2 encode+commit: " + ms(runner.totalCb2Nanos) + " ms\n"
            lines += "  unaccounted (GPU waits): "
            lines += String(format: "%.1f", total - accounted) + " ms\n"
            stderr.write(Data(lines.utf8))
        }
        if let io = runner.decodeExpertIO() {
            let total = io.hits + io.misses
            let rate = total > 0 ? 100.0 * Double(io.hits) / Double(total) : 0
            var line = "\n[decode expert io] hits \(io.hits) misses \(io.misses)"
            line += String(format: " (%.1f%% hit)", rate)
            line += String(format: " %.2f GiB",
                           Double(io.bytes) / 1_073_741_824)
            if stats.newTokens > 0 {
                line += String(format: " = %.1f MiB/token",
                               Double(io.bytes) / 1_048_576 / Double(stats.newTokens))
            }
            stderr.write(Data((line + "\n").utf8))
        }
        if model.config.family == .inkling2 && stats.newTokens > 0 {
            let n = Double(stats.newTokens)
            let ms = { (nanos: UInt64) -> Double in Double(nanos) / (1e6 * n) }
            let totalMsPerToken = (stats.decodeSeconds * 1000.0) / n

            let io = runner.decodeExpertIO()
            let totalLookups = Double(stats.newTokens * 48 * 8)
            let hits = Double(io?.hits ?? 0)
            let misses = Double(io?.misses ?? 0)
            let tempo = Double(runner.totalTempoSubstitutions)
            let bytes = Double(io?.bytes ?? 0)

            var report = "\n[Inkling 2 Profile over \(stats.newTokens) decode tokens]\n"
            report += String(format: "  Average Decode Time:        %8.2f ms/token (%6.2f tok/s)\n", totalMsPerToken, Double(stats.newTokens) / stats.decodeSeconds)
            report += String(format: "  1. Attn+Router (48 layers): %8.2f ms/token (GPU exec: %.2f ms/token)\n", ms(runner.totalInklingAttnWaitNanos), ms(runner.totalInklingAttnGPUNanos))
            report += String(format: "  2. MoE Expert SSD I/O:      %8.2f ms/token (%.2f MiB/token)\n", ms(runner.totalIoNanos), bytes / (1048576.0 * n))
            report += String(format: "     - Cache Lookups:         %8.1f / token (out of 384)\n", totalLookups / n)
            // A stand-in is resident, so the streamer counts it as a hit:
            // the exact hits are what is left.
            let exact = max(0, hits - tempo)
            report += String(format: "     - RAM Cache Hits:        %8.1f / token (%5.1f%%, stand-ins included)\n", hits / n, totalLookups > 0 ? (hits / totalLookups) * 100.0 : 0)
            report += String(format: "       - Exact (router's own): %7.1f / token (%5.1f%%)\n", exact / n, totalLookups > 0 ? (exact / totalLookups) * 100.0 : 0)
            report += String(format: "       - Tempo Stand-ins:    %7.1f / token (%5.1f%%)\n", tempo / n, totalLookups > 0 ? (tempo / totalLookups) * 100.0 : 0)
            report += String(format: "     - SSD Misses:            %8.1f / token (%5.1f%%)\n", misses / n, totalLookups > 0 ? (misses / totalLookups) * 100.0 : 0)
            report += String(format: "     - Prefetches Issued:     %8.1f / token\n", Double(runner.totalPrefetchIssued) / n)
            report += String(format: "     - Prefetches Adopted:    %8.1f / token\n", Double(runner.totalPrefetchAdopted) / n)
            report += String(format: "     - Prefetch Matched(Done):%8.1f / token\n", Double(runner.totalPrefetchMatchedCompleted) / n)
            report += String(format: "     - Prefetch Matched(Busy):%8.1f / token (skipped: %.1f)\n",
                             Double(runner.totalPrefetchMatchedInFlight) / n,
                             Double(runner.totalPrefetchMatchedInFlightSkipped) / n)
            report += String(format: "     - Prefetch Mismatched:   %8.1f / token\n", Double(runner.totalPrefetchMatchedWrong) / n)
            report += String(format: "  3. MoE GPU GEMV Compute:    %8.2f ms/token\n", ms(runner.totalInklingMoEGPUNanos))
            report += String(format: "  4. LM Head + Sampling:      %8.2f ms/token (Head: %.2f ms, Sample: %.2f ms)\n",
                             ms(runner.totalInklingHeadWaitNanos) + ms(runner.totalLoopSampleNanos),
                             ms(runner.totalInklingHeadWaitNanos), ms(runner.totalLoopSampleNanos))
            stderr.write(Data(report.utf8))
        }
        if !args.quiet {
            let tokensPerSecond = stats.decodeSeconds > 0
                ? Double(stats.newTokens) / stats.decodeSeconds
                : 0
            let footer = "\n[stop=\(String(describing: stats.reason)) prefill=\(stats.prefillTokens)tok/\(String(format: "%.2f", stats.prefillSeconds))s new=\(stats.newTokens)tok decode=\(String(format: "%.2f", stats.decodeSeconds))s tok/s=\(String(format: "%.3f", tokensPerSecond))]\n"
            stderr.write(Data(footer.utf8))
        }
        if runner.isTempoRollbackActive {
            let candidates = runner.totalTempoRollbackCandidates
            let rollbacks = runner.totalTempoRollbacks
            let pct = stats.newTokens > 0
                ? 100.0 * Double(rollbacks) / Double(stats.newTokens) : 0
            stderr.write(Data(String(
                format: "[tempo-rollback] rollbacks=%llu candidates=%llu (%.1f%% of %d tok) stand-ins=%llu\n",
                rollbacks, candidates, pct, stats.newTokens, runner.totalTempoSubstitutions).utf8))
        }
        if let shadow = runner.dflashShadowSummary() { stderr.write(Data((shadow + "\n").utf8)) }
        if let pass = runner.dflashPassSummary() { stderr.write(Data((pass + "\n").utf8)) }
        return RunResult(exitCode: 0)
    } catch is CancellationError {
        stdout.write(Data("\n".utf8))
        return RunResult(exitCode: 130)
    } catch {
        return errored(stderr, "\(error)", 1)
    }
}

private func errored(_ stderr: FileHandle, _ message: String, _ code: Int32) -> RunResult {
    stderr.write(Data("error: \(message)\n".utf8))
    return RunResult(exitCode: code)
}
