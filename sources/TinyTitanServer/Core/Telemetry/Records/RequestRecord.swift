import Foundation
import TinyTitan

/// One finished, failed or cancelled request as a telemetry record: sizes,
/// times and counts, never a word of the prompt or the reply. Bytes and
/// milliseconds throughout, and null for what was not measured. The fields are
/// described in docs/reference/telemetry-records.md.
struct RequestOutcome {
    enum Ending {
        case completed(ServerCompletion, RequestTimings)
        case failed(phase: String, status: UInt, code: String)
        case cancelled(phase: String)
    }

    var id: String
    var endpoint: String
    var model: String
    var streaming: Bool
    var arrivedAt: ContinuousClock.Instant?
    var workspace: String? = nil
    var client: String? = nil
    var ending: Ending
}

enum RequestRecord {
    static func fields(_ outcome: RequestOutcome, progress: GenerationProgress?,
                       thermal: ThermalHistory = .shared,
                       finishedAt now: ContinuousClock.Instant = .now,
                       date: Date = Date()) -> [String: Any] {
        let observed = progress?.observations
        let arrived = outcome.arrivedAt ?? progress?.startedAt
        let seconds = arrived.map { RequestTimings.seconds($0.duration(to: now)) }
        var fields: [String: Any] = [
            "request_id": outcome.id,
            "ts_ms": RunRecord.milliseconds(date),
            "started_ts_ms": orNull(seconds.map { RunRecord.milliseconds(date.addingTimeInterval(-$0)) }),
            "endpoint": outcome.endpoint,
            "model_id": outcome.model,
            "streaming": outcome.streaming,
            "shared_engine": orNull(observed?.overlapped),
            "workspace": orNull(outcome.workspace),
            "client": orNull(outcome.client),
        ]
        fields.merge(ending(outcome.ending)) { $1 }
        switch outcome.ending {
        case .completed(let completion, let timings):
            fields.merge(measured(completion, timings)) { $1 }
        case .failed, .cancelled:
            fields.merge(partial(observed?.snapshot, arrived: arrived, now: now)) { $1 }
        }
        fields["itl"] = orNull(observed?.latency.summary.map(latency))
        fields.merge(engine(observed?.engine)) { $1 }
        fields["memory"] = memory(observed?.engine)
        fields["host"] = host(arrived.flatMap { thermal.summary(from: $0, to: now) },
                              powerAtStart: observed?.powerSource)
        return fields
    }

    private static func ending(_ ending: RequestOutcome.Ending) -> [String: Any] {
        var fields: [String: Any] = ["finish_reason": NSNull(), "error_phase": NSNull(),
                                     "http_status": NSNull(), "error_code": NSNull()]
        switch ending {
        case .completed(let completion, _):
            fields["status"] = "completed"
            fields["finish_reason"] = completion.finishReason
            fields["http_status"] = 200
        case .failed(let phase, let status, let code):
            fields["status"] = "failed"
            fields["error_phase"] = phase
            fields["http_status"] = Int(status)
            fields["error_code"] = code
        case .cancelled(let phase):
            fields["status"] = "cancelled"
            fields["error_phase"] = phase
        }
        return fields
    }

    private static func measured(_ completion: ServerCompletion, _ timings: RequestTimings) -> [String: Any] {
        let usage = completion.usage
        let session = timings.generation
        func ms(_ seconds: Double?) -> Any { orNull(seconds.map(RequestTimings.ms)) }
        return [
            "prompt_tokens": usage.promptTokens,
            "cached_tokens": usage.promptTokensDetails.cachedTokens,
            "prefill_tokens": orNull(session?.prefilledTokens),
            "completion_tokens": usage.completionTokens,
            "reasoning_tokens": usage.completionTokensDetails.reasoningTokens,
            "tool_calls": completion.toolCalls.count,
            "cache_tier": session.map { $0.cacheTier ?? "none" } ?? NSNull(),
            "queue_ms": ms(timings.queueSeconds),
            "load_ms": ms(timings.loadSeconds),
            "prepare_ms": ms(session?.prepareSeconds),
            "cache_lookup_ms": ms(session?.cacheLookupSeconds),
            "vision_ms": ms(session?.visionSeconds),
            "prefill_ms": ms(session?.prefillSeconds),
            "ttft_ms": ms(timings.timeToFirstTokenSeconds),
            "first_content_ms": ms(timings.timeToFirstContentSeconds),
            "decode_ms": ms(session?.decodeSeconds),
            "total_ms": ms(timings.totalSeconds),
            "prefill_tok_s": rate(session?.prefilledTokens, session?.prefillSeconds),
            "decode_tok_s": rate(session?.generatedTokens, session?.decodeSeconds),
            "draft_tokens": orNull(session?.draftedTokens),
            "draft_accepted_tokens": orNull(session?.acceptedDraftTokens),
        ]
    }

    /// How far a request that did not finish got, from its progress.
    private static func partial(_ reached: GenerationProgress.Snapshot?,
                                arrived: ContinuousClock.Instant?,
                                now: ContinuousClock.Instant) -> [String: Any] {
        func ms(_ from: ContinuousClock.Instant?, _ to: ContinuousClock.Instant?) -> Any {
            guard let from, let to else { return NSNull() }
            return RequestTimings.ms(RequestTimings.seconds(from.duration(to: to)))
        }
        let cached = reached?.prefillStart?.done
        let read = reached.flatMap { reached in
            cached.map { max(0, reached.prefillDone - $0) }
        }
        let decoded: Double? = reached.flatMap { reached in
            guard let first = reached.firstTokenAt, let last = reached.lastTokenAt else { return nil }
            return RequestTimings.seconds(first.duration(to: last))
        }
        let prefillSeconds: Double? = reached.flatMap { reached in
            guard let start = reached.prefillStart, let done = reached.prefillDoneAt else { return nil }
            return RequestTimings.seconds(start.at.duration(to: done))
        }
        return [
            "prompt_tokens": orNull(reached.flatMap { $0.prefillTotal > 0 ? $0.prefillTotal : nil }),
            "cached_tokens": orNull(cached),
            "prefill_tokens": orNull(read),
            "completion_tokens": orNull(reached?.generated),
            "reasoning_tokens": orNull(reached?.reasoning),
            "tool_calls": NSNull(), "cache_tier": NSNull(), "load_ms": NSNull(),
            "queue_ms": ms(arrived, reached?.startedAt),
            "prepare_ms": NSNull(), "cache_lookup_ms": NSNull(), "vision_ms": NSNull(),
            "prefill_ms": orNull(prefillSeconds.map(RequestTimings.ms)),
            "ttft_ms": ms(arrived, reached?.firstTokenAt),
            "first_content_ms": NSNull(),
            "decode_ms": orNull(decoded.map(RequestTimings.ms)),
            "total_ms": ms(arrived, now),
            "prefill_tok_s": rate(read, prefillSeconds),
            "decode_tok_s": rate(reached.map { max(0, $0.generated - 1) }, decoded),
            "draft_tokens": NSNull(), "draft_accepted_tokens": NSNull(),
        ]
    }

    private static func rate(_ count: Int?, _ seconds: Double?) -> Any {
        guard let count, let seconds, count > 0, seconds > 0 else { return NSNull() }
        return RequestTimings.rate(count, seconds)
    }

    private static func latency(_ summary: TokenLatency.Summary) -> [String: Any] {
        ["count": summary.count, "p50_ms": summary.p50, "p95_ms": summary.p95,
         "p99_ms": summary.p99, "max_ms": summary.max, "stalls": summary.stalls,
         "stall_threshold_ms": TokenLatency.stallMilliseconds,
         "bucket_edges_ms": TokenLatency.bucketEdges, "bucket_counts": summary.buckets]
    }

    /// `experts`, `ssd`, `stages_ms` and `layers`; all null without an engine
    /// that streams experts.
    private static func engine(_ usage: EngineUsage?) -> [String: Any] {
        guard let usage else {
            return ["experts": NSNull(), "ssd": NSNull(), "stages_ms": NSNull(), "layers": NSNull()]
        }
        let layers = usage.layers
        func sum(_ value: (LayerTelemetrySnapshot) -> UInt64) -> UInt64 {
            layers.reduce(0) { $0 &+ value($1) }
        }
        func load(_ percentile: Double) -> Any {
            orNull(usage.streaming.boundedLoadLatency(percentile).map { Double($0) / 1_000_000 })
        }
        let (exact, standIns, misses) = (sum(\.exactHits), sum(\.standIns), sum(\.misses))
        let lookups = Double(exact + standIns + misses)
        func share(_ count: UInt64) -> Any { rounded(lookups > 0 ? Double(count) / lookups : nil) }
        return [
            "experts": [
                "exact_hits": exact,
                "hotrod_standins": standIns,
                "misses": misses,
                // Also written out, as old logs have the shares alone.
                "exact_hit_rate": share(exact),
                "standin_rate": share(standIns),
                "miss_rate": share(misses),
                "decode_lookups": orNull(usage.routes.map { $0.reduce(0) { $0 + $1.lookups } }),
                "evictions": usage.streaming.evictions,
                "reloads": usage.streaming.reloads,
                "prefetch_issued": usage.prefetchIssued,
                "prefetch_used": usage.prefetchUsed,
                "usage_entropy_bits": mean(usage.routes?.map(\.entropyBits)),
                "churn": mean(usage.routes?.map(\.churn)),
            ] as [String: Any],
            "ssd": [
                "demand_read_bytes": sum(\.demandBytesRead),
                "prefetch_read_bytes": sum(\.prefetchBytesRead),
                "load_batches": usage.streaming.loadBatches,
                "load_total_ms": RequestTimings.ms(Double(usage.streaming.totalLoadNanos) / 1e9),
                "load_p50_ms": load(0.5), "load_p95_ms": load(0.95), "load_p99_ms": load(0.99),
                "load_exposed_ms": orNull(usage.exposedLoadMilliseconds),
            ] as [String: Any],
            "stages_ms": usage.stageMilliseconds,
            "layers": [
                "exact_hits": layers.map(\.exactHits),
                "hotrod_standins": layers.map(\.standIns),
                "misses": layers.map(\.misses),
                "demand_read_bytes": layers.map(\.demandBytesRead),
                "prefetch_read_bytes": layers.map(\.prefetchBytesRead),
                "active_slots": layers.map(\.activeSlots),
                "distinct_experts": orNull(usage.routes?.map(\.distinctExperts)),
                "usage_entropy_bits": orNull(usage.routes?.map { rounded($0.entropyBits) }),
                "churn": orNull(usage.routes?.map { rounded($0.churn) }),
            ] as [String: Any],
        ]
    }

    private static func rounded(_ value: Double?) -> Any { orNull(value?.telemetryRounded(4)) }

    /// The mean over the layers that have a value.
    private static func mean(_ values: [Double?]?) -> Any {
        let known = values?.compactMap { $0 } ?? []
        return known.isEmpty ? NSNull() : rounded(known.reduce(0, +) / Double(known.count))
    }

    private static func memory(_ usage: EngineUsage?) -> [String: Any] {
        let footprint = ProcessMemory.physFootprintMiB()
        return [
            "footprint_bytes": footprint > 0 ? Int(footprint * 1_048_576) as Any : NSNull(),
            "kv_bytes": orNull(usage?.kvBytes),
            "expert_cache_bytes": orNull(usage?.expertCacheBytes),
            "swap_used_bytes": HostTelemetry.swapUsedBytes(),
            "pressure": pressureName(HostTelemetry.pressure()),
        ]
    }

    /// The monitor's words, which the samples use.
    private static func pressureName(_ pressure: TelemetryTick.Pressure) -> String {
        switch pressure {
        case .green: "normal"
        case .yellow: "warning"
        case .red: "critical"
        }
    }

    private static func host(_ thermal: ThermalHistory.Summary?, powerAtStart: String?) -> [String: Any] {
        ["thermal_start": orNull(thermal?.start),
         "thermal_worst": orNull(thermal?.worst),
         "thermal_ms": orNull(thermal?.milliseconds),
         "power_source_start": orNull(powerAtStart),
         "power_source_end": orNull(HostPower.source()),
         "low_power_mode": HostPower.lowPowerMode]
    }
}
