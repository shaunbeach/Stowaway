//
//  ServerMetrics.swift
//  TinyTitanServer
//
//  Running totals and the most recent requests, served as JSON by
//  `GET /metrics` so a monitoring app can poll the server.
//

import Foundation
import Synchronization
import TinyTitan

/// Lifetime counters and a short history of finished requests.
///
/// One per server, shared by every connection's handler. Recording is a few
/// additions under a lock after a request has already been answered, so it
/// costs the generation path nothing it can measure.
public final class ServerMetrics: Sendable {
    /// How many finished requests `/metrics` lists.
    public static let recentLimit = 32

    struct Record: Sendable {
        let id: String
        let endpoint: String
        let model: String
        let streaming: Bool
        let finishedAt: Date
        let outcome: Outcome
    }

    enum Outcome: Sendable {
        case completed(finishReason: String, usage: OpenAIUsage, timings: RequestTimings)
        case failed(phase: String, status: UInt, code: String)
        case cancelled(phase: String)
    }

    private struct Totals {
        var completed = 0
        var failed = 0
        var cancelled = 0
        var byEndpoint: [String: Int] = [:]
        var promptTokens = 0
        var cachedTokens = 0
        var prefilledTokens = 0
        var generatedTokens = 0
        var reasoningTokens = 0
        var prefillSeconds = 0.0
        var decodeSeconds = 0.0
        var queueSeconds = 0.0
        var ttftSeconds = 0.0
        var ttftCount = 0
        var cacheHits: [String: Int] = [:]
        var cacheMisses = 0
        var expertHits: UInt64 = 0
        var expertMisses: UInt64 = 0
        var expertStandIns: UInt64 = 0
        var expertBytesRead: UInt64 = 0
        var recent: [Record] = []
    }

    private let totals = Mutex(Totals())
    /// The generations still running, listed under `in_flight`.
    let inFlight = InFlightGenerations()
    private let startedAt = Date()
    private let startedInstant = ContinuousClock.now

    /// Keeps each request on disk as well; nil where records are off.
    let recorder: TelemetryRecorder?

    public init(recorder: TelemetryRecorder? = nil) { self.recorder = recorder }

    func recordCompleted(id: String, endpoint: String, model: String, streaming: Bool,
                         arrivedAt: ContinuousClock.Instant? = nil,
                         workspace: String? = nil, client: String? = nil,
                         completion: ServerCompletion, timings: RequestTimings) {
        let progress = inFlight.takeEnded(id: id)
        recorder?.record(RequestOutcome(id: id, endpoint: endpoint, model: model,
                                        streaming: streaming, arrivedAt: arrivedAt,
                                        workspace: workspace, client: client,
                                        ending: .completed(completion, timings)),
                         progress: progress)
        let record = Record(
            id: id, endpoint: endpoint, model: model, streaming: streaming,
            finishedAt: Date(),
            outcome: .completed(finishReason: completion.finishReason,
                                usage: completion.usage, timings: timings))
        totals.withLock { t in
            t.completed += 1
            t.byEndpoint[endpoint, default: 0] += 1
            let usage = completion.usage
            t.promptTokens += usage.promptTokens
            t.cachedTokens += usage.promptTokensDetails.cachedTokens
            t.generatedTokens += usage.completionTokens
            t.reasoningTokens += usage.completionTokensDetails.reasoningTokens
            t.queueSeconds += timings.queueSeconds
            if let ttft = timings.timeToFirstTokenSeconds {
                t.ttftSeconds += ttft
                t.ttftCount += 1
            }
            if let g = timings.generation {
                t.prefilledTokens += g.prefilledTokens
                t.prefillSeconds += g.prefillSeconds
                t.decodeSeconds += g.decodeSeconds
                if let tier = g.cacheTier {
                    t.cacheHits[tier, default: 0] += 1
                } else {
                    t.cacheMisses += 1
                }
                t.expertHits += g.expertHits
                t.expertMisses += g.expertMisses
                t.expertStandIns += min(g.expertStandIns, g.expertHits)
                t.expertBytesRead += g.expertBytesRead
            }
            Self.append(record, to: &t.recent)
        }
    }

    func recordFailed(id: String, endpoint: String, model: String, streaming: Bool,
                      arrivedAt: ContinuousClock.Instant? = nil,
                      workspace: String? = nil, client: String? = nil,
                      phase: String, status: UInt, code: String, cancelled: Bool) {
        let progress = inFlight.takeEnded(id: id)
        recorder?.record(RequestOutcome(id: id, endpoint: endpoint, model: model,
                                        streaming: streaming, arrivedAt: arrivedAt,
                                        workspace: workspace, client: client,
                                        ending: cancelled ? .cancelled(phase: phase)
                                            : .failed(phase: phase, status: status, code: code)),
                         progress: progress)
        let record = Record(
            id: id, endpoint: endpoint, model: model, streaming: streaming,
            finishedAt: Date(),
            outcome: cancelled ? .cancelled(phase: phase)
                : .failed(phase: phase, status: status, code: code))
        totals.withLock { t in
            if cancelled { t.cancelled += 1 } else { t.failed += 1 }
            t.byEndpoint[endpoint, default: 0] += 1
            Self.append(record, to: &t.recent)
        }
    }

    private static func append(_ record: Record, to recent: inout [Record]) {
        recent.append(record)
        if recent.count > recentLimit { recent.removeFirst(recent.count - recentLimit) }
    }

    /// The measured footprint and the ledger's parts beside it.
    private static func memoryFields() -> [String: Any] {
        let footprint = ProcessMemory.physFootprintMiB()
        var fields = ServerMemoryLedger.current.metricsFields(footprintMiB: footprint)
        fields["footprint_mib"] = (footprint * 10).rounded() / 10
        fields["physical_mib"] = Int(ProcessInfo.processInfo.physicalMemory / 1_048_576)
        return fields
    }

    /// The `/metrics` document. `running` and `queued` come from the
    /// coordinator, which the caller has already asked.
    func snapshot(modelID: String, servedModels: [String], imageInput: Bool,
                  running: Int, queued: Int) -> [String: Any] {
        let t = totals.withLock { $0 }
        let uptime = RequestTimings.seconds(startedInstant.duration(to: .now))
        let finished = t.completed + t.failed + t.cancelled
        let lookups = t.expertHits + t.expertMisses
        var object: [String: Any] = [
            "object": "stowaway.metrics",
            "server": [
                "name": "Stowaway",
                "version": ServerVersion.current,
                "upstream_base": ServerVersion.upstreamBase,
                "pid": Int(ProcessInfo.processInfo.processIdentifier),
                // The run in the telemetry records; null where they are off.
                "run_id": orNull(recorder?.currentRunID),
                "started_at": Self.iso8601(startedAt),
                "uptime_s": (uptime * 10).rounded() / 10,
            ] as [String: Any],
            "model": [
                "id": modelID,
                "served": servedModels,
                "image_input": imageInput,
            ] as [String: Any],
            "requests": [
                "finished": finished,
                "completed": t.completed,
                "failed": t.failed,
                "cancelled": t.cancelled,
                "running": running,
                "queued": queued,
                "by_endpoint": t.byEndpoint,
            ] as [String: Any],
            "tokens": [
                "prompt": t.promptTokens,
                "cached": t.cachedTokens,
                "prefilled": t.prefilledTokens,
                "generated": t.generatedTokens,
                "reasoning": t.reasoningTokens,
            ],
            "time_ms": [
                "prefill": RequestTimings.ms(t.prefillSeconds),
                "decode": RequestTimings.ms(t.decodeSeconds),
                "queue": RequestTimings.ms(t.queueSeconds),
            ],
            "averages": [
                "prefill_tok_s": RequestTimings.rate(t.prefilledTokens, t.prefillSeconds),
                "decode_tok_s": RequestTimings.rate(t.generatedTokens, t.decodeSeconds),
                "ttft_ms": t.ttftCount == 0 ? 0
                    : RequestTimings.ms(t.ttftSeconds / Double(t.ttftCount)),
                "cached_prompt_fraction": t.promptTokens == 0 ? 0
                    : (Double(t.cachedTokens) / Double(t.promptTokens) * 10000).rounded() / 10000,
            ],
            "prompt_cache": [
                "hits": t.cacheHits.values.reduce(0, +),
                "misses": t.cacheMisses,
                "by_tier": t.cacheHits,
            ] as [String: Any],
            "experts": [
                "hits": t.expertHits,
                "misses": t.expertMisses,
                "hit_rate": lookups == 0 ? 0
                    : (Double(t.expertHits) / Double(lookups) * 10000).rounded() / 10000,
                "exact_hits": t.expertHits - t.expertStandIns,
                // HotRod stand-ins are resident, so `hits` and `hit_rate` include them.
                "stand_ins": t.expertStandIns,
                "exact_hit_rate": lookups == 0 ? 0
                    : (Double(t.expertHits - t.expertStandIns) / Double(lookups) * 10000).rounded() / 10000,
                "ssd_read_mib": (Double(t.expertBytesRead) / 1_048_576 * 10).rounded() / 10,
            ] as [String: Any],
            "memory": Self.memoryFields(),
        ]
        let recent = t.recent.map(Self.object(for:))
        object["recent_requests"] = recent
        // Always present, empty when idle: its presence is how a monitor tells
        // a server that reports progress from one that cannot.
        object["in_flight"] = inFlight.jsonObjects()
        object["last_request"] = recent.last ?? NSNull()
        return object
    }

    private static func object(for record: Record) -> [String: Any] {
        var object: [String: Any] = [
            "id": record.id,
            "endpoint": record.endpoint,
            "model": record.model,
            "streaming": record.streaming,
            "finished_at": iso8601(record.finishedAt),
        ]
        switch record.outcome {
        case .completed(let finishReason, let usage, let timings):
            object["status"] = "completed"
            object["finish_reason"] = finishReason
            object["usage"] = [
                "prompt_tokens": usage.promptTokens,
                "completion_tokens": usage.completionTokens,
                "cached_tokens": usage.promptTokensDetails.cachedTokens,
                "reasoning_tokens": usage.completionTokensDetails.reasoningTokens,
            ]
            object["timings"] = timings.jsonObject
        case .failed(let phase, let status, let code):
            object["status"] = "failed"
            object["phase"] = phase
            object["http_status"] = Int(status)
            object["error_code"] = code
        case .cancelled(let phase):
            object["status"] = "cancelled"
            object["phase"] = phase
        }
        return object
    }

    private static func iso8601(_ date: Date) -> String {
        Date.ISO8601FormatStyle(includingFractionalSeconds: true).format(date)
    }
}
