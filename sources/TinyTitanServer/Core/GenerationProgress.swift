//
//  GenerationProgress.swift
//  TinyTitanServer
//
//  The generations in progress, as `/metrics` reports them under `in_flight`.
//

import Foundation
import Synchronization

/// One generation's progress while it runs: how far prefill has got, how many
/// tokens it has generated, and when the first one came.
///
/// `/metrics` used to describe a request only once it had finished, so a
/// monitor watching a long turn (an agent step of a few thousand tokens at
/// 8-10 tok/s takes minutes) saw nothing move until the end. The HTTP layer
/// creates one of these per generating request and binds it to the request's
/// task (`current`); the session picks it up when the generation starts and
/// counts each token into it. Updating it is one lock and two additions per
/// token, next to a decode step of ~100 ms.
final class GenerationProgress: Sendable {
    /// The progress object of the request this task is generating for, or nil
    /// for a generation nobody is tracking (the compact endpoint, a test).
    @TaskLocal static var current: GenerationProgress?

    let id: String
    let model: String
    let startedAt: ContinuousClock.Instant

    /// The generation as it stands at one moment, for `/v1/telemetry`.
    struct Snapshot: Sendable {
        let id: String
        let startedAt: ContinuousClock.Instant
        /// Where this request's own prefill began: what the prompt cache
        /// already held, and when.
        var prefillStart: (done: Int, at: ContinuousClock.Instant)?
        var prefillDoneAt: ContinuousClock.Instant?
        var prefillDone = 0
        var prefillTotal = 0
        var generated = 0
        var reasoning = 0
        var firstTokenAt: ContinuousClock.Instant?
        var lastTokenAt: ContinuousClock.Instant?

        /// Tokens the conversation holds: what was read plus what was written.
        var contextTokens: Int { max(prefillDone, prefillStart?.done ?? 0) + generated }

        /// Prompt tokens read for this request over the time they took, as of
        /// the last chunk finished; 0 until one has.
        var promptTokensPerSecond: Double {
            guard let prefillStart, let prefillDoneAt else { return 0 }
            return RequestTimings.rate(
                prefillDone - prefillStart.done,
                RequestTimings.seconds(prefillStart.at.duration(to: prefillDoneAt)))
        }
    }

    /// What a telemetry record needs of the request once it has ended,
    /// finished or not.
    struct Observations: Sendable {
        var snapshot: Snapshot
        var latency = TokenLatency()
        var engine: EngineUsage?
        var powerSource: String?
        /// Another generation ran at some point during this one, so the
        /// engine's counters hold parts of both.
        var overlapped = false
    }

    private let state: Mutex<Observations>

    init(id: String, model: String, startedAt: ContinuousClock.Instant = .now) {
        self.id = id
        self.model = model
        self.startedAt = startedAt
        state = Mutex(Observations(snapshot: Snapshot(id: id, startedAt: startedAt)))
    }

    var snapshot: Snapshot { state.withLock { $0.snapshot } }
    var observations: Observations { state.withLock { $0 } }

    /// What the engine did for this request; the session says so as it ends,
    /// also when it throws. Accumulates across multi-round tool loops.
    func noteEngine(_ usage: EngineUsage) {
        state.withLock {
            $0.engine = $0.engine.map { $0.merging(usage) } ?? usage
        }
    }
    func notePowerSource(_ source: String?) { state.withLock { $0.powerSource = source } }
    func noteOverlap() { state.withLock { $0.overlapped = true } }

    /// Prefill is about to start, `cached` tokens into the prompt. Clears
    /// `lastTokenAt` so a second tool-loop round does not measure tool
    /// execution + prefill time as an inter-token latency stall.
    func beginPrefill(cached: Int, at now: ContinuousClock.Instant = .now) {
        state.withLock {
            $0.snapshot.prefillStart = (cached, now)
            $0.snapshot.lastTokenAt = nil
        }
    }

    /// Prefill has reached position `done` of the prompt's `total` tokens. A
    /// prefix restored from the prompt cache counts as done.
    func notePrefill(done: Int, total: Int, at now: ContinuousClock.Instant = .now) {
        state.withLock {
            $0.snapshot.prefillDone = done
            $0.snapshot.prefillTotal = total
            $0.snapshot.prefillDoneAt = now
        }
    }

    /// One sampled token; `reasoning` when it landed in the thought channel.
    func noteToken(reasoning: Bool, at now: ContinuousClock.Instant = .now) {
        state.withLock {
            $0.snapshot.generated += 1
            if reasoning { $0.snapshot.reasoning += 1 }
            if $0.snapshot.firstTokenAt == nil { $0.snapshot.firstTokenAt = now }
            if let last = $0.snapshot.lastTokenAt { $0.latency.note(from: last, to: now) }
            $0.snapshot.lastTokenAt = now
        }
    }

    /// The `/metrics` entry. `decode_tok_s` counts the tokens after the first
    /// over the time since it, the way a finished request's decode speed is
    /// measured, so the live figure and the final one agree.
    func jsonObject(now: ContinuousClock.Instant = .now) -> [String: Any] {
        let s = snapshot
        var object: [String: Any] = [
            "id": id,
            "model": model,
            "phase": s.firstTokenAt == nil ? (s.prefillTotal > 0 ? "prefill" : "starting") : "decoding",
            "elapsed_ms": RequestTimings.ms(RequestTimings.seconds(startedAt.duration(to: now))),
            "prefill_done": s.prefillDone,
            "prefill_total": s.prefillTotal,
            "generated_tokens": s.generated,
            "reasoning_tokens": s.reasoning,
        ]
        if let first = s.firstTokenAt {
            let decodeSeconds = RequestTimings.seconds(first.duration(to: now))
            object["decode_ms"] = RequestTimings.ms(decodeSeconds)
            object["decode_tok_s"] = s.generated > 1
                ? RequestTimings.rate(s.generated - 1, decodeSeconds) : 0.0
        }
        return object
    }
}

/// The server's generations in progress, oldest first.
final class InFlightGenerations: Sendable {
    private let entries = Mutex([GenerationProgress]())
    /// Ended, and not yet recorded. The request's handler takes each one right
    /// after; the limit only bounds what a missed one could keep.
    private let ended = Mutex([GenerationProgress]())
    private static let endedLimit = 64

    func begin(id: String, model: String) -> GenerationProgress {
        let progress = GenerationProgress(id: id, model: model)
        entries.withLock { list in
            if !list.isEmpty {
                progress.noteOverlap()
                for other in list { other.noteOverlap() }
            }
            list.append(progress)
        }
        return progress
    }

    func end(_ progress: GenerationProgress) {
        entries.withLock { list in list.removeAll { $0 === progress } }
        ended.withLock { list in
            list.append(progress)
            if list.count > Self.endedLimit { list.removeFirst() }
        }
    }

    /// The progress of a request that has ended, once.
    func takeEnded(id: String) -> GenerationProgress? {
        ended.withLock { list in
            guard let index = list.lastIndex(where: { $0.id == id }) else { return nil }
            return list.remove(at: index)
        }
    }

    func snapshots() -> [GenerationProgress.Snapshot] {
        entries.withLock { $0 }.map(\.snapshot)
    }

    func jsonObjects(now: ContinuousClock.Instant = .now) -> [[String: Any]] {
        entries.withLock { $0 }.map { $0.jsonObject(now: now) }
    }
}
