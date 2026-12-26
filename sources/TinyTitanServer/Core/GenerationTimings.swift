//
//  GenerationTimings.swift
//  TinyTitanServer
//
//  Where one request's time went, for the `timings` object a chat completion
//  returns, the `/metrics` endpoint and the `request … completed` log line.
//

import Foundation
import Synchronization

/// What the model session measured while it generated one completion.
///
/// Instants rather than durations where the HTTP layer has to line them up
/// with its own clock: the time to first token runs from when the request
/// arrived, which only the handler knows, to when the first token was
/// sampled, which only the session knows. Measuring only, never steering:
/// nothing here feeds back into what is generated.
public struct GenerationTimings: Equatable, Sendable {
    /// When the session took the request, after any model load or switch.
    public var sessionStartedAt: ContinuousClock.Instant
    /// Just before prefill began; the gap from `sessionStartedAt` is the
    /// template render, the prompt-cache lookup or restore, and image encoding.
    public var generationStartedAt: ContinuousClock.Instant
    /// The first sampled token of any kind: thought, answer or tool call.
    public var firstTokenAt: ContinuousClock.Instant?
    /// The first visible answer text or tool call, after any thought.
    public var firstContentAt: ContinuousClock.Instant?
    /// When the decode loop ended.
    public var finishedAt: ContinuousClock.Instant

    /// Resolving the tokenizer, rendering the chat template and tokenizing.
    public var prepareSeconds: Double
    /// Matching the prompt cache and restoring a snapshot when one hit.
    public var cacheLookupSeconds: Double
    /// Sizing and encoding images; zero for a text-only request.
    public var visionSeconds: Double
    /// GPU prefill of the tokens the cache did not cover.
    public var prefillSeconds: Double
    /// From the end of prefill to the last token.
    public var decodeSeconds: Double

    /// The whole prompt, cached part included.
    public var promptTokens: Int
    /// Prompt tokens served from the prompt cache instead of prefilled.
    public var cachedTokens: Int
    /// Prompt tokens actually run through prefill.
    public var prefilledTokens: Int
    /// Tokens generated, thought included.
    public var generatedTokens: Int
    /// `live`, `ram` or `disk` when the prompt cache hit; nil on a miss.
    public var cacheTier: String?

    /// Routed-expert lookups this request made that were already resident,
    /// that had to be read from the SSD, and the bytes those reads moved.
    /// A HotRod stand-in is resident, so it is one of the hits; the exact
    /// hits are `expertHits - expertStandIns`.
    public var expertHits: UInt64
    public var expertMisses: UInt64
    public var expertBytesRead: UInt64
    /// Lookups HotRod served with a resident stand-in instead of the expert
    /// the router chose. Zero without HotRod.
    public var expertStandIns: UInt64

    /// MTP speculative decoding, when it ran: tokens drafted and accepted.
    public var draftedTokens: Int?
    public var acceptedDraftTokens: Int?

    public init(sessionStartedAt: ContinuousClock.Instant,
                generationStartedAt: ContinuousClock.Instant,
                firstTokenAt: ContinuousClock.Instant?,
                firstContentAt: ContinuousClock.Instant?,
                finishedAt: ContinuousClock.Instant,
                prepareSeconds: Double = 0,
                cacheLookupSeconds: Double = 0,
                visionSeconds: Double = 0,
                prefillSeconds: Double,
                decodeSeconds: Double,
                promptTokens: Int,
                cachedTokens: Int,
                prefilledTokens: Int,
                generatedTokens: Int,
                cacheTier: String? = nil,
                expertHits: UInt64 = 0,
                expertMisses: UInt64 = 0,
                expertBytesRead: UInt64 = 0,
                expertStandIns: UInt64 = 0,
                draftedTokens: Int? = nil,
                acceptedDraftTokens: Int? = nil) {
        self.sessionStartedAt = sessionStartedAt
        self.generationStartedAt = generationStartedAt
        self.firstTokenAt = firstTokenAt
        self.firstContentAt = firstContentAt
        self.finishedAt = finishedAt
        self.prepareSeconds = prepareSeconds
        self.cacheLookupSeconds = cacheLookupSeconds
        self.visionSeconds = visionSeconds
        self.prefillSeconds = prefillSeconds
        self.decodeSeconds = decodeSeconds
        self.promptTokens = promptTokens
        self.cachedTokens = cachedTokens
        self.prefilledTokens = prefilledTokens
        self.generatedTokens = generatedTokens
        self.cacheTier = cacheTier
        self.expertHits = expertHits
        self.expertMisses = expertMisses
        self.expertBytesRead = expertBytesRead
        self.expertStandIns = expertStandIns
        self.draftedTokens = draftedTokens
        self.acceptedDraftTokens = acceptedDraftTokens
    }

    /// Combines consecutive rounds of one request (e.g. a multi-round memory
    /// tool turn), preserving first-token instants from the earlier round and
    /// summing work and counters across both rounds.
    public func accumulating(_ next: GenerationTimings) -> GenerationTimings {
        let drafted: Int? = switch (draftedTokens, next.draftedTokens) {
        case (let a?, let b?): a + b
        case (let a?, nil): a
        case (nil, let b?): b
        case (nil, nil): nil
        }
        let accepted: Int? = switch (acceptedDraftTokens, next.acceptedDraftTokens) {
        case (let a?, let b?): a + b
        case (let a?, nil): a
        case (nil, let b?): b
        case (nil, nil): nil
        }
        return GenerationTimings(
            sessionStartedAt: sessionStartedAt,
            generationStartedAt: generationStartedAt,
            firstTokenAt: firstTokenAt ?? next.firstTokenAt,
            firstContentAt: firstContentAt ?? next.firstContentAt,
            finishedAt: next.finishedAt,
            prepareSeconds: prepareSeconds + next.prepareSeconds,
            cacheLookupSeconds: cacheLookupSeconds + next.cacheLookupSeconds,
            visionSeconds: visionSeconds + next.visionSeconds,
            prefillSeconds: prefillSeconds + next.prefillSeconds,
            decodeSeconds: decodeSeconds + next.decodeSeconds,
            promptTokens: next.promptTokens,
            cachedTokens: next.cachedTokens,
            prefilledTokens: prefilledTokens + next.prefilledTokens,
            generatedTokens: generatedTokens + next.generatedTokens,
            cacheTier: cacheTier ?? next.cacheTier,
            expertHits: expertHits &+ next.expertHits,
            expertMisses: expertMisses &+ next.expertMisses,
            expertBytesRead: expertBytesRead &+ next.expertBytesRead,
            expertStandIns: expertStandIns &+ next.expertStandIns,
            draftedTokens: drafted,
            acceptedDraftTokens: accepted)
    }
}

/// The first-token instants of one generation, written from the token
/// callback and the event sink, which run off the session's actor.
final class GenerationMarks: Sendable {
    private struct State {
        var firstToken: ContinuousClock.Instant?
        var firstContent: ContinuousClock.Instant?
    }

    private let state = Mutex(State())

    /// Called for every sampled token; only the first one stores a time.
    func noteToken() {
        state.withLock { state in
            if state.firstToken == nil { state.firstToken = .now }
        }
    }

    /// Called for every published event; answer text and tool calls count
    /// as content, thought does not.
    func note(_ event: ServerInferenceEvent) {
        if case .reasoning = event { return }
        state.withLock { state in
            let now = ContinuousClock.now
            if state.firstContent == nil { state.firstContent = now }
            // A tail flushed after the loop can publish without a token
            // callback; never report content before the first token.
            if state.firstToken == nil { state.firstToken = now }
        }
    }

    var firstToken: ContinuousClock.Instant? { state.withLock { $0.firstToken } }
    var firstContent: ContinuousClock.Instant? { state.withLock { $0.firstContent } }
}

/// One finished request's timings, from arrival to the last token, in the
/// shape the wire and the log report.
///
/// The field names that llama.cpp's server uses (`prompt_n`, `prompt_ms`,
/// `predicted_per_second`, `cache_n`, `draft_n`, …) mean the same thing here,
/// so a tool that already reads llama.cpp's `timings` reads these unchanged.
/// The rest are Stowaway's own.
public struct RequestTimings: Equatable, Sendable {
    /// Waiting behind other requests for the coordinator.
    public let queueSeconds: Double
    /// From admission to the session taking the request: a model load or
    /// switch when one was needed, otherwise close to zero. Nil when the
    /// backend reported no session timings.
    public let loadSeconds: Double?
    /// Arrival to the response being ready.
    public let totalSeconds: Double
    /// Arrival to the first token of any kind, and to the first answer token
    /// or tool call. Nil when no such token was produced.
    public let timeToFirstTokenSeconds: Double?
    public let timeToFirstContentSeconds: Double?
    /// The session's own measurements; nil for a backend that keeps none.
    public let generation: GenerationTimings?

    public init(arrivedAt: ContinuousClock.Instant,
                admittedAt: ContinuousClock.Instant,
                completedAt: ContinuousClock.Instant,
                generation: GenerationTimings?) {
        queueSeconds = Self.seconds(arrivedAt.duration(to: admittedAt))
        totalSeconds = Self.seconds(arrivedAt.duration(to: completedAt))
        self.generation = generation
        if let generation {
            loadSeconds = max(0, Self.seconds(admittedAt.duration(to: generation.sessionStartedAt)))
            timeToFirstTokenSeconds = generation.firstTokenAt.map {
                Self.seconds(arrivedAt.duration(to: $0))
            }
            timeToFirstContentSeconds = generation.firstContentAt.map {
                Self.seconds(arrivedAt.duration(to: $0))
            }
        } else {
            loadSeconds = nil
            timeToFirstTokenSeconds = nil
            timeToFirstContentSeconds = nil
        }
    }

    static func seconds(_ duration: Duration) -> Double {
        let parts = duration.components
        return Double(parts.seconds) + Double(parts.attoseconds) / 1e18
    }

    /// Milliseconds to three decimals, so the JSON stays readable.
    static func ms(_ seconds: Double) -> Double {
        (seconds * 1_000_000).rounded() / 1000
    }

    static func rate(_ count: Int, _ seconds: Double) -> Double {
        seconds > 0 ? (Double(count) / seconds * 1000).rounded() / 1000 : 0
    }

    static func perToken(_ seconds: Double, _ count: Int) -> Double {
        count > 0 ? ms(seconds / Double(count)) : 0
    }

    /// The `timings` object. Keys whose value is unknown are left out rather
    /// than sent as null, the way llama.cpp leaves out the draft counts when
    /// it did not speculate.
    public var jsonObject: [String: Any] {
        var object: [String: Any] = [
            "queue_ms": Self.ms(queueSeconds),
            "total_ms": Self.ms(totalSeconds),
        ]
        if let ttft = timeToFirstTokenSeconds { object["ttft_ms"] = Self.ms(ttft) }
        if let first = timeToFirstContentSeconds { object["first_content_ms"] = Self.ms(first) }
        if let loadSeconds { object["load_ms"] = Self.ms(loadSeconds) }
        guard let g = generation else { return object }
        object["prompt_n"] = g.prefilledTokens
        object["prompt_ms"] = Self.ms(g.prefillSeconds)
        object["prompt_per_token_ms"] = Self.perToken(g.prefillSeconds, g.prefilledTokens)
        object["prompt_per_second"] = Self.rate(g.prefilledTokens, g.prefillSeconds)
        object["predicted_n"] = g.generatedTokens
        object["predicted_ms"] = Self.ms(g.decodeSeconds)
        object["predicted_per_token_ms"] = Self.perToken(g.decodeSeconds, g.generatedTokens)
        object["predicted_per_second"] = Self.rate(g.generatedTokens, g.decodeSeconds)
        object["cache_n"] = g.cachedTokens
        object["cache_tier"] = g.cacheTier ?? "none"
        object["setup_ms"] = Self.ms(Self.seconds(
            g.sessionStartedAt.duration(to: g.generationStartedAt)))
        object["prepare_ms"] = Self.ms(g.prepareSeconds)
        object["cache_lookup_ms"] = Self.ms(g.cacheLookupSeconds)
        object["vision_ms"] = Self.ms(g.visionSeconds)
        let lookups = g.expertHits + g.expertMisses
        object["expert_hits"] = g.expertHits
        object["expert_misses"] = g.expertMisses
        object["expert_hit_rate"] = lookups == 0 ? 0
            : (Double(g.expertHits) / Double(lookups) * 10000).rounded() / 10000
        // The hit rate counts a HotRod stand-in as a hit (it is resident);
        // these say how many were stand-ins and how often the router's own
        // choice was there.
        let standIns = min(g.expertStandIns, g.expertHits)
        object["expert_stand_ins"] = standIns
        object["expert_exact_hit_rate"] = lookups == 0 ? 0
            : (Double(g.expertHits - standIns) / Double(lookups) * 10000).rounded() / 10000
        object["ssd_read_mib"] = (Double(g.expertBytesRead) / 1_048_576 * 10).rounded() / 10
        if let drafted = g.draftedTokens, let accepted = g.acceptedDraftTokens {
            object["draft_n"] = drafted
            object["draft_n_accepted"] = accepted
        }
        return object
    }

    /// The fields appended to the `request … completed` log line.
    var logFields: String {
        var fields = "queue=\(String(format: "%.2f", queueSeconds))s"
        if let ttft = timeToFirstTokenSeconds {
            fields += " ttft=\(String(format: "%.2f", ttft))s"
        }
        guard let g = generation else { return fields }
        if let loadSeconds, loadSeconds >= 0.5 {
            fields += " load=\(String(format: "%.1f", loadSeconds))s"
        }
        fields += String(format: " prefill=%d@%.1ftok/s decode=%d@%.2ftok/s",
                         g.prefilledTokens, Self.rate(g.prefilledTokens, g.prefillSeconds),
                         g.generatedTokens, Self.rate(g.generatedTokens, g.decodeSeconds))
        fields += " cache=\(g.cacheTier ?? "miss")"
        let lookups = g.expertHits + g.expertMisses
        if lookups > 0 {
            let standIns = min(g.expertStandIns, g.expertHits)
            fields += String(format: " experts=%.1f%%", 100 * Double(g.expertHits) / Double(lookups))
            if standIns > 0 {
                fields += String(format: "(exact %.1f%%)",
                                 100 * Double(g.expertHits - standIns) / Double(lookups))
            }
        }
        if g.expertBytesRead > 0 {
            fields += String(format: " ssd=%.0fMiB", Double(g.expertBytesRead) / 1_048_576)
        }
        return fields
    }
}
