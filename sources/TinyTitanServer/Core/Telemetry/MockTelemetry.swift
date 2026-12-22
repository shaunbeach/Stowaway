import Foundation
import StowawayPage

private func bytes(_ mebibytes: Double) -> Int { Int(max(0, mebibytes) * 1_048_576) }

/// `--mock-telemetry`: a simulated 40-layer Qwen4 35B-A3B chat, so a dashboard
/// can be built without loading a model. Nothing here reads the engine or the
/// Mac; the numbers are shaped after runs on the 16 GB reference machine. The
/// same clock gives the same readings, so a run can be repeated.
struct MockTelemetrySource: TelemetrySource {
    static let modelID = "qwen4-35b-a3b-mock"

    let modelGeneration = 1

    func makeInit() -> TelemetryInit {
        TelemetryInit(
            model: .init(name: Self.modelID, architecture: "qwen4_moe",
                         numLayers: MockTelemetrySampler.layerCount, numExperts: 256, activeExperts: 8,
                         layerTypes: (0..<MockTelemetrySampler.layerCount).map {
                             ($0 + 1).isMultiple(of: 4) ? "qsa" : "deltanet"
                         }),
            config: .init(hotrodBudget: 0.04, elasticSlots: true, ramCapBytes: bytes(11.2 * 1_024),
                          maxContext: 262_144,
                          slotsPerLayer: [Int](repeating: MockTelemetrySampler.slots,
                                               count: MockTelemetrySampler.layerCount)),
            hardware: .init(totalRAMBytes: bytes(16 * 1_024),
                            wiredLimitBytes: bytes(11.25 * 1_024)))
    }

    func makeSampler(now: ContinuousClock.Instant) -> any TelemetrySampler {
        MockTelemetrySampler(now: now)
    }
}

/// One simulated conversation after another. Each turn idles, reads a prompt
/// and writes a reply; the context grows past the 32k tokens the plan covers,
/// so elastic slots are given back, until a new chat takes them again. Every
/// third reply runs into swap.
struct MockTelemetrySampler: TelemetrySampler {
    static let layerCount = 40
    static let slots = 96
    /// One expert of one layer, and one slot across all of them, in MiB.
    private static let expertMiB = 1.875
    private static let slotMiB = 75.0
    /// K/V grows this many tokens, and MiB, at a time.
    private static let kvStepTokens = 16_384
    private static let kvStepMiB = 220.0
    private static let coveredTokens = 32_768
    private static let cachedPromptTokens = 16_800.0
    private static let promptTokens = 5_200.0
    private static let replyTokens = 320.0
    private static let newChatAfter = 62_000.0

    private var random = SplitMix64(seed: 20_261_220)
    private var state = TelemetryState.idle
    private var phaseRemaining = 3.0
    private var turn = 0
    private var context = 0.0
    private var prefillRate = 0.0
    private var decodeRate = 0.0
    private var swapMiB = 0.0
    private var totalReadMiB = 0.0
    private var clock: ContinuousClock.Instant
    private var lastTick: ContinuousClock.Instant

    init(now: ContinuousClock.Instant) {
        clock = now
        lastTick = now
    }

    /// The middle layers miss the most, as on the real model.
    private static func usualHitRate(_ layer: Int) -> Double {
        let middle = 1 - abs(Double(layer) - 19.5) / 19.5
        return 0.965 - 0.05 * middle
    }

    /// K/V for `tokens` of context, in whole steps.
    private static func kvMiB(_ tokens: Double) -> Double {
        kvStepMiB * (1 + (tokens / Double(kvStepTokens)).rounded(.up))
    }

    /// The elastic-slot rule: a slot for every 75 MiB past the planned K/V.
    private var retiredSlots: Int {
        let excess = Self.kvMiB(context) - Self.kvMiB(Double(Self.coveredTokens))
        return Int((max(0, excess) / Self.slotMiB).rounded(.up))
    }

    mutating func state(now: ContinuousClock.Instant) -> TelemetryState {
        var seconds = RequestTimings.seconds(clock.duration(to: now))
        clock = now
        while seconds > 0 {
            let step = min(seconds, phaseRemaining)
            switch state {
            case .idle: break
            case .prefill: context += prefillRate * step
            case .decoding: context += decodeRate * step
            }
            seconds -= step
            phaseRemaining -= step
            if phaseRemaining <= 1e-9 { beginNextPhase() }
        }
        return state
    }

    private mutating func beginNextPhase() {
        switch state {
        case .idle:
            state = .prefill
            turn += 1
            // A chat opens with most of its first prompt already cached, so
            // the context nears the covered 32k within a few turns.
            if context == 0 || context > Self.newChatAfter { context = Self.cachedPromptTokens }
            prefillRate = 412 * (1 + jitter(0.06))
            phaseRemaining = Self.promptTokens / prefillRate
        case .prefill:
            state = .decoding
            decodeRate = 16.1 * (1 + jitter(0.05))
            phaseRemaining = Self.replyTokens / decodeRate
        case .decoding:
            state = .idle
            phaseRemaining = 6
        }
    }

    mutating func tick(now: ContinuousClock.Instant) -> TelemetryTick {
        let state = state(now: now)
        let seconds = max(RequestTimings.seconds(lastTick.duration(to: now)), 0.001)
        lastTick = now
        advanceSwap(state, seconds: seconds)
        let (layers, missed) = layerReadings(state, seconds: seconds)
        let readMiB = Double(missed) * Self.expertMiB
        totalReadMiB += readMiB
        let active = Self.slots - retiredSlots
        let pinned = 3_020.0
        let cache = Double(active) * Self.slotMiB
        let kv = Self.kvMiB(context)
        return TelemetryTick(
            tsMs: Int64((Date().timeIntervalSince1970 * 1000).rounded()),
            state: state,
            perf: .init(
                tokPerSec: state == .decoding
                    ? (decodeRate * (1 + jitter(0.04))).telemetryRounded(2) : 0,
                promptTokPerSec: state == .idle ? 0 : prefillRate.telemetryRounded(1),
                contextUsed: Int(context),
                // A quarter of what is read is read ahead.
                ssdDemandBytesPerSec: bytes(readMiB * 0.75 / seconds),
                ssdPrefetchBytesPerSec: bytes(readMiB * 0.25 / seconds),
                ssdDemandBytesTotal: UInt64(bytes(totalReadMiB * 0.75)),
                ssdPrefetchBytesTotal: UInt64(bytes(totalReadMiB * 0.25))),
            memory: .init(
                footprintBytes: bytes(pinned + cache + kv),
                pinnedNonExpertsBytes: bytes(pinned),
                expertCacheBytes: bytes(cache),
                kvCacheBytes: bytes(kv),
                swapUsedBytes: bytes(swapMiB),
                pressure: swapMiB > 350 ? .red : swapMiB > 60 ? .yellow : .green),
            layers: layers)
    }

    /// Swap fills while every third reply is written, and drains afterwards.
    private mutating func advanceSwap(_ state: TelemetryState, seconds: Double) {
        if state == .decoding, turn.isMultiple(of: 3) {
            swapMiB = min(460, swapMiB + 42 * seconds)
        } else {
            swapMiB = max(0, swapMiB - 70 * seconds)
        }
    }

    private mutating func layerReadings(_ state: TelemetryState, seconds: Double)
        -> (TelemetryTick.Layers, missed: Int) {
        var layers = TelemetryTick.Layers()
        layers.activeSlots = [Int](repeating: Self.slots - retiredSlots, count: Self.layerCount)
        var missed = 0
        for layer in 0..<Self.layerCount {
            var lookups = 0.0
            var missRate = 0.0
            var standInShare = 0.0
            switch state {
            case .idle: break
            case .prefill:
                // A chunk asks each layer for most of its 256 experts.
                lookups = 26 * seconds
                missRate = 0.55 + jitter(0.08)
            case .decoding:
                lookups = decodeRate * 8 * seconds
                missRate = (1 - Self.usualHitRate(layer)) * (1 + jitter(0.5))
                    + 0.002 * Double(retiredSlots)
                standInShare = 0.22 + 0.16 * (1 - abs(Double(layer) - 19.5) / 19.5) + jitter(0.05)
            }
            let asked = Int(lookups.rounded())
            let misses = min(asked, Int((lookups * missRate).rounded()))
            let standIns = min(asked - misses, Int((lookups * standInShare).rounded()))
            layers.exactHits.append(asked - misses - standIns)
            layers.hotrodStandins.append(standIns)
            layers.misses.append(misses)
            missed += misses
        }
        return (layers, missed)
    }

    /// Between `-size` and `size`.
    private mutating func jitter(_ size: Double) -> Double {
        Double.random(in: -size...size, using: &random)
    }
}

/// A small seeded generator (Steele, Lea and Flood's SplitMix64).
private struct SplitMix64: RandomNumberGenerator {
    private var state: UInt64

    init(seed: UInt64) { state = seed }

    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}

/// The backend behind `--mock-telemetry`: no model, so it answers every
/// generation with an error.
struct MockTelemetryBackend: ServerInferenceBackend {
    func generate(
        _ request: ValidatedChatRequest,
        onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
    ) async throws -> ServerCompletion {
        throw ServerRequestError.unsupportedOperation("generation under --mock-telemetry")
    }
}

extension TinyTitanHTTPServer {
    /// The server `--mock-telemetry` starts: every route is there, no model is
    /// loaded, and `/v1/telemetry` streams a simulated run.
    public static func mockTelemetry(dashboard: DashboardFiles? = nil) -> TinyTitanHTTPServer {
        TinyTitanHTTPServer(modelID: MockTelemetrySource.modelID, queueLimit: 1,
                            backend: MockTelemetryBackend(),
                            telemetry: TelemetryHub(source: MockTelemetrySource()),
                            dashboard: dashboard)
    }
}
