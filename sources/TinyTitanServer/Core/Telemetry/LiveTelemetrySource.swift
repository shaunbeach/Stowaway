import Foundation
import TinyTitan

/// Telemetry of the running engine: the counters the forward pass keeps, the
/// generations in progress, this process's memory and the Mac's.
struct LiveTelemetrySource: TelemetrySource {
    let inFlight: InFlightGenerations
    /// The server's model id, or nil when it routes between models and each
    /// one goes by its own.
    let modelID: String?
    /// Reported until a model is loaded.
    let maximumContext: Int

    var modelGeneration: Int { LoadedModelTelemetry.current.generation }

    func makeInit() -> TelemetryInit {
        let hardware = HostTelemetry.hardware()
        guard let loaded = LoadedModelTelemetry.current.loaded else {
            // Nothing loaded yet (--lazy-load), or the CPU engine, which
            // streams no experts.
            return TelemetryInit(
                model: .init(name: modelID ?? "", architecture: "unknown", numLayers: 0,
                             numExperts: 0, activeExperts: 0, layerTypes: []),
                config: .init(hotrodBudget: nil, elasticSlots: false, ramCapBytes: nil,
                              maxContext: maximumContext, slotsPerLayer: []),
                hardware: hardware)
        }
        var model = loaded.model
        if let modelID { model.name = modelID }
        return TelemetryInit(model: model, config: loaded.config, hardware: hardware)
    }

    func makeSampler(now: ContinuousClock.Instant) -> any TelemetrySampler {
        LiveTelemetrySampler(inFlight: inFlight, now: now)
    }
}

struct LiveTelemetrySampler: TelemetrySampler {
    private let inFlight: InFlightGenerations
    private var traffic: ExpertTrafficDeltas
    private var rates = TokenRates()
    private var generation: Int
    private var lastTick: ContinuousClock.Instant

    init(inFlight: InFlightGenerations, now: ContinuousClock.Instant) {
        self.inFlight = inFlight
        let (generation, loaded) = LoadedModelTelemetry.current
        self.generation = generation
        traffic = ExpertTrafficDeltas(from: loaded?.counters?.layers.map(\.snapshot) ?? [])
        lastTick = now
    }

    func state(now: ContinuousClock.Instant) -> TelemetryState {
        Self.state(of: inFlight.snapshots())
    }

    /// A request that is not writing yet (preparing, waiting for a model to
    /// load, reading its prompt) is `prefill`.
    static func state(of running: [GenerationProgress.Snapshot]) -> TelemetryState {
        if running.isEmpty { return .idle }
        return running.contains { $0.firstTokenAt != nil } ? .decoding : .prefill
    }

    mutating func tick(now: ContinuousClock.Instant) -> TelemetryTick {
        let running = inFlight.snapshots()
        let (current, loaded) = LoadedModelTelemetry.current
        let counters = loaded?.counters
        if current != generation {
            generation = current
            traffic = ExpertTrafficDeltas(from: [])
        }
        let seconds = max(RequestTimings.seconds(lastTick.duration(to: now)), 0.001)
        lastTick = now
        let read = traffic.advance(to: counters?.layers.map(\.snapshot) ?? [])
        func perSecond(_ bytes: UInt64) -> Int { Int((Double(bytes) / seconds).rounded()) }
        let kvBytes = counters?.kvBytes ?? 0
        return TelemetryTick(
            tsMs: Int64((Date().timeIntervalSince1970 * 1000).rounded()),
            state: Self.state(of: running),
            perf: .init(
                tokPerSec: rates.tokensPerSecond(running, now: now).telemetryRounded(2),
                promptTokPerSec: (running.last?.promptTokensPerSecond ?? 0).telemetryRounded(1),
                contextUsed: running.last.map(\.contextTokens) ?? counters?.contextTokens ?? 0,
                ssdDemandBytesPerSec: perSecond(read.demandBytes),
                ssdPrefetchBytesPerSec: perSecond(read.prefetchBytes),
                ssdDemandBytesTotal: read.totalDemandBytes,
                ssdPrefetchBytesTotal: read.totalPrefetchBytes),
            memory: .init(
                footprintBytes: Int(max(0, ProcessMemory.physFootprintMiB()) * 1_048_576),
                pinnedNonExpertsBytes: counters == nil ? 0 : loaded?.pinnedBytes ?? 0,
                expertCacheBytes: counters?.expertCacheBytes ?? 0,
                kvCacheBytes: kvBytes,
                swapUsedBytes: HostTelemetry.swapUsedBytes(),
                pressure: HostTelemetry.pressure()),
            layers: read.layers)
    }
}

/// Turns the running per-layer totals into what happened since the last tick.
struct ExpertTrafficDeltas {
    struct Reading {
        var layers = TelemetryTick.Layers()
        var demandBytes: UInt64 = 0
        var prefetchBytes: UInt64 = 0
        var totalDemandBytes: UInt64 = 0
        var totalPrefetchBytes: UInt64 = 0
    }

    private var previous: [LayerTelemetrySnapshot]

    init(from baseline: [LayerTelemetrySnapshot]) { previous = baseline }

    mutating func advance(to current: [LayerTelemetrySnapshot]) -> Reading {
        if previous.count != current.count {
            previous = [LayerTelemetrySnapshot](repeating: .init(), count: current.count)
        }
        var reading = Reading()
        for (now, before) in zip(current, previous) {
            let since = now.subtracting(before)
            reading.layers.activeSlots.append(now.activeSlots)
            reading.layers.exactHits.append(Int(clamping: since.exactHits))
            reading.layers.hotrodStandins.append(Int(clamping: since.standIns))
            reading.layers.misses.append(Int(clamping: since.misses))
            reading.demandBytes &+= since.demandBytesRead
            reading.prefetchBytes &+= since.prefetchBytesRead
            reading.totalDemandBytes &+= now.demandBytesRead
            reading.totalPrefetchBytes &+= now.prefetchBytesRead
        }
        previous = current
        return reading
    }
}

/// Writing speed over the last few seconds, per generation, added up.
///
/// A tick holds about six tokens, so counting them per tick would jump by a
/// sixth from one to the next. This divides the tokens of a longer window by
/// the time between its first and last token.
struct TokenRates {
    private static let window = Duration.seconds(2)
    /// Without a new token for this long, the speed is 0.
    private static let stall = Duration.seconds(5)
    private var samples: [String: [(tokens: Int, at: ContinuousClock.Instant)]] = [:]

    mutating func tokensPerSecond(_ running: [GenerationProgress.Snapshot],
                                  now: ContinuousClock.Instant) -> Double {
        let live = Set(running.map(\.id))
        samples = samples.filter { live.contains($0.key) }
        var total = 0.0
        for generation in running {
            guard let first = generation.firstTokenAt, let last = generation.lastTokenAt else { continue }
            var seen = samples[generation.id] ?? [(1, first)]
            if generation.generated > seen[seen.count - 1].tokens {
                seen.append((generation.generated, last))
            }
            while seen.count > 2, seen[1].at.duration(to: last) >= Self.window { seen.removeFirst() }
            samples[generation.id] = seen
            let (from, to) = (seen[0], seen[seen.count - 1])
            let seconds = RequestTimings.seconds(from.at.duration(to: to.at))
            if seconds > 0, last.duration(to: now) < Self.stall {
                total += Double(to.tokens - from.tokens) / seconds
            }
        }
        return total
    }
}
