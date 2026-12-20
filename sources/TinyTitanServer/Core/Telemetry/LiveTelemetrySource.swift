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
                config: .init(hotrodBudget: nil, elasticSlots: false, ramCapGB: nil,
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
        let (layers, bytesRead, totalBytes) = traffic.advance(
            to: counters?.layers.map(\.snapshot) ?? [])
        let kvBytes = counters?.kvBytes ?? 0
        return TelemetryTick(
            tsMs: Int64((Date().timeIntervalSince1970 * 1000).rounded()),
            state: Self.state(of: running),
            perf: .init(
                tokPerSec: rates.tokensPerSecond(running, now: now).telemetryRounded(2),
                promptTokPerSec: (running.last?.promptTokensPerSecond ?? 0).telemetryRounded(1),
                contextUsed: running.last.map(\.contextTokens) ?? counters?.contextTokens ?? 0,
                ssdReadMBPerSec: (Double(bytesRead) / 1_048_576 / seconds).telemetryRounded(1),
                ssdReadTotalMB: (Double(totalBytes) / 1_048_576).telemetryRounded(1)),
            memory: .init(
                wiredGB: (max(0, ProcessMemory.physFootprintMiB()) / 1024).telemetryRounded(2),
                pinnedNonExpertsGB: counters == nil ? 0 : telemetryGiB(loaded?.pinnedBytes ?? 0),
                expertCacheGB: telemetryGiB(counters?.expertCacheBytes ?? 0),
                kvCacheGB: telemetryGiB(kvBytes),
                swapUsedMB: HostTelemetry.swapUsedMiB().telemetryRounded(1),
                pressure: HostTelemetry.pressure()),
            layers: layers)
    }
}

/// Turns the running per-layer totals into what happened since the last tick.
struct ExpertTrafficDeltas {
    private var previous: [LayerTelemetrySnapshot]
    private var hitRate: [Double]

    init(from baseline: [LayerTelemetrySnapshot]) {
        previous = baseline
        hitRate = baseline.map { Self.rate(hits: $0.hits, misses: $0.misses) ?? 0 }
    }

    private static func rate(hits: UInt64, misses: UInt64) -> Double? {
        let lookups = hits &+ misses
        return lookups == 0 ? nil : (Double(hits) / Double(lookups)).telemetryRounded(4)
    }

    /// A layer with no lookups since the last tick keeps its last hit rate:
    /// 0 would read as every lookup missing.
    mutating func advance(to current: [LayerTelemetrySnapshot])
        -> (layers: TelemetryTick.Layers, bytesRead: UInt64, totalBytes: UInt64) {
        if previous.count != current.count {
            previous = [LayerTelemetrySnapshot](repeating: .init(), count: current.count)
            hitRate = [Double](repeating: 0, count: current.count)
        }
        var layers = TelemetryTick.Layers()
        var bytesRead: UInt64 = 0
        var totalBytes: UInt64 = 0
        for (index, now) in current.enumerated() {
            let before = previous[index]
            let misses = now.misses &- before.misses
            let hits = now.hits &- before.hits
            if let rate = Self.rate(hits: hits, misses: misses) {
                hitRate[index] = rate
            }
            layers.lookups.append(Int(clamping: hits &+ misses))
            layers.activeSlots.append(now.activeSlots)
            layers.ssdMisses.append(Int(clamping: misses))
            layers.hotrodStandins.append(Int(clamping: now.standIns &- before.standIns))
            bytesRead &+= now.bytesRead &- before.bytesRead
            totalBytes &+= now.bytesRead
        }
        layers.hitRate = hitRate
        previous = current
        return (layers, bytesRead, totalBytes)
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
