import Synchronization

/// One layer's running totals for `GET /v1/telemetry`.
///
/// The forward pass adds to these with relaxed atomics: no lock, no
/// allocation, a few adds per layer and step, whether or not anyone is
/// watching. Nothing here is ever reset by a reader. A reader keeps the totals
/// it last saw and takes the difference, so it never writes to a counter the
/// decode thread is adding to.
public final class LayerTelemetry: Sendable {
    /// Expert lookups the cache answered. A HotRod stand-in is one of them
    /// (the stand-in is resident), as in `/metrics`.
    private let hits = Atomic<UInt64>(0)
    /// Expert lookups that needed an SSD read: cache misses, and the experts a
    /// long prefill chunk reads into staging buffers beside the cache.
    private let misses = Atomic<UInt64>(0)
    /// Lookups HotRod served with a resident stand-in.
    private let standIns = Atomic<UInt64>(0)
    /// Expert bytes read from the SSD because a step asked for them: cache
    /// misses, and what a long prefill chunk stages.
    private let demandBytesRead = Atomic<UInt64>(0)
    /// Expert bytes read ahead, on a guess that a step will ask for them.
    private let prefetchBytesRead = Atomic<UInt64>(0)
    /// Cache slots that hold memory now; falls and rises with elastic slots.
    private let activeSlots: Atomic<Int>
    /// Bytes one slot takes in this layer.
    let slotBytes: Int

    init(slots: Int, slotBytes: Int) {
        self.activeSlots = Atomic(slots)
        self.slotBytes = slotBytes
    }

    @inline(__always)
    func noteLookups(hits: Int, misses: Int) {
        if hits > 0 { self.hits.wrappingAdd(UInt64(hits), ordering: .relaxed) }
        if misses > 0 { self.misses.wrappingAdd(UInt64(misses), ordering: .relaxed) }
    }

    @inline(__always)
    func noteStandIns(_ count: Int) {
        if count > 0 { standIns.wrappingAdd(UInt64(count), ordering: .relaxed) }
    }

    @inline(__always)
    func noteBytesRead(_ count: UInt64, for purpose: ExpertReadPurpose) {
        switch purpose {
        case .demand: demandBytesRead.wrappingAdd(count, ordering: .relaxed)
        case .prefetch: prefetchBytesRead.wrappingAdd(count, ordering: .relaxed)
        }
    }

    func setActiveSlots(_ count: Int) {
        activeSlots.store(count, ordering: .relaxed)
    }

    public var snapshot: LayerTelemetrySnapshot {
        LayerTelemetrySnapshot(hits: hits.load(ordering: .relaxed),
                               misses: misses.load(ordering: .relaxed),
                               standIns: standIns.load(ordering: .relaxed),
                               demandBytesRead: demandBytesRead.load(ordering: .relaxed),
                               prefetchBytesRead: prefetchBytesRead.load(ordering: .relaxed),
                               activeSlots: activeSlots.load(ordering: .relaxed))
    }
}

/// `LayerTelemetry` as read at one moment. The fields are read one after the
/// other, so a snapshot taken mid-step may be a lookup apart between them.
public struct LayerTelemetrySnapshot: Sendable, Equatable {
    public var hits: UInt64 = 0
    public var misses: UInt64 = 0
    public var standIns: UInt64 = 0
    public var demandBytesRead: UInt64 = 0
    public var prefetchBytesRead: UInt64 = 0
    public var activeSlots = 0

    /// Lookups answered with the very expert the router chose. The counters
    /// are read one after the other, so stand-ins can be a step ahead of hits.
    public var exactHits: UInt64 { hits - min(standIns, hits) }

    public init(hits: UInt64 = 0, misses: UInt64 = 0, standIns: UInt64 = 0,
                demandBytesRead: UInt64 = 0, prefetchBytesRead: UInt64 = 0,
                activeSlots: Int = 0) {
        self.hits = hits
        self.misses = misses
        self.standIns = standIns
        self.demandBytesRead = demandBytesRead
        self.prefetchBytesRead = prefetchBytesRead
        self.activeSlots = activeSlots
    }

    /// What happened since `baseline`; the slots are the ones held now.
    public func subtracting(_ baseline: LayerTelemetrySnapshot) -> LayerTelemetrySnapshot {
        LayerTelemetrySnapshot(hits: hits &- baseline.hits,
                               misses: misses &- baseline.misses,
                               standIns: standIns &- baseline.standIns,
                               demandBytesRead: demandBytesRead &- baseline.demandBytesRead,
                               prefetchBytesRead: prefetchBytesRead &- baseline.prefetchBytesRead,
                               activeSlots: activeSlots)
    }

    /// Combines two consecutive intervals (e.g. multi-round tool turns); keeps
    /// the newer interval's `activeSlots`.
    public func adding(_ other: LayerTelemetrySnapshot) -> LayerTelemetrySnapshot {
        LayerTelemetrySnapshot(hits: hits &+ other.hits,
                               misses: misses &+ other.misses,
                               standIns: standIns &+ other.standIns,
                               demandBytesRead: demandBytesRead &+ other.demandBytesRead,
                               prefetchBytesRead: prefetchBytesRead &+ other.prefetchBytesRead,
                               activeSlots: other.activeSlots)
    }
}

/// Why expert bytes were read from the SSD.
public enum ExpertReadPurpose: Sendable {
    /// A step needs them: a cache miss or prefill staging.
    case demand
    /// Read ahead of the step that may need them.
    case prefetch
}

/// A loaded model's counters for `GET /v1/telemetry`. Owned by the `Model`, so
/// they outlive a layer's streamer being closed and reopened, and go when the
/// model is released.
public final class ModelTelemetry: Sendable {
    public let layers: [LayerTelemetry]
    private let kvBytesHeld = Atomic<Int>(0)
    private let contextPosition = Atomic<Int>(0)

    init(layers: [LayerTelemetry]) {
        self.layers = layers
    }

    /// Bytes the K/V cache and the sparse indexer's key caches hold.
    public var kvBytes: Int { kvBytesHeld.load(ordering: .relaxed) }
    /// Tokens in the K/V cache, as of the last step.
    public var contextTokens: Int { contextPosition.load(ordering: .relaxed) }
    /// Bytes of the expert slots that hold memory now.
    public var expertCacheBytes: Int {
        layers.reduce(0) { $0 + $1.snapshot.activeSlots * $1.slotBytes }
    }

    func setKVBytes(_ count: Int) { kvBytesHeld.store(count, ordering: .relaxed) }
    func setContextTokens(_ count: Int) { contextPosition.store(count, ordering: .relaxed) }
}

extension Model {
    /// Counters for every layer, starting from the planned slots. A layer with
    /// a dense FFN streams no experts and reports no slots.
    static func makeTelemetry(config: ArchConfig, layout: PackedExpertsLayout,
                              slotCounts: [Int]) -> ModelTelemetry {
        ModelTelemetry(layers: (0..<config.numLayers).map { layer in
            guard !config.layerHasDenseFFN(layer),
                  layout.layers.indices.contains(layer),
                  slotCounts.indices.contains(layer),
                  !layout.layers[layer].experts.isEmpty else {
                return LayerTelemetry(slots: 0, slotBytes: 0)
            }
            return LayerTelemetry(slots: slotCounts[layer],
                                  slotBytes: Int(layout.layers[layer].expertStride))
        })
    }
}

extension RealForwardRunner {
    /// Called right after every `reserve`, before the step's work: publishes
    /// what the K/V stores hold, then lets the expert cache follow
    /// (`adjustElasticExpertSlots`). The sizes are summed only when a store
    /// was resized, two counters compared otherwise.
    func noteStoresReserved() {
        if let kv {
            let signature = (kv: kv.resizeCount, indexer: qsaIndexer?.reservedTokens ?? 0)
            if signature != telemetryKVSignature {
                telemetryKVSignature = signature
                model.telemetry.setKVBytes(kvAllocatedBytes)
            }
            model.telemetry.setContextTokens(kv.position)
        }
        adjustElasticExpertSlots()
    }

    /// The loaded model's per-layer counters.
    public var telemetry: ModelTelemetry { model.telemetry }

    /// HotRod's stand-in budget in force; nil when HotRod is off.
    public var activeHotRodBudget: Float? { hotrodMode ? hotrodBudget : nil }
    /// Whether the expert cache gives slots back as the K/V grows.
    public var elasticExpertSlotsEnabled: Bool { elasticSlots != nil }
}
