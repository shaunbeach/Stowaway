import Foundation

/// What the server is doing, as `event: tick` names it.
enum TelemetryState: String, Codable, Sendable {
    case idle, prefill, decoding
}

/// `event: init`: the model, its settings and the Mac. Sent to each client as
/// it connects, and again if another model is loaded while it is connected.
/// Sizes are bytes and times milliseconds, as in the telemetry records.
struct TelemetryInit: Codable, Sendable, Equatable {
    struct Model: Codable, Sendable, Equatable {
        var name: String
        var architecture: String
        var numLayers: Int
        var numExperts: Int
        var activeExperts: Int
        var layerTypes: [String]

        enum CodingKeys: String, CodingKey {
            case name, architecture
            case numLayers = "num_layers"
            case numExperts = "num_experts"
            case activeExperts = "active_experts"
            case layerTypes = "layer_types"
        }
    }

    struct Config: Codable, Sendable, Equatable {
        /// Nil, and `null` on the wire, when HotRod is off.
        var hotrodBudget: Double?
        var elasticSlots: Bool
        /// Nil, and `null` on the wire, without a `--ram-budget` target.
        var ramCapBytes: Int?
        var maxContext: Int
        var slotsPerLayer: [Int]

        enum CodingKeys: String, CodingKey {
            case hotrodBudget = "hotrod_budget"
            case elasticSlots = "elastic_slots"
            case ramCapBytes = "ram_cap_bytes"
            case maxContext = "max_context"
            case slotsPerLayer = "slots_per_layer"
        }

        /// Written out so an absent value is `null`: the synthesized encoder
        /// drops the key, and a client would have to handle both.
        func encode(to encoder: any Encoder) throws {
            var container = encoder.container(keyedBy: CodingKeys.self)
            try container.encode(hotrodBudget, forKey: .hotrodBudget)
            try container.encode(elasticSlots, forKey: .elasticSlots)
            try container.encode(ramCapBytes, forKey: .ramCapBytes)
            try container.encode(maxContext, forKey: .maxContext)
            try container.encode(slotsPerLayer, forKey: .slotsPerLayer)
        }
    }

    struct Hardware: Codable, Sendable, Equatable {
        var totalRAMBytes: Int
        var wiredLimitBytes: Int

        enum CodingKeys: String, CodingKey {
            case totalRAMBytes = "total_ram_bytes"
            case wiredLimitBytes = "wired_limit_bytes"
        }
    }

    /// 2: bytes instead of GiB and MiB, demand and prefetch reads apart, exact
    /// hits instead of a hit rate, and the footprint under its own name.
    var schemaVersion = 2
    var model: Model
    var config: Config
    var hardware: Hardware

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case model, config, hardware
    }
}

/// `event: tick`: one reading. Counts under `layers` are since the tick before.
struct TelemetryTick: Codable, Sendable, Equatable {
    enum Pressure: String, Codable, Sendable {
        case green, yellow, red
    }

    struct Perf: Codable, Sendable, Equatable {
        var tokPerSec = 0.0
        var promptTokPerSec = 0.0
        var contextUsed = 0
        /// Since the tick before, a second.
        var ssdDemandBytesPerSec = 0
        var ssdPrefetchBytesPerSec = 0
        /// Since the model was loaded.
        var ssdDemandBytesTotal: UInt64 = 0
        var ssdPrefetchBytesTotal: UInt64 = 0

        enum CodingKeys: String, CodingKey {
            case tokPerSec = "tok_per_sec"
            case promptTokPerSec = "prompt_tok_per_sec"
            case contextUsed = "context_used"
            case ssdDemandBytesPerSec = "ssd_demand_bytes_per_sec"
            case ssdPrefetchBytesPerSec = "ssd_prefetch_bytes_per_sec"
            case ssdDemandBytesTotal = "ssd_demand_bytes_total"
            case ssdPrefetchBytesTotal = "ssd_prefetch_bytes_total"
        }
    }

    struct Memory: Codable, Sendable, Equatable {
        /// The process's memory footprint, the figure Activity Monitor shows.
        var footprintBytes = 0
        var pinnedNonExpertsBytes = 0
        var expertCacheBytes = 0
        var kvCacheBytes = 0
        var swapUsedBytes = 0
        var pressure = Pressure.green

        enum CodingKeys: String, CodingKey {
            case footprintBytes = "footprint_bytes"
            case pinnedNonExpertsBytes = "pinned_non_experts_bytes"
            case expertCacheBytes = "expert_cache_bytes"
            case kvCacheBytes = "kv_cache_bytes"
            case swapUsedBytes = "swap_used_bytes"
            case pressure
        }
    }

    struct Layers: Codable, Sendable, Equatable {
        var activeSlots: [Int] = []
        /// Every lookup is one of these three, so ticks can be added up and any
        /// rate worked out from the sums.
        var exactHits: [Int] = []
        var hotrodStandins: [Int] = []
        var misses: [Int] = []

        enum CodingKeys: String, CodingKey {
            case activeSlots = "active_slots"
            case exactHits = "exact_hits"
            case hotrodStandins = "hotrod_standins"
            case misses
        }
    }

    var tsMs: Int64
    var state: TelemetryState
    var perf = Perf()
    var memory = Memory()
    var layers = Layers()

    enum CodingKeys: String, CodingKey {
        case tsMs = "ts_ms"
        case state, perf, memory, layers
    }
}

enum TelemetryFrame {
    static let keepAlive = Data(": keep-alive\n\n".utf8)

    /// One SSE event. Nil only if a value cannot be written as JSON, which the
    /// rounding in `telemetryRounded` rules out.
    static func encode(_ event: String, _ payload: some Encodable) -> Data? {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        guard let json = try? encoder.encode(payload) else { return nil }
        var frame = Data("event: \(event)\ndata: ".utf8)
        frame.append(json)
        frame.append(Data("\n\n".utf8))
        return frame
    }
}

extension Double {
    /// Rounded for the wire; a value JSON cannot hold (NaN, infinity) is 0.
    func telemetryRounded(_ places: Int) -> Double {
        guard isFinite else { return 0 }
        var scale = 1.0
        for _ in 0..<places { scale *= 10 }
        let scaled = (self * scale).rounded()
        return scaled.isFinite ? scaled / scale : self
    }
}
