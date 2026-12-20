import Foundation

/// What the server is doing, as `event: tick` names it.
enum TelemetryState: String, Codable, Sendable {
    case idle, prefill, decoding
}

/// `event: init`: the model, its settings and the Mac. Sent to each client as
/// it connects, and again if another model is loaded while it is connected.
/// Every `_gb` is GiB and every `_mb` MiB, as in the rest of the server.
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
        var ramCapGB: Double?
        var maxContext: Int
        var slotsPerLayer: [Int]

        enum CodingKeys: String, CodingKey {
            case hotrodBudget = "hotrod_budget"
            case elasticSlots = "elastic_slots"
            case ramCapGB = "ram_cap_gb"
            case maxContext = "max_context"
            case slotsPerLayer = "slots_per_layer"
        }

        /// Written out so an absent value is `null`: the synthesized encoder
        /// drops the key, and a client would have to handle both.
        func encode(to encoder: any Encoder) throws {
            var container = encoder.container(keyedBy: CodingKeys.self)
            try container.encode(hotrodBudget, forKey: .hotrodBudget)
            try container.encode(elasticSlots, forKey: .elasticSlots)
            try container.encode(ramCapGB, forKey: .ramCapGB)
            try container.encode(maxContext, forKey: .maxContext)
            try container.encode(slotsPerLayer, forKey: .slotsPerLayer)
        }
    }

    struct Hardware: Codable, Sendable, Equatable {
        var totalRAMGB: Double
        var wiredLimitGB: Double

        enum CodingKeys: String, CodingKey {
            case totalRAMGB = "total_ram_gb"
            case wiredLimitGB = "wired_limit_gb"
        }
    }

    var schemaVersion = 1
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
        var ssdReadMBPerSec = 0.0
        var ssdReadTotalMB = 0.0

        enum CodingKeys: String, CodingKey {
            case tokPerSec = "tok_per_sec"
            case promptTokPerSec = "prompt_tok_per_sec"
            case contextUsed = "context_used"
            case ssdReadMBPerSec = "ssd_read_mb_s"
            case ssdReadTotalMB = "ssd_read_total_mb"
        }
    }

    struct Memory: Codable, Sendable, Equatable {
        var wiredGB = 0.0
        var pinnedNonExpertsGB = 0.0
        var expertCacheGB = 0.0
        var kvCacheGB = 0.0
        var swapUsedMB = 0.0
        var pressure = Pressure.green

        enum CodingKeys: String, CodingKey {
            case wiredGB = "wired_gb"
            case pinnedNonExpertsGB = "pinned_non_experts_gb"
            case expertCacheGB = "expert_cache_gb"
            case kvCacheGB = "kv_cache_gb"
            case swapUsedMB = "swap_used_mb"
            case pressure
        }
    }

    struct Layers: Codable, Sendable, Equatable {
        var activeSlots: [Int] = []
        var hitRate: [Double] = []
        /// What `hitRate` is a share of. With it ticks can be added up: the
        /// rate over several is 1 - misses / lookups, each summed.
        var lookups: [Int] = []
        var ssdMisses: [Int] = []
        var hotrodStandins: [Int] = []

        enum CodingKeys: String, CodingKey {
            case activeSlots = "active_slots"
            case hitRate = "hit_rate"
            case lookups
            case ssdMisses = "ssd_misses"
            case hotrodStandins = "hotrod_standins"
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

func telemetryGiB(_ bytes: Int) -> Double {
    (Double(bytes) / 1_073_741_824).telemetryRounded(2)
}
