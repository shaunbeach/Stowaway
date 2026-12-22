import Foundation

/// A Stowaway server at one moment, from its `/metrics`.
struct ServerReading: Encodable, Equatable, Sendable {
    var port: Int
    var runID: String?
    var modelID: String?
    var running: Int?
    var queued: Int?
    var liveTokensPerSecond: Double?
    var footprintBytes: Int?
    var targetBytes: Int?
    var weightsBytes: Int?
    var expertCacheBytes: Int?
    var kvBytes: Int?
    var promptCacheBytes: Int?
    var visionBytes: Int?
    var otherBytes: Int?

    enum CodingKeys: String, CodingKey {
        case port, running, queued
        case runID = "run_id"
        case modelID = "model_id"
        case liveTokensPerSecond = "live_tok_s"
        case footprintBytes = "footprint_bytes"
        case targetBytes = "target_bytes"
        case weightsBytes = "weights_bytes"
        case expertCacheBytes = "expert_cache_bytes"
        case kvBytes = "kv_bytes"
        case promptCacheBytes = "prompt_cache_bytes"
        case visionBytes = "vision_bytes"
        case otherBytes = "other_bytes"
    }

    private struct Metrics: Decodable {
        struct Server: Decodable { var run_id: String? }
        struct Model: Decodable { var id: String? }
        struct Requests: Decodable { var running, queued: Int? }
        struct InFlight: Decodable { var decode_tok_s: Double? }
        struct Memory: Decodable {
            var footprint_mib, target_mib, weights_mib, expert_cache_mib, kv_mib: Double?
            var prompt_cache_ram_mib, vision_mib, other_mib: Double?
        }
        var object: String
        var server: Server?
        var model: Model?
        var requests: Requests?
        var in_flight: [InFlight]?
        var memory: Memory?
    }

    /// Nil for a document that is not a Stowaway server's.
    init?(port: Int, metrics: Data) {
        guard let found = try? JSONDecoder().decode(Metrics.self, from: metrics),
              found.object == "stowaway.metrics" else { return nil }
        func bytes(_ mib: Double?) -> Int? { mib.map { Int(($0 * 1_048_576).rounded()) } }
        let memory = found.memory
        self.port = port
        runID = found.server?.run_id
        modelID = found.model?.id
        running = found.requests?.running
        queued = found.requests?.queued
        liveTokensPerSecond = found.in_flight?.lazy.compactMap(\.decode_tok_s).first { $0 > 0 }
        footprintBytes = bytes(memory?.footprint_mib)
        targetBytes = bytes(memory?.target_mib).flatMap { $0 > 0 ? $0 : nil }
        weightsBytes = bytes(memory?.weights_mib)
        expertCacheBytes = bytes(memory?.expert_cache_mib)
        kvBytes = bytes(memory?.kv_mib)
        promptCacheBytes = bytes(memory?.prompt_cache_ram_mib)
        visionBytes = bytes(memory?.vision_mib)
        otherBytes = bytes(memory?.other_mib)
    }

    /// Asks the server on this Mac's `port`; nil when none answers in time.
    static func now(port: Int) async -> ServerReading? {
        guard let url = URL(string: "http://127.0.0.1:\(port)/metrics"),
              let (body, response) = try? await session.data(from: url),
              (response as? HTTPURLResponse)?.statusCode == 200 else { return nil }
        return ServerReading(port: port, metrics: body)
    }

    private static let session = {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.timeoutIntervalForRequest = 2
        configuration.timeoutIntervalForResource = 2
        // Never through a proxy: this is a question to this Mac.
        configuration.connectionProxyDictionary = [:]
        return URLSession(configuration: configuration)
    }()
}
