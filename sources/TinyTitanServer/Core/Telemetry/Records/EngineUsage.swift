import Foundation
import TinyTitan

/// What one request cost the engine: the difference between the runner's
/// lifetime counters when it began and when it ended, however it ended.
struct EngineUsage: Sendable {
    /// The model that served it, which names the run it belongs to.
    var loaded: LoadedModelTelemetry?
    var layers: [LayerTelemetrySnapshot]
    /// The router's choices while writing; nil when requests share the runner.
    var routes: [RouteUsage.Layer]?
    var streaming: ExpertStreamingStatistics
    var prefetchIssued: UInt64
    var prefetchUsed: UInt64
    /// Milliseconds by stage. The stages overlap: do not add them up.
    var stageMilliseconds: [String: Double]
    /// SSD time that nothing else hid; measured under TINYTITAN_RUNNER_STATS only.
    var exposedLoadMilliseconds: Double?
    var kvBytes: Int
    var expertCacheBytes: Int
}
