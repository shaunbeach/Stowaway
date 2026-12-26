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

    /// Combines consecutive rounds of one request (e.g. a multi-round memory
    /// tool turn) so earlier rounds' hits, misses, SSD reads and stages are not
    /// overwritten by the final round.
    func merging(_ next: EngineUsage) -> EngineUsage {
        let mergedLayers: [LayerTelemetrySnapshot] = layers.count == next.layers.count
            ? zip(layers, next.layers).map { $0.adding($1) }
            : next.layers
        var mergedStages = stageMilliseconds
        for (key, value) in next.stageMilliseconds {
            mergedStages[key, default: 0] += value
        }
        let mergedExposed: Double? = switch (exposedLoadMilliseconds, next.exposedLoadMilliseconds) {
        case (let a?, let b?): a + b
        case (let a?, nil): a
        case (nil, let b?): b
        case (nil, nil): nil
        }
        return EngineUsage(
            loaded: next.loaded ?? loaded,
            layers: mergedLayers,
            routes: next.routes ?? routes,
            streaming: streaming.adding(next.streaming),
            prefetchIssued: prefetchIssued &+ next.prefetchIssued,
            prefetchUsed: prefetchUsed &+ next.prefetchUsed,
            stageMilliseconds: mergedStages,
            exposedLoadMilliseconds: mergedExposed,
            kvBytes: next.kvBytes,
            expertCacheBytes: next.expertCacheBytes)
    }
}
