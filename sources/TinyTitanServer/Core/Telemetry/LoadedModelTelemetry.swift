import Foundation
import Synchronization
import TinyTitan

/// The loaded model as telemetry describes it. The session publishes one at
/// load, as it does the memory ledger: one process serves one model at a time.
final class LoadedModelTelemetry: Sendable {
    let model: TelemetryInit.Model
    let config: TelemetryInit.Config
    /// Weights and the vision encoder: what stays resident beside the expert
    /// cache and the K/V.
    let pinnedBytes: Int
    /// Weak, so telemetry never keeps a released model's counters and can tell
    /// that it has gone.
    weak let counters: ModelTelemetry?
    /// What only a telemetry record needs.
    let details: LoadedModelDetails?

    init(model: TelemetryInit.Model, config: TelemetryInit.Config, pinnedBytes: Int,
         counters: ModelTelemetry, details: LoadedModelDetails? = nil) {
        self.details = details
        self.model = model
        self.config = config
        self.pinnedBytes = pinnedBytes
        self.counters = counters
    }

    private static let shared = Mutex<(generation: Int, loaded: LoadedModelTelemetry?)>((0, nil))

    /// The model loaded last, if any, and how many have been loaded.
    static var current: (generation: Int, loaded: LoadedModelTelemetry?) { shared.withLock { $0 } }

    static func publish(_ loaded: LoadedModelTelemetry) {
        shared.withLock { $0 = ($0.generation + 1, loaded) }
    }

    /// Clears the loaded model when it unloads or switches to a backend that
    /// does not publish expert telemetry (e.g. the CPU engine), bumping the
    /// generation so live SSE subscribers drop stale model metadata.
    static func clear() {
        shared.withLock { $0 = ($0.generation + 1, nil) }
    }

    static func publish(name: String, arch: ArchConfig, slotsPerLayer: [Int], maxContext: Int,
                        runner: RealForwardRunner, ledger: ServerMemoryLedger,
                        counters: ModelTelemetry, details: LoadedModelDetails) {
        publish(LoadedModelTelemetry(
            model: TelemetryInit.Model(
                name: name,
                architecture: TelemetryArchitecture.name(arch.family),
                numLayers: arch.numLayers,
                numExperts: arch.numExperts,
                activeExperts: arch.topKExperts,
                layerTypes: TelemetryArchitecture.layerTypes(arch)),
            config: TelemetryInit.Config(
                // Through the decimal text, so a budget of 0.04 is not sent as
                // 0.03999999910593033.
                hotrodBudget: runner.activeHotRodBudget.flatMap { Double("\($0)") },
                elasticSlots: runner.elasticExpertSlotsEnabled,
                ramCapBytes: ledger.targetBytes,
                maxContext: maxContext,
                slotsPerLayer: slotsPerLayer),
            pinnedBytes: ledger.residentWeightBytes + ledger.visionBytes,
            counters: counters,
            details: details))
    }
}

/// The names telemetry gives an architecture and its layers.
enum TelemetryArchitecture {
    static func name(_ family: ModelFamily) -> String {
        switch family {
        // Qwen3.8-Flash-Next and Qwen4 35B-A3B are one architecture.
        case .qwen38flash, .qwen38flashMTP: "qwen4_moe"
        case .qwen36, .qwen36MTP: "qwen36_moe"
        case .qwen35Dense: "qwen35_dense"
        case .gemma4: "gemma4_moe"
        case .lfm2moe: "lfm2_moe"
        case .flint: "flint_moe"
        case .maxwell: "maxwell_moe"
        case .inkling2: "inkling_moe"
        }
    }

    /// The layers whose experts the Inkling 2 checkpoint ships as MXFP8; the
    /// ones before are NVFP4. An install may have re-quantized them.
    static let inklingMXFP8Layers = 20..<24

    /// One label per layer: what kind of attention it runs, or for Inkling 2
    /// whether the core loop repeats it. Every other family is plain `moe`.
    static func layerTypes(_ arch: ArchConfig) -> [String] {
        let layers = 0..<arch.numLayers
        switch arch.family {
        case .qwen38flash, .qwen38flashMTP:
            return layers.map { arch.layerIsLinear($0) ? "deltanet" : "qsa" }
        case .gemma4:
            return layers.map { arch.layerIsFull($0) ? "global" : "sliding" }
        case .inkling2:
            var visits = [Int](repeating: 0, count: arch.numLayers)
            for visit in arch.executionVisits { visits[visit.layer] += 1 }
            return layers.map {
                inklingMXFP8Layers.contains($0) ? "mxfp8_tail" : visits[$0] > 1 ? "looped" : "unique"
            }
        default:
            return [String](repeating: "moe", count: arch.numLayers)
        }
    }
}
