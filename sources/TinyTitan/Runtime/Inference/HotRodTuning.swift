import Foundation

/// Read-once feature switches for HotRod and the routed-expert cache.
///
/// The proven overhaul levers ship on by default with individual `=0` opt-outs
/// for diagnostics and bisecting. Experimental switches stay off unless opted in.
enum HotRodTuning {
    private static let env = ProcessInfo.processInfo.environment

    private static func flag(_ key: String, default defaultValue: Bool) -> Bool {
        if let raw = env[key], !raw.isEmpty {
            return raw != "0"
        }
        return defaultValue
    }

    /// Seed the expert cache from `PrefillExpertStager` buffers at the end of
    /// each prefill layer (0 extra SSD reads) and weight short prefills.
    static let prefillSeed: Bool = flag("TINYTITAN_PREFILL_SEED", default: true)

    /// Track rank-weighted Ghost-LFU on true pre-HotRod router picks and stop
    /// stand-ins from poisoning LFU counts and LRU recency.
    static let ghostLFU: Bool = flag("TINYTITAN_GHOST_LFU", default: true)

    /// Halve LFU counts every 256 decode steps per layer (`>> 1`).
    static let lfuDecay: Bool = flag("TINYTITAN_LFU_DECAY", default: true)

    /// Decouple speculative prefetch from demand `ParallelExpertReader`
    /// (`fetchDirect`), expose completed prefetches to HotRod, eliminate
    /// `matchedInFlightSkipped` duplicate reads, and launch prefetch after
    /// `routedCB.commit()`.
    static let decouplePrefetch: Bool = flag("TINYTITAN_DECOUPLE_PREFETCH", default: true)

    /// Per-layer EMA adoption threshold below which speculative prefetch
    /// throttles to 1-in-8 probe tokens. `TINYTITAN_PREFETCH_GATE=0` disables.
    static let prefetchGateThreshold: Float? = {
        if let raw = env["TINYTITAN_PREFETCH_GATE"], !raw.isEmpty {
            if raw == "0" { return nil }
            if raw == "1" { return 0.15 }
            if let v = Float(raw), v > 0, v < 1 { return v }
            return 0.15
        }
        return 0.15
    }()

    /// Probe layer 0's router from the token embedding inside `embedCB`.
    static let l0Prefetch: Bool = flag("TINYTITAN_L0_PREFETCH", default: true)

    /// Experimental (off by default): use `sigmoid(logit) + selection_bias`
    /// candidate selection and `4 * Δ(sigmoid + bias)` cost on
    /// `routerSigmoidBias` families (`TINYTITAN_HOTROD_SIGMOID_BIAS=1`).
    static let sigmoidBias: Bool = flag("TINYTITAN_HOTROD_SIGMOID_BIAS", default: false)

    /// Rescale Gemma 4 stand-in routing weights by
    /// `per_expert_scale[standIn] / per_expert_scale[orig]`.
    static let gemmaScale: Bool = flag("TINYTITAN_HOTROD_GEMMA_SCALE", default: true)

    /// Track decayed per-expert `ghostRegret` (`*= 0.985`) to prevent eternal
    /// substitution starvation via piggyback (`m >= 1`) and hard promotion
    /// thresholds.
    static let regretPromote: Bool = flag("TINYTITAN_REGRET_PROMOTE", default: true)

    /// Layer-level two-regime marginal-time planner matching the real SSD
    /// latency curve (`m -> 0` cliff vs `m >= 1` sunk-cost tightening + layer
    /// cumulative regret cap).
    static let knapsack: Bool = flag("TINYTITAN_HOTROD_KNAPSACK", default: true)

    /// Scale per-layer effective HotRod budget by `stride[L] / meanStride`
    /// (clamped `[0.75, 1.35]`) so larger, lower-damage late-layer experts
    /// absorb more substitutions than smaller early-layer experts.
    static let byteScale: Bool = flag("TINYTITAN_HOTROD_BYTE_SCALE", default: true)

    /// Fixed-point rank weights (`sum = 100` for top-8) used by both Ghost-LFU
    /// and prompt-aware prefill seeding.
    static let rankWeights: [Int] = [30, 20, 14, 10, 8, 7, 6, 5]

    @inline(__always)
    static func rankWeight(_ rank: Int) -> Int {
        rank < rankWeights.count ? rankWeights[rank] : 4
    }
}

/// Self-tuning per-layer prefetch adoption gate.
///
/// Tracks an exponential moving average of how often speculative prefetches
/// targeting each layer are actually adopted by the exact route (or used as a
/// stand-in). Layers whose adoption EMA falls below `threshold` (such as Qwen4
/// hyper-connection stream-switching transitions like L18->19) are throttled to
/// probe once every `probeInterval` tokens so they stop burning SSD bandwidth
/// while remaining able to recover if the workload shifts.
final class PrefetchLayerGate {
    let threshold: Float
    let alpha: Float
    let probeInterval: UInt32
    private var ema: [Float]
    private var skippedSinceProbe: [UInt32]
    private(set) var gatedSkips: UInt64 = 0

    init(numLayers: Int, threshold: Float, alpha: Float = 0.05, probeInterval: UInt32 = 8) {
        self.threshold = threshold
        self.alpha = alpha
        self.probeInterval = max(1, probeInterval)
        // Start optimistic so every layer gets explored before throttling.
        self.ema = [Float](repeating: max(0.5, threshold + 0.15), count: max(0, numLayers))
        self.skippedSinceProbe = [UInt32](repeating: 0, count: max(0, numLayers))
    }

    /// Returns whether to issue a speculative prefetch for `layer` on this step.
    func shouldPrefetch(layer: Int) -> Bool {
        guard layer >= 0 && layer < ema.count else { return true }
        if ema[layer] >= threshold {
            skippedSinceProbe[layer] = 0
            return true
        }
        skippedSinceProbe[layer] &+= 1
        if skippedSinceProbe[layer] >= probeInterval {
            skippedSinceProbe[layer] = 0
            return true
        }
        gatedSkips &+= 1
        return false
    }

    /// Records the outcome of speculative prefetch slots evaluated at `layer`.
    func recordOutcome(layer: Int, adopted: Int, wrong: Int) {
        guard layer >= 0 && layer < ema.count else { return }
        let total = adopted + wrong
        guard total > 0 else { return }
        let rate = Float(adopted) / Float(total)
        ema[layer] = (1 - alpha) * ema[layer] + alpha * rate
    }

    func adoptionEMA(for layer: Int) -> Float {
        guard layer >= 0 && layer < ema.count else { return 0 }
        return ema[layer]
    }
}
