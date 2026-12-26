import Foundation

/// How a model's routed-expert cache slots are shared between its layers.
///
/// The RAM budget fixes the total (`base` slots a layer, times the layer
/// count); the layout only decides where they go. Layers do not reuse experts
/// equally: on Ornith 1.5 4-bit at 96 slots, a 767-token decode missed 2-3
/// experts a token in each of layers 0-3 and 0.3-0.9 in most middle layers,
/// on an essay and on a code prompt alike. Moving slots from the middle to
/// the start and the end of the stack cut misses 9.0% (essay) and 4.8% (code)
/// in a trace replay of the cache's own eviction rule, at the same total.
///
/// Which experts are resident never changes what is computed -- a miss is
/// read from the SSD into a slot before it is used -- so the layout cannot
/// change output, only how often a layer waits for the SSD.
public enum ExpertSlotLayout: String, Sendable, Equatable {
    /// Every layer gets `base` slots.
    case uniform
    /// The first three layers get 2x the base, the next three and the last
    /// layer 1.4x, and the remaining layers share what is left equally. Fitted
    /// to the Qwen 3.6 35B-A3B family (Ornith 1.5, measured); the other
    /// installs of that family share its geometry and take it by inference.
    case earlyHeavy = "early-heavy"
    /// Sensitivity- and byte-budgeted 40-layer profile (`S2-balanced`) fitted
    /// to Qwen4 35B-A3B UD-Q4_K_M at 96-slot-class budgets: shifts slots out
    /// of wider, lower-damage late layers (L32-39, 2.31 MB) and high-hit
    /// layers into narrower, high-damage early/mid layers (L0, L2, L14, L18)
    /// while staying within the uniform base's total memory budget.
    case qwen4Sensitivity = "qwen4-sensitivity"

    /// Below this base the middle layers would drop too far for prefill's
    /// tiles and a top-k plan, so small budgets stay uniform.
    static let minimumBaseForEarlyHeavy = 48
    /// Below this base (e.g. 64-slot runs) Qwen4 stays uniform so narrow
    /// layers do not squeeze below their working set.
    static let minimumBaseForQwen4Sensitivity = 80
    static let granularity = 8

    /// Measured 40-layer `S2-balanced` slot counts for Qwen4 35B-A3B UD-Q4_K_M
    /// at a 96-slot base (7,557.48 MB vs 7,562.33 MB uniform-96: -4.85 MB,
    /// +8 net slots because L0-7/L8-31 slots are narrower than L32-39).
    static let qwen4Sensitivity96: [Int] = [
        144, 112, 128,  96, 104,  96,  72,  72, 104, 104,
         72,  96, 104, 120, 152,  80,  88, 112, 144,  64,
         64, 104, 120, 112,  64,  72, 112,  72,  88,  80,
         96,  72,  80,  88,  88,  96,  88,  88,  96, 104,
    ]

    /// TINYTITAN_SLOT_LAYOUT=uniform turns the layout off for an A/B.
    static func environmentOverride(
        _ environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> ExpertSlotLayout? {
        environment["TINYTITAN_SLOT_LAYOUT"].flatMap(ExpertSlotLayout.init(rawValue:))
    }

    /// Slots for each of `layers` layers. Total memory never exceeds what
    /// `base` slots a layer would take (measured in bytes when `slotBytes` is
    /// provided, or total slot count when nil), and no layer gets more than
    /// `maxPerLayer` (its expert count): a slot past that could never hold
    /// anything.
    public func slotCounts(base: Int, layers: Int, maxPerLayer: Int = .max,
                           slotBytes: [Int]? = nil) -> [Int] {
        guard layers > 0 else { return [] }
        // Never more slots than a layer has experts (LFM2 routes over 64):
        // the surplus would be allocated and never filled.
        let uniform = [Int](repeating: min(base, maxPerLayer), count: layers)
        switch self {
        case .uniform:
            return uniform
        case .earlyHeavy:
            return Self.earlyHeavyCounts(base: base, layers: layers,
                                         maxPerLayer: maxPerLayer, uniform: uniform)
        case .qwen4Sensitivity:
            return Self.qwen4SensitivityCounts(base: base, layers: layers,
                                               maxPerLayer: maxPerLayer,
                                               slotBytes: slotBytes, uniform: uniform)
        }
    }

    private static func earlyHeavyCounts(base: Int, layers: Int, maxPerLayer: Int,
                                         uniform: [Int]) -> [Int] {
        guard base >= Self.minimumBaseForEarlyHeavy, layers >= 8, base < maxPerLayer else {
            return uniform
        }
        let step = Self.granularity
        let budget = base * layers
        var boosts: [Int: Double] = [layers - 1: 1.4]
        for layer in 0..<3 { boosts[layer] = 2.0 }
        for layer in 3..<6 { boosts[layer] = 1.4 }
        var counts = [Int](repeating: 0, count: layers)
        for (layer, weight) in boosts {
            counts[layer] = min(Int(Double(base) * weight) / step * step, maxPerLayer)
        }
        let rest = (0..<layers).filter { boosts[$0] == nil }
        let share = (budget - counts.reduce(0, +)) / rest.count / step * step
        for layer in rest { counts[layer] = min(share, maxPerLayer) }
        // Rounding and the cap leave part of the budget unassigned; hand it
        // back a step at a time to layers below the cap, shared layers first.
        let order = rest + boosts.keys.sorted()
        var progressed = true
        while progressed {
            progressed = false
            for layer in order where counts[layer] + step <= maxPerLayer
                && counts.reduce(0, +) + step <= budget {
                counts[layer] += step
                progressed = true
            }
        }
        return counts
    }

    private static func qwen4SensitivityCounts(base: Int, layers: Int, maxPerLayer: Int,
                                               slotBytes: [Int]?, uniform: [Int]) -> [Int] {
        guard layers == Self.qwen4Sensitivity96.count,
              base >= Self.minimumBaseForQwen4Sensitivity,
              base < maxPerLayer else {
            return uniform
        }
        let step = Self.granularity
        let floorSlots = min(48, base / step * step)
        let weights: [Int] = if let sb = slotBytes, sb.count == layers, sb.allSatisfy({ $0 > 0 }) {
            sb
        } else {
            [Int](repeating: 1, count: layers)
        }
        let byteBudget = base * weights.reduce(0, +)
        var counts: [Int]
        if base == 96 {
            counts = Self.qwen4Sensitivity96.map { min($0, maxPerLayer) }
        } else {
            let scale = Double(base) / 96.0
            counts = Self.qwen4Sensitivity96.map { raw in
                let rounded = Int((Double(raw) * scale / Double(step)).rounded()) * step
                return min(max(rounded, floorSlots), maxPerLayer)
            }
        }
        var usedBytes = zip(counts, weights).reduce(0) { $0 + $1.0 * $1.1 }
        while usedBytes > byteBudget {
            guard let victim = (0..<layers)
                .filter({ counts[$0] - step >= floorSlots })
                .max(by: { a, b in
                    if counts[a] != counts[b] { return counts[a] < counts[b] }
                    return weights[a] < weights[b]
                }) else {
                return uniform
            }
            counts[victim] -= step
            usedBytes -= step * weights[victim]
        }
        if base != 96 {
            let priority = (0..<layers).sorted { Self.qwen4Sensitivity96[$0] > Self.qwen4Sensitivity96[$1] }
            var progressed = true
            while progressed {
                progressed = false
                for layer in priority
                where counts[layer] + step <= maxPerLayer
                    && usedBytes + step * weights[layer] <= byteBudget {
                    counts[layer] += step
                    usedBytes += step * weights[layer]
                    progressed = true
                }
            }
        }
        return counts
    }
}
