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
    /// Sensitivity- and rank-0-miss-weighted 24-layer profile (`I3`) fitted to
    /// Inkling 2 Mini on unbiased HotRod-off traces at 48-slot budgets: moves
    /// slots out of low-miss coda layers (L18-22) into high-rank-0-miss
    /// prelude and 3x-core layers (L2, L5, L6, L12, L17) at the same total
    /// cache memory budget.
    case inkling2Sensitivity = "inkling2-sensitivity"

    /// Below this base the middle layers would drop too far for prefill's
    /// tiles and a top-k plan, so small budgets stay uniform.
    static let minimumBaseForEarlyHeavy = 48
    /// Below this base (e.g. 64-slot runs) Qwen4 stays uniform so narrow
    /// layers do not squeeze below their working set.
    static let minimumBaseForQwen4Sensitivity = 80
    /// Below this base Inkling stays uniform so coda layers do not squeeze
    /// below 24 slots.
    static let minimumBaseForInkling2Sensitivity = 40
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

    /// Measured 24-layer `I3` slot counts for Inkling 2 Mini at a 48-slot base
    /// (exact 1,152 slots = 24 * 48): prelude [48..64], 3x core [40..64], coda
    /// [24..48].
    static let inkling2Sensitivity48: [Int] = [
        48, 48, 64, 48, 56, 64,
        64, 48, 40, 40, 48, 48,
        64, 48, 56, 48, 56, 64,
        24, 24, 32, 32, 40, 48,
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
            return Self.sensitivityCounts(
                reference: Self.qwen4Sensitivity96, referenceBase: 96,
                minBase: Self.minimumBaseForQwen4Sensitivity, floorCap: 48,
                base: base, layers: layers, maxPerLayer: maxPerLayer,
                slotBytes: slotBytes, uniform: uniform)
        case .inkling2Sensitivity:
            return Self.sensitivityCounts(
                reference: Self.inkling2Sensitivity48, referenceBase: 48,
                minBase: Self.minimumBaseForInkling2Sensitivity, floorCap: 24,
                base: base, layers: layers, maxPerLayer: maxPerLayer,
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

    static func sensitivityCounts(reference: [Int], referenceBase: Int,
                                  minBase: Int, floorCap: Int,
                                  base: Int, layers: Int, maxPerLayer: Int,
                                  slotBytes: [Int]?, uniform: [Int]) -> [Int] {
        guard layers == reference.count,
              base >= minBase,
              base < maxPerLayer else {
            return uniform
        }
        let step = Self.granularity
        let floorSlots = min(floorCap, base / step * step)
        // Preserve exact per-layer byte strides on mixed dense+MoE models
        // (dense layers carry 0 bytes/slot and stay at 0 slots).
        let weights: [Int] = if let sb = slotBytes, sb.count == layers,
                                sb.allSatisfy({ $0 >= 0 }),
                                sb.contains(where: { $0 > 0 }) {
            sb
        } else {
            reference.map { $0 > 0 ? 1 : 0 }
        }
        let byteBudget = base * weights.reduce(0, +)
        var counts: [Int]
        if base == referenceBase {
            counts = zip(reference, weights).map { raw, w in
                w == 0 ? 0 : min(raw, maxPerLayer)
            }
        } else {
            let scale = Double(base) / Double(referenceBase)
            counts = zip(reference, weights).map { raw, w in
                guard w > 0 else { return 0 }
                let rounded = Int((Double(raw) * scale / Double(step)).rounded()) * step
                return min(max(rounded, floorSlots), maxPerLayer)
            }
        }
        var usedBytes = zip(counts, weights).reduce(0) { $0 + $1.0 * $1.1 }
        while usedBytes > byteBudget {
            guard let victim = (0..<layers)
                .filter({ weights[$0] > 0 && counts[$0] - step >= floorSlots })
                .max(by: { a, b in
                    if counts[a] != counts[b] { return counts[a] < counts[b] }
                    return weights[a] < weights[b]
                }) else {
                return uniform
            }
            counts[victim] -= step
            usedBytes -= step * weights[victim]
        }
        if base != referenceBase {
            let priority = (0..<layers)
                .filter { weights[$0] > 0 }
                .sorted { reference[$0] > reference[$1] }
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
