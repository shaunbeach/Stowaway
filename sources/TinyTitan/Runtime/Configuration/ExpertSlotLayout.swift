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

    /// Below this base the middle layers would drop too far for prefill's
    /// tiles and a top-k plan, so small budgets stay uniform.
    static let minimumBaseForEarlyHeavy = 48
    static let granularity = 8

    /// TINYTITAN_SLOT_LAYOUT=uniform turns the layout off for an A/B.
    static func environmentOverride(
        _ environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> ExpertSlotLayout? {
        environment["TINYTITAN_SLOT_LAYOUT"].flatMap(ExpertSlotLayout.init(rawValue:))
    }

    /// Slots for each of `layers` layers. The sum never exceeds
    /// `base * layers`, so the cache's memory is what the budget allowed, and
    /// no layer gets more than `maxPerLayer` (its expert count): a slot past
    /// that could never hold anything.
    public func slotCounts(base: Int, layers: Int, maxPerLayer: Int = .max) -> [Int] {
        guard layers > 0 else { return [] }
        // Never more slots than a layer has experts (LFM2 routes over 64):
        // the surplus would be allocated and never filled.
        let uniform = [Int](repeating: min(base, maxPerLayer), count: layers)
        guard self == .earlyHeavy, base >= Self.minimumBaseForEarlyHeavy, layers >= 8,
              base < maxPerLayer else {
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
}
