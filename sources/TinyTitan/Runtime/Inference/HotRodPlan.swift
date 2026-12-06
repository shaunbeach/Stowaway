import Foundation

/// HotRod's stand-in rule, kept apart from the decode loop so it can be
/// tested on its own.
///
/// A pick at rank `minRank` or later (rank 0 is the top pick) that is not
/// available (in the layer's cache, or a finished prefetch) is replaced by
/// the available expert with the highest router logit not already in use, when
/// `routing weight x (pick's logit - stand-in's logit) <= budget`.
public enum HotRodPlan {
    /// The routing weight a stand-in is computed with.
    public enum WeightMode: String, Sendable {
        /// The replaced pick's weight, unchanged (the shipped rule).
        case inherit
        /// The weight the router gives the stand-in itself under the same
        /// softmax: the pick's weight times `exp(stand-in logit - pick logit)`.
        /// Never more than the pick's (a stand-in ranks below every pick), so
        /// the layer's weights then sum to less than they did.
        case own
        /// `own`, then every weight of the token scaled so they sum to what
        /// they summed to before: the softmax over the final picks' logits
        /// when the router normalizes its top k.
        case ownNormalized = "own-norm"
        /// A control: the stand-in contributes nothing (weight 0) and the
        /// remaining weights are rescaled to the former sum, as if the pick
        /// had been dropped from the top k. Still computes the stand-in.
        case drop
    }

    /// The routing weights after stand-ins: `weights[i]` and `logits[i]` are
    /// rank i's weight and raw router logit before, `standInLogits[i]` the
    /// stand-in's logit where rank i was replaced (nil where it was not).
    static func standInWeights(weights: [Float], logits: [Float],
                               standInLogits: [Float?], mode: WeightMode) -> [Float] {
        guard mode != .inherit else { return weights }
        var out = weights
        for i in out.indices {
            guard let standIn = standInLogits[i] else { continue }
            out[i] = mode == .drop ? 0 : weights[i] * Float(exp(Double(min(0, standIn - logits[i]))))
        }
        if mode == .ownNormalized || mode == .drop {
            let before = weights.reduce(0, +), after = out.reduce(0, +)
            if after > 0 {
                let scale = before / after
                for i in out.indices { out[i] *= scale }
            }
        }
        return out
    }

    /// The picks with stand-ins applied, and how many were replaced.
    /// `weight(rank)` is the routing weight at that rank, `logit(expert)`
    /// the router's raw logit for that expert.
    static func applyStandIns(experts: [Int],
                              weight: (Int) -> Float,
                              logit: (Int) -> Float,
                              available: Set<Int>,
                              minRank: Int,
                              budget: Float) -> (experts: [Int], substitutions: Int) {
        guard !available.isEmpty else { return (experts, 0) }
        var picks = experts
        var substitutions = 0
        var usedResidents = Set<Int>()
        for exp in picks where available.contains(exp) {
            usedResidents.insert(exp)
        }
        for i in picks.indices {
            let exp = picks[i]
            if available.contains(exp) || i < minRank { continue }
            let origLogit = logit(exp)
            var bestCandidate: Int? = nil
            var bestLogit: Float = -Float.greatestFiniteMagnitude
            for cand in available where !usedResidents.contains(cand) {
                let candLogit = logit(cand)
                if candLogit > bestLogit {
                    bestLogit = candLogit
                    bestCandidate = cand
                }
            }
            guard let standIn = bestCandidate else { continue }
            let gap = max(0, origLogit - bestLogit)
            if weight(i) * gap <= budget {
                picks[i] = standIn
                usedResidents.insert(standIn)
                substitutions += 1
            }
        }
        return (picks, substitutions)
    }
}
