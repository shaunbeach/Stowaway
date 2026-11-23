import Foundation

/// HotRod's stand-in rule, kept apart from the decode loop so it can be
/// tested on its own.
///
/// A pick at rank `minRank` or later (rank 0 is the top pick) that is not
/// available (in the layer's cache, or a finished prefetch) is replaced by
/// the available expert with the highest router logit not already in use, when
/// `routing weight x (pick's logit - stand-in's logit) <= budget`.
enum HotRodPlan {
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
