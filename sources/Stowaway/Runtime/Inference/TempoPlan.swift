import Foundation

/// Tempo's stand-in rule, kept apart from the decode loop so it can be
/// tested on its own.
///
/// A pick at rank `minRank` or later (rank 0 is the top pick) that is not
/// available (in the layer's cache, or a finished prefetch) is replaced by
/// the available expert with the highest router score not already in use, when
/// `routing weight x gap <= budget`.
///
/// Softmax routers score candidates by raw logit (`gap = origLogit - bestLogit`).
/// Sigmoid + selection-bias routers (Inkling 2 Mini, LFM2.5, Flint, Maxwell)
/// score candidates by `sigmoid(logit) + selection_bias` (matching the GPU
/// router's own selection key) and scale the gap by `4.0` (`4 * sigmoid'(0) = 1`)
/// so calibrated budgets keep the same scale at the decision boundary without
/// the 5x saturation distortion of raw logit differences.
enum TempoPlan {
    /// The picks with stand-ins applied, and how many were replaced.
    /// `weight(rank)` is the routing weight at that rank, `logit(expert)`
    /// the router's raw logit for that expert.
    static func applyStandIns(experts: [Int],
                              weight: (Int) -> Float,
                              logit: (Int) -> Float,
                              available: Set<Int>,
                              minRank: Int,
                              budget: Float,
                              selectionBias: ((Int) -> Float)? = nil,
                              costUsesSelectionBias: Bool = true) -> (experts: [Int], substitutions: Int) {
        guard !available.isEmpty else { return (experts, 0) }
        var picks = experts
        var substitutions = 0
        var usedResidents = Set<Int>()
        for exp in picks where available.contains(exp) {
            usedResidents.insert(exp)
        }
        let useBiasCost = selectionBias != nil && costUsesSelectionBias
        let gapScale: Float = useBiasCost ? 4.0 : 1.0
        @inline(__always)
        func rankScore(_ e: Int) -> Float {
            if let bias = selectionBias {
                return (1.0 / (1.0 + expf(-logit(e)))) + bias(e)
            }
            return logit(e)
        }
        @inline(__always)
        func costScore(_ e: Int) -> Float {
            useBiasCost ? rankScore(e) : logit(e)
        }
        for i in picks.indices {
            let exp = picks[i]
            if available.contains(exp) || i < minRank { continue }
            var bestCandidate: Int? = nil
            var bestScore: Float = -Float.greatestFiniteMagnitude
            for cand in available where !usedResidents.contains(cand) {
                let candScore = rankScore(cand)
                if candScore > bestScore {
                    bestScore = candScore
                    bestCandidate = cand
                }
            }
            guard let standIn = bestCandidate else { continue }
            let gap = gapScale * max(0, costScore(exp) - costScore(standIn))
            if weight(i) * gap <= budget {
                picks[i] = standIn
                usedResidents.insert(standIn)
                substitutions += 1
            }
        }
        return (picks, substitutions)
    }

    /// Allocation-free hot-path overload scanning a dense availability mask
    /// (`isAvailable(e)` for `0..<expertCount`) instead of allocating a `Set<Int>`.
    static func applyStandInsWithRegret(
        experts: [Int],
        weight: (Int) -> Float,
        logit: (Int) -> Float,
        isAvailable: (Int) -> Bool,
        expertCount: Int,
        minRank: Int,
        budget: Float,
        selectionBias: ((Int) -> Float)? = nil,
        costUsesSelectionBias: Bool = true
    ) -> (experts: [Int], substitutions: Int, totalRegret: Float) {
        guard expertCount > 0 else { return (experts, 0, 0) }
        var picks = experts
        var substitutions = 0
        var totalRegret: Float = 0
        let useBiasCost = selectionBias != nil && costUsesSelectionBias
        let gapScale: Float = useBiasCost ? 4.0 : 1.0
        @inline(__always)
        func rankScore(_ e: Int) -> Float {
            if let bias = selectionBias {
                return (1.0 / (1.0 + expf(-logit(e)))) + bias(e)
            }
            return logit(e)
        }
        @inline(__always)
        func costScore(_ e: Int) -> Float {
            useBiasCost ? rankScore(e) : logit(e)
        }
        for i in picks.indices {
            let exp = picks[i]
            if (exp >= 0 && exp < expertCount && isAvailable(exp)) || i < minRank { continue }
            var bestCandidate = -1
            var bestScore: Float = -Float.greatestFiniteMagnitude
            for cand in 0..<expertCount where isAvailable(cand) {
                // `picks.count <= 16`: linear scan beats Set hashing & avoids heap alloc.
                if picks.contains(cand) { continue }
                let candScore = rankScore(cand)
                if candScore > bestScore {
                    bestScore = candScore
                    bestCandidate = cand
                }
            }
            guard bestCandidate >= 0 else { continue }
            let gap = gapScale * max(0, costScore(exp) - costScore(bestCandidate))
            let regret = weight(i) * gap
            if regret <= budget {
                picks[i] = bestCandidate
                substitutions += 1
                totalRegret += regret
            }
        }
        return (picks, substitutions, totalRegret)
    }

    static func applyStandIns(experts: [Int],
                              weight: (Int) -> Float,
                              logit: (Int) -> Float,
                              isAvailable: (Int) -> Bool,
                              expertCount: Int,
                              minRank: Int,
                              budget: Float,
                              selectionBias: ((Int) -> Float)? = nil,
                              costUsesSelectionBias: Bool = true) -> (experts: [Int], substitutions: Int) {
        let r = applyStandInsWithRegret(
            experts: experts, weight: weight, logit: logit,
            isAvailable: isAvailable, expertCount: expertCount,
            minRank: minRank, budget: budget,
            selectionBias: selectionBias, costUsesSelectionBias: costUsesSelectionBias)
        return (r.experts, r.substitutions)
    }

    /// Tuning parameters for the layer-level two-regime marginal-time planner
    /// and anti-starvation regret promotion.
    struct KnapsackConfig {
        /// Zero-miss cliff multiplier for ranks >= 2 when clearing all misses
        /// avoids the SSD wakeup (`m -> 0`). Rank 1 is never loosened past `1.0 * budget`.
        var cliffMultiplier: Float = 1.35
        /// Tightened per-miss multiplier when at least one SSD read is already inevitable (`m >= 1`).
        var sunkMultiplier: Float = 0.50
        /// Maximum summed layer regret allowed across all substituted picks in a layer.
        var layerCapMultiplier: Float = 2.50
        /// Cumulative ghost-regret threshold to piggyback-promote a substituted pick when `m >= 1`.
        var piggybackRegretMultiplier: Float = 1.50
        /// Hard cumulative ghost-regret threshold that forces a demand load even if `m` would be 0.
        var hardRegretMultiplier: Float = 4.00
        /// Enable two-regime marginal-time cliff vs sunk-cost logic.
        var knapsackEnabled: Bool = true
        /// Enable ghost-regret anti-starvation & piggyback promotion.
        var regretPromoteEnabled: Bool = true
    }

    struct DecisionResult {
        let experts: [Int]
        let substitutions: Int
        /// `(origExpert, regret)` for each pick that remained substituted.
        let substitutedRegrets: [(origExpert: Int, regret: Float)]
        /// Original experts that were NOT available and were KEPT as demand loads.
        let keptMissExperts: [Int]

        var totalRegret: Float {
            substitutedRegrets.reduce(0) { $0 + $1.regret }
        }
    }

    /// Finds the highest-scoring available expert not already in `used`.
    @inline(__always)
    private static func bestStandIn(
        expertCount: Int,
        isAvailable: (Int) -> Bool,
        isUsed: (Int) -> Bool,
        score: (Int) -> Float
    ) -> (expert: Int, score: Float)? {
        var bestCandidate = -1
        var bestScore: Float = -Float.greatestFiniteMagnitude
        for cand in 0..<expertCount where isAvailable(cand) {
            if isUsed(cand) { continue }
            let s = score(cand)
            if s > bestScore {
                bestScore = s
                bestCandidate = cand
            }
        }
        return bestCandidate >= 0 ? (bestCandidate, bestScore) : nil
    }

    /// Pass 1 helper: attempts to clear every miss so `m -> 0` (avoiding the
    /// full SSD wakeup cliff) within `cliffBudget` (clamped to `budget` for
    /// ranks < 2 so rank 1 is never loosened), `layerCap`, and `hardTh`.
    private static func tryClearZeroMissCliff(
        experts: [Int],
        missIndices: [Int],
        expertCount: Int,
        isAvailable: (Int) -> Bool,
        rankScore: (Int) -> Float,
        costScore: (Int) -> Float,
        weight: (Int) -> Float,
        priorRegret: (Int) -> Float,
        gapScale: Float,
        budget: Float,
        cliffBudget: Float,
        hardTh: Float,
        layerCap: Float
    ) -> DecisionResult? {
        var cliffPicks = experts
        var cliffRegrets: [(origExpert: Int, regret: Float)] = []
        cliffRegrets.reserveCapacity(missIndices.count)
        var totalRegret: Float = 0
        for i in missIndices {
            let orig = experts[i]
            guard let cand = bestStandIn(
                expertCount: expertCount, isAvailable: isAvailable,
                isUsed: { cliffPicks.contains($0) }, score: rankScore) else {
                return nil
            }
            let r = weight(i) * gapScale * max(0, costScore(orig) - costScore(cand.expert))
            let pickLimit = (i < 2) ? min(budget, cliffBudget) : cliffBudget
            if r > pickLimit || priorRegret(orig) + r >= hardTh || totalRegret + r > layerCap {
                return nil
            }
            cliffPicks[i] = cand.expert
            totalRegret += r
            cliffRegrets.append((origExpert: orig, regret: r))
        }
        return DecisionResult(
            experts: cliffPicks, substitutions: cliffRegrets.count,
            substitutedRegrets: cliffRegrets, keptMissExperts: [])
    }

    /// Layer-level Tempo planner combining:
    /// - repeated-regret anti-starvation (`hardRegret`) + piggyback promotion (`m >= 1`);
    /// - two-regime SSD marginal-time rule (`m -> 0` cliff for ranks >= 2 vs
    ///   `m >= 1` sunk-cost tightening) + cumulative layer regret cap.
    static func applyStandInsKnapsack(
        experts: [Int],
        weight: (Int) -> Float,
        logit: (Int) -> Float,
        isAvailable: (Int) -> Bool,
        expertCount: Int,
        minRank: Int,
        budget: Float,
        ghostRegret: [Float]? = nil,
        config: KnapsackConfig = KnapsackConfig(),
        selectionBias: ((Int) -> Float)? = nil,
        costUsesSelectionBias: Bool = true
    ) -> DecisionResult {
        guard expertCount > 0 else {
            return DecisionResult(experts: experts, substitutions: 0,
                                  substitutedRegrets: [], keptMissExperts: [])
        }
        let useBiasCost = selectionBias != nil && costUsesSelectionBias
        let gapScale: Float = useBiasCost ? 4.0 : 1.0
        @inline(__always)
        func rankScore(_ e: Int) -> Float {
            if let bias = selectionBias {
                return (1.0 / (1.0 + expf(-logit(e)))) + bias(e)
            }
            return logit(e)
        }
        @inline(__always)
        func costScore(_ e: Int) -> Float {
            useBiasCost ? rankScore(e) : logit(e)
        }
        @inline(__always)
        func priorRegret(_ e: Int) -> Float {
            guard config.regretPromoteEnabled, let g = ghostRegret, e >= 0 && e < g.count else {
                return 0
            }
            return g[e]
        }

        let hardTh = (config.regretPromoteEnabled && budget > 0)
            ? config.hardRegretMultiplier * budget : Float.infinity
        let piggyTh = (config.regretPromoteEnabled && budget > 0)
            ? config.piggybackRegretMultiplier * budget : Float.infinity
        let layerCap = config.knapsackEnabled ? config.layerCapMultiplier * budget : Float.infinity

        var hasForcedMiss = false
        var missIndices: [Int] = []
        missIndices.reserveCapacity(experts.count)
        for i in experts.indices {
            let e = experts[i]
            if e >= 0 && e < expertCount && isAvailable(e) { continue }
            if i < minRank { hasForcedMiss = true } else { missIndices.append(i) }
        }
        if missIndices.isEmpty {
            let kept = experts.filter { !($0 >= 0 && $0 < expertCount && isAvailable($0)) }
            return DecisionResult(experts: experts, substitutions: 0,
                                  substitutedRegrets: [], keptMissExperts: kept)
        }

        if config.knapsackEnabled, !hasForcedMiss,
           let cleared = tryClearZeroMissCliff(
               experts: experts, missIndices: missIndices, expertCount: expertCount,
               isAvailable: isAvailable, rankScore: rankScore, costScore: costScore,
               weight: weight, priorRegret: priorRegret, gapScale: gapScale, budget: budget,
               cliffBudget: config.cliffMultiplier * budget, hardTh: hardTh, layerCap: layerCap) {
            return cleared
        }

        let perPickBudget = config.knapsackEnabled ? (config.sunkMultiplier * budget) : budget
        var picks = experts
        var subEntries: [(rankIndex: Int, origExpert: Int, regret: Float)] = []
        subEntries.reserveCapacity(missIndices.count)
        var cumRegret: Float = 0
        for i in missIndices {
            let orig = experts[i]
            guard let cand = bestStandIn(
                expertCount: expertCount, isAvailable: isAvailable,
                isUsed: { picks.contains($0) }, score: rankScore) else { continue }
            let r = weight(i) * gapScale * max(0, costScore(orig) - costScore(cand.expert))
            if r <= perPickBudget, priorRegret(orig) + r < hardTh, cumRegret + r <= layerCap {
                picks[i] = cand.expert
                cumRegret += r
                subEntries.append((rankIndex: i, origExpert: orig, regret: r))
            }
        }

        let hasAnyMiss = hasForcedMiss || (subEntries.count < missIndices.count)
        if config.regretPromoteEnabled, hasAnyMiss, !subEntries.isEmpty {
            var bestIdx = -1
            var bestAccum: Float = piggyTh
            for idx in subEntries.indices {
                let entry = subEntries[idx]
                let accum = priorRegret(entry.origExpert) + entry.regret
                if accum >= bestAccum { bestAccum = accum; bestIdx = idx }
            }
            if bestIdx >= 0 {
                let promoted = subEntries.remove(at: bestIdx)
                picks[promoted.rankIndex] = promoted.origExpert
            }
        }

        let keptMisses = experts.indices.compactMap { i -> Int? in
            let e = experts[i]
            return (picks[i] == e && !(e >= 0 && e < expertCount && isAvailable(e))) ? e : nil
        }
        return DecisionResult(
            experts: picks,
            substitutions: subEntries.count,
            substitutedRegrets: subEntries.map { ($0.origExpert, $0.regret) },
            keptMissExperts: keptMisses)
    }
}
