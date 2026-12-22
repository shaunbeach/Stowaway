import Foundation

/// Which experts the router chose for the tokens of one reply: how widely each
/// layer spreads its choices, and how much they change from token to token.
///
/// The router's own choice, before HotRod puts a stand-in in its place. Written
/// by the decode step, which already has the ids on the CPU: a few additions
/// per layer and token. It measures and never steers, so output is unchanged.
/// Prefill is left out, since a chunk asks for most experts at once.
///
/// One sequence's tokens follow each other here. A runner that serves several
/// at once mixes them, so its figures mean nothing and are not reported.
public struct RouteUsage: Sendable {
    /// One layer's figures.
    public struct Layer: Sendable, Equatable {
        /// Experts the layer was asked for.
        public var lookups: Int
        /// Different experts among them.
        public var distinctExperts: Int
        /// Shannon entropy of the layer's choices, in bits: 0 when one expert
        /// took them all, log2(expert count) when all were chosen equally.
        public var entropyBits: Double?
        /// The mean share of a token's experts the token before did not use:
        /// 0 for the same set every time, 1 for a new one. Nil without two
        /// tokens in a row.
        public var churn: Double?
    }

    private struct Row: Sendable {
        var counts: [UInt32]
        var previous: [Int] = []
        var previousPosition = Int.min
        var changed = 0
        var compared = 0
    }

    private var rows: [Row]

    public init(layers: Int, experts: Int) {
        rows = [Row](repeating: Row(counts: [UInt32](repeating: 0, count: experts)), count: layers)
    }

    mutating func note(layer: Int, position: Int, experts: [Int]) {
        guard rows.indices.contains(layer) else { return }
        for expert in experts where rows[layer].counts.indices.contains(expert) {
            rows[layer].counts[expert] &+= 1
        }
        // A looped layer runs more than once per position; its last pass is
        // the one the next token is compared with.
        if position == rows[layer].previousPosition + 1 {
            var changed = 0
            for expert in experts where !rows[layer].previous.contains(expert) { changed += 1 }
            rows[layer].changed += changed
            rows[layer].compared += experts.count
        }
        rows[layer].previousPosition = position
        // Same length every time, so this reuses the array's memory.
        rows[layer].previous.replaceSubrange(0..., with: experts)
    }

    public var layers: [Layer] {
        rows.map { row in
            let lookups = row.counts.reduce(0) { $0 + Int($1) }
            return Layer(lookups: lookups,
                         distinctExperts: row.counts.count { $0 > 0 },
                         entropyBits: Self.entropyBits(row.counts, total: lookups),
                         churn: row.compared == 0 ? nil
                             : Double(row.changed) / Double(row.compared))
        }
    }

    static func entropyBits(_ counts: [UInt32], total: Int) -> Double? {
        guard total > 0 else { return nil }
        let bits = counts.reduce(0.0) { sum, count in
            guard count > 0 else { return sum }
            let share = Double(count) / Double(total)
            return sum - share * log2(share)
        }
        return max(0, bits)
    }
}

extension RealForwardRunner {
    /// Starts the count over for a new reply.
    public func resetRouteUsage() {
        routeUsage = RouteUsage(layers: cfg.numLayers, experts: cfg.numExperts)
    }
}
