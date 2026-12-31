import Darwin
import Foundation
import Synchronization

/// Serializable snapshot of a model's flat `L × E` cumulative decayed expert
/// hotness table. Scores are packed as little-endian IEEE-754 Float32 values
/// (`Data` encodes to compact base64 in JSON: ~54 KiB for 40 × 256 experts).
public struct ExpertHotnessSnapshot: Codable, Equatable, Sendable {
    public let layerCount: Int
    public let expertsPerLayer: Int
    public let halfLifeSeconds: Double
    public let updatedAtUnixSeconds: Double
    public let scoresData: Data

    public init(layerCount: Int,
                expertsPerLayer: Int,
                halfLifeSeconds: Double,
                updatedAtUnixSeconds: Double,
                scores: [Float]) {
        precondition(layerCount >= 0 && expertsPerLayer >= 0)
        precondition(scores.count == layerCount * expertsPerLayer)
        self.layerCount = layerCount
        self.expertsPerLayer = expertsPerLayer
        self.halfLifeSeconds = halfLifeSeconds
        self.updatedAtUnixSeconds = updatedAtUnixSeconds
        self.scoresData = Self.pack(scores)
    }

    public init(layerCount: Int,
                expertsPerLayer: Int,
                halfLifeSeconds: Double,
                updatedAtUnixSeconds: Double,
                scoresData: Data) {
        self.layerCount = layerCount
        self.expertsPerLayer = expertsPerLayer
        self.halfLifeSeconds = halfLifeSeconds
        self.updatedAtUnixSeconds = updatedAtUnixSeconds
        self.scoresData = scoresData
    }

    public var decodedScores: [Float]? {
        let expectedCount = layerCount * expertsPerLayer
        guard layerCount >= 0, expertsPerLayer >= 0,
              scoresData.count == expectedCount * MemoryLayout<UInt32>.size else {
            return nil
        }
        var result = [Float](repeating: 0, count: expectedCount)
        scoresData.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            for i in 0..<expectedCount {
                var bits: UInt32 = 0
                memcpy(&bits, base.advanced(by: i * 4), 4)
                let value = Float(bitPattern: UInt32(littleEndian: bits))
                result[i] = (value.isFinite && value > 0) ? value : 0
            }
        }
        return result
    }

    private static func pack(_ scores: [Float]) -> Data {
        var data = Data(capacity: scores.count * MemoryLayout<UInt32>.size)
        for value in scores {
            let clean: Float = (value.isFinite && value > 0) ? value : 0
            var le = clean.bitPattern.littleEndian
            withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
        }
        return data
    }
}

/// Flat `L × E` cumulative expert hotness tracker with exponential time decay
/// (default 30-minute half-life).
///
/// Tracks which routed experts are hot across requests and sessions so warm
/// starts and snapshot hints prioritize persistently hot experts rather than
/// whatever happened to occupy slots at the moment of unload.
public final class ExpertHotnessTable: Sendable {
    public static let defaultHalfLifeSeconds: Double = 1_800.0
    private static let decayIntervalSeconds: Double = 60.0
    private static let decayFloor: Double = 1e-6

    private struct State {
        var scores: [Float]
        var lastUpdatedUnixSeconds: Double
        var lastDecayCheckSeconds: Double
    }

    public let layerCount: Int
    public let expertsPerLayer: Int
    public let halfLifeSeconds: Double
    private let state: Mutex<State>

    public init(layerCount: Int,
                expertsPerLayer: Int,
                halfLifeSeconds: Double = defaultHalfLifeSeconds,
                nowUnixSeconds: Double = Date().timeIntervalSince1970) {
        let safeLayers = max(0, layerCount)
        let safeExperts = max(0, expertsPerLayer)
        self.layerCount = safeLayers
        self.expertsPerLayer = safeExperts
        self.halfLifeSeconds = max(1.0, halfLifeSeconds)
        self.state = Mutex(State(
            scores: [Float](repeating: 0, count: safeLayers * safeExperts),
            lastUpdatedUnixSeconds: nowUnixSeconds,
            lastDecayCheckSeconds: nowUnixSeconds))
    }

    /// Exponential decay factor `0.5^(elapsed / halfLife)`, clamped cleanly
    /// for non-positive intervals and underflow.
    public static func decayFactor(elapsedSeconds: Double,
                                   halfLifeSeconds: Double) -> Float {
        guard elapsedSeconds > 0, halfLifeSeconds > 0 else { return 1.0 }
        let factor = pow(0.5, elapsedSeconds / halfLifeSeconds)
        return factor < decayFloor ? 0.0 : Float(factor)
    }

    /// Records a routed top-K selection for `layer`, weighting by rank when
    /// `rankWeighted` is true so rank-0 experts accumulate more hotness than
    /// tail ranks.
    public func record(layer: Int,
                       experts: [Int],
                       rankWeighted: Bool = true,
                       nowUnixSeconds: Double = Date().timeIntervalSince1970) {
        guard layer >= 0, layer < layerCount, expertsPerLayer > 0, !experts.isEmpty else {
            return
        }
        let base = layer * expertsPerLayer
        state.withLock { state in
            if nowUnixSeconds - state.lastDecayCheckSeconds >= Self.decayIntervalSeconds {
                Self.applyDecayUnlocked(&state, to: nowUnixSeconds, halfLife: halfLifeSeconds)
            }
            for (rank, expert) in experts.enumerated()
                where expert >= 0 && expert < expertsPerLayer {
                let weight: Float = rankWeighted ? Float(TempoTuning.rankWeight(rank)) : 1.0
                state.scores[base + expert] += weight
            }
        }
    }

    /// Records pre-aggregated per-expert scores (e.g. from a prefill chunk)
    /// into `layer`.
    public func recordScores(layer: Int,
                             scores: [Double],
                             scale: Double = 1.0,
                             nowUnixSeconds: Double = Date().timeIntervalSince1970) {
        guard layer >= 0, layer < layerCount, expertsPerLayer > 0, scale > 0 else {
            return
        }
        let base = layer * expertsPerLayer
        let limit = min(expertsPerLayer, scores.count)
        state.withLock { state in
            if nowUnixSeconds - state.lastDecayCheckSeconds >= Self.decayIntervalSeconds {
                Self.applyDecayUnlocked(&state, to: nowUnixSeconds, halfLife: halfLifeSeconds)
            }
            for e in 0..<limit {
                let v = scores[e] * scale
                if v > 0 && v.isFinite {
                    state.scores[base + e] += Float(v)
                }
            }
        }
    }

    /// Applies exact decay up to `nowUnixSeconds` and exports a persistent
    /// snapshot.
    public func exportSnapshot(
        nowUnixSeconds: Double = Date().timeIntervalSince1970
    ) -> ExpertHotnessSnapshot {
        state.withLock { state in
            Self.applyDecayUnlocked(&state, to: nowUnixSeconds, halfLife: halfLifeSeconds)
            return ExpertHotnessSnapshot(
                layerCount: layerCount,
                expertsPerLayer: expertsPerLayer,
                halfLifeSeconds: halfLifeSeconds,
                updatedAtUnixSeconds: state.lastUpdatedUnixSeconds,
                scores: state.scores)
        }
    }

    /// Restores persisted hotness scores, applying exponential decay for the
    /// elapsed time between `snapshot.updatedAtUnixSeconds` and `nowUnixSeconds`.
    /// Returns `true` when the snapshot geometry matched and at least one
    /// positive score survived decay.
    @discardableResult
    public func restore(from snapshot: ExpertHotnessSnapshot,
                        nowUnixSeconds: Double = Date().timeIntervalSince1970) -> Bool {
        guard snapshot.layerCount == layerCount,
              snapshot.expertsPerLayer == expertsPerLayer,
              var decoded = snapshot.decodedScores else {
            return false
        }
        let elapsed = nowUnixSeconds - snapshot.updatedAtUnixSeconds
        let factor = Self.decayFactor(elapsedSeconds: elapsed, halfLifeSeconds: halfLifeSeconds)
        var anyPositive = false
        for i in decoded.indices {
            let scaled = decoded[i] * factor
            if scaled > 0 && scaled.isFinite {
                decoded[i] = scaled
                anyPositive = true
            } else {
                decoded[i] = 0
            }
        }
        state.withLock { state in
            state.scores = decoded
            state.lastUpdatedUnixSeconds = nowUnixSeconds
            state.lastDecayCheckSeconds = nowUnixSeconds
        }
        return anyPositive
    }

    /// Ranked hot expert IDs per layer (highest decayed score first, lower ID
    /// tie-break), excluding zero-score experts.
    public func rankedExperts(
        maxPerLayer: [Int]? = nil,
        limit: Int? = nil,
        nowUnixSeconds: Double = Date().timeIntervalSince1970
    ) -> [[Int]] {
        let snapshot = state.withLock { state -> [Float] in
            Self.applyDecayUnlocked(&state, to: nowUnixSeconds, halfLife: halfLifeSeconds)
            return state.scores
        }
        guard layerCount > 0, expertsPerLayer > 0 else {
            return Array(repeating: [], count: layerCount)
        }
        return (0..<layerCount).map { layer in
            let base = layer * expertsPerLayer
            var active: [(id: Int, score: Float)] = []
            active.reserveCapacity(min(expertsPerLayer, 128))
            for e in 0..<expertsPerLayer {
                let s = snapshot[base + e]
                if s > 0 { active.append((e, s)) }
            }
            active.sort { a, b in
                a.score != b.score ? a.score > b.score : a.id < b.id
            }
            let cap: Int
            if let perLayer = maxPerLayer, layer < perLayer.count {
                cap = min(perLayer[layer], limit ?? perLayer[layer])
            } else if let limit {
                cap = limit
            } else {
                cap = active.count
            }
            return active.prefix(max(0, cap)).map(\.id)
        }
    }

    /// Current decayed score for `(layer, expert)`, primarily for tests.
    public func score(layer: Int,
                      expert: Int,
                      at nowUnixSeconds: Double? = nil) -> Float {
        guard layer >= 0, layer < layerCount, expert >= 0, expert < expertsPerLayer else {
            return 0
        }
        return state.withLock { state in
            if let now = nowUnixSeconds {
                Self.applyDecayUnlocked(&state, to: now, halfLife: halfLifeSeconds)
            }
            return state.scores[layer * expertsPerLayer + expert]
        }
    }

    private static func applyDecayUnlocked(_ state: inout State,
                                           to nowUnixSeconds: Double,
                                           halfLife: Double) {
        let elapsed = nowUnixSeconds - state.lastUpdatedUnixSeconds
        if elapsed > 0 {
            let factor = decayFactor(elapsedSeconds: elapsed, halfLifeSeconds: halfLife)
            if factor == 0 {
                for i in state.scores.indices { state.scores[i] = 0 }
            } else if factor < 1.0 {
                for i in state.scores.indices { state.scores[i] *= factor }
            }
            state.lastUpdatedUnixSeconds = nowUnixSeconds
        }
        state.lastDecayCheckSeconds = nowUnixSeconds
    }
}
