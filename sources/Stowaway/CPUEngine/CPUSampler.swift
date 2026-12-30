import Foundation

/// Choosing the next token, on the CPU.
///
/// Greedy is the default and the only mode the memory work uses: distilling
/// a session and checking a claim both want the model's best answer, and a
/// deterministic side-engine is one whose output can be compared between
/// runs. But a CPU-served model is a served model, and a client that sends a
/// temperature expects it to mean something.
///
/// Deliberately the simple algorithms. Sampling 248,320 logits costs a
/// fraction of the 1.9 GB of weight reads that produced them, so the clever
/// version would save nothing measurable and could get the distribution
/// wrong.
public struct CPUSampler: Sendable {
    public var temperature: Float
    public var topP: Float
    public var topK: Int
    /// Drop candidates whose probability is below `minP` x the top one's
    /// (untempered), as the GPU sampler does. Zero is off.
    public var minP: Float
    /// Nil is deterministic: the same prompt gives the same answer, which is
    /// what makes a regression visible.
    public var seed: UInt64?

    public init(temperature: Float = 0, topP: Float = 1, topK: Int = 0,
                minP: Float = 0, seed: UInt64? = nil) {
        self.temperature = temperature
        self.topP = topP
        self.topK = topK
        self.minP = minP
        self.seed = seed
    }

    public var isGreedy: Bool { temperature <= 0 }

    /// unchecked-invariant: `state` is only touched from `next()`, and a
    /// sampler belongs to one generation, which is one task.
    public final class Generator: @unchecked Sendable {
        private var state: UInt64
        /// The seed is mixed first (SplitMix64): a client's seed is usually a
        /// small number, and xorshift started from one draws almost exactly
        /// zero for its first steps, which always picks the top token.
        init(seed: UInt64) {
            var mixed = seed &+ 0x9E37_79B9_7F4A_7C15
            mixed = (mixed ^ (mixed >> 30)) &* 0xBF58_476D_1CE4_E5B9
            mixed = (mixed ^ (mixed >> 27)) &* 0x94D0_49BB_1331_11EB
            mixed ^= mixed >> 31
            state = mixed == 0 ? 0x9E37_79B9_7F4A_7C15 : mixed
        }
        func next() -> Float {
            state ^= state << 13
            state ^= state >> 7
            state ^= state << 17
            return Float(state >> 40) / Float(1 << 24)
        }
    }

    public func makeGenerator() -> Generator {
        Generator(seed: seed ?? UInt64(Date().timeIntervalSince1970 * 1000))
    }

    public func pick(_ logits: [Float], using generator: Generator) -> Int {
        guard !isGreedy else {
            var best = 0
            for index in logits.indices where logits[index] > logits[best] { best = index }
            trace(logits, chosen: best)
            return best
        }
        // Top-k first, because it bounds the sort; top-p then trims what is
        // left by mass. Both are no-ops at their defaults.
        let limit = topK > 0 ? min(topK, logits.count) : logits.count
        var order = Array(logits.indices)
        if limit < logits.count {
            order.sort { logits[$0] > logits[$1] }
            order = Array(order.prefix(limit))
        } else {
            order.sort { logits[$0] > logits[$1] }
        }
        let peak = logits[order[0]]
        var weights = [Float]()
        weights.reserveCapacity(order.count)
        var total: Float = 0
        for index in order {
            let value = expf((logits[index] - peak) / max(temperature, 1e-4))
            weights.append(value)
            total += value
        }
        var cutoff = order.count
        if topP < 1 {
            var mass: Float = 0
            for position in weights.indices {
                mass += weights[position] / total
                if mass >= topP { cutoff = position + 1; break }
            }
        }
        if minP > 0 {
            // p_i / p_max = exp(logit_i - peak) on the untempered distribution.
            let floor = logf(minP)
            for position in 1..<max(1, cutoff) where logits[order[position]] - peak < floor {
                cutoff = position
                break
            }
        }
        var remaining: Float = 0
        for position in 0..<cutoff { remaining += weights[position] }
        let target = generator.next() * remaining
        var running: Float = 0
        for position in 0..<cutoff {
            running += weights[position]
            if running >= target {
                trace(logits, chosen: order[position])
                return order[position]
            }
        }
        trace(logits, chosen: order[0])
        return order[0]
    }

    /// `TINYTITAN_LOGIT_TRACE=1`: the top-2 of this step's logits, for
    /// engine-agreement work (TT-002). The GPU path prints the same line from
    /// `sampleOnce`; a greedy argmax alone hides how close the decision was.
    /// Lines arrive in generation order, so the Nth is generated token N.
    static let logitTrace = ProcessInfo.processInfo.environment["TINYTITAN_LOGIT_TRACE"] == "1"
    private func trace(_ logits: [Float], chosen: Int) {
        guard Self.logitTrace else { return }
        var first = -Float.greatestFiniteMagnitude
        var second = first
        var firstID = 0
        var secondID = 0
        for index in logits.indices {
            let value = logits[index]
            if value > first {
                second = first; secondID = firstID
                first = value; firstID = index
            } else if value > second {
                second = value; secondID = index
            }
        }
        StandardError.write(Data(String(
            format: "[logit] chosen=%d top1=%d:%.4f top2=%d:%.4f margin=%.4f\n",
            chosen, firstID, first, secondID, second, first - second).utf8))
    }
}
