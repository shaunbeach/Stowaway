import Foundation

/// The gaps between one reply's tokens. Every gap is kept while the reply is
/// written (four bytes each), so the percentiles are exact; the histogram is
/// what adds up over many requests.
struct TokenLatency: Sendable {
    /// A pause this long is seen by a reader as a stall.
    static let stallMilliseconds = 500.0
    /// Upper edges in milliseconds, inclusive; one more bucket holds the rest.
    /// Part of the record format: change them only with `schema_version`.
    static let bucketEdges: [Double] = [
        5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 140, 160, 200, 250,
        300, 400, 500, 750, 1_000, 2_000, 5_000, 10_000,
    ]

    private(set) var gaps: [Float] = []

    mutating func note(from last: ContinuousClock.Instant, to now: ContinuousClock.Instant) {
        gaps.append(Float(RequestTimings.seconds(last.duration(to: now)) * 1000))
    }

    struct Summary: Sendable, Equatable {
        var count: Int
        var p50, p95, p99, max: Double
        var stalls: Int
        var buckets: [Int]
    }

    /// Nil for a reply of fewer than two tokens, which has no gap.
    var summary: Summary? {
        guard !gaps.isEmpty else { return nil }
        let sorted = gaps.sorted()
        // Nearest rank: always a gap that happened, never one in between.
        func percentile(_ share: Double) -> Double {
            let rank = Int((share * Double(sorted.count)).rounded(.up))
            return Double(sorted[min(sorted.count, Swift.max(1, rank)) - 1]).telemetryRounded(3)
        }
        var buckets = [Int](repeating: 0, count: Self.bucketEdges.count + 1)
        var edge = 0
        for gap in sorted {
            while edge < Self.bucketEdges.count, Double(gap) > Self.bucketEdges[edge] { edge += 1 }
            buckets[edge] += 1
        }
        return Summary(count: sorted.count, p50: percentile(0.5), p95: percentile(0.95),
                       p99: percentile(0.99), max: percentile(1),
                       stalls: sorted.count { Double($0) >= Self.stallMilliseconds },
                       buckets: buckets)
    }
}
