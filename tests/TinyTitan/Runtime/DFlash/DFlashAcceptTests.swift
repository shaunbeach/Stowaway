import Foundation
import Testing
@testable import TinyTitan

/// Phase 6 (docs/studies/qwen4-dflash.md): the accept rule for one-hot drafts keeps the
/// target's distribution exactly. A toy target over three tokens, two
/// positions deep; every sample outcome of a block of two drafts is enumerated
/// with its exact probability, and the emitted sequences' distribution is
/// compared with sampling the target token by token. No tolerance beyond
/// double rounding: the rule must not reweight anything.
@Suite struct DFlashAcceptTests {
    /// p(x1) and p(x2 | x1), x in 0...2; rows of each sum to 1.
    static let p1: [Double] = [0.5, 0.3, 0.2]
    static let p2: [[Double]] = [[0.6, 0.3, 0.1], [0.2, 0.2, 0.6], [0.1, 0.7, 0.2]]
    static let p3: [[Double]] = [[0.25, 0.25, 0.5], [0.4, 0.4, 0.2], [0.9, 0.05, 0.05]]

    /// The target's own distribution over the first `length` emitted tokens.
    static func direct(_ seq: [Int]) -> Double {
        var p = p1[seq[0]]
        if seq.count > 1 { p *= p2[seq[0]][seq[1]] }
        if seq.count > 2 { p *= p3[seq[1]][seq[2]] }
        return p
    }

    @Test(arguments: [[0, 0], [0, 1], [1, 2], [2, 2]])
    func theEmittedTokensFollowTheTargetExactly(drafts: [Int]) {
        // Row j samples position j+1 given the drafts before it.
        var emitted: [[Int]: Double] = [:]
        for t0 in 0..<3 {
            for t1 in 0..<3 {
                for t2 in 0..<3 {
                    let w = Self.p1[t0] * Self.p2[drafts[0]][t1] * Self.p3[drafts[1]][t2]
                    let out = RealForwardRunner.dflashEmitted(drafts: drafts.map(Int32.init),
                                                             targets: [t0, t1, t2].map(Int32.init))
                    emitted[out.tokens.map(Int.init), default: 0] += w
                }
            }
        }
        // A block that stops early is followed by plain sampling; extend
        // every emitted prefix to length 3 with the target's own conditionals
        // and compare the joint over three tokens.
        var joint: [[Int]: Double] = [:]
        for (seq, w) in emitted {
            switch seq.count {
            case 3: joint[seq, default: 0] += w
            case 2:
                for x in 0..<3 { joint[seq + [x], default: 0] += w * Self.p3[seq[1]][x] }
            default:
                for x in 0..<3 {
                    for y in 0..<3 {
                        joint[seq + [x, y], default: 0] += w * Self.p2[seq[0]][x] * Self.p3[x][y]
                    }
                }
            }
        }
        for a in 0..<3 { for b in 0..<3 { for c in 0..<3 {
            let got = joint[[a, b, c]] ?? 0
            #expect(abs(got - Self.direct([a, b, c])) < 1e-12, "\(drafts): \([a, b, c]) \(got)")
        } } }
    }

    @Test func keptCountsStopAtTheFirstMismatch() {
        let r = RealForwardRunner.dflashEmitted(drafts: [5, 6, 7], targets: [5, 9, 7, 1])
        #expect(r.kept == 1 && r.tokens == [5, 9])
        let all = RealForwardRunner.dflashEmitted(drafts: [5, 6], targets: [5, 6, 8])
        #expect(all.kept == 2 && all.tokens == [5, 6, 8])
        let none = RealForwardRunner.dflashEmitted(drafts: [], targets: [3])
        #expect(none.kept == 0 && none.tokens == [3])
    }
}
