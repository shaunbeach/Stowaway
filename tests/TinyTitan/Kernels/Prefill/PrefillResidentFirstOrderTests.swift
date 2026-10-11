import Testing
@testable import TinyTitan

/// Resident-first tile order: the experts already in the slot cache are
/// visited first, each half in physical file order, and the reordering is a
/// permutation of the routes -- every (token, rank) pair is still there once.
@Suite struct PrefillResidentFirstOrderTests {
    // File order deliberately differs from index order: expert 7 is first.
    static let offsets: [UInt64] = (0..<8).map { UInt64(7 - $0) * 1_769_472 }

    static func pairs() -> [PrefillTokenExpertPair] {
        let routes: [[UInt32]] = [[0, 2], [5, 7], [2, 3], [1, 5], [6, 4], [0, 3]]
        return routes.enumerated().flatMap { token, experts in
            experts.enumerated().map { rank, expert in
                PrefillTokenExpertPair(token: UInt32(token), expert: expert,
                                       rank: UInt32(rank), weight: 0.5)
            }
        }
    }

    @Test func residentExpertsAreVisitedFirstInFileOrder() throws {
        let keys = PrefillMoEGrouping.residentFirstSortKeys(
            physicalOffsets: Self.offsets, resident: [2, 5, 6])
        let routes = try PrefillMoEGrouping.groupTokenExpertPairs(
            Self.pairs(), queryCount: 6, topK: 2, numExperts: 8,
            tileExpertCount: 2, expertSortKeys: keys)
        // Resident 6, 5, 2 (in file order), then the rest: 7, 4, 3, 1, 0.
        #expect(routes.groups.map(\.expert) == [6, 5, 2, 7, 4, 3, 1, 0])
    }

    @Test func reorderingKeepsEveryRouteExactlyOnce() throws {
        let plain = try PrefillMoEGrouping.groupTokenExpertPairs(
            Self.pairs(), queryCount: 6, topK: 2, numExperts: 8,
            tileExpertCount: 2, expertSortKeys: Self.offsets)
        let reordered = try PrefillMoEGrouping.groupTokenExpertPairs(
            Self.pairs(), queryCount: 6, topK: 2, numExperts: 8,
            tileExpertCount: 2,
            expertSortKeys: PrefillMoEGrouping.residentFirstSortKeys(
                physicalOffsets: Self.offsets, resident: [3, 0]))
        func key(_ p: PrefillTokenExpertPair) -> [UInt32] { [p.token, p.rank, p.expert] }
        #expect(Set(plain.sortedPairs.map(key)) == Set(reordered.sortedPairs.map(key)))
        #expect(reordered.sortedPairs.count == 12)
        // The tiles still partition the pairs: contiguous, covering, no overlap.
        var next: UInt32 = 0
        for tile in reordered.tiles {
            #expect(tile.pairStart == next)
            next = tile.pairStart + tile.pairCount
        }
        #expect(next == 12)
    }

    @Test func emptyCacheKeepsPlainFileOrder() {
        let keys = PrefillMoEGrouping.residentFirstSortKeys(
            physicalOffsets: Self.offsets, resident: [])
        let order = (0..<8).sorted { keys[$0] < keys[$1] }
        #expect(order == (0..<8).sorted { Self.offsets[$0] < Self.offsets[$1] })
    }
}
