import Testing

@testable import TinyTitan

@Suite("Route usage")
struct RouteUsageTests {
    @Test func entropyIsZeroForOneExpertAndFullWhenEven() throws {
        #expect(RouteUsage.entropyBits([9, 0, 0, 0], total: 9) == 0)
        #expect(RouteUsage.entropyBits([3, 3, 3, 3], total: 12) == 2)
        #expect(RouteUsage.entropyBits([0, 0], total: 0) == nil)
    }

    @Test func churnComparesEachTokenWithTheOneBefore() throws {
        var usage = RouteUsage(layers: 2, experts: 8)
        usage.note(layer: 0, position: 10, experts: [0, 1])
        #expect(usage.layers[0].churn == nil)
        usage.note(layer: 0, position: 11, experts: [1, 0])   // the same set
        usage.note(layer: 0, position: 12, experts: [1, 5])   // one of two is new
        let layer = usage.layers[0]
        #expect(layer.churn == 0.25)
        #expect(layer.lookups == 6 && layer.distinctExperts == 3)
        #expect(usage.layers[1] == .init(lookups: 0, distinctExperts: 0, entropyBits: nil, churn: nil))
    }

    @Test func aJumpInPositionIsNotCompared() {
        var usage = RouteUsage(layers: 1, experts: 8)
        usage.note(layer: 0, position: 10, experts: [0, 1])
        usage.note(layer: 0, position: 40, experts: [6, 7])
        #expect(usage.layers[0].churn == nil)
    }

    @Test func aLoopedLayerIsComparedOncePerToken() {
        var usage = RouteUsage(layers: 1, experts: 8)
        usage.note(layer: 0, position: 1, experts: [0, 1])
        usage.note(layer: 0, position: 1, experts: [2, 3])
        usage.note(layer: 0, position: 2, experts: [2, 3])
        #expect(usage.layers[0].churn == 0)
    }

    @Test func idsAndLayersOutOfRangeAreIgnored() {
        var usage = RouteUsage(layers: 1, experts: 2)
        usage.note(layer: 3, position: 0, experts: [0])
        usage.note(layer: 0, position: 0, experts: [0, 9])
        #expect(usage.layers[0].lookups == 1)
    }
}
