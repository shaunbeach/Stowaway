import Testing
@testable import TinyTitan

/// `TINYTITAN_LAYER_SLOTS` (`ExpertLayerSlots`): enforces exact layer counts
/// strictly inside the base count's memory budget.
@Suite struct ExpertLayerSlotsTests {
    private func resolve(_ text: String, base: Int = 96, bytes: [Int] = [2, 2, 3, 3],
                         elastic: Bool = false) throws -> [Int] {
        try ExpertLayerSlots(parsing: text).resolved(
            base: base, slotBytes: bytes, minimum: 8, maximum: 256, elasticSlots: elastic)
    }

    @Test func unsetKeepsTheProfilesLayout() throws {
        #expect(try ExpertLayerSlots.fromEnvironment([:]) == nil)
        #expect(try ExpertLayerSlots.fromEnvironment(["TINYTITAN_LAYER_SLOTS": "96, 88"])?.counts
                == [96, 88])
    }

    @Test func movesSlotsInsideTheByteBudget() throws {
        #expect(try resolve("96,96,96,96") == [96, 96, 96, 96])
        // 24 slots of 2 bytes pay for 16 of 3, not for 24.
        #expect(try resolve("72,96,112,96") == [72, 96, 112, 96])
        #expect(throws: RuntimeConfigurationError.self) { try resolve("72,96,120,96") }
    }

    @Test(arguments: ["", "96", "96,96,96", "96,96,96,96,96", "96,96,96,", "96,x,96,96",
                      "96,-8,96,96", "96,0,96,96", "96,92,96,96", "8,8,8,264"])
    func refusesWhatItCannotRunAsNamed(_ text: String) {
        #expect(throws: RuntimeConfigurationError.self) { try resolve(text) }
    }

    @Test func refusesElasticSlots() {
        #expect(throws: RuntimeConfigurationError.self) { try resolve("96,96,96,96", elastic: true) }
    }
}
