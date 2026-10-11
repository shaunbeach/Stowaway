import Foundation
import Metal
import Testing
@testable import TinyTitan

/// Warm start at the model: what is cached can be listed and read back, an
/// expert already resident is not read twice, and a layer never takes more
/// experts than it has slots.
@Suite struct ModelWarmStartTests {
    @Test func warmLoadingFillsTheCacheAndListsIt() throws {
        let dir = try ModelLoaderTests.writeToySynthetic()
        defer { try? FileManager.default.removeItem(at: dir) }
        let device = try #require(MTLCreateSystemDefaultDevice())
        let model = try Model.load(directoryURL: dir, device: device,
                                   expecting: .qwenToy(), streamingMode: .pread(slotCount: 4))
        let initial = model.routedExpertWarmList()
        #expect(initial.allSatisfy { $0.isEmpty })

        #expect(try model.warmRoutedExperts(layer: 1, experts: [5, 3, 1]) == 3)
        #expect(Set(model.routedExpertWarmList()[1]) == [1, 3, 5])
        // Already resident: nothing to read.
        #expect(try model.warmRoutedExperts(layer: 1, experts: [3, 5]) == 0)
        // Never past the layer's slots (4), whatever the list asks for.
        #expect(try model.warmRoutedExperts(layer: 1, experts: [0, 2, 4, 6]) == 1)
        #expect(model.routedExpertWarmList()[1].count == 4)
        // Out-of-range ids are skipped, not trusted.
        #expect(try model.warmRoutedExperts(layer: 0, experts: [-1, 9_999]) == 0)
    }
}
