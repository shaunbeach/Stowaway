import Foundation
import Testing
@testable import TinyTitanServerCore

/// The warm-start list belongs to exactly one model: another model, another
/// install or another layer count reads as no list, and neither an empty cache
/// nor a session that served no request overwrites a useful one.
@Suite("Server expert warm start")
struct ServerExpertWarmStartTests {
    private func temporaryDirectory() -> URL {
        FileManager.default.temporaryDirectory
            .appendingPathComponent("tinytitan-warm-tests-\(UUID().uuidString)")
    }

    @Test func aListRoundTripsForItsOwnModelOnly() throws {
        let root = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let url = ServerExpertWarmList.fileURL(directory: root, modelID: "ornith-1.5-35b-a3b-4bit")
        #expect(url.lastPathComponent == "expert-warm-ornith-1.5-35b-a3b-4bit.json")
        let layers = [[3, 1], [], [7]]
        try ServerExpertWarmList.save(layers: layers, modelID: "ornith-1.5-35b-a3b-4bit",
                                      sourceSnapshotHash: "abc", to: url)

        #expect(ServerExpertWarmList.load(from: url, modelID: "ornith-1.5-35b-a3b-4bit",
                                          sourceSnapshotHash: "abc", layerCount: 3) == layers)
        #expect(ServerExpertWarmList.load(from: url, modelID: "qwen3.6-35b-a3b-4bit",
                                          sourceSnapshotHash: "abc", layerCount: 3) == nil)
        #expect(ServerExpertWarmList.load(from: url, modelID: "ornith-1.5-35b-a3b-4bit",
                                          sourceSnapshotHash: "other", layerCount: 3) == nil)
        #expect(ServerExpertWarmList.load(from: url, modelID: "ornith-1.5-35b-a3b-4bit",
                                          sourceSnapshotHash: "abc", layerCount: 40) == nil)
    }

    @Test func anEmptyCacheDoesNotOverwriteAUsefulList() throws {
        let root = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let url = ServerExpertWarmList.fileURL(directory: root, modelID: "m")
        try ServerExpertWarmList.save(layers: [[1, 2]], modelID: "m", sourceSnapshotHash: nil, to: url)
        try ServerExpertWarmList.save(layers: [[], []], modelID: "m", sourceSnapshotHash: nil, to: url)
        #expect(ServerExpertWarmList.load(from: url, modelID: "m", sourceSnapshotHash: nil,
                                          layerCount: 1) == [[1, 2]])
    }

    @Test func theFirstRequestStopsAWarmUp() {
        let control = ServerWarmStartControl()
        #expect(!control.isStopped && !control.hasServed)
        control.beginServing()
        #expect(control.isStopped && control.hasServed)
    }

    @Test func aReleaseWithoutARequestDoesNotCountAsServing() {
        let control = ServerWarmStartControl()
        control.stop()
        #expect(control.isStopped)
        #expect(!control.hasServed)
    }

    /// A server stopped before any request (a probe, a quick switch away) holds
    /// only part of the list its warm start was reading back. Saving that
    /// shortened a full 88-slot list to 464 experts on 2026-12-06.
    @Test func aSessionThatServedNothingKeepsTheEarlierList() throws {
        let root = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let url = ServerExpertWarmList.fileURL(directory: root, modelID: "m")
        let full = [[1, 2, 3], [4, 5, 6]]
        try ServerExpertWarmList.save(layers: full, modelID: "m", sourceSnapshotHash: nil, to: url)

        var computed = false
        let wrote = try ServerExpertWarmList.saveOnRelease(
            served: false, layers: { computed = true; return [[1, 2, 3], []] }(),
            modelID: "m", sourceSnapshotHash: nil, to: url)
        #expect(!wrote)
        #expect(!computed)
        #expect(ServerExpertWarmList.load(from: url, modelID: "m", sourceSnapshotHash: nil,
                                          layerCount: 2) == full)
    }

    @Test func aSessionThatServedARequestSavesItsCache() throws {
        let root = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let url = ServerExpertWarmList.fileURL(directory: root, modelID: "m")
        try ServerExpertWarmList.save(layers: [[1, 2, 3], [4, 5, 6]], modelID: "m",
                                      sourceSnapshotHash: nil, to: url)
        #expect(try ServerExpertWarmList.saveOnRelease(served: true, layers: [[9], [8, 7]],
                                                       modelID: "m", sourceSnapshotHash: nil, to: url))
        #expect(ServerExpertWarmList.load(from: url, modelID: "m", sourceSnapshotHash: nil,
                                          layerCount: 2) == [[9], [8, 7]])
        // Served but empty (nothing cached) still writes nothing.
        #expect(try !ServerExpertWarmList.saveOnRelease(served: true, layers: [[], []],
                                                        modelID: "m", sourceSnapshotHash: nil, to: url))
    }
}
