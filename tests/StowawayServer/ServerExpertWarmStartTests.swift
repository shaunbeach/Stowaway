import Foundation
import Testing
@testable import Stowaway
@testable import StowawayServerCore

/// The warm-start list belongs to exactly one model: another model, another
/// install or another layer count reads as no list, and neither an empty cache
/// nor a session that served no request overwrites a useful one.
@Suite("Server expert warm start")
struct ServerExpertWarmStartTests {
    private func temporaryDirectory() -> URL {
        FileManager.default.temporaryDirectory
            .appendingPathComponent("stowaway-warm-tests-\(UUID().uuidString)")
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

    @Test func v2HotnessPersistsDecaysAndFallsBackToRouterNormOnColdBoot() throws {
        let root = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let url = ServerExpertWarmList.fileURL(directory: root, modelID: "m")
        let t0: Double = 1_700_000_000

        // 1. Fresh cold boot (no file): falls back to router-norm ranking.
        let coldTable = ExpertHotnessTable(layerCount: 2, expertsPerLayer: 8, nowUnixSeconds: t0)
        let coldResolved = ServerExpertWarmList.resolveStartup(
            from: url,
            modelID: "m",
            sourceSnapshotHash: "h1",
            layerCount: 2,
            slotCounts: [3, 3],
            hotnessTable: coldTable,
            coldPrewarm: true,
            nowUnixSeconds: t0,
            routerNormFallback: { [[4, 1, 0], [7, 2, 3]] })
        #expect(coldResolved == ServerExpertWarmList.ResolvedWarmStart(
            layers: [[4, 1, 0], [7, 2, 3]], source: .routerNormFallback))

        // Cold prewarm disabled returns nil when no file exists.
        let disabledCold = ServerExpertWarmList.resolveStartup(
            from: url, modelID: "m", sourceSnapshotHash: "h1",
            layerCount: 2, slotCounts: [3, 3], hotnessTable: coldTable,
            coldPrewarm: false, nowUnixSeconds: t0,
            routerNormFallback: { [[4, 1, 0], [7, 2, 3]] })
        #expect(disabledCold == nil)

        // 2. Save v2 file with hotness snapshot and verify decayed reload after 30 min.
        let activeTable = ExpertHotnessTable(layerCount: 2, expertsPerLayer: 8, nowUnixSeconds: t0)
        activeTable.record(layer: 0, experts: [6, 3], nowUnixSeconds: t0)
        activeTable.record(layer: 1, experts: [2], nowUnixSeconds: t0)
        let snap = activeTable.exportSnapshot(nowUnixSeconds: t0)
        try ServerExpertWarmList.saveOnRelease(
            served: true,
            layers: activeTable.rankedExperts(nowUnixSeconds: t0),
            hotness: snap,
            modelID: "m",
            sourceSnapshotHash: "h1",
            to: url)

        let nextTable = ExpertHotnessTable(layerCount: 2, expertsPerLayer: 8, nowUnixSeconds: t0 + 1_800)
        let warmResolved = ServerExpertWarmList.resolveStartup(
            from: url, modelID: "m", sourceSnapshotHash: "h1",
            layerCount: 2, slotCounts: [3, 3], hotnessTable: nextTable,
            coldPrewarm: true, nowUnixSeconds: t0 + 1_800,
            routerNormFallback: { [[0]] })
        #expect(warmResolved == ServerExpertWarmList.ResolvedWarmStart(
            layers: [[6, 3], [2]], source: .hotnessFile))
        #expect(abs(nextTable.score(layer: 0, expert: 6, at: t0 + 1_800)
                    - activeTable.score(layer: 0, expert: 6, at: t0) * 0.5) < 1e-4)

        // 3. Legacy v1 file without hotness still resolves cleanly.
        let v1JSON = #"{"version":1,"modelID":"m","sourceSnapshotHash":"h1","layers":[[5,1],[4]]}"#
        try Data(v1JSON.utf8).write(to: url)
        let legacyTable = ExpertHotnessTable(layerCount: 2, expertsPerLayer: 8, nowUnixSeconds: t0)
        let legacyResolved = ServerExpertWarmList.resolveStartup(
            from: url, modelID: "m", sourceSnapshotHash: "h1",
            layerCount: 2, slotCounts: [3, 3], hotnessTable: legacyTable,
            coldPrewarm: true, nowUnixSeconds: t0,
            routerNormFallback: { [[0]] })
        #expect(legacyResolved == ServerExpertWarmList.ResolvedWarmStart(
            layers: [[5, 1], [4]], source: .warmListFile))
    }
}
