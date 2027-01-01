import Foundation
import Testing

@testable import Stowaway
@testable import StowawayServerCore

@Suite("Server prompt state store")
struct ServerPromptStateStoreTests {
    private let domain = ServerPromptCacheDomain(
        modelID: "model",
        sourceSnapshotHash: "snapshot",
        runtimeProfileHash: "profile",
        maximumContext: 16_384,
        kvStorage: "fp16",
        fp16RingEnabled: true,
        templateSHA256: "template")

    @Test func diskSnapshotSurvivesStoreRecreation() async throws {
        let root = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let entry = makeEntry(tokens: [1, 2])
        let snapshot = makeSnapshot(position: 2, payload: Data([1, 2, 3, 4, 5, 6, 7]))
        let configuration = ServerPromptCacheStorageConfiguration(
            memoryLimitBytes: 0,
            diskDirectory: root,
            diskLimitBytes: 1_024)

        let writer = try ServerPromptStateStore(configuration: configuration)
        let saved = await writer.save(entry: entry, snapshot: snapshot)
        #expect(saved.diskError == nil)
        #expect(saved.diskBytes == snapshot.payload.count)
        let entryDirectory = root.appendingPathComponent(
            entry.id.uuidString.lowercased())
        #expect(permissions(of: root) & 0o077 == 0)
        #expect(permissions(of: entryDirectory) & 0o077 == 0)
        #expect(permissions(of: entryDirectory.appendingPathComponent("metadata.json"))
            & 0o077 == 0)
        #expect(permissions(of: entryDirectory.appendingPathComponent("state.bin"))
            & 0o077 == 0)

        let reader = try ServerPromptStateStore(configuration: configuration)
        #expect(reader.loadEntries(domain: domain) == [entry])
        #expect(reader.loadEntries(domain: domain) == [entry])
        let restored = try reader.loadSnapshot(entryID: entry.id)
        #expect(restored.tier == "ssd")
        #expect(restored.snapshot == snapshot)
    }

    @Test func memoryLRUEvictsOldestUnbackedSnapshot() async throws {
        let store = try ServerPromptStateStore(
            configuration: ServerPromptCacheStorageConfiguration(
                memoryLimitBytes: 10,
                diskDirectory: nil,
                diskLimitBytes: 0))
        let first = makeEntry(tokens: [1])
        let second = makeEntry(tokens: [2])
        let firstSnapshot = makeSnapshot(position: 1, payload: Data(repeating: 1, count: 6))
        let secondSnapshot = makeSnapshot(position: 1, payload: Data(repeating: 2, count: 6))

        _ = await store.save(entry: first, snapshot: firstSnapshot)
        let saved = await store.save(entry: second, snapshot: secondSnapshot)

        #expect(saved.unbackedEntryIDs.contains(first.id))
        #expect(!store.contains(first.id))
        #expect(store.contains(second.id))
        #expect(try store.loadSnapshot(entryID: second.id).snapshot == secondSnapshot)
    }

    /// Spill, not write-through: a snapshot RAM can hold is not written to
    /// the SSD, so a short conversation costs no disk writes at all.
    @Test func snapshotThatFitsInMemoryIsNotWrittenToDisk() async throws {
        let root = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let store = try ServerPromptStateStore(
            configuration: ServerPromptCacheStorageConfiguration(
                memoryLimitBytes: 64,
                diskDirectory: root,
                diskLimitBytes: 1_024))
        let entry = makeEntry(tokens: [1])
        let saved = await store.save(
            entry: entry, snapshot: makeSnapshot(position: 1, payload: Data(repeating: 1, count: 6)))
        #expect(saved.diskBytes == 0)
        #expect(saved.memoryBytes == 6)
        #expect(saved.unbackedEntryIDs.isEmpty)
        #expect(!FileManager.default.fileExists(
            atPath: root.appendingPathComponent(entry.id.uuidString.lowercased()).path))
        #expect(try store.loadSnapshot(entryID: entry.id).tier == "ram")
    }

    /// A snapshot pushed out of RAM goes to disk instead of being dropped, so
    /// returning to an older conversation is a disk read, not a re-prefill.
    @Test func snapshotPushedOutOfMemorySpillsToDisk() async throws {
        let root = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let store = try ServerPromptStateStore(
            configuration: ServerPromptCacheStorageConfiguration(
                memoryLimitBytes: 10,
                diskDirectory: root,
                diskLimitBytes: 1_024))
        let first = makeEntry(tokens: [1])
        let second = makeEntry(tokens: [2])
        let firstSnapshot = makeSnapshot(position: 1, payload: Data(repeating: 1, count: 6))
        _ = await store.save(entry: first, snapshot: firstSnapshot)
        let saved = await store.save(
            entry: second, snapshot: makeSnapshot(position: 1, payload: Data(repeating: 2, count: 6)))

        #expect(saved.diskError == nil)
        #expect(saved.unbackedEntryIDs.isEmpty)
        #expect(saved.memoryBytes == 6)
        #expect(saved.diskBytes == 6)
        #expect(store.contains(first.id))
        let restored = try store.loadSnapshot(entryID: first.id)
        #expect(restored.tier == "ssd")
        #expect(restored.snapshot == firstSnapshot)
    }

    /// A snapshot marked to discard on eviction (the edit save point) is
    /// dropped, not written to disk, when RAM pushes it out; an unmarked one
    /// still spills.
    @Test func aDiscardMarkedSnapshotIsDroppedNotSpilled() async throws {
        let root = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let configuration = ServerPromptCacheStorageConfiguration(
            memoryLimitBytes: 10, diskDirectory: root, diskLimitBytes: 1_024)
        let store = try ServerPromptStateStore(configuration: configuration)
        let kept = makeEntry(tokens: [1])
        _ = await store.save(entry: kept, snapshot: makeSnapshot(
            position: 1, payload: Data(repeating: 1, count: 6)))
        store.markDiscardOnEviction(kept.id)
        let next = makeEntry(tokens: [2])
        let saved = await store.save(entry: next, snapshot: makeSnapshot(
            position: 1, payload: Data(repeating: 2, count: 6)))
        #expect(saved.diskBytes == 0, "the marked snapshot was not written")
        #expect(!store.contains(kept.id))
        #expect(store.contains(next.id))

        // Unmarked, the same push spills as before.
        let third = makeEntry(tokens: [3])
        let spilled = await store.save(entry: third, snapshot: makeSnapshot(
            position: 1, payload: Data(repeating: 3, count: 6)))
        #expect(spilled.diskBytes == 6)
        #expect(store.contains(next.id))
        #expect(store.contains(third.id))
    }

    /// What is only in RAM is written out when the store goes away (server
    /// shutdown, model unload), so the next store finds it on disk.
    @Test func memoryOnlySnapshotIsFlushedToDiskOnRelease() async throws {
        let root = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let configuration = ServerPromptCacheStorageConfiguration(
            memoryLimitBytes: 64,
            diskDirectory: root,
            diskLimitBytes: 1_024)
        let entry = makeEntry(tokens: [1, 2])
        let snapshot = makeSnapshot(position: 2, payload: Data([1, 2, 3, 4, 5, 6, 7]))
        do {
            let writer = try ServerPromptStateStore(configuration: configuration)
            let saved = await writer.save(entry: entry, snapshot: snapshot)
            #expect(saved.diskBytes == 0)
        }
        // The save's disk-queue block can hold the last reference for a
        // moment after `save` returns, so the flush lands shortly after.
        let metadata = root.appendingPathComponent(entry.id.uuidString.lowercased())
            .appendingPathComponent("metadata.json")
        for _ in 0..<200 where !FileManager.default.fileExists(atPath: metadata.path) {
            try await Task.sleep(for: .milliseconds(10))
        }
        let reader = try ServerPromptStateStore(configuration: configuration)
        #expect(reader.loadEntries(domain: domain) == [entry])
        let restored = try reader.loadSnapshot(entryID: entry.id)
        #expect(restored.tier == "ssd")
        #expect(restored.snapshot == snapshot)
    }

    @Test func diskLRUEvictsOldestUnbackedSnapshot() async throws {
        let root = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let store = try ServerPromptStateStore(
            configuration: ServerPromptCacheStorageConfiguration(
                memoryLimitBytes: 0,
                diskDirectory: root,
                diskLimitBytes: 10))
        let first = makeEntry(tokens: [1])
        let second = makeEntry(tokens: [2])

        _ = await store.save(
            entry: first,
            snapshot: makeSnapshot(
                position: 1,
                payload: Data(repeating: 1, count: 6)))
        let saved = await store.save(
            entry: second,
            snapshot: makeSnapshot(
                position: 1,
                payload: Data(repeating: 2, count: 6)))

        #expect(saved.unbackedEntryIDs.contains(first.id))
        #expect(!store.contains(first.id))
        #expect(store.contains(second.id))
        #expect(saved.diskBytes == 6)
    }

    @Test func corruptDiskPayloadFailsClosedAndIsRemoved() async throws {
        let root = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let entry = makeEntry(tokens: [1, 2])
        let snapshot = makeSnapshot(position: 2, payload: Data([1, 2, 3, 4, 5, 6, 7]))
        let configuration = ServerPromptCacheStorageConfiguration(
            memoryLimitBytes: 0,
            diskDirectory: root,
            diskLimitBytes: 1_024)
        let writer = try ServerPromptStateStore(configuration: configuration)
        _ = await writer.save(entry: entry, snapshot: snapshot)
        let payload = root
            .appendingPathComponent(entry.id.uuidString.lowercased())
            .appendingPathComponent("state.bin")
        try Data([9, 2, 3, 4, 5, 6, 7]).write(to: payload)

        let reader = try ServerPromptStateStore(configuration: configuration)
        #expect(reader.loadEntries(domain: domain) == [entry])
        #expect(throws: ServerPromptStateStoreError.self) {
            try reader.loadSnapshot(entryID: entry.id)
        }
        #expect(!FileManager.default.fileExists(
            atPath: payload.deletingLastPathComponent().path))
    }

    /// What a server killed in the middle of a write leaves behind: a partial
    /// `.tmp-` directory goes, and a snapshot moved aside (`.bak-`) comes back
    /// when its replacement never arrived. Fresh ones are left alone, since
    /// another server may be writing them.
    @Test func interruptedWritesAreReclaimed() async throws {
        let root = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let configuration = ServerPromptCacheStorageConfiguration(
            memoryLimitBytes: 0, diskDirectory: root, diskLimitBytes: 1_024)
        let orphaned = makeEntry(tokens: [1, 2])
        let replaced = makeEntry(tokens: [3, 4])
        let writer = try ServerPromptStateStore(configuration: configuration)
        for entry in [orphaned, replaced] {
            _ = await writer.save(entry: entry, snapshot: makeSnapshot(
                position: 2, payload: Data([1, 2, 3, 4, 5, 6, 7])))
        }
        func id(_ entry: ServerPromptCacheEntry) -> String { entry.id.uuidString.lowercased() }
        func leftover(_ prefix: String, _ entry: ServerPromptCacheEntry) -> URL {
            root.appendingPathComponent("\(prefix)-\(id(entry))-\(UUID().uuidString.lowercased())")
        }
        let manager = FileManager.default
        try manager.moveItem(at: root.appendingPathComponent(id(orphaned)), to: leftover(".bak", orphaned))
        try manager.createDirectory(at: leftover(".bak", replaced), withIntermediateDirectories: false)
        try manager.createDirectory(at: leftover(".tmp", replaced), withIntermediateDirectories: false)
        let unrelated = root.appendingPathComponent(".tmp-notes")
        try manager.createDirectory(at: unrelated, withIntermediateDirectories: false)

        let reader = try ServerPromptStateStore(configuration: configuration)
        #expect(reader.loadEntries(domain: domain) == [replaced])
        #expect(try manager.contentsOfDirectory(atPath: root.path).count == 5)

        // An hour on: everything left behind is old.
        let later = try ServerPromptStateStore(configuration: configuration,
                                               interruptedWriteAge: -60)
        #expect(Set(later.loadEntries(domain: domain).map(\.id)) == [orphaned.id, replaced.id])
        #expect(Set(try manager.contentsOfDirectory(atPath: root.path))
            == [id(orphaned), id(replaced), ".tmp-notes"])
    }

    @Test func runtimeProfileHashIgnoresExpertCacheSlots() throws {
        let s48 = try RuntimeConfiguration(expertCacheSlots: 48)
        let s57 = try RuntimeConfiguration(expertCacheSlots: 57)
        let s96 = try RuntimeConfiguration(expertCacheSlots: 96)
        #expect(ServerModelSession.runtimeProfileHash(for: s48)
                == ServerModelSession.runtimeProfileHash(for: s57))
        #expect(ServerModelSession.runtimeProfileHash(for: s57)
                == ServerModelSession.runtimeProfileHash(for: s96))

        let fp16KV = try RuntimeConfiguration(expertCacheSlots: 96, kvCachePrecision: .fp16)
        #expect(ServerModelSession.runtimeProfileHash(for: s96)
                != ServerModelSession.runtimeProfileHash(for: fp16KV))
    }

    private func makeEntry(tokens: [Int32]) -> ServerPromptCacheEntry {
        ServerPromptCacheEntry(
            id: UUID(),
            domain: domain,
            inputMessages: [GFTokenizer.Message(role: .user, content: "prompt")],
            tools: [],
            assistantTurn: CachedAssistantTurn(
                message: GFTokenizer.Message(role: .assistant, content: "answer"),
                rawStopReason: .endOfTurn),
            kvBackedTokenIDs: tokens,
            uncommittedBoundaryTokenIDs: [99],
            kvPosition: tokens.count)
    }

    private func makeSnapshot(position: Int, payload: Data) -> InferenceStateSnapshot {
        InferenceStateSnapshot(
            descriptor: InferenceStateSnapshotDescriptor(
                position: position,
                kvSegmentLengths: [payload.count - 3],
                gdnSegmentLengths: [3],
                payloadBytes: payload.count),
            payload: payload)
    }

    private func temporaryDirectory() -> URL {
        FileManager.default.temporaryDirectory
            .appendingPathComponent("stowaway-prompt-cache-tests-\(UUID().uuidString)")
    }

    private func permissions(of url: URL) -> Int {
        let attributes = try? FileManager.default.attributesOfItem(atPath: url.path)
        return attributes?[.posixPermissions] as? Int ?? 0o777
    }
}
