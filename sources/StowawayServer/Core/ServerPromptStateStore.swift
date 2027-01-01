import CryptoKit
import Foundation
import Stowaway
import Synchronization

struct ServerPromptCacheStorageConfiguration: Sendable, Equatable {
    let memoryLimitBytes: Int
    let diskDirectory: URL?
    let diskLimitBytes: Int

    init(memoryLimitBytes: Int,
         diskDirectory: URL?,
         diskLimitBytes: Int) {
        precondition(memoryLimitBytes >= 0)
        precondition(diskLimitBytes >= 0)
        self.memoryLimitBytes = memoryLimitBytes
        self.diskDirectory = diskDirectory
        self.diskLimitBytes = diskLimitBytes
    }
}

struct ServerPromptStateSaveResult: Sendable, Equatable {
    let unbackedEntryIDs: [UUID]
    let diskError: String?
    let memoryBytes: Int
    let diskBytes: Int
}

enum ServerPromptStateStoreError: Error, CustomStringConvertible {
    case missing(UUID)
    case corrupt(UUID, String)

    var description: String {
        switch self {
        case .missing(let id):
            "prompt-cache state \(id.uuidString.lowercased()) is unavailable"
        case .corrupt(let id, let reason):
            "prompt-cache state \(id.uuidString.lowercased()) is corrupt: \(reason)"
        }
    }
}

/// Persistent + in-memory backing for published prompt-cache entries.
///
/// Concurrency model: the store is shared between the session actor (restore,
/// remove, contains) and the detached save tasks. All in-memory bookkeeping is
/// guarded by `state`; all disk writes are serialized on `diskQueue` so
/// concurrent saves (a later generation's snapshot while an earlier write is
/// still in flight) never interleave file operations or clobber each other.
/// unchecked-invariant: see the concurrency note above -- in-memory
/// bookkeeping is guarded by `state`, and every disk write is serialized on
/// `diskQueue` so concurrent saves cannot interleave file operations.
final class ServerPromptStateStore: @unchecked Sendable {
    private struct DiskMetadata: Codable {
        static let currentVersion = 1

        let version: Int
        let entry: ServerPromptCacheEntry
        let descriptor: InferenceStateSnapshotDescriptor
        let payloadSHA256: String
    }

    private struct DiskRecord {
        let metadata: DiskMetadata
        let directory: URL
        let payload: URL
        var modificationDate: Date
    }

    private static let metadataName = "metadata.json"
    private static let payloadName = "state.bin"
    private static let maximumMetadataBytes = 16 * 1_048_576

    /// Hard ceiling for one snapshot capture (S2). A snapshot above this is
    /// never allocated, bounding the multi-GiB capture + write cost regardless
    /// of a large configured disk budget (default 8 GiB).
    static let maximumCaptureBytes = 4 * 1_024 * 1_048_576

    private struct State {
        var memory: [UUID: InferenceStateSnapshot] = [:]
        /// The entry each RAM snapshot belongs to, kept so a snapshot pushed
        /// out of RAM can still be written to disk with its metadata.
        var memoryEntries: [UUID: ServerPromptCacheEntry] = [:]
        var memoryLRU: [UUID] = []
        var memoryBytes = 0
        var disk: [UUID: DiskRecord] = [:]
        var diskLRU: [UUID] = []
        var diskBytes = 0
        /// RAM snapshots that are dropped, not written to disk, when they are
        /// pushed out of RAM or the store goes away (`markDiscardOnEviction`).
        var discardOnEviction: Set<UUID> = []
    }

    private let configuration: ServerPromptCacheStorageConfiguration
    private let fileManager: FileManager
    private let state = Mutex(State())
    private let diskQueue = DispatchQueue(
        label: "stowaway.prompt-state-store.disk",
        qos: .utility)

    var maximumSnapshotBytes: Int {
        min(max(configuration.memoryLimitBytes,
                configuration.diskDirectory == nil ? 0 : configuration.diskLimitBytes),
            Self.maximumCaptureBytes)
    }

    init(configuration: ServerPromptCacheStorageConfiguration,
         fileManager: FileManager = .default,
         interruptedWriteAge: TimeInterval = 3_600) throws {
        self.configuration = configuration
        self.interruptedWriteAge = interruptedWriteAge
        self.fileManager = fileManager
        if let root = configuration.diskDirectory {
            try fileManager.createDirectory(
                at: root,
                withIntermediateDirectories: true,
                attributes: [.posixPermissions: 0o700])
            try fileManager.setAttributes(
                [.posixPermissions: 0o700],
                ofItemAtPath: root.path)
        }
    }

    func loadEntries(domain: ServerPromptCacheDomain) -> [ServerPromptCacheEntry] {
        state.withLock { state in
            state.disk.removeAll(keepingCapacity: true)
            state.diskLRU.removeAll(keepingCapacity: true)
            state.diskBytes = 0
        }
        guard let root = configuration.diskDirectory,
              configuration.diskLimitBytes > 0 else { return [] }
        reclaimInterruptedWrites(in: root)
        let keys: Set<URLResourceKey> = [
            .isDirectoryKey,
            .isSymbolicLinkKey,
            .contentModificationDateKey,
            .fileSizeKey,
        ]
        guard let children = try? fileManager.contentsOfDirectory(
            at: root,
            includingPropertiesForKeys: Array(keys),
            options: [.skipsHiddenFiles]) else { return [] }

        var loaded: [DiskRecord] = []
        for directory in children {
            guard let directoryID = UUID(uuidString: directory.lastPathComponent),
                  let values = try? directory.resourceValues(forKeys: keys),
                  values.isDirectory == true,
                  values.isSymbolicLink != true else { continue }
            let metadataURL = directory.appendingPathComponent(Self.metadataName)
            let payloadURL = directory.appendingPathComponent(Self.payloadName)
            guard let metadataValues = try? metadataURL.resourceValues(
                forKeys: [.fileSizeKey, .isRegularFileKey, .isSymbolicLinkKey]),
                  metadataValues.isRegularFile == true,
                  metadataValues.isSymbolicLink != true,
                  let metadataSize = metadataValues.fileSize,
                  metadataSize <= Self.maximumMetadataBytes,
                  let metadataData = try? Data(contentsOf: metadataURL),
                  let metadata = try? JSONDecoder().decode(
                    DiskMetadata.self,
                    from: metadataData),
                  metadata.version == DiskMetadata.currentVersion,
                  metadata.entry.id == directoryID,
                  metadata.descriptor.version
                    == InferenceStateSnapshotDescriptor.currentVersion,
                  metadata.entry.kvPosition == metadata.descriptor.position,
                  (try? metadata.descriptor.validatedPayloadBytes()) != nil,
                  let payloadValues = try? payloadURL.resourceValues(
                    forKeys: [.fileSizeKey, .isRegularFileKey, .isSymbolicLinkKey]),
                  payloadValues.isRegularFile == true,
                  payloadValues.isSymbolicLink != true,
                  payloadValues.fileSize == metadata.descriptor.payloadBytes else {
                continue
            }
            loaded.append(DiskRecord(
                metadata: metadata,
                directory: directory,
                payload: payloadURL,
                modificationDate: values.contentModificationDate ?? .distantPast))
        }

        loaded.sort { $0.modificationDate < $1.modificationDate }
        state.withLock { state in
            for record in loaded {
                let id = record.metadata.entry.id
                state.disk[id] = record
                state.diskLRU.append(id)
                state.diskBytes += record.metadata.descriptor.payloadBytes
            }
        }
        _ = evictDiskIfNeeded()
        return state.withLock { state in
            state.diskLRU.compactMap {
                guard let entry = state.disk[$0]?.metadata.entry,
                      entry.domain == domain else { return nil }
                return entry
            }
        }
    }

    /// How long a write's temporary directory may sit before it counts as left
    /// behind. Far longer than any write, because another server can be using
    /// this folder and its running write must not be taken for a dead one.
    private let interruptedWriteAge: TimeInterval

    /// Cleans up after a server that stopped in the middle of `writeDisk`: a
    /// half-written `.tmp-` directory is deleted, and a `.bak-` one, the
    /// earlier snapshot moved aside for the swap, goes back when its
    /// replacement never arrived. Neither is listed as an entry, so without
    /// this they stay for good, outside the disk limit.
    private func reclaimInterruptedWrites(in root: URL) {
        // Moving a directory changes its attributes, not its contents' date.
        let key = URLResourceKey.attributeModificationDateKey
        guard let children = try? fileManager.contentsOfDirectory(
            at: root, includingPropertiesForKeys: [key]) else { return }
        let cutoff = Date().addingTimeInterval(-interruptedWriteAge)
        for directory in children {
            let name = directory.lastPathComponent
            let isBackup = name.hasPrefix(".bak-")
            guard isBackup || name.hasPrefix(".tmp-"),
                  let id = UUID(uuidString: String(name.dropFirst(5).prefix(36))),
                  let changed = try? directory.resourceValues(forKeys: [key])
                    .attributeModificationDate,
                  changed <= cutoff else { continue }
            let final = root.appendingPathComponent(id.uuidString.lowercased())
            if isBackup, !fileManager.fileExists(atPath: final.path),
               (try? fileManager.moveItem(at: directory, to: final)) != nil { continue }
            try? fileManager.removeItem(at: directory)
        }
    }

    /// Persist a snapshot. Async: the write (SHA-256 + state.bin +
    /// metadata.json) runs on the store's serial disk queue, never on the
    /// caller's actor, so a multi-GiB write does not stall the session.
    func save(entry: ServerPromptCacheEntry,
              snapshot: InferenceStateSnapshot) async -> ServerPromptStateSaveResult {
        await withCheckedContinuation { continuation in
            diskQueue.async { [self] in
                continuation.resume(returning: saveSync(entry: entry, snapshot: snapshot))
            }
        }
    }

    var memoryLimitBytes: Int { configuration.memoryLimitBytes }

    /// Bytes of snapshots held in RAM now.
    var memoryBytesInUse: Int { state.withLock { $0.memoryBytes } }

    /// `save`, on the calling thread: for a session that is going away.
    func saveNow(entry: ServerPromptCacheEntry, snapshot: InferenceStateSnapshot) {
        _ = diskQueue.sync { saveSync(entry: entry, snapshot: snapshot) }
    }

    /// Streams a snapshot directly from `runner`'s Metal buffers to disk
    /// (`F_NOCACHE` chunks + running SHA-256) without materializing a full
    /// in-memory `Data` payload. Used when a snapshot bypasses the RAM tier
    /// (`memoryLimitBytes == 0` or payload exceeds `memoryLimitBytes`).
    func saveStreaming(
        entry: ServerPromptCacheEntry,
        from runner: RealForwardRunner,
        touch: Bool = true
    ) -> ServerPromptStateSaveResult {
        var unbacked: [UUID] = []
        var diskError: String?
        let estimated = runner.inferenceStateBytes()
        if let root = configuration.diskDirectory,
           configuration.diskLimitBytes > 0,
           estimated > 0,
           estimated <= configuration.diskLimitBytes {
            do {
                try writeDiskStreaming(entry: entry, in: root, touch: touch) { payloadURL in
                    let limit = min(maximumSnapshotBytes, configuration.diskLimitBytes)
                    let result = try runner.captureInferenceStateStreaming(
                        to: payloadURL, maximumBytes: limit)
                    guard result.descriptor.position == entry.kvPosition else {
                        throw InferenceStateSnapshotError.invalidPosition(
                            result.descriptor.position)
                    }
                    return result
                }
            } catch {
                diskError = String(describing: error)
            }
        }
        let diskEvicted = diskQueue.sync { evictDiskIfNeeded() }
        for id in diskEvicted where !contains(id) {
            if !unbacked.contains(id) { unbacked.append(id) }
        }
        if !contains(entry.id), !unbacked.contains(entry.id) {
            unbacked.append(entry.id)
        }
        let bytes = state.withLock { state in (state.memoryBytes, state.diskBytes) }
        return ServerPromptStateSaveResult(
            unbackedEntryIDs: unbacked,
            diskError: diskError,
            memoryBytes: bytes.0,
            diskBytes: bytes.1)
    }

    /// Marks `entryID`'s RAM snapshot to be dropped rather than written to
    /// disk when it is pushed out of RAM. For a snapshot kept only while it
    /// costs nothing: the turn before the newest one, held so an edited or
    /// regenerated last message can resume, never adds an SSD write. A
    /// snapshot already on disk is left alone.
    func markDiscardOnEviction(_ entryID: UUID) {
        state.withLock { state in
            guard state.memory[entryID] != nil, state.disk[entryID] == nil else { return }
            state.discardOnEviction.insert(entryID)
        }
    }

    /// Drops `entryIDs` after every save queued so far, so one still being
    /// written does not come back.
    func removeAfterPendingSaves(entryIDs: [UUID]) {
        guard !entryIDs.isEmpty else { return }
        diskQueue.async { [self] in remove(entryIDs: entryIDs) }
    }

    private func saveSync(entry: ServerPromptCacheEntry,
                          snapshot: InferenceStateSnapshot) -> ServerPromptStateSaveResult {
        precondition(entry.kvPosition == snapshot.descriptor.position)
        var unbacked: [UUID] = []
        var diskError: String?

        // Spill, not write-through: a snapshot that fits in RAM stays there,
        // and the SSD is written only when a snapshot is too large for RAM,
        // is pushed out of it, or is still there when the store goes away
        // (`deinit`). Every reply used to write its whole snapshot to disk
        // (~64 MB plus ~11 KB a token) even when RAM alone held it.
        if snapshot.payload.count <= configuration.memoryLimitBytes,
           configuration.memoryLimitBytes > 0 {
            insertMemory(snapshot, entry: entry)
        } else if fitsDisk(snapshot) {
            do {
                try writeDisk(entry: entry, snapshot: snapshot)
            } catch {
                diskError = String(describing: error)
            }
        }

        let memoryEvicted = evictMemoryIfNeeded()
        if let spillError = spill(memoryEvicted) {
            diskError = diskError ?? spillError
        }
        let diskEvicted = evictDiskIfNeeded()
        for id in memoryEvicted.map(\.id) + diskEvicted where !contains(id) {
            if !unbacked.contains(id) { unbacked.append(id) }
        }
        if !contains(entry.id), !unbacked.contains(entry.id) {
            unbacked.append(entry.id)
        }

        let bytes = state.withLock { state in (state.memoryBytes, state.diskBytes) }
        return ServerPromptStateSaveResult(
            unbackedEntryIDs: unbacked,
            diskError: diskError,
            memoryBytes: bytes.0,
            diskBytes: bytes.1)
    }

    func restore(entryID: UUID,
                 into runner: RealForwardRunner) async throws -> String {
        if let snapshot = state.withLock({ $0.memory[entryID] }) {
            touchMemory(entryID)
            touchDisk(entryID)
            do {
                try runner.restoreInferenceState(snapshot)
                let warmed = await runner.warmSnapshotExpertHints(
                    snapshot.descriptor.expertWarm)
                if warmed > 0 {
                    ServerLog.residency("snapshot restore warmed \(warmed) hinted experts")
                }
                return "ram"
            } catch {
                remove(entryIDs: [entryID])
                throw error
            }
        }
        guard let record = state.withLock({ $0.disk[entryID] }) else {
            throw ServerPromptStateStoreError.missing(entryID)
        }
        do {
            // Stream `F_NOCACHE` preads directly into `runner`'s Metal buffers
            // with a running SHA-256 (calling `runner.reset()` on hash or size
            // mismatch) — zero full-payload RAM allocation during restore.
            try runner.restoreInferenceStateStreaming(
                descriptor: record.metadata.descriptor,
                from: record.payload,
                expectedSHA256: record.metadata.payloadSHA256)
            touchDisk(entryID)
            let warmed = await runner.warmSnapshotExpertHints(
                record.metadata.descriptor.expertWarm)
            if warmed > 0 {
                ServerLog.residency("snapshot restore warmed \(warmed) hinted experts")
            }
            return "ssd"
        } catch {
            remove(entryIDs: [entryID])
            throw error
        }
    }

    func loadSnapshot(
        entryID: UUID
    ) throws -> (snapshot: InferenceStateSnapshot, tier: String) {
        if let snapshot = state.withLock({ $0.memory[entryID] }) {
            touchMemory(entryID)
            touchDisk(entryID)
            return (snapshot, "ram")
        }
        guard let record = state.withLock({ $0.disk[entryID] }) else {
            throw ServerPromptStateStoreError.missing(entryID)
        }
        do {
            // S3: stream the payload in bounded chunks, verifying the SHA-256
            // while copying (single pass over the file) — never materialize a
            // second full copy just to hash it.
            let payload = try readPayloadVerifying(record: record, entryID: entryID)
            let snapshot = InferenceStateSnapshot(
                descriptor: record.metadata.descriptor,
                payload: payload)
            if payload.count <= configuration.memoryLimitBytes,
               configuration.memoryLimitBytes > 0 {
                insertMemory(snapshot, entry: record.metadata.entry)
                let evicted = evictMemoryIfNeeded()
                if !evicted.isEmpty {
                    // Disk writes stay on the serial queue.
                    diskQueue.async { [self] in _ = spill(evicted) }
                }
            }
            touchDisk(entryID)
            return (snapshot, "ssd")
        } catch {
            remove(entryIDs: [entryID])
            throw error
        }
    }

    private func readPayloadVerifying(
        record: DiskRecord,
        entryID: UUID
    ) throws -> Data {
        let expected = record.metadata.descriptor.payloadBytes
        let reader = try SnapshotStreamReader(url: record.payload)
        guard reader.fileSize == expected else {
            throw ServerPromptStateStoreError.corrupt(entryID, "payload size mismatch")
        }
        var payload = Data(count: expected)
        do {
            try payload.withUnsafeMutableBytes { raw in
                guard let base = raw.baseAddress, expected > 0 else { return }
                try reader.read(into: base, count: expected)
            }
            _ = try reader.verifyAndFinish(
                expectedBytes: expected,
                expectedSHA256: record.metadata.payloadSHA256)
        } catch let error as InferenceStateSnapshotError {
            throw ServerPromptStateStoreError.corrupt(entryID, error.description)
        }
        return payload
    }

    func contains(_ entryID: UUID) -> Bool {
        state.withLock { $0.memory[entryID] != nil || $0.disk[entryID] != nil }
    }

    func remove(entryIDs: some Sequence<UUID>) {
        var directories: [URL] = []
        state.withLock { state in
            for id in entryIDs {
                if let snapshot = state.memory.removeValue(forKey: id) {
                    state.memoryBytes -= snapshot.payload.count
                }
                state.memoryEntries.removeValue(forKey: id)
                state.memoryLRU.removeAll { $0 == id }
                state.discardOnEviction.remove(id)
                if let record = state.disk.removeValue(forKey: id) {
                    state.diskBytes -= record.metadata.descriptor.payloadBytes
                    directories.append(record.directory)
                }
                state.diskLRU.removeAll { $0 == id }
            }
        }
        for directory in directories {
            try? fileManager.removeItem(at: directory)
        }
    }

    private func insertMemory(_ snapshot: InferenceStateSnapshot,
                              entry: ServerPromptCacheEntry) {
        let id = entry.id
        state.withLock { state in
            if let previous = state.memory.updateValue(snapshot, forKey: id) {
                state.memoryBytes -= previous.payload.count
            }
            state.memoryEntries[id] = entry
            state.memoryBytes += snapshot.payload.count
        }
        touchMemory(id)
    }

    private func fitsDisk(_ snapshot: InferenceStateSnapshot) -> Bool {
        configuration.diskDirectory != nil
            && configuration.diskLimitBytes > 0
            && snapshot.payload.count <= configuration.diskLimitBytes
    }

    /// A snapshot leaving RAM, with the entry needed to write it to disk.
    private struct EvictedSnapshot: Sendable {
        let id: UUID
        let entry: ServerPromptCacheEntry?
        let snapshot: InferenceStateSnapshot
    }

    /// Writes snapshots leaving RAM to disk, unless disk already holds them.
    /// Returns the first write error. `touch: false` is for `deinit`, which
    /// must not hand `self` to the disk queue.
    private func spill(_ evicted: [EvictedSnapshot], touch: Bool = true) -> String? {
        var firstError: String?
        for item in evicted {
            let discard = state.withLock { $0.discardOnEviction.remove(item.id) != nil }
            guard !discard, let entry = item.entry,
                  fitsDisk(item.snapshot),
                  state.withLock({ $0.disk[item.id] == nil }) else { continue }
            do {
                try writeDisk(entry: entry, snapshot: item.snapshot, touch: touch)
            } catch {
                firstError = firstError ?? String(describing: error)
            }
        }
        return firstError
    }

    /// Flush what is only in RAM, so a restart (or a model unload) can resume
    /// those conversations from disk. Nothing else holds the store here, so
    /// no queued disk work can be running.
    deinit {
        let pending = state.withLock { state in
            state.memoryLRU.compactMap { id -> EvictedSnapshot? in
                guard state.disk[id] == nil, !state.discardOnEviction.contains(id),
                      let snapshot = state.memory[id] else {
                    return nil
                }
                return EvictedSnapshot(id: id, entry: state.memoryEntries[id],
                                       snapshot: snapshot)
            }
        }
        _ = spill(pending, touch: false)
    }

    private func touchMemory(_ id: UUID) {
        state.withLock { state in
            state.memoryLRU.removeAll { $0 == id }
            state.memoryLRU.append(id)
        }
    }

    private func touchDisk(_ id: UUID) {
        let record = state.withLock { state -> DiskRecord? in
            guard var record = state.disk[id] else { return nil }
            record.modificationDate = Date()
            state.disk[id] = record
            state.diskLRU.removeAll { $0 == id }
            state.diskLRU.append(id)
            return record
        }
        guard let record else { return }
        // S34: the mtime only feeds cross-restart LRU ordering; update it on
        // the background disk queue so the caller's actor never blocks on
        // setAttributes.
        let date = record.modificationDate
        let path = record.directory.path
        diskQueue.async { [self] in
            try? self.fileManager.setAttributes([.modificationDate: date], ofItemAtPath: path)
        }
    }

    private func evictMemoryIfNeeded() -> [EvictedSnapshot] {
        state.withLock { state -> [EvictedSnapshot] in
            var evicted: [EvictedSnapshot] = []
            while state.memoryBytes > configuration.memoryLimitBytes,
                  let id = state.memoryLRU.first {
                state.memoryLRU.removeFirst()
                let entry = state.memoryEntries.removeValue(forKey: id)
                if let snapshot = state.memory.removeValue(forKey: id) {
                    state.memoryBytes -= snapshot.payload.count
                    evicted.append(EvictedSnapshot(id: id, entry: entry, snapshot: snapshot))
                }
            }
            return evicted
        }
    }

    private func evictDiskIfNeeded() -> [UUID] {
        var directories: [URL] = []
        let evicted = state.withLock { state -> [UUID] in
            var evicted: [UUID] = []
            while state.diskBytes > configuration.diskLimitBytes,
                  let id = state.diskLRU.first {
                state.diskLRU.removeFirst()
                if let record = state.disk.removeValue(forKey: id) {
                    state.diskBytes -= record.metadata.descriptor.payloadBytes
                    directories.append(record.directory)
                    evicted.append(id)
                }
            }
            return evicted
        }
        for directory in directories {
            try? fileManager.removeItem(at: directory)
        }
        return evicted
    }

    private func writeDisk(entry: ServerPromptCacheEntry,
                           snapshot: InferenceStateSnapshot,
                           touch: Bool = true) throws {
        guard let root = configuration.diskDirectory else { return }
        try writeDiskPayload(entry: entry, in: root, touch: touch) { payloadURL in
            let writer = try SnapshotStreamWriter(url: payloadURL)
            try writer.write(data: snapshot.payload)
            let finished = try writer.finish()
            return (snapshot.descriptor, finished.sha256)
        }
    }

    private func writeDiskStreaming(
        entry: ServerPromptCacheEntry,
        in root: URL,
        touch: Bool,
        writePayload: (URL) throws -> (descriptor: InferenceStateSnapshotDescriptor, sha256: String)
    ) throws {
        PromptCacheWrites.shared.enter()
        defer { PromptCacheWrites.shared.leave() }
        let id = entry.id
        let temporaryDirectory = root.appendingPathComponent(
            ".tmp-\(id.uuidString.lowercased())-\(UUID().uuidString.lowercased())")
        try fileManager.createDirectory(
            at: temporaryDirectory,
            withIntermediateDirectories: false,
            attributes: [.posixPermissions: 0o700])
        do {
            let payloadURL = temporaryDirectory.appendingPathComponent(Self.payloadName)
            let (descriptor, sha256) = try writePayload(payloadURL)
            try writeMetadata(entry: entry, descriptor: descriptor, sha256: sha256,
                              in: temporaryDirectory)
            try diskQueue.sync {
                try commitTemporaryDirectory(
                    temporaryDirectory, entry: entry, descriptor: descriptor,
                    sha256: sha256, in: root, touch: touch)
            }
        } catch {
            try? fileManager.removeItem(at: temporaryDirectory)
            throw error
        }
    }

    private func writeDiskPayload(
        entry: ServerPromptCacheEntry,
        in root: URL,
        touch: Bool,
        writePayload: (URL) throws -> (descriptor: InferenceStateSnapshotDescriptor, sha256: String)
    ) throws {
        PromptCacheWrites.shared.enter()
        defer { PromptCacheWrites.shared.leave() }
        let id = entry.id
        let temporaryDirectory = root.appendingPathComponent(
            ".tmp-\(id.uuidString.lowercased())-\(UUID().uuidString.lowercased())")
        try fileManager.createDirectory(
            at: temporaryDirectory,
            withIntermediateDirectories: false,
            attributes: [.posixPermissions: 0o700])
        do {
            let payloadURL = temporaryDirectory.appendingPathComponent(Self.payloadName)
            let (descriptor, sha256) = try writePayload(payloadURL)
            try writeMetadata(entry: entry, descriptor: descriptor, sha256: sha256,
                              in: temporaryDirectory)
            try commitTemporaryDirectory(
                temporaryDirectory, entry: entry, descriptor: descriptor,
                sha256: sha256, in: root, touch: touch)
        } catch {
            try? fileManager.removeItem(at: temporaryDirectory)
            throw error
        }
    }

    private func writeMetadata(entry: ServerPromptCacheEntry,
                               descriptor: InferenceStateSnapshotDescriptor,
                               sha256: String,
                               in directory: URL) throws {
        let metadata = DiskMetadata(
            version: DiskMetadata.currentVersion,
            entry: entry,
            descriptor: descriptor,
            payloadSHA256: sha256)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        let metadataURL = directory.appendingPathComponent(Self.metadataName)
        try encoder.encode(metadata).write(to: metadataURL, options: [.atomic])
        try fileManager.setAttributes(
            [.posixPermissions: 0o600],
            ofItemAtPath: metadataURL.path)
    }

    private func commitTemporaryDirectory(
        _ temporaryDirectory: URL,
        entry: ServerPromptCacheEntry,
        descriptor: InferenceStateSnapshotDescriptor,
        sha256: String,
        in root: URL,
        touch: Bool
    ) throws {
        let id = entry.id
        let finalDirectory = root.appendingPathComponent(id.uuidString.lowercased())
        // S23: never remove the live directory before the replacement is in
        // place. Swap via renames so a failed swap keeps the previous record.
        if fileManager.fileExists(atPath: finalDirectory.path) {
            let backupDirectory = root.appendingPathComponent(
                ".bak-\(id.uuidString.lowercased())-\(UUID().uuidString.lowercased())")
            try fileManager.moveItem(at: finalDirectory, to: backupDirectory)
            do {
                try fileManager.moveItem(at: temporaryDirectory, to: finalDirectory)
                try? fileManager.removeItem(at: backupDirectory)
            } catch {
                try? fileManager.moveItem(at: backupDirectory, to: finalDirectory)
                throw error
            }
        } else {
            try fileManager.moveItem(at: temporaryDirectory, to: finalDirectory)
        }
        let metadata = DiskMetadata(
            version: DiskMetadata.currentVersion,
            entry: entry,
            descriptor: descriptor,
            payloadSHA256: sha256)
        state.withLock { state in
            if let previous = state.disk[id] {
                state.diskBytes -= previous.metadata.descriptor.payloadBytes
            }
            let record = DiskRecord(
                metadata: metadata,
                directory: finalDirectory,
                payload: finalDirectory.appendingPathComponent(Self.payloadName),
                modificationDate: Date())
            state.disk[id] = record
            state.diskBytes += descriptor.payloadBytes
            if !touch {
                state.diskLRU.removeAll { $0 == id }
                state.diskLRU.append(id)
            }
        }
        if touch { touchDisk(id) }
    }
}
