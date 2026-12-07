import Foundation
import Synchronization
import TinyTitan

/// Warm start: which routed experts were cached when a model was released, so
/// the next startup can read them back before the first request instead of
/// beginning on an empty cache.
///
/// Saved when a session that served at least one request is released (idle
/// unload, shutdown, a switch to another model) into the prompt cache's disk
/// directory, which already holds the state that outlives a load, and read
/// back once after a load. The list names experts only -- a
/// few kilobytes -- and only changes what is resident, never what is
/// computed. A list from another model, install or layer count is ignored.
/// TINYTITAN_WARM_START=0 turns it off.
struct ServerExpertWarmList: Codable, Equatable {
    static let currentVersion = 1

    let version: Int
    let modelID: String
    let sourceSnapshotHash: String?
    /// Per layer, most valuable first.
    let layers: [[Int]]

    static var enabled: Bool {
        ProcessInfo.processInfo.environment["TINYTITAN_WARM_START"] != "0"
    }

    /// One file per model inside the prompt-cache directory. The store only
    /// reads UUID-named directories there, so a file never collides with it.
    static func fileURL(directory: URL, modelID: String) -> URL {
        let safe = String(modelID.map { $0.isLetter || $0.isNumber || $0 == "." || $0 == "-" ? $0 : "_" })
        return directory.appendingPathComponent("expert-warm-\(safe).json")
    }

    /// Writes `layers` for `model`; an all-empty cache writes nothing, so an
    /// earlier, useful list is not overwritten by a session that never ran.
    static func save(layers: [[Int]], modelID: String, sourceSnapshotHash: String?,
                     to url: URL) throws {
        guard layers.contains(where: { !$0.isEmpty }) else { return }
        let list = ServerExpertWarmList(version: currentVersion, modelID: modelID,
                                        sourceSnapshotHash: sourceSnapshotHash, layers: layers)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(),
                                                withIntermediateDirectories: true)
        try JSONEncoder().encode(list).write(to: url, options: [.atomic])
    }

    /// What a released session leaves for the next load: its cache, but only
    /// if it served a request. Until then the cache holds nothing but what the
    /// warm start read back from the earlier list -- a read stopped by the
    /// release leaves only its first layers -- so saving it could only
    /// shorten that list. Returns whether a list was written.
    @discardableResult
    static func saveOnRelease(served: Bool, layers: @autoclosure () -> [[Int]],
                              modelID: String, sourceSnapshotHash: String?,
                              to url: URL) throws -> Bool {
        guard served else { return false }
        let cached = layers()
        guard cached.contains(where: { !$0.isEmpty }) else { return false }
        try save(layers: cached, modelID: modelID, sourceSnapshotHash: sourceSnapshotHash, to: url)
        return true
    }

    /// The saved layers, if the file belongs to exactly this model.
    static func load(from url: URL, modelID: String, sourceSnapshotHash: String?,
                     layerCount: Int) -> [[Int]]? {
        guard let data = try? Data(contentsOf: url, options: [.mappedIfSafe]),
              data.count < 1 << 20,
              let list = try? JSONDecoder().decode(ServerExpertWarmList.self, from: data),
              list.version == currentVersion,
              list.modelID == modelID,
              list.sourceSnapshotHash == sourceSnapshotHash,
              list.layers.count == layerCount else { return nil }
        return list.layers
    }
}

/// Stops a warm start the moment real work arrives, and remembers whether any
/// did, which decides whether the session's cache is worth saving on release.
/// Both flags are set once and never cleared.
final class ServerWarmStartControl: Sendable {
    private let stopped = Mutex(false)
    private let served = Mutex(false)
    var isStopped: Bool { stopped.withLock { $0 } }
    var hasServed: Bool { served.withLock { $0 } }
    /// Ends a warm-up without a request: the session is being released.
    func stop() { stopped.withLock { $0 = true } }
    /// A request is starting: end any warm-up and mark the session as used.
    func beginServing() {
        served.withLock { $0 = true }
        stop()
    }
}
