import Foundation
import Synchronization
import TinyTitan

/// Warm start: which routed experts were cached when a model was released, so
/// the next startup can read them back before the first request instead of
/// beginning on an empty cache.
///
/// Saved whenever a session is released (idle unload, shutdown) into the
/// prompt cache's disk directory, which already holds the state that outlives
/// a load, and read back once after a load. The list names experts only -- a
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

/// Stops a warm start the moment real work arrives. Set once, never cleared.
final class ServerWarmStartControl: Sendable {
    private let stopped = Mutex(false)
    var isStopped: Bool { stopped.withLock { $0 } }
    func stop() { stopped.withLock { $0 = true } }
}
