import Foundation
import Synchronization
import Stowaway

/// Warm start: which routed experts to preload after a model loads so the first
/// request does not begin on an empty cache.
///
/// Format v2 persists both the ranked per-layer warm list (`layers`) and the
/// flat `L × E` cumulative decayed expert hotness table (`hotness`, 30-minute
/// half-life). Format v1 files (with `layers` only) remain readable. When no
/// valid file exists yet on a fresh cold boot, the server falls back to
/// model-intrinsic router-norm ranking (`||gate.weight[e]||_2`).
///
/// Saved when a session that served at least one request is released (idle
/// unload, shutdown, or a switch to another model) into the prompt cache's disk
/// directory. A list from another model, install or layer count is ignored.
/// `STOWAWAY_WARM_START=0` turns warm start off; `STOWAWAY_COLD_PREWARM=0`
/// disables only the router-norm cold fallback.
struct ServerExpertWarmList: Codable, Equatable {
    static let legacyVersion = 1
    static let currentVersion = 2
    private static let maximumFileBytes = 4 << 20

    let version: Int
    let modelID: String
    let sourceSnapshotHash: String?
    /// Per layer, most valuable first.
    let layers: [[Int]]
    /// Optional cumulative decayed hotness snapshot (30-minute half-life).
    let hotness: ExpertHotnessSnapshot?

    init(version: Int = currentVersion,
         modelID: String,
         sourceSnapshotHash: String?,
         layers: [[Int]],
         hotness: ExpertHotnessSnapshot? = nil) {
        self.version = version
        self.modelID = modelID
        self.sourceSnapshotHash = sourceSnapshotHash
        self.layers = layers
        self.hotness = hotness
    }

    static var enabled: Bool {
        ProcessInfo.processInfo.environment["STOWAWAY_WARM_START"] != "0"
    }

    static var coldPrewarmEnabled: Bool {
        ProcessInfo.processInfo.environment["STOWAWAY_COLD_PREWARM"] != "0"
    }

    enum WarmStartSource: String, Sendable, Equatable {
        case hotnessFile = "hotness"
        case warmListFile = "warm-list"
        case routerNormFallback = "router-norm"
    }

    struct ResolvedWarmStart: Equatable {
        let layers: [[Int]]
        let source: WarmStartSource
    }

    /// One file per model inside the prompt-cache directory. The store only
    /// reads UUID-named directories there, so a file never collides with it.
    static func fileURL(directory: URL, modelID: String) -> URL {
        let safe = String(modelID.map {
            $0.isLetter || $0.isNumber || $0 == "." || $0 == "-" ? $0 : "_"
        })
        return directory.appendingPathComponent("expert-warm-\(safe).json")
    }

    /// Writes `layers` (and optional decayed `hotness`) for `model`; an
    /// all-empty cache writes nothing, so an earlier, useful list is not
    /// overwritten by a session that never ran.
    static func save(layers: [[Int]],
                     hotness: ExpertHotnessSnapshot? = nil,
                     modelID: String,
                     sourceSnapshotHash: String?,
                     to url: URL) throws {
        guard layers.contains(where: { !$0.isEmpty }) else { return }
        let list = ServerExpertWarmList(
            version: hotness == nil ? legacyVersion : currentVersion,
            modelID: modelID,
            sourceSnapshotHash: sourceSnapshotHash,
            layers: layers,
            hotness: hotness)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(),
                                                withIntermediateDirectories: true)
        try JSONEncoder().encode(list).write(to: url, options: [.atomic])
    }

    /// What a released session leaves for the next load: its decayed hotness
    /// and warm list, but only if it served a request. Until then the cache
    /// holds nothing but what the warm start read back -- a read stopped by
    /// the release leaves only partial layers -- so saving it could only
    /// shorten that list. Returns whether a list was written.
    @discardableResult
    static func saveOnRelease(served: Bool,
                              layers: @autoclosure () -> [[Int]],
                              hotness: @autoclosure () -> ExpertHotnessSnapshot? = nil,
                              modelID: String,
                              sourceSnapshotHash: String?,
                              to url: URL) throws -> Bool {
        guard served else { return false }
        let cached = layers()
        guard cached.contains(where: { !$0.isEmpty }) else { return false }
        try save(layers: cached,
                 hotness: hotness(),
                 modelID: modelID,
                 sourceSnapshotHash: sourceSnapshotHash,
                 to: url)
        return true
    }

    /// The saved layers, if the file belongs to exactly this model (v1 or v2).
    static func load(from url: URL, modelID: String, sourceSnapshotHash: String?,
                     layerCount: Int) -> [[Int]]? {
        loadRecord(from: url, modelID: modelID,
                   sourceSnapshotHash: sourceSnapshotHash,
                   layerCount: layerCount)?.layers
    }

    /// Loads a validated warm-start record (supporting both v1 legacy files
    /// and v2 hotness-backed files).
    static func loadRecord(from url: URL,
                           modelID: String,
                           sourceSnapshotHash: String?,
                           layerCount: Int) -> ServerExpertWarmList? {
        guard let data = try? Data(contentsOf: url, options: [.mappedIfSafe]),
              data.count < maximumFileBytes,
              let list = try? JSONDecoder().decode(ServerExpertWarmList.self, from: data),
              list.version == legacyVersion || list.version == currentVersion,
              list.modelID == modelID,
              list.sourceSnapshotHash == sourceSnapshotHash,
              list.layers.count == layerCount else { return nil }
        return list
    }

    /// Resolves startup warm-start lists:
    /// 1. Persisted v2 decayed hotness (restored into `hotnessTable` with
    ///    30-minute half-life decay),
    /// 2. Persisted v1/v2 `layers` list,
    /// 3. Model-intrinsic router-norm fallback (`||gate.weight[e]||_2`) on a
    ///    fresh cold boot when `coldPrewarmEnabled` is true.
    static func resolveStartup(
        from url: URL?,
        modelID: String,
        sourceSnapshotHash: String?,
        layerCount: Int,
        slotCounts: [Int],
        hotnessTable: ExpertHotnessTable?,
        coldPrewarm: Bool = coldPrewarmEnabled,
        nowUnixSeconds: Double = Date().timeIntervalSince1970,
        routerNormFallback: () -> [[Int]]
    ) -> ResolvedWarmStart? {
        if let url,
           let record = loadRecord(from: url,
                                   modelID: modelID,
                                   sourceSnapshotHash: sourceSnapshotHash,
                                   layerCount: layerCount) {
            if let snapshot = record.hotness,
               let hotnessTable,
               hotnessTable.restore(from: snapshot, nowUnixSeconds: nowUnixSeconds) {
                let ranked = hotnessTable.rankedExperts(
                    maxPerLayer: slotCounts,
                    nowUnixSeconds: nowUnixSeconds)
                if ranked.contains(where: { !$0.isEmpty }) {
                    return ResolvedWarmStart(layers: ranked, source: .hotnessFile)
                }
            }
            if record.layers.contains(where: { !$0.isEmpty }) {
                return ResolvedWarmStart(layers: record.layers, source: .warmListFile)
            }
        }
        guard coldPrewarm else { return nil }
        let fallback = routerNormFallback()
        guard fallback.contains(where: { !$0.isEmpty }) else { return nil }
        return ResolvedWarmStart(layers: fallback, source: .routerNormFallback)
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
