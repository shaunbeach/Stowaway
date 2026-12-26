import Foundation
import Synchronization
import TinyTitan

/// Writes a `run` record for each server start and loaded model, and a
/// `request` record for each request, to a folder that outlives the server.
/// On in the server program, off with `--telemetry-records off` or
/// `TINYTITAN_TELEMETRY_RECORDS=off`; a server made in a test has none.
public final class TelemetryRecorder: Sendable {
    static let schemaVersion = 1

    private struct Run {
        /// Weak so unloading a model lets its `LoadedModelTelemetry` deallocate.
        weak var loaded: LoadedModelTelemetry?
        /// True when this entry represents a loaded model (distinguishing an
        /// unloaded weak reference from an explicit `loaded == nil` entry).
        var hadLoaded: Bool
        var modelID: String?
        var id: String
        var line: Data
    }

    private struct State {
        static let maximumCachedRuns = 64
        var runs: [Run] = []
        /// A run's id by what defines it: unloading an idle model and loading
        /// it again with the same settings continues the run.
        var ids: [Data: String] = [:]
        var idOrder: [Data] = []
        /// Run IDs already announced to `RecordStore` by `currentRunID` / `recordRun`.
        var announcedRunIDs: Set<String> = []
    }

    private let store: RecordStore
    private let facts: RunFacts
    private let port: Int?
    private let serverID = UUID().uuidString.lowercased()
    private let startedAt = Date()
    private let state = Mutex(State())

    public convenience init(directory: URL, limitBytes: Int, port: Int, arguments: [String],
                            environment: [String: String] = ProcessInfo.processInfo.environment) {
        self.init(store: RecordStore(directory: directory, totalLimit: limitBytes),
                  facts: RunFacts(arguments: arguments, environment: environment), port: port)
        ThermalHistory.shared.start()
    }

    init(store: RecordStore, facts: RunFacts, port: Int? = nil) {
        self.store = store
        self.facts = facts
        self.port = port
    }

    /// The run a request would belong to now, for a monitor to join its own
    /// samples to; nil before a model is loaded. Announces the run record once
    /// so samples recorded before the first request never carry an orphan `run_id`.
    var currentRunID: String? {
        guard let loaded = LoadedModelTelemetry.current.loaded else { return nil }
        let (run, needsAnnounce) = resolveRun(for: loaded, modelID: nil, announce: true)
        if needsAnnounce { store.append(runID: run.id, run: run.line) }
        return run.id
    }

    /// Writes the current run's record without waiting for its first request.
    public func recordRun() {
        guard let loaded = LoadedModelTelemetry.current.loaded else { return }
        let (run, _) = resolveRun(for: loaded, modelID: nil, announce: true)
        store.append(runID: run.id, run: run.line)
    }

    func record(_ outcome: RequestOutcome, progress: GenerationProgress?) {
        // The model that served it, which a switch may have replaced since. A
        // request that never reached one belongs to a run without one.
        // One that failed before it got there belongs to the model in memory.
        var loaded = progress?.observations.engine?.loaded
        if case .completed = outcome.ending {} else {
            loaded = loaded ?? LoadedModelTelemetry.current.loaded
        }
        let (run, _) = resolveRun(for: loaded, modelID: outcome.model, announce: false)
        var fields = RequestRecord.fields(outcome, progress: progress)
        fields["run_id"] = run.id
        guard let line = Self.line("request", fields) else { return }
        store.append(runID: run.id, run: run.line, line: line)
    }

    /// Waits until everything recorded so far is on disk.
    public func flush() { store.flush() }

    private func resolveRun(for loaded: LoadedModelTelemetry?,
                            modelID: String?,
                            announce: Bool) -> (Run, Bool) {
        state.withLock { state in
            // Drop stale weak entries whose model has already unloaded.
            state.runs.removeAll { $0.hadLoaded && $0.loaded == nil }
            if let known = state.runs.first(where: {
                loaded == nil
                    ? !$0.hadLoaded && $0.modelID == modelID
                    : $0.loaded === loaded
            }) {
                let needsAnnounce = announce && state.announcedRunIDs.insert(known.id).inserted
                return (known, needsAnnounce)
            }
            var fields = RunRecord.fields(facts: facts, loaded: loaded, modelID: modelID)
            fields["port"] = orNull(port)
            fields["server_id"] = serverID
            fields["server_started_ts_ms"] = RunRecord.milliseconds(startedAt)
            let identity = Self.line("run", fields) ?? Data()
            let id: String
            if let existing = state.ids[identity] {
                id = existing
            } else {
                id = UUID().uuidString.lowercased()
                state.ids[identity] = id
                state.idOrder.append(identity)
                if state.idOrder.count > State.maximumCachedRuns {
                    let evicted = state.idOrder.removeFirst()
                    if let oldID = state.ids.removeValue(forKey: evicted) {
                        state.announcedRunIDs.remove(oldID)
                    }
                }
            }
            fields["run_id"] = id
            fields["ts_ms"] = RunRecord.milliseconds(Date())
            let run = Run(loaded: loaded, hadLoaded: loaded != nil, modelID: modelID, id: id,
                          line: Self.line("run", fields) ?? Data("{}".utf8))
            state.runs.append(run)
            if state.runs.count > State.maximumCachedRuns {
                state.runs.removeFirst(state.runs.count - State.maximumCachedRuns)
            }
            let needsAnnounce = announce && state.announcedRunIDs.insert(id).inserted
            return (run, needsAnnounce)
        }
    }

    static func line(_ record: String, _ fields: [String: Any]) -> Data? {
        var object = fields
        object["record"] = record
        object["schema_version"] = schemaVersion
        object["source"] = "server"
        object["backfilled"] = false
        // Checked first: the encoder ends the process on a value it cannot write.
        guard JSONSerialization.isValidJSONObject(object) else { return nil }
        return try? JSONSerialization.data(withJSONObject: object,
                                           options: [.sortedKeys, .withoutEscapingSlashes])
    }
}
