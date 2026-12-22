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
        /// Nil for requests no loaded model served.
        var loaded: LoadedModelTelemetry?
        var modelID: String?
        var id: String
        var line: Data
    }

    private struct State {
        var runs: [Run] = []
        /// A run's id by what defines it: unloading an idle model and loading
        /// it again with the same settings continues the run.
        var ids: [Data: String] = [:]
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
    /// samples to; nil before a model is loaded.
    var currentRunID: String? {
        LoadedModelTelemetry.current.loaded.map { run(for: $0, modelID: nil).id }
    }

    /// Writes the current run's record without waiting for its first request.
    public func recordRun() {
        guard let loaded = LoadedModelTelemetry.current.loaded else { return }
        let run = run(for: loaded, modelID: nil)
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
        let run = run(for: loaded, modelID: outcome.model)
        var fields = RequestRecord.fields(outcome, progress: progress)
        fields["run_id"] = run.id
        guard let line = Self.line("request", fields) else { return }
        store.append(runID: run.id, run: run.line, line: line)
    }

    /// Waits until everything recorded so far is on disk.
    public func flush() { store.flush() }

    private func run(for loaded: LoadedModelTelemetry?, modelID: String?) -> Run {
        state.withLock { state in
            if let known = state.runs.first(where: {
                loaded == nil ? $0.loaded == nil && $0.modelID == modelID : $0.loaded === loaded
            }) { return known }
            var fields = RunRecord.fields(facts: facts, loaded: loaded, modelID: modelID)
            fields["port"] = orNull(port)
            fields["server_id"] = serverID
            fields["server_started_ts_ms"] = RunRecord.milliseconds(startedAt)
            let identity = Self.line("run", fields) ?? Data()
            let id = state.ids[identity] ?? UUID().uuidString.lowercased()
            state.ids[identity] = id
            fields["run_id"] = id
            fields["ts_ms"] = RunRecord.milliseconds(Date())
            let run = Run(loaded: loaded, modelID: modelID, id: id,
                          line: Self.line("run", fields) ?? Data("{}".utf8))
            state.runs.append(run)
            return run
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
