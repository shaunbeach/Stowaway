import Foundation
import Synchronization

/// Asks `tools/stowaway_history.py` about the recorded requests.
///
/// The same program answers `stowaway-stats`, so the app has no second reader
/// of the records, and the records are only ever opened for reading.
public struct HistoryTool: Sendable {
    /// What the page may ask, and the options each question takes.
    static let questions: [String: Set<String>] = [
        "requests": [
            "limit", "model", "status", "setup", "before",
            "from_ts", "to_ts", "run_id", "server_id", "hotrod_budget",
            "cache_tier", "git_sha", "workspace", "q", "sort_by", "sort_dir",
        ],
        "request": ["id"],
        "setups": [],
        "trends": ["model", "setup", "prompt", "days"],
        "compare": ["a", "b", "prompt"],
        "explore": ["model", "prompt"],
        "layout_fit": ["model", "prompt", "day", "run_id"],
        "run_replay": ["run_id", "limit"],
    ]
    static let longestAnswer: TimeInterval = 30
    public static let maxOutputBytes = 64 * 1_048_576

    let python: URL
    let script: URL
    let maxOutputBytes: Int

    /// The Mac's own Python comes with the Command Line Tools that built this.
    public init(script: URL,
                python: URL = URL(fileURLWithPath: "/usr/bin/python3"),
                maxOutputBytes: Int = HistoryTool.maxOutputBytes) {
        self.script = script
        self.python = python
        self.maxOutputBytes = maxOutputBytes
    }

    /// The program's arguments for `/history/<question>?<option>=<value>`; nil
    /// for anything the page has no business asking.
    static func arguments(for url: URL) -> [String]? {
        let path = url.path.split(separator: "/", omittingEmptySubsequences: false)
        guard path.count == 3, path[0].isEmpty, path[1] == "history",
              let options = questions[String(path[2])] else { return nil }
        var arguments = [String(path[2])]
        for item in URLComponents(url: url, resolvingAgainstBaseURL: false)?.queryItems ?? [] {
            guard options.contains(item.name), let value = item.value, !value.utf8.contains(0) else { return nil }
            // One word, so a value that starts with a dash stays a value.
            arguments.append("--\(item.name)=\(value)")
        }
        return arguments
    }

    struct Answer: Sendable {
        var succeeded: Bool
        var json: Data
    }

    private final class RunningProcess: Sendable {
        struct State {
            var process: Process?
            var cancelled = false
        }
        private let state = Mutex(State())

        func attach(_ process: Process) -> Bool {
            state.withLock { state in
                if state.cancelled { return false }
                state.process = process
                return true
            }
        }

        func cancel() {
            let process = state.withLock { state -> Process? in
                state.cancelled = true
                let current = state.process
                state.process = nil
                return current
            }
            if let process, process.isRunning { process.terminate() }
        }

        func clear() { state.withLock { $0.process = nil } }
        var isCancelled: Bool { state.withLock { $0.cancelled } }
    }

    func answer(_ arguments: [String]) async -> Answer {
        let tracker = RunningProcess()
        return await withTaskCancellationHandler {
            await withCheckedContinuation { continuation in
                DispatchQueue.global(qos: .userInitiated).async {
                    continuation.resume(returning: run(arguments, tracker: tracker))
                }
            }
        } onCancel: {
            tracker.cancel()
        }
    }

    private func run(_ arguments: [String], tracker: RunningProcess) -> Answer {
        if tracker.isCancelled { return .failure("Cancelled.") }
        let process = Process()
        process.executableURL = python
        // -B: no __pycache__ inside the signed app.
        process.arguments = ["-B", script.path] + arguments
        let output = Pipe()
        process.standardOutput = output
        process.standardError = FileHandle.nullDevice
        do {
            try process.run()
        } catch {
            return .failure("Python could not be started: \(error.localizedDescription)")
        }
        if !tracker.attach(process) {
            process.terminate()
            process.waitUntilExit()
            return .failure("Cancelled.")
        }
        defer { tracker.clear() }
        let stop = DispatchWorkItem { if process.isRunning { process.terminate() } }
        DispatchQueue.global().asyncAfter(deadline: .now() + Self.longestAnswer, execute: stop)
        defer { stop.cancel() }

        var json = Data()
        var overflowed = false
        let handle = output.fileHandleForReading
        while let chunk = try? handle.read(upToCount: 65_536), !chunk.isEmpty {
            if json.count + chunk.count > maxOutputBytes {
                overflowed = true
                if process.isRunning { process.terminate() }
                break
            }
            json.append(chunk)
        }
        try? handle.close()
        process.waitUntilExit()
        if tracker.isCancelled { return .failure("Cancelled.") }
        if overflowed { return .failure("History output exceeded size limit.") }
        guard !json.isEmpty else { return .failure("The history could not be read.") }
        return Answer(succeeded: process.terminationStatus == 0, json: json)
    }
}

extension HistoryTool.Answer {
    static func failure(_ message: String) -> Self {
        Self(succeeded: false, json: (try? JSONEncoder().encode(["error": message])) ?? Data("{}".utf8))
    }
}
