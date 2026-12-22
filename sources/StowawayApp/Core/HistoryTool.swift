import Foundation

/// Asks `tools/stowaway_history.py` about the recorded requests.
///
/// The same program answers `stowaway-stats`, so the app has no second reader
/// of the records, and the records are only ever opened for reading.
public struct HistoryTool: Sendable {
    /// What the page may ask, and the options each question takes.
    static let questions: [String: Set<String>] = [
        "requests": ["limit", "model", "status", "setup", "before"],
        "request": ["id"],
        "setups": [],
        "trends": ["model", "setup", "prompt", "days"],
        "compare": ["a", "b", "prompt"],
        "explore": ["model", "prompt"],
    ]
    static let longestAnswer: TimeInterval = 30

    let python: URL
    let script: URL

    /// The Mac's own Python comes with the Command Line Tools that built this.
    public init(script: URL, python: URL = URL(fileURLWithPath: "/usr/bin/python3")) {
        self.script = script
        self.python = python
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

    func answer(_ arguments: [String]) async -> Answer {
        await withCheckedContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                continuation.resume(returning: run(arguments))
            }
        }
    }

    private func run(_ arguments: [String]) -> Answer {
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
        let stop = DispatchWorkItem { process.terminate() }
        DispatchQueue.global().asyncAfter(deadline: .now() + Self.longestAnswer, execute: stop)
        let json = (try? output.fileHandleForReading.readToEnd()) ?? Data()
        process.waitUntilExit()
        stop.cancel()
        guard !json.isEmpty else { return .failure("The history could not be read.") }
        return Answer(succeeded: process.terminationStatus == 0, json: json)
    }
}

extension HistoryTool.Answer {
    static func failure(_ message: String) -> Self {
        Self(succeeded: false, json: (try? JSONEncoder().encode(["error": message])) ?? Data("{}".utf8))
    }
}
