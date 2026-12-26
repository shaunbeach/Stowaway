import Darwin
import Foundation
import Synchronization
import TinyTitan

/// Append-only JSON lines in a folder, one record a line, capped in size.
///
/// Records go to `server.jsonl`. At `fileLimit` it is renamed to
/// `server-<UTC time>.jsonl`, and the oldest of those are deleted so the
/// server's files stay under `totalLimit`. Files it did not write (the
/// monitor's `samples*.jsonl`, `backfill*.jsonl`) are never touched.
///
/// Several servers may share the folder: every write holds a lock file and
/// opens the file by name, so one server's rotation cannot send another's lines
/// to a renamed file. A request is only useful with its run, so the run's line
/// is written again in each file that holds one of its requests. A write that
/// fails is reported once and dropped: records never stop a server.
final class RecordStore: Sendable {
    static let fileName = "server.jsonl"
    static let defaultTotalLimit = 256 * 1_048_576

    let directory: URL
    let fileLimit: Int
    let totalLimit: Int

    private struct State {
        static let maximumTrackedRuns = 64
        /// The files that hold each run's line, by inode.
        var runFiles: [String: Set<UInt64>] = [:]
        var runOrder: [String] = []
        var reported = false
    }

    private let state = Mutex(State())
    /// Writes happen here, off the task that answered the request.
    private let queue = DispatchQueue(label: "stowaway.telemetry-records", qos: .utility)

    init(directory: URL, totalLimit: Int = RecordStore.defaultTotalLimit, fileLimit: Int? = nil) {
        self.directory = directory
        self.totalLimit = totalLimit
        self.fileLimit = fileLimit ?? min(32 * 1_048_576, max(1, totalLimit / 4))
    }

    /// Appends the run's line if this file does not have it yet, then `line`.
    func append(runID: String, run: Data, line: Data? = nil) {
        queue.async { [self] in
            do {
                try write(runID: runID, run: run, line: line)
            } catch {
                report(error)
            }
        }
    }

    /// Waits until everything handed over so far is written.
    func flush() { queue.sync {} }

    private func report(_ error: any Error) {
        let first = state.withLock { state in
            defer { state.reported = true }
            return !state.reported
        }
        guard first else { return }
        StandardError.write(Data(
            "Stowaway telemetry_records write_failed directory=\(directory.path) error=\(error)\n".utf8))
    }

    private func write(runID: String, run: Data, line: Data?) throws {
        try FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: true,
            attributes: [.posixPermissions: 0o700])
        let lock = open(directory.appending(path: ".lock").path, O_CREAT | O_RDWR | O_CLOEXEC, 0o600)
        guard lock >= 0 else { throw POSIXError.current }
        defer { close(lock) }
        guard flock(lock, LOCK_EX) == 0 else { throw POSIXError.current }

        let file = directory.appending(path: Self.fileName)
        try rotateIfNeeded(file, adding: run.count + (line?.count ?? 0) + 2)
        // O_NOFOLLOW: a link planted under this name is refused, not followed.
        let descriptor = open(file.path, O_CREAT | O_RDWR | O_APPEND | O_CLOEXEC | O_NOFOLLOW, 0o600)
        guard descriptor >= 0 else { throw POSIXError.current }
        defer { close(descriptor) }
        var status = stat()
        guard fstat(descriptor, &status) == 0 else { throw POSIXError.current }

        var bytes = Data()
        // A server killed in the middle of a write leaves half a line. Ending it
        // costs that record only, not this one too.
        if status.st_size > 0 {
            var last: UInt8 = 0
            if pread(descriptor, &last, 1, status.st_size - 1) == 1, last != 0x0A { bytes.append(0x0A) }
        }
        let inode = UInt64(status.st_ino)
        let needsRun = state.withLock { $0.runFiles[runID]?.contains(inode) != true }
        if needsRun {
            bytes.append(run)
            bytes.append(0x0A)
        }
        if let line {
            bytes.append(line)
            bytes.append(0x0A)
        }
        try Self.writeAll(bytes, to: descriptor)
        if needsRun {
            state.withLock { state in
                if state.runFiles[runID] == nil {
                    state.runOrder.append(runID)
                }
                state.runFiles[runID, default: []].insert(inode)
                while state.runOrder.count > State.maximumTrackedRuns {
                    let oldest = state.runOrder.removeFirst()
                    state.runFiles.removeValue(forKey: oldest)
                }
            }
        }
    }

    private static func writeAll(_ bytes: Data, to descriptor: Int32) throws {
        try bytes.withUnsafeBytes { buffer in
            var written = 0
            while written < buffer.count {
                let count = Darwin.write(descriptor, buffer.baseAddress?.advanced(by: written),
                                         buffer.count - written)
                if count < 0, errno == EINTR { continue }
                guard count > 0 else { throw POSIXError.current }
                written += count
            }
        }
    }

    private func rotateIfNeeded(_ file: URL, adding count: Int) throws {
        var status = stat()
        guard lstat(file.path, &status) == 0, status.st_size > 0,
              Int(status.st_size) + count > fileLimit else { return }
        let stamp = Date().formatted(Date.ISO8601FormatStyle(dateSeparator: .omitted,
                                                             timeSeparator: .omitted))
        // A second file of the same second is numbered after the last one, not
        // into a gap: the names must stay in the order of the files.
        let taken = try finishedFiles().filter { $0.hasPrefix("server-\(stamp)") }.last
        let name = taken.map { last in
            let counter = Int(last.dropLast(6).suffix(3)).map { last.contains("_") ? $0 + 1 : 1 } ?? 1
            return String(format: "server-\(stamp)_%03d.jsonl", counter)
        } ?? "server-\(stamp).jsonl"
        guard rename(file.path, directory.appending(path: name).path) == 0 else {
            throw POSIXError.current
        }
        let removedInodes = try prune()
        if !removedInodes.isEmpty {
            state.withLock { state in
                for key in Array(state.runFiles.keys) {
                    state.runFiles[key]?.subtract(removedInodes)
                    if state.runFiles[key]?.isEmpty == true {
                        state.runFiles.removeValue(forKey: key)
                        state.runOrder.removeAll { $0 == key }
                    }
                }
            }
        }
    }

    /// The names of the server's full files, oldest first.
    private func finishedFiles() throws -> [String] {
        try FileManager.default.contentsOfDirectory(atPath: directory.path)
            .filter { $0.wholeMatch(of: /server-\d{8}T\d{6}Z(_\d{3})?\.jsonl/) != nil }
            // Without the suffix, so "…Z.jsonl" comes before "…Z_001.jsonl".
            .sorted { $0.dropLast(6) < $1.dropLast(6) }
    }

    /// Deletes the oldest finished files until a full new one still fits,
    /// returning the inodes of deleted files so `runFiles` can drop them.
    private func prune() throws -> Set<UInt64> {
        var files = try finishedFiles().map { name in
            var status = stat()
            let path = directory.appending(path: name).path
            let ok = lstat(path, &status) == 0
            return (path: path, size: ok ? Int(status.st_size) : 0,
                    inode: ok ? UInt64(status.st_ino) : nil)
        }
        var total = files.reduce(0) { $0 + $1.size }
        var removed: Set<UInt64> = []
        while total + fileLimit > totalLimit, !files.isEmpty {
            let oldest = files.removeFirst()
            unlink(oldest.path)
            if let inode = oldest.inode { removed.insert(inode) }
            total -= oldest.size
        }
        return removed
    }
}

extension POSIXError {
    /// The error `errno` names now.
    static var current: POSIXError { POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
}
