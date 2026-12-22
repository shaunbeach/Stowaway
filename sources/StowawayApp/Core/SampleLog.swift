import Darwin
import Foundation

/// One `sample` record (docs/reference/telemetry-records.md): a server and the
/// Mac it runs on, at one moment.
struct SampleRecord: Encodable, Sendable {
    var at: Date
    var server: ServerReading
    var mac: MacReading

    private enum CodingKeys: String, CodingKey {
        case record, source, backfilled
        case schemaVersion = "schema_version"
        case time = "ts_ms"
    }

    func encode(to encoder: any Encoder) throws {
        var fields = encoder.container(keyedBy: CodingKeys.self)
        try fields.encode("sample", forKey: .record)
        try fields.encode(1, forKey: .schemaVersion)
        try fields.encode("app", forKey: .source)
        try fields.encode(false, forKey: .backfilled)
        try fields.encode(at.milliseconds, forKey: .time)
        // Their fields go beside these, in the same object.
        try server.encode(to: encoder)
        try mac.encode(to: encoder)
    }
}

extension Date {
    var milliseconds: Int { Int((timeIntervalSince1970 * 1000).rounded()) }
}

/// Appends samples to `samples.jsonl` in the telemetry folder. At `fileLimit`
/// that is renamed to `samples-<UTC time>.jsonl`, and the oldest of those are
/// deleted so that all stay under `totalLimit`. The server's records are other
/// files, with a lock of their own, and are never touched.
struct SampleLog {
    enum Outcome: Equatable { case written, leftToAnother }

    static let fileName = "samples.jsonl"
    /// Another program that wrote this lately is recording already.
    static let anotherWithin: TimeInterval = 15

    let folder: URL
    var fileLimit = 32 * 1_048_576
    var totalLimit = 256 * 1_048_576
    /// The file's time after this log's own last write.
    private var lastWrite: timespec?

    init(folder: URL) { self.folder = folder }

    /// Where the records are kept; nil when `TINYTITAN_TELEMETRY_RECORDS` turns them off.
    static func place(_ environment: [String: String] = ProcessInfo.processInfo.environment) -> URL? {
        switch environment["TINYTITAN_TELEMETRY_RECORDS"] {
        case "off", "0": nil
        case let folder? where !folder.isEmpty: URL(fileURLWithPath: (folder as NSString).expandingTildeInPath)
        default: FileManager.default.homeDirectoryForCurrentUser.appending(path: ".tinytitan/telemetry")
        }
    }

    /// Two programs recording the same servers would count each moment twice,
    /// so while another one writes here this one does not.
    mutating func append(_ records: [SampleRecord], now: Date = Date()) throws -> Outcome {
        guard !records.isEmpty else { return .written }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        var bytes = Data()
        for record in records {
            bytes.append(try encoder.encode(record))
            bytes.append(0x0A)
        }
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true,
                                                attributes: [.posixPermissions: 0o700])
        let lock = open(folder.appending(path: ".samples.lock").path, O_CREAT | O_RDWR | O_CLOEXEC, 0o600)
        guard lock >= 0 else { throw Self.problem }
        defer { close(lock) }
        guard flock(lock, LOCK_EX) == 0 else { throw Self.problem }

        let path = folder.appending(path: Self.fileName).path
        var status = stat()
        if lstat(path, &status) == 0 {
            let changed = status.st_mtimespec
            let own = lastWrite.map { $0.tv_sec == changed.tv_sec && $0.tv_nsec == changed.tv_nsec } ?? false
            let age = now.timeIntervalSince1970 - Double(changed.tv_sec)
            if !own, status.st_size > 0, age < Self.anotherWithin { return .leftToAnother }
            try rotate(path, size: Int(status.st_size), adding: bytes.count, now: now)
        }
        // O_NOFOLLOW: a link planted under this name is refused, not followed.
        let file = open(path, O_CREAT | O_WRONLY | O_APPEND | O_CLOEXEC | O_NOFOLLOW, 0o600)
        guard file >= 0 else { throw Self.problem }
        defer { close(file) }
        try FileHandle(fileDescriptor: file, closeOnDealloc: false).write(contentsOf: bytes)
        if fstat(file, &status) == 0 { lastWrite = status.st_mtimespec }
        return .written
    }

    private func rotate(_ path: String, size: Int, adding: Int, now: Date) throws {
        guard size > 0, size + adding > fileLimit else { return }
        let stamp = now.formatted(Date.ISO8601FormatStyle(dateSeparator: .omitted, timeSeparator: .omitted))
        let full = folder.appending(path: "samples-\(stamp).jsonl").path
        // Twice in one second: it goes on in the same file.
        guard renamex_np(path, full, UInt32(RENAME_EXCL)) == 0 else { return }
        var files = try FileManager.default.contentsOfDirectory(atPath: folder.path)
            .filter { $0.wholeMatch(of: /samples-\d{8}T\d{6}Z\.jsonl/) != nil }.sorted()
            .map { name in
                let path = folder.appending(path: name).path
                var status = stat()
                return (path: path, size: lstat(path, &status) == 0 ? Int(status.st_size) : 0)
            }
        var total = files.reduce(0) { $0 + $1.size }
        while total + fileLimit > totalLimit, !files.isEmpty {
            let oldest = files.removeFirst()
            unlink(oldest.path)
            total -= oldest.size
        }
    }

    private static var problem: POSIXError { POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
}
