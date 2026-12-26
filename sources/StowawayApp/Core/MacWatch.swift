import Foundation
import Synchronization

/// Reads the Mac and the servers on it every few seconds while the app is
/// open, keeps the last ten minutes for the page, and records a sample of each
/// server that is up.
///
/// It only reads: `/metrics` answers from counters the server keeps anyway.
public actor MacWatch {
    static let everySeconds = 5
    static let kept = 120
    /// Where `stowaway` serves. Another port is asked only while the page follows it:
    /// what runs there may be somebody else's program.
    static let usualPort = 8081

    struct Moment: Encodable, Sendable {
        var time: Int
        var mac: MacReading

        func encode(to encoder: any Encoder) throws {
            var fields = encoder.container(keyedBy: Key.self)
            try fields.encode(time, forKey: .time)
            try mac.encode(to: encoder)
        }

        private enum Key: String, CodingKey { case time = "ts_ms" }
    }

    /// What `/mac` answers.
    struct Answer: Encodable, Sendable {
        enum Recording: String, Encodable { case on, off, elsewhere, failed }

        var ramBytes: Int
        var recording: Recording
        var moments: [Moment]
        var servers: [ServerReading]

        enum CodingKeys: String, CodingKey {
            case ramBytes = "ram_bytes"
            case recording, moments, servers
        }
    }

    /// Serializes `SampleLog` disk I/O off the `MacWatch` actor so `/mac`
    /// answers never block on `flock` or file rotation.
    private final class LogWriter: Sendable {
        private let queue = DispatchQueue(label: "stowaway.sample-log", qos: .utility)
        private let log: Mutex<SampleLog>

        init(folder: URL) { self.log = Mutex(SampleLog(folder: folder)) }

        func append(_ records: [SampleRecord], now: Date) async throws -> SampleLog.Outcome {
            try await withCheckedThrowingContinuation { continuation in
                queue.async {
                    do {
                        let outcome = try self.log.withLock { try $0.append(records, now: now) }
                        continuation.resume(returning: outcome)
                    } catch {
                        continuation.resume(throwing: error)
                    }
                }
            }
        }
    }

    private let macmon: Macmon?
    private let logWriter: LogWriter?
    private(set) var ports: Set<Int> = [MacWatch.usualPort]
    private var recording: Answer.Recording
    private var wanted: Bool
    private var moments: [Moment] = []
    private var servers: [ServerReading] = []
    private let pollingTask = Mutex<Task<Void, Never>?>(nil)

    public init(recording wanted: Bool) {
        self.init(recording: wanted, folder: SampleLog.place(), macmon: Macmon(interval: Self.everySeconds * 1_000))
    }

    init(recording wanted: Bool, folder: URL?, macmon: Macmon?) {
        self.macmon = macmon
        self.wanted = wanted
        logWriter = folder.map(LogWriter.init(folder:))
        recording = wanted && folder != nil ? .on : .off
    }

    public func start() {
        let alreadyRunning = pollingTask.withLock { $0 != nil }
        guard !alreadyRunning else { return }
        macmon?.start()
        let started = Task { [weak self] in
            while !Task.isCancelled {
                await self?.look()
                try? await Task.sleep(for: .seconds(Self.everySeconds))
            }
        }
        pollingTask.withLock { $0 = started }
    }

    /// Ends `macmon` and cancels the polling task. Not on the actor, as the app
    /// calls it while it quits.
    public nonisolated func stop() {
        pollingTask.withLock { task in
            task?.cancel()
            task = nil
        }
        macmon?.stop()
    }

    var isPolling: Bool { pollingTask.withLock { $0 != nil } }

    public func record(_ wanted: Bool) {
        self.wanted = wanted
        recording = wanted && logWriter != nil ? .on : .off
    }

    /// One reading of everything.
    func look(at now: Date = Date()) async {
        let found = await withTaskGroup(of: ServerReading?.self) { group in
            for port in ports { group.addTask { await ServerReading.now(port: port) } }
            var up: [ServerReading] = []
            for await server in group { if let server { up.append(server) } }
            return up
        }
        await note(MacReading.now(heat: macmon?.latest()), servers: found.sorted { $0.port < $1.port }, at: now)
    }

    func note(_ mac: MacReading, servers: [ServerReading], at now: Date) async {
        self.servers = servers
        moments = (moments + [Moment(time: now.milliseconds, mac: mac)]).suffix(Self.kept)
        guard wanted, !servers.isEmpty, let logWriter else { return }
        let records = servers.map { SampleRecord(at: now, server: $0, mac: mac) }
        do {
            let outcome = try await logWriter.append(records, now: now)
            if wanted { recording = outcome == .leftToAnother ? .elsewhere : .on }
        } catch {
            // The next reading tries again; the page says so meanwhile.
            if wanted { recording = .failed }
        }
    }

    /// The page's question. It names the local port it follows, which is then
    /// watched too; `nil` (a remote host) drops any previously followed local port.
    func answer(following port: Int?) -> Answer {
        if let port {
            if (1...65_535).contains(port) { ports = [Self.usualPort, port] }
        } else {
            ports = [Self.usualPort]
        }
        return Answer(ramBytes: Int(ProcessInfo.processInfo.physicalMemory), recording: recording,
                      moments: moments, servers: servers)
    }
}
