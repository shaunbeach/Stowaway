import Foundation
import Synchronization

/// Temperatures and power from `macmon` (`brew install macmon`), which reads
/// the chip's sensors without sudo.
///
/// Without it there are simply no temperatures; macOS's own thermal level does
/// not need it. The program runs while the app does and is started again,
/// waiting longer each time, when it ends by itself.
final class Macmon: Sendable {
    struct Reading: Equatable, Sendable {
        var cpuCelsius: Double?
        var gpuCelsius: Double?
        var cpuWatts: Double?
        var gpuWatts: Double?
    }

    /// By full path: an app opened from the Finder has no Homebrew on its PATH.
    static let places = ["/opt/homebrew/bin/macmon", "/usr/local/bin/macmon"]

    private struct State {
        var latest: (reading: Reading, at: ContinuousClock.Instant)?
        var process: Process?
        var rest = Data()
        var wait = 5.0
        var stopped = false
    }

    private let program: URL
    private let interval: Int
    private let state = Mutex(State())
    private let queue = DispatchQueue(label: "stowaway.macmon", qos: .utility)

    /// Nil where `macmon` is not installed. `interval` is in milliseconds.
    init?(places: [String] = Macmon.places, interval: Int) {
        guard let path = places.first(where: FileManager.default.isExecutableFile) else { return nil }
        program = URL(fileURLWithPath: path)
        self.interval = interval
    }

    func start() { queue.async { self.run() } }

    func stop() {
        let process = state.withLock { state -> Process? in
            state.stopped = true
            let current = state.process
            state.process = nil
            return current
        }
        process?.terminate()
    }

    /// The newest reading; nil once it is too old to pass for the present one.
    func latest(at now: ContinuousClock.Instant = .now) -> Reading? {
        guard let latest = state.withLock({ $0.latest }),
              latest.at.duration(to: now) < .milliseconds(interval * 3 + 2_000) else { return nil }
        return latest.reading
    }

    private func run() {
        let process = Process()
        process.executableURL = program
        process.arguments = ["pipe", "-i", String(interval)]
        process.standardInput = FileHandle.nullDevice
        process.standardError = FileHandle.nullDevice
        let output = Pipe()
        process.standardOutput = output
        output.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let bytes = handle.availableData
            if bytes.isEmpty { handle.readabilityHandler = nil } else { self?.take(bytes) }
        }
        process.terminationHandler = { [weak self] _ in self?.runAgain() }
        // Under the lock, so that a stop comes before the start or finds it.
        let started = state.withLock { state in
            guard !state.stopped else { return true }
            state.rest = Data()
            state.process = process
            return (try? process.run()) != nil
        }
        if !started { runAgain() }
    }

    private func runAgain() {
        let wait = state.withLock { state -> Double? in
            guard !state.stopped else { return nil }
            defer { state.wait = min(60, state.wait * 2) }
            return state.wait
        }
        if let wait { queue.asyncAfter(deadline: .now() + wait) { [weak self] in self?.run() } }
    }

    private func take(_ bytes: Data) {
        state.withLock { state in
            state.rest.append(bytes)
            while let end = state.rest.firstIndex(of: 0x0A) {
                if let reading = Self.reading(line: state.rest[state.rest.startIndex..<end]) {
                    state.latest = (reading, .now)
                    state.wait = 5
                }
                state.rest = Data(state.rest[state.rest.index(after: end)...])
            }
            // No reading is this long: whatever it is, it is not one.
            if state.rest.count > 65_536 { state.rest = Data() }
        }
    }

    private struct Line: Decodable {
        struct Temperatures: Decodable { var cpu_temp_avg, gpu_temp_avg: Double? }
        var temp: Temperatures?
        var cpu_power, gpu_power: Double?
    }

    /// One line of `macmon pipe`; nil for one without a temperature.
    static func reading(line: Data) -> Reading? {
        guard let line = try? JSONDecoder().decode(Line.self, from: line) else { return nil }
        // It writes 0 for a sensor it could not read.
        func celsius(_ value: Double?) -> Double? { value.flatMap { $0 > 0 && $0 < 150 ? $0 : nil } }
        let reading = Reading(cpuCelsius: celsius(line.temp?.cpu_temp_avg), gpuCelsius: celsius(line.temp?.gpu_temp_avg),
                              cpuWatts: line.cpu_power, gpuWatts: line.gpu_power)
        return reading.cpuCelsius == nil && reading.gpuCelsius == nil ? nil : reading
    }
}
