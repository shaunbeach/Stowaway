import Darwin
import Foundation
import IOKit.ps
import Synchronization
import notify

/// macOS's thermal pressure level over time: the one it slows the chip by, and
/// the one Stowaway Monitor shows. The system reports each change, so nothing
/// is polled and a request's share of each level is exact.
final class ThermalHistory: Sendable {
    static let shared = ThermalHistory()

    struct Summary: Equatable, Sendable {
        var start: String
        var worst: String
        /// Milliseconds spent at each level that occurred.
        var milliseconds: [String: Double]
    }

    private static let notification = "com.apple.system.thermalpressurelevel"
    private static let names = ["nominal", "moderate", "heavy", "trapping", "sleeping"]
    /// Changes are minutes apart; this holds far more than one request's.
    private static let limit = 512

    private let changes = Mutex([(at: ContinuousClock.Instant, level: Int)]())
    private let started = Mutex(false)

    /// Begins listening. Until then, and where macOS gives no reading, a
    /// summary is nil.
    func start() {
        let first = started.withLock { started in
            defer { started = true }
            return !started
        }
        guard first else { return }
        var token: Int32 = 0
        let queue = DispatchQueue(label: "stowaway.thermal", qos: .utility)
        let status = notify_register_dispatch(Self.notification, &token, queue) { [weak self] token in
            self?.read(token)
        }
        if status == UInt32(NOTIFY_STATUS_OK) { read(token) }
    }

    private func read(_ token: Int32) {
        var level: UInt64 = 0
        guard notify_get_state(token, &level) == UInt32(NOTIFY_STATUS_OK) else { return }
        note(level: Int(clamping: level), at: .now)
    }

    func note(level: Int, at now: ContinuousClock.Instant) {
        changes.withLock { changes in
            if changes.last?.level == level { return }
            changes.append((now, level))
            if changes.count > Self.limit { changes.removeFirst(changes.count - Self.limit) }
        }
    }

    func summary(from start: ContinuousClock.Instant, to end: ContinuousClock.Instant) -> Summary? {
        let changes = changes.withLock { $0 }
        // The level in force at the start, or the first one known.
        guard let first = changes.lastIndex(where: { $0.at <= start }) ?? changes.indices.first else {
            return nil
        }
        var worst = changes[first].level
        var milliseconds: [String: Double] = [:]
        for index in first..<changes.count where index == first || changes[index].at < end {
            let from = max(changes[index].at, start)
            let to = index + 1 < changes.count ? min(changes[index + 1].at, end) : end
            guard to > from else { continue }
            worst = max(worst, changes[index].level)
            milliseconds[Self.name(changes[index].level), default: 0]
                += RequestTimings.ms(RequestTimings.seconds(from.duration(to: to)))
        }
        return Summary(start: Self.name(changes[first].level), worst: Self.name(worst),
                       milliseconds: milliseconds)
    }

    private static func name(_ level: Int) -> String {
        names.indices.contains(level) ? names[level] : "unknown"
    }
}

/// What the Mac runs on.
enum HostPower {
    /// `ac`, `battery` or `ups`; nil when macOS does not say.
    static func source() -> String? {
        guard let info = IOPSCopyPowerSourcesInfo()?.takeRetainedValue(),
              let type = IOPSGetProvidingPowerSourceType(info)?.takeUnretainedValue() as String? else {
            return nil
        }
        switch type {
        case kIOPMACPowerKey: return "ac"
        case kIOPMBatteryPowerKey: return "battery"
        case kIOPMUPSPowerKey: return "ups"
        default: return nil
        }
    }

    static var lowPowerMode: Bool { ProcessInfo.processInfo.isLowPowerModeEnabled }
}

/// The Mac and its system, as a run records them.
enum HostIdentity {
    static func sysctl(_ name: String) -> String? {
        var size = 0
        guard sysctlbyname(name, nil, &size, nil, 0) == 0, size > 1 else { return nil }
        var bytes = [UInt8](repeating: 0, count: size)
        guard sysctlbyname(name, &bytes, &size, nil, 0) == 0 else { return nil }
        return String(decoding: bytes.prefix(size).prefix { $0 != 0 }, as: UTF8.self)
    }
}
