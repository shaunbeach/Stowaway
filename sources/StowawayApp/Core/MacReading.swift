import Darwin
import Foundation
import notify

/// The whole Mac at one moment: memory, swap, heat and power. A value the Mac
/// did not give is nil, never zero.
struct MacReading: Encodable, Equatable, Sendable {
    var usedBytes: Int?
    var availableBytes: Int?
    var swapUsedBytes: Int?
    /// macOS's own words for it, the ones the telemetry records use.
    var pressure: String?
    /// 0 to 100: what `memory_pressure` calls free, the other way round.
    var pressurePercent: Double?
    /// macOS's thermal pressure level, the one it slows the chip by.
    var thermalLevel: String?
    var heat: Macmon.Reading?

    enum CodingKeys: String, CodingKey {
        case usedBytes = "mac_used_bytes"
        case availableBytes = "mac_available_bytes"
        case swapUsedBytes = "swap_used_bytes"
        case pressure
        case pressurePercent = "pressure_percent"
        case thermalLevel = "thermal_level"
        case cpuCelsius = "cpu_temp_c"
        case gpuCelsius = "gpu_temp_c"
        case cpuWatts = "cpu_power_w"
        case gpuWatts = "gpu_power_w"
    }

    func encode(to encoder: any Encoder) throws {
        var fields = encoder.container(keyedBy: CodingKeys.self)
        try fields.encodeIfPresent(usedBytes, forKey: .usedBytes)
        try fields.encodeIfPresent(availableBytes, forKey: .availableBytes)
        try fields.encodeIfPresent(swapUsedBytes, forKey: .swapUsedBytes)
        try fields.encodeIfPresent(pressure, forKey: .pressure)
        try fields.encodeIfPresent(pressurePercent, forKey: .pressurePercent)
        try fields.encodeIfPresent(thermalLevel, forKey: .thermalLevel)
        try fields.encodeIfPresent(heat?.cpuCelsius, forKey: .cpuCelsius)
        try fields.encodeIfPresent(heat?.gpuCelsius, forKey: .gpuCelsius)
        try fields.encodeIfPresent(heat?.cpuWatts, forKey: .cpuWatts)
        try fields.encodeIfPresent(heat?.gpuWatts, forKey: .gpuWatts)
    }

    /// Asks the kernel. Each value is one call that takes microseconds.
    static func now(heat: Macmon.Reading?) -> MacReading {
        var reading = MacReading(heat: heat)
        if let available = availableBytes() {
            reading.availableBytes = available
            reading.usedBytes = Int(ProcessInfo.processInfo.physicalMemory) - available
        }
        var swap = xsw_usage()
        var size = MemoryLayout<xsw_usage>.size
        if sysctlbyname("vm.swapusage", &swap, &size, nil, 0) == 0 {
            reading.swapUsedBytes = Int(clamping: swap.xsu_used)
        }
        reading.pressure = integer("kern.memorystatus_vm_pressure_level").flatMap {
            [1: "normal", 2: "warning", 4: "critical"][$0]
        }
        reading.pressurePercent = integer("kern.memorystatus_level").map { Double(min(max(100 - $0, 0), 100)) }
        reading.thermalLevel = ThermalLevel.shared.now()
        return reading
    }

    /// Memory a program could have at once: free, or held only in case it is
    /// wanted again.
    private static func availableBytes() -> Int? {
        var pages = vm_statistics64()
        var count = mach_msg_type_number_t(
            MemoryLayout<vm_statistics64>.stride / MemoryLayout<integer_t>.stride)
        let port = mach_host_self()
        defer { mach_port_deallocate(mach_task_self_, port) }
        let result = withUnsafeMutablePointer(to: &pages) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                host_statistics64(port, HOST_VM_INFO64, $0, &count)
            }
        }
        guard result == KERN_SUCCESS else { return nil }
        return (Int(pages.free_count) + Int(pages.inactive_count)) * Int(getpagesize())
    }

    private static func integer(_ name: String) -> Int? {
        var value: Int32 = 0
        var size = MemoryLayout<Int32>.size
        guard sysctlbyname(name, &value, &size, nil, 0) == 0 else { return nil }
        return Int(value)
    }
}

/// Reads the system's thermal pressure notification.
final class ThermalLevel: Sendable {
    static let shared = ThermalLevel()
    static let names = ["nominal", "moderate", "heavy", "trapping", "sleeping"]

    private let token: Int32?

    private init() {
        var token: Int32 = 0
        let status = notify_register_check("com.apple.system.thermalpressurelevel", &token)
        self.token = status == UInt32(NOTIFY_STATUS_OK) ? token : nil
    }

    func now() -> String? {
        var level: UInt64 = 0
        guard let token, notify_get_state(token, &level) == UInt32(NOTIFY_STATUS_OK),
              level < UInt64(Self.names.count) else { return nil }
        return Self.names[Int(level)]
    }
}
