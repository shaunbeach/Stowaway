import Darwin
import Foundation
import Metal

/// What the Mac itself reports: swap, memory pressure and the GPU's memory
/// limit. Each call is one `sysctl`.
enum HostTelemetry {
    /// Swap in use across the whole system, in MiB (`vm.swapusage`).
    static func swapUsedMiB() -> Double {
        var usage = xsw_usage()
        var size = MemoryLayout<xsw_usage>.size
        guard sysctlbyname("vm.swapusage", &usage, &size, nil, 0) == 0 else { return 0 }
        return Double(usage.xsu_used) / 1_048_576
    }

    /// The kernel's own memory-pressure level, the one Activity Monitor
    /// colours: 1 normal, 2 warning, 4 critical.
    static func pressure() -> TelemetryTick.Pressure {
        pressure(level: integer("kern.memorystatus_vm_pressure_level") ?? 1)
    }

    static func pressure(level: Int) -> TelemetryTick.Pressure {
        switch level {
        case ..<2: .green
        case 2..<4: .yellow
        default: .red
        }
    }

    /// The most memory the GPU may wire, in bytes. `iogpu.wired_limit_mb` is 0
    /// unless someone has set it; the limit in force is then the one Metal
    /// reports for the device.
    static func wiredLimitBytes() -> Int {
        if let limit = integer("iogpu.wired_limit_mb"), limit > 0 { return limit * 1_048_576 }
        return MTLCreateSystemDefaultDevice().map { Int($0.recommendedMaxWorkingSetSize) } ?? 0
    }

    static func hardware() -> TelemetryInit.Hardware {
        TelemetryInit.Hardware(
            totalRAMGB: telemetryGiB(Int(ProcessInfo.processInfo.physicalMemory)),
            wiredLimitGB: telemetryGiB(wiredLimitBytes()))
    }

    /// A 32-bit integer `sysctl`, or nil where it does not exist.
    private static func integer(_ name: String) -> Int? {
        var value: Int32 = 0
        var size = MemoryLayout<Int32>.size
        guard sysctlbyname(name, &value, &size, nil, 0) == 0 else { return nil }
        return Int(value)
    }
}
