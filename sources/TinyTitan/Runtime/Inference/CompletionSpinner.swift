import Foundation
import Metal
import QuartzCore

/// A low-latency wait for a command buffer whose results the CPU reads the
/// moment it finishes: the Inkling decode loop's router readback, 48 times a
/// token.
///
/// `waitUntilCompleted` wakes the waiting thread a mean 111 µs after the GPU
/// finishes (Inkling 2 Mini decode, M4 Air, measured 2026-11-23), and that
/// latency sits on the critical path: the GPU idles until the CPU has read the
/// router, planned the experts and committed the routed command buffer.
/// Polling `MTLCommandBuffer.status` is worse (182 µs, and it slows the CPU
/// work that follows). Here the buffer signals a shared event as its last
/// command and the CPU watches the event value, which the GPU writes directly.
///
/// Spinning for the whole GPU run would hold a core at full load for most of
/// decode on a fanless machine whose CPU and GPU share one thermal budget, so
/// the wait first sleeps through most of the run time it expects at that call
/// site (learned per key) and spins only for the remainder.
///
/// A signalled event means the buffer's commands have executed; it does not
/// make the buffer's completion timestamps or error state available. Callers
/// read those later, after a blocking `waitUntilCompleted` that by then
/// returns at once, so a failed buffer still fails the generation.
final class CompletionSpinner {
    private let event: MTLSharedEvent
    private var value: UInt64 = 0
    /// Expected commit-to-signal time per call site, in seconds.
    private var expected: [Double]
    /// Time left to spin after the sleep: covers the sleep's own overshoot and
    /// run-to-run variation, so the common case never wakes after the signal.
    private static let spinMargin = 0.000_15
    /// Only this share of the expected time is slept, for the same reason.
    /// Measured: sleeping 85% or 92% of it (margins 100 / 60 µs) oversleeps
    /// often enough to cost 7-25% of decode speed while saving under 10% of
    /// the spin's CPU time.
    /// `TINYTITAN_DECODE_SPIN_ONLY=1` sets it to 0 (spin for the whole run),
    /// a diagnostic for how much of the wake-up latency the sleep costs.
    private static let sleepShare =
        ProcessInfo.processInfo.environment["TINYTITAN_DECODE_SPIN_ONLY"] == "1" ? 0 : 0.7

    /// `TINYTITAN_DECODE_WAIT=block` restores `waitUntilCompleted`, for A/B
    /// runs; output is identical either way.
    static let enabled = ProcessInfo.processInfo.environment["TINYTITAN_DECODE_WAIT"] != "block"

    /// `TINYTITAN_DECODE_WAIT=spin` also spins in the shared decode loop of
    /// families that block by default, for A/B runs.
    static let forcedOn = ProcessInfo.processInfo.environment["TINYTITAN_DECODE_WAIT"] == "spin"

    init?(device: MTLDevice, keys: Int) {
        guard let event = device.makeSharedEvent() else { return nil }
        event.label = "decode.completionSpinner"
        self.event = event
        self.expected = Array(repeating: 0, count: keys)
    }

    /// Encodes the completion signal; call last, just before `commit()`.
    func arm(_ commandBuffer: MTLCommandBuffer) -> UInt64 {
        value &+= 1
        commandBuffer.encodeSignalEvent(event, value: value)
        return value
    }

    /// Returns once `commandBuffer` has executed through its `arm` signal.
    /// Throws if the buffer fails instead, so a GPU error cannot leave the
    /// caller spinning on a signal that will never come.
    func wait(for ticket: UInt64, of commandBuffer: MTLCommandBuffer,
              key: Int, committedAt: CFTimeInterval) throws {
        let slot = min(max(key, 0), expected.count - 1)
        let sleepFor = expected[slot] * Self.sleepShare - Self.spinMargin
        var overslept = false
        if sleepFor > 0.000_05, event.signaledValue < ticket {
            var request = timespec(tv_sec: 0, tv_nsec: Int(sleepFor * 1e9))
            nanosleep(&request, nil)
            overslept = event.signaledValue >= ticket
        }
        var spins = 0
        while event.signaledValue < ticket {
            spins &+= 1
            if spins & 4095 == 0 {
                let status = commandBuffer.status
                if status == .error {
                    throw ModelError.commandBufferFailed(
                        detail: String(describing: commandBuffer.error))
                }
                // Completed without the signal being visible yet: done.
                if status == .completed { break }
            }
        }
        let observed = CACurrentMediaTime() - committedAt
        if overslept {
            // The signal came during the sleep, so `observed` overstates the
            // run; back off instead of learning the inflated time.
            expected[slot] *= 0.85
        } else if expected[slot] == 0 {
            expected[slot] = observed
        } else {
            expected[slot] = 0.8 * expected[slot] + 0.2 * observed
        }
    }
}
