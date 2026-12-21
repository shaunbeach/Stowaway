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
    private static let sleepShare = 0.7

    /// `TINYTITAN_DECODE_WAIT=block` restores `waitUntilCompleted`, for A/B
    /// runs; output is identical either way.
    static let enabled = ProcessInfo.processInfo.environment["TINYTITAN_DECODE_WAIT"] != "block"

    /// `TINYTITAN_DECODE_WAIT=spin` also spins in the shared decode loop of
    /// families that block by default, for A/B runs.
    static let forcedOn = ProcessInfo.processInfo.environment["TINYTITAN_DECODE_WAIT"] == "spin"

    /// Queues a small buffer behind each armed buffer (`commitAwakeBuffer`).
    /// On by default where the runner asks for it (the hyper-connection
    /// families, docs/studies/qwen4.md: code decode +7-13%);
    /// `TINYTITAN_DECODE_AWAKE=0` turns it off.
    static let awakeEnabled = ProcessInfo.processInfo.environment["TINYTITAN_DECODE_AWAKE"] != "0"

    /// The awake buffer's one-thread kernel and the word it writes; nil when
    /// the switch is off.
    private let awake: (pipeline: MTLComputePipelineState, scratch: MTLBuffer)?

    init?(device: MTLDevice, keys: Int, awakePipeline: MTLComputePipelineState? = nil) {
        guard let event = device.makeSharedEvent() else { return nil }
        event.label = "decode.completionSpinner"
        self.event = event
        self.expected = Array(repeating: 0, count: keys)
        if let awakePipeline,
           let scratch = device.makeBuffer(length: 16,
                                           options: [.storageModePrivate, .hazardTrackingModeUntracked]) {
            scratch.label = "decode.awakeScratch"
            self.awake = (awakePipeline, scratch)
        } else {
            self.awake = nil
        }
    }

    var awakeActive: Bool { awake != nil }

    /// Queues, behind the buffer armed with `ticket`, a buffer that waits for
    /// that signal on the GPU and then runs one thread. Measured in a
    /// standalone probe on the M4 Air: with a single buffer in flight while the
    /// CPU plans, the GPU stays in its lowest performance state and the same
    /// work runs at half speed; a queued buffer waiting on an event lifts it,
    /// and one without the wait does not
    /// (`stowaway-bench/gpu-spin-phase0-2026-12-07`).
    ///
    /// It orders nothing: no buffer waits for it, and its kernel writes only
    /// its own untracked scratch word, which nothing reads, so output cannot
    /// change. A no-op (nil) when the spinner has no awake pipeline.
    @discardableResult
    func commitAwakeBuffer(on queue: MTLCommandQueue, after ticket: UInt64) -> MTLCommandBuffer? {
        guard let awake, let cb = queue.makeCommandBufferWithUnretainedReferences() else { return nil }
        cb.label = "decode.awake"
        cb.encodeWaitForEvent(event, value: ticket)
        guard let encoder = cb.makeComputeCommandEncoder() else { return nil }
        encoder.setComputePipelineState(awake.pipeline)
        encoder.setBuffer(awake.scratch, offset: 0, index: 0)
        let one = MTLSize(width: 1, height: 1, depth: 1)
        encoder.dispatchThreads(one, threadsPerThreadgroup: one)
        encoder.endEncoding()
        cb.commit()
        return cb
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
                    // A failed buffer may never signal: raise the value from
                    // the CPU so an awake buffer waiting for it cannot hold
                    // up the queue.
                    if event.signaledValue < ticket { event.signaledValue = ticket }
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
