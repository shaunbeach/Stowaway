import Foundation
import Metal

/// Experiment, `TINYTITAN_RESIDENCY_SET=1`: every expert-cache slot buffer
/// joins one `MTLResidencySet` attached to the command queue, and the routed
/// MoE encoders skip `useResource` for buffers in it.
///
/// The decode path commits one routed command buffer per layer, each naming
/// its eight experts' slot buffers with `useResource` (twice: phase 1 and 2),
/// and the driver makes those resident per buffer. Measured with
/// `TINYTITAN_ROUTER_GAP`: 49 µs a buffer of driver scheduling and 114 µs from
/// scheduled to running, with the GPU idle. A residency set makes the slots
/// resident once. Output is unaffected: residency changes no arithmetic.
///
/// unchecked-invariant: `set`, `queues`, `pendingQueues` and `members` are touched only under
/// `lock`; the residency set itself is thread-safe per Metal's documentation.
final class ExpertResidency: @unchecked Sendable {
    static let enabled = ProcessInfo.processInfo.environment["TINYTITAN_RESIDENCY_SET"] == "1"
    static let shared = ExpertResidency()

    private let lock = NSLock()
    private var set: MTLResidencySet?
    private var queues: [ObjectIdentifier] = []
    /// Queues asked to attach before the first slot buffer made the set.
    private var pendingQueues: [MTLCommandQueue] = []
    private var members = Set<ObjectIdentifier>()

    /// Adds slot buffers and makes them resident (no-op unless enabled).
    func add(_ buffers: [MTLBuffer], device: MTLDevice) {
        guard Self.enabled, !buffers.isEmpty else { return }
        lock.lock(); defer { lock.unlock() }
        if set == nil {
            let descriptor = MTLResidencySetDescriptor()
            descriptor.label = "expert.slots"
            descriptor.initialCapacity = 4096
            set = try? device.makeResidencySet(descriptor: descriptor)
        }
        guard let set else { return }
        for queue in pendingQueues { queue.addResidencySet(set) }
        queues += pendingQueues.map(ObjectIdentifier.init)
        pendingQueues.removeAll()
        set.addAllocations(buffers)
        set.commit()
        set.requestResidency()
        for buffer in buffers { members.insert(ObjectIdentifier(buffer)) }
    }

    /// Attaches the set to `queue` once, so its command buffers see it.
    func attach(to queue: MTLCommandQueue) {
        guard Self.enabled else { return }
        lock.lock(); defer { lock.unlock() }
        guard !queues.contains(ObjectIdentifier(queue)) else { return }
        guard let set else {
            if !pendingQueues.contains(where: { $0 === queue }) { pendingQueues.append(queue) }
            return
        }
        queue.addResidencySet(set)
        queues.append(ObjectIdentifier(queue))
    }

    /// Whether `buffer` is resident through the attached set, so an encoder
    /// may skip `useResource` for it.
    func covers(_ buffer: MTLBuffer) -> Bool {
        guard Self.enabled else { return false }
        lock.lock(); defer { lock.unlock() }
        return !queues.isEmpty && members.contains(ObjectIdentifier(buffer))
    }
}
