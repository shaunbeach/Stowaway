import Foundation
import Metal

/// One model's expert-cache slot buffers, resident through one
/// `MTLResidencySet` attached to the command queue its runners decode on.
///
/// Every decode layer commits a routed command buffer that reads its experts'
/// slot buffers. Named per buffer with `useResource`, the driver makes them
/// resident on every commit: on Qwen4 (2026-12-06, docs/studies/qwen4.md) that was
/// 49 µs of driver time and 114 µs before the GPU ran, per layer, with the
/// GPU idle. With the slots in a residency set the
/// routed buffers launch ~1.5 ms a token sooner: +2-4% decode under HotRod,
/// ~+1% with it off. Residency changes no arithmetic, so output is the same.
///
/// Owned by the `Model` whose streamers allocate the slots, and attached by
/// each `RealForwardRunner` for its lifetime. When the last runner on a
/// queue detaches, the set leaves that queue; when the model goes, the set
/// and the slot buffers it holds go with it. That matters because the server
/// keeps one queue across model switches and unloads: a set attached for the
/// life of the queue kept every unloaded model's slots (~6 GB for Qwen4)
/// alive.
///
/// `TINYTITAN_RESIDENCY_SET=0` turns it off; the encoders then name the slots
/// with `useResource` again.
///
/// unchecked-invariant: `members` and `attachments` are read and written only
/// under `lock`; `set` is a `let`, and MTLResidencySet is thread-safe.
final class ExpertSlotResidencySet: @unchecked Sendable {
    static let enabled = ProcessInfo.processInfo.environment["TINYTITAN_RESIDENCY_SET"] != "0"

    private let lock = NSLock()
    private let set: MTLResidencySet
    private var members = Set<ObjectIdentifier>()
    /// Runners attached, per queue. The queue is held so the set can leave it.
    private var attachments: [ObjectIdentifier: (queue: MTLCommandQueue, runners: Int)] = [:]

    /// Nil when turned off or when the device cannot make a residency set; the
    /// encoders then fall back to `useResource`.
    init?(device: MTLDevice) {
        guard Self.enabled else { return nil }
        let descriptor = MTLResidencySetDescriptor()
        descriptor.label = "expert.slots"
        descriptor.initialCapacity = 4096
        guard let set = try? device.makeResidencySet(descriptor: descriptor) else { return nil }
        self.set = set
    }

    deinit {
        // Runners hold the model that holds this, so every runner has detached
        // by now; this only covers a set dropped while still attached.
        for attachment in attachments.values {
            attachment.queue.removeResidencySet(set)
        }
        set.endResidency()
        set.removeAllAllocations()
        set.commit()
    }

    /// Adds one layer's slot buffers (layers open lazily) and makes them
    /// resident.
    func add(_ buffers: [MTLBuffer]) {
        guard !buffers.isEmpty else { return }
        lock.lock(); defer { lock.unlock() }
        set.addAllocations(buffers)
        set.commit()
        set.requestResidency()
        for buffer in buffers { members.insert(ObjectIdentifier(buffer)) }
    }

    /// Takes buffers out of the set (an elastic slot being retired), so the
    /// set no longer holds them and they can be freed.
    func remove(_ buffers: [MTLBuffer]) {
        guard !buffers.isEmpty else { return }
        lock.lock(); defer { lock.unlock() }
        for buffer in buffers {
            set.removeAllocation(buffer)
            members.remove(ObjectIdentifier(buffer))
        }
        set.commit()
    }

    /// Attaches the set to `queue` for one runner.
    func attach(to queue: MTLCommandQueue) {
        lock.lock(); defer { lock.unlock() }
        let key = ObjectIdentifier(queue)
        if let attachment = attachments[key] {
            attachments[key] = (attachment.queue, attachment.runners + 1)
        } else {
            queue.addResidencySet(set)
            attachments[key] = (queue, 1)
        }
    }

    /// Detaches one runner; the last one on `queue` takes the set off it.
    func detach(from queue: MTLCommandQueue) {
        lock.lock(); defer { lock.unlock() }
        let key = ObjectIdentifier(queue)
        guard let attachment = attachments[key] else { return }
        if attachment.runners > 1 {
            attachments[key] = (attachment.queue, attachment.runners - 1)
        } else {
            queue.removeResidencySet(set)
            attachments[key] = nil
        }
    }

    /// Whether `buffer` is resident through this set on `queue`, so an encoder
    /// for a command buffer of that queue may skip `useResource` for it.
    func covers(_ buffer: MTLBuffer, on queue: MTLCommandQueue) -> Bool {
        lock.lock(); defer { lock.unlock() }
        return attachments[ObjectIdentifier(queue)] != nil
            && members.contains(ObjectIdentifier(buffer))
    }

    /// Test hooks.
    var memberCount: Int { lock.lock(); defer { lock.unlock() }; return members.count }
    func runnerCount(on queue: MTLCommandQueue) -> Int {
        lock.lock(); defer { lock.unlock() }
        return attachments[ObjectIdentifier(queue)]?.runners ?? 0
    }
}
