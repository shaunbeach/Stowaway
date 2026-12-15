import Testing
import Foundation
import Metal
@testable import TinyTitan

/// Whether Metal itself makes a residency set here; the virtual GPU of GitHub's
/// runners does not, and the engine then runs without one. Asked of Metal and
/// not of `ExpertSlotResidencySet`, so a fault in ours still fails the suite.
private let residencySetsAvailable: Bool = {
    guard let device = MTLCreateSystemDefaultDevice() else { return false }
    return (try? device.makeResidencySet(descriptor: MTLResidencySetDescriptor())) != nil
}()

/// The slot residency set belongs to one model: runners attach and detach it,
/// the last detach takes it off the queue, and dropping it frees the slots.
@Suite("Expert slot residency set",
       .enabled(if: residencySetsAvailable, "Requires a GPU that makes residency sets"))
struct ExpertSlotResidencySetTests {
    /// unchecked-invariant: written once by a Metal deallocator, read after.
    final class Flag: @unchecked Sendable { var freed = false }

    /// A page-aligned no-copy buffer whose deallocator records that it ran.
    private static func slotBuffer(_ device: MTLDevice, flag: Flag) throws -> MTLBuffer {
        let length = 16_384
        var raw: UnsafeMutableRawPointer?
        #expect(posix_memalign(&raw, 16_384, length) == 0)
        let pointer = try #require(raw)
        nonisolated(unsafe) let captured = pointer
        return try #require(device.makeBuffer(
            bytesNoCopy: pointer, length: length, options: .storageModeShared,
            deallocator: { _, _ in free(captured); flag.freed = true }))
    }

    @Test func coversOnlyMembersOnAnAttachedQueue() throws {
        let context = try MetalContext()
        let set = try #require(ExpertSlotResidencySet(device: context.device))
        let other = try #require(context.device.makeCommandQueue())
        let member = try Self.slotBuffer(context.device, flag: Flag())
        let stranger = try Self.slotBuffer(context.device, flag: Flag())
        set.add([member])
        #expect(set.memberCount == 1)
        #expect(!set.covers(member, on: context.queue))   // not attached yet
        set.attach(to: context.queue)
        #expect(set.covers(member, on: context.queue))
        #expect(!set.covers(stranger, on: context.queue))
        #expect(!set.covers(member, on: other))
        set.detach(from: context.queue)
        #expect(!set.covers(member, on: context.queue))
    }

    @Test func lastRunnerTakesTheSetOffTheQueue() throws {
        let context = try MetalContext()
        let set = try #require(ExpertSlotResidencySet(device: context.device))
        let buffer = try Self.slotBuffer(context.device, flag: Flag())
        set.add([buffer])
        set.attach(to: context.queue)
        set.attach(to: context.queue)
        #expect(set.runnerCount(on: context.queue) == 2)
        set.detach(from: context.queue)
        #expect(set.covers(buffer, on: context.queue))    // one runner still attached
        set.detach(from: context.queue)
        #expect(set.runnerCount(on: context.queue) == 0)
        #expect(!set.covers(buffer, on: context.queue))
        set.detach(from: context.queue)                   // extra detach is harmless
        #expect(set.runnerCount(on: context.queue) == 0)
    }

    /// The bug the per-model set fixes: the server keeps one queue across
    /// model switches, so the slots must be freed once the model's set is
    /// detached and dropped, while the queue lives on.
    @Test func droppingTheSetFreesTheSlotsWhileTheQueueLives() throws {
        let context = try MetalContext()
        let flag = Flag()
        var set: ExpertSlotResidencySet? = try #require(ExpertSlotResidencySet(device: context.device))
        do {
            let buffer = try Self.slotBuffer(context.device, flag: flag)
            set?.add([buffer])
        }
        set?.attach(to: context.queue)
        #expect(!flag.freed)                              // the set keeps it alive
        set?.detach(from: context.queue)
        set = nil
        for _ in 0..<100 where !flag.freed { usleep(10_000) }
        #expect(flag.freed)
    }

    /// A set dropped while still attached takes itself off the queue.
    @Test func droppingAnAttachedSetStillFreesTheSlots() throws {
        let context = try MetalContext()
        let flag = Flag()
        var set: ExpertSlotResidencySet? = try #require(ExpertSlotResidencySet(device: context.device))
        do {
            let buffer = try Self.slotBuffer(context.device, flag: flag)
            set?.add([buffer])
        }
        set?.attach(to: context.queue)
        set = nil
        for _ in 0..<100 where !flag.freed { usleep(10_000) }
        #expect(flag.freed)
    }
}
