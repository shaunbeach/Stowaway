import Foundation
import Testing

@testable import TinyTitanServerCore

/// The slot a queued caller suspends on (upstream AUD-143, ported).
@Suite struct SuspensionSlotTests {
    /// A wake that lands before the caller suspends is not lost.
    @Test func aWakeBeforeTheWaitIsKept() async {
        let slot = SuspensionSlot()
        #expect(slot.signal(.wake))
        await slot.wait()
        #expect(slot.received == .wake)
    }

    /// The first reason wins; a second signal neither changes it nor resumes again.
    @Test func theFirstReasonWins() async {
        let slot = SuspensionSlot()
        let waiter = Task { await slot.wait() }
        #expect(slot.signal(.cancel))
        #expect(!slot.signal(.wake))
        await waiter.value
        #expect(slot.received == .cancel)
    }

    /// Many waiters woken from many threads each resume exactly once.
    @Test func everyWaiterResumesOnce() async {
        let slots = (0..<200).map { _ in SuspensionSlot() }
        await withTaskGroup(of: Void.self) { group in
            for slot in slots { group.addTask { await slot.wait() } }
            for slot in slots { group.addTask { slot.signal(.wake) } }
        }
        #expect(slots.allSatisfy { $0.received == .wake })
    }

    /// The request queue under contention: every admitted run finishes, none
    /// overlaps another at width 1, and the queue drains.
    @Test func theCoordinatorQueueDrainsUnderContention() async throws {
        let coordinator = ServerCoordinator(queueLimit: 64, width: 1)
        let running = Counter()
        let results = await withTaskGroup(of: Bool.self) { group -> [Bool] in
            for _ in 0..<48 {
                group.addTask {
                    (try? await coordinator.run {
                        let now = running.enter()
                        try? await Task.sleep(for: .microseconds(200))
                        running.leave()
                        return now
                    }) == 1
                }
            }
            var all: [Bool] = []
            for await result in group { all.append(result) }
            return all
        }
        #expect(results.count == 48)
        #expect(results.allSatisfy { $0 })
        #expect(await coordinator.queuedCount == 0)
        #expect(await coordinator.runningCount == 0)
    }
}

private final class Counter: @unchecked Sendable {
    // unchecked-invariant: `value` is only touched under `lock`.
    private let lock = NSLock()
    private var value = 0
    func enter() -> Int { lock.withLock { value += 1; return value } }
    func leave() { lock.withLock { value -= 1 } }
}
