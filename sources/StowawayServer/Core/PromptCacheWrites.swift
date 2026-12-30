import Synchronization

/// Counts prompt-cache saves in progress, so the process can wait for them
/// before it exits. A reply's snapshot is saved by a detached task after the
/// reply is delivered, and a released store spills what is still in RAM from
/// its `deinit`; a server stopped just after a long reply used to exit in the
/// middle of either, leaving a partial `.tmp-` directory and losing the
/// conversation.
public final class PromptCacheWrites: Sendable {
    public static let shared = PromptCacheWrites()

    private let active = Mutex(0)

    public init() {}

    public var count: Int { active.withLock { $0 } }

    func enter() { active.withLock { $0 += 1 } }
    func leave() { active.withLock { $0 -= 1 } }

    /// Returns once no save has been running for `settle`: the task that ends a
    /// save may drop the store's last reference, whose spill starts just after.
    /// False when `timeout` passed first.
    @discardableResult
    public func waitUntilIdle(settle: Duration = .milliseconds(150),
                              timeout: Duration = .seconds(30)) async -> Bool {
        let deadline = ContinuousClock.now + timeout
        var idleSince: ContinuousClock.Instant?
        while ContinuousClock.now < deadline {
            if count == 0 {
                let since = idleSince ?? .now
                idleSince = since
                if ContinuousClock.now - since >= settle { return true }
            } else {
                idleSince = nil
            }
            try? await Task.sleep(for: .milliseconds(10))
        }
        return false
    }
}
