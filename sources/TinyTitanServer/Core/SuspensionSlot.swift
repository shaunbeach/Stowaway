import Foundation

/// One caller's suspension point: what a `withCheckedContinuation` closure may
/// touch instead of its actor's own waiter list.
///
/// The closure does not reliably run on the calling actor's executor, so an
/// actor that appended the continuation to its own array from inside it mutated
/// actor state off the actor. Upstream TinyTitan found this (AUD-143, ported
/// here): their stand-alone probe of that shape, built with `swiftc -O` and this
/// project's Swift 6.4, ran clean 0 of 6 times here (two `SIGSEGV`, one trap,
/// three hangs), against no crashes with the list behind a lock. The server's
/// request queue, its slot queue, the model router, the managed backend's
/// unload waiters and the memory backend's gate all had that shape.
///
/// So the caller registers this slot in its actor's queue in the same
/// synchronous step as the check that decided it must wait, then suspends; the
/// closure only hands the continuation to the slot. A wake that lands before the
/// hand-over is recorded and resumes it at once, which also closes the
/// lost-wakeup window the check-then-append order had.
///
/// unchecked-invariant: `continuation` and `reason` are read and written only
/// under `lock`, and only the first `signal(_:)` records a reason, so exactly
/// one path resumes the continuation, exactly once.
final class SuspensionSlot: @unchecked Sendable {
    enum Reason: Sendable {
        /// The caller's condition is met; it may proceed.
        case wake
        /// The caller was cancelled and taken out of the queue.
        case cancel
    }

    private let lock = NSLock()
    private var continuation: CheckedContinuation<Void, Never>?
    private var reason: Reason?

    /// Suspends until `signal` is called, or returns at once if it already was.
    func wait() async {
        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            let resumeNow: Bool = lock.withLock {
                if reason != nil { return true }
                self.continuation = continuation
                return false
            }
            if resumeNow { continuation.resume() }
        }
    }

    /// Records why the caller is released and resumes it if it is suspended.
    /// The first reason wins, so a wake racing a cancellation resumes once.
    @discardableResult
    func signal(_ reason: Reason) -> Bool {
        let claimed: (CheckedContinuation<Void, Never>?, Bool) = lock.withLock {
            guard self.reason == nil else { return (nil, false) }
            self.reason = reason
            let pending = continuation
            continuation = nil
            return (pending, true)
        }
        claimed.0?.resume()
        return claimed.1
    }

    /// The recorded reason, nil while the caller should still wait.
    var received: Reason? { lock.withLock { reason } }
}
