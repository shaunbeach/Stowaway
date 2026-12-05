import Foundation

/// Completion of one background n-gram gather (`beginPLEGather`).
///
/// unchecked-invariant: `failure` is written once, on the gather queue,
/// before `done` is signalled, and read only after `wait` has taken that
/// signal; the semaphore orders the two.
final class PLEGatherTicket: @unchecked Sendable {
    private let done = DispatchSemaphore(value: 0)
    private var failure: Error?

    func finish(_ error: Error?) {
        failure = error
        done.signal()
    }

    /// Blocks until the gather has finished; rethrows its failure.
    func wait() throws {
        done.wait()
        if let failure { throw failure }
    }
}
