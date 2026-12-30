import Dispatch

/// Runs `body` for every index in `0..<iterations` concurrently and returns
/// when all of them have finished.
///
/// The safe replacement for `DispatchQueue.concurrentPerform` on a fixed-width
/// worker pool. `concurrentPerform` blocks the calling thread and counts it as
/// one of its workers; called from `ExpertIOScheduler`'s four worker threads,
/// concurrent fetches can starve the GCD pool. Earlier concurrent dispatch hit exactly
/// that: a full 4,096-token MoE prefill chunk deadlocked mid-layer at 0% CPU
/// (`61f92ba1`). Here the caller only waits on a group while the iterations run
/// as independent members of the global pool, so they always get threads,
/// however many callers are waiting.
///
/// `body` is not escaping for the caller: the group wait below guarantees
/// every iteration has returned before this does, which is what makes the
/// `withoutActuallyEscaping` sound.
func parallelFor(iterations: Int, _ body: @Sendable (Int) -> Void) {
    guard iterations > 0 else { return }
    if iterations == 1 {
        body(0)
        return
    }
    withoutActuallyEscaping(body) { escapable in
        let group = DispatchGroup()
        let queue = DispatchQueue.global(qos: .userInitiated)
        for index in 0..<iterations {
            queue.async(group: group) { escapable(index) }
        }
        group.wait()
    }
}
