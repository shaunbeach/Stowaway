import Foundation
import Synchronization
import Testing
@testable import TinyTitan

@Suite struct ParallelForTests {
    @Test func runsEveryIndexExactlyOnce() {
        for iterations in [0, 1, 2, 7, 64] {
            let counts = Mutex<[Int]>(Array(repeating: 0, count: iterations))
            parallelFor(iterations: iterations) { index in
                counts.withLock { $0[index] += 1 }
            }
            #expect(counts.withLock { $0 } == Array(repeating: 1, count: iterations))
        }
    }

    /// The shape that deadlocked upstream: a fixed pool of four threads, each
    /// fanning out reads at once. Every caller must finish well inside the
    /// timeout; with a blocking fan-out the pool can starve instead.
    @Test func fixedWorkerPoolCallersAllFinish() {
        let workers = 4
        let iterations = 32
        let finished = DispatchSemaphore(value: 0)
        let total = Mutex(0)
        for _ in 0..<workers {
            let thread = Thread {
                parallelFor(iterations: iterations) { _ in
                    usleep(2_000)
                    total.withLock { $0 += 1 }
                }
                finished.signal()
            }
            thread.start()
        }
        var completed = 0
        for _ in 0..<workers where finished.wait(timeout: .now() + 30) == .success {
            completed += 1
        }
        #expect(completed == workers)
        #expect(total.withLock { $0 } == workers * iterations)
    }
}
