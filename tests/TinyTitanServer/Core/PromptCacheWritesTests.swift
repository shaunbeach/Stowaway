import Testing
@testable import TinyTitanServerCore

@Suite struct PromptCacheWritesTests {
    @Test func waitsForARunningSaveAndOneThatStartsAfterIt() async {
        let writes = PromptCacheWrites()
        writes.enter()
        let finished = Task {
            try? await Task.sleep(for: .milliseconds(80))
            writes.leave()
            // The store's own spill, starting just after the save ended.
            try? await Task.sleep(for: .milliseconds(20))
            writes.enter()
            try? await Task.sleep(for: .milliseconds(80))
            writes.leave()
        }
        let start = ContinuousClock.now
        #expect(await writes.waitUntilIdle(settle: .milliseconds(150), timeout: .seconds(5)))
        #expect(ContinuousClock.now - start >= .milliseconds(180))
        await finished.value
        #expect(writes.count == 0)
    }

    @Test func givesUpAfterTheTimeout() async {
        let writes = PromptCacheWrites()
        writes.enter()
        #expect(await writes.waitUntilIdle(settle: .zero, timeout: .milliseconds(60)) == false)
        writes.leave()
    }
}
