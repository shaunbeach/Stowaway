import Foundation
import Testing
@testable import TinyTitan
@testable import TinyTitanServerCore

/// `--idle-unload-seconds` in multi-model mode: the resident model is released
/// after a quiet spell, never while work is in flight, and the next request
/// reloads it. Before this the flag was accepted here and did nothing.
@Suite("Model router idle unload")
struct ModelRouterIdleTests {
    private typealias Fixture = RoutingFixture

    @Test func theIdleClockRunsOnlyWhileNothingIsInFlight() async throws {
        let log = RoutingEventLog()
        let gate = RoutingGate()
        let router = try Fixture.router(log: log, gates: [Fixture.alpha.id: gate],
                                        idleTimeout: .seconds(300))
        try await router.preload()
        #expect(await router.hasReaper)
        guard case .sleep(let remaining) = await router.reaperStep(),
              remaining > .seconds(290) else {
            Issue.record("a freshly loaded model should have most of the window left"); return
        }

        // A generation in flight stops the clock, however long ago work began.
        let running = Task { try await router.generate(Fixture.request(Fixture.alpha.id)) { _ in } }
        await Fixture.eventually("alpha to start") { await gate.isWaiting }
        await router.backdateActivity(by: .seconds(3_600))
        #expect(await router.reaperStep() == .sleep(.seconds(300)))
        await gate.open()
        _ = try await running.value

        // Finishing restarts the window from now; past it, the model goes.
        #expect(await router.reaperStep() != .stop)
        await router.backdateActivity(by: .seconds(301))
        #expect(await router.reaperStep() == .stop)
    }

    @Test func anIdleModelIsReleasedAndTheNextRequestReloadsIt() async throws {
        let log = RoutingEventLog()
        let router = try Fixture.router(log: log, idleTimeout: .milliseconds(150))
        try await router.preload()
        #expect(await router.residentModelID == Fixture.alpha.id)

        await Fixture.eventually("the idle unload") { await router.residentModelID == nil }
        #expect(await router.hasReaper == false)

        let reply = try await router.generate(Fixture.request(Fixture.alpha.id)) { _ in }
        #expect(reply.content == Fixture.alpha.id)
        #expect(log.loads == ["load alpha_4-Bit", "load alpha_4-Bit"])
        #expect(await router.hasReaper, "the reload must restart the idle clock")
    }

    @Test func withoutATimeoutTheModelStaysLoaded() async throws {
        let log = RoutingEventLog()
        let router = try Fixture.router(log: log)
        try await router.preload()
        #expect(await router.hasReaper == false)
        #expect(await router.reaperStep() == .stop)
        #expect(await router.residentModelID == Fixture.alpha.id)
    }

    @Test func aManualUnloadStopsTheTimerAndALoadRestartsIt() async throws {
        let log = RoutingEventLog()
        let router = try Fixture.router(log: log, idleTimeout: .seconds(300))
        try await router.preload()
        #expect(await router.unload())
        #expect(await router.hasReaper == false)
        _ = try await router.generate(Fixture.request(Fixture.small.id)) { _ in }
        #expect(await router.residentModelID == Fixture.small.id)
        #expect(await router.hasReaper)
    }

    /// A client that gives up on its unload request leaves the model loaded,
    /// so the idle timer the request had stopped must run again.
    @Test func anAbandonedUnloadKeepsTheIdleTimer() async throws {
        let log = RoutingEventLog()
        let gate = RoutingGate()
        let router = try Fixture.router(log: log, gates: [Fixture.alpha.id: gate],
                                        idleTimeout: .seconds(300))
        try await router.preload()
        let running = Task { try await router.generate(Fixture.request(Fixture.alpha.id)) { _ in } }
        await Fixture.eventually("alpha to start") { await gate.isWaiting }
        let unloading = Task { await router.unload() }
        await Fixture.eventually("the unload to queue") { await router.waiterCount == 1 }
        unloading.cancel()
        #expect(await unloading.value == false)
        #expect(await router.residentModelID == Fixture.alpha.id)
        #expect(await router.hasReaper)
        await gate.open()
        _ = try await running.value
    }

    @Test func unloadingClearsTheMemoryLedger() async throws {
        defer { ServerMemoryLedger.clear() }
        let log = RoutingEventLog()
        let router = try Fixture.router(log: log, idleTimeout: .seconds(300))
        try await router.preload()

        var ledger = ServerMemoryLedger()
        ledger.targetBytes = 10_000
        ledger.residentWeightBytes = 2_500_000_000
        ledger.expertCacheBytes = 7_500_000_000
        ServerMemoryLedger.publish(ledger)

        #expect(await router.unload())
        #expect(ServerMemoryLedger.current == ServerMemoryLedger())
        let fields = ServerMemoryLedger.current.metricsFields(footprintMiB: 93.4)
        #expect(fields["other_mib"] as? Double == 93.4)

        // Idle unload clears it too.
        let idleRouter = try Fixture.router(log: log, idleTimeout: .milliseconds(150))
        try await idleRouter.preload()
        ServerMemoryLedger.publish(ledger)
        await Fixture.eventually("the idle unload") { await idleRouter.residentModelID == nil }
        #expect(ServerMemoryLedger.current == ServerMemoryLedger())
    }
}
