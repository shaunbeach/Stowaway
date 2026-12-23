import Foundation
import NIOCore
import Synchronization
import Testing

@testable import TinyTitan
@testable import TinyTitanServerCore

/// Counts every call the hub makes, and reports whatever state it is told to.
private final class CountingSource: TelemetrySource {
    struct Calls: Equatable {
        var inits = 0
        var samplers = 0
        var states = 0
        var ticks = 0
    }

    let calls = Mutex(Calls())
    let current = Mutex(TelemetryState.idle)
    let generation = Mutex(1)

    var modelGeneration: Int { generation.withLock { $0 } }

    func makeInit() -> TelemetryInit {
        calls.withLock { $0.inits += 1 }
        var value = MockTelemetrySource().makeInit()
        value.model.name = "model-\(modelGeneration)"
        return value
    }

    func makeSampler(now: ContinuousClock.Instant) -> any TelemetrySampler {
        calls.withLock { $0.samplers += 1 }
        return Sampler(source: self)
    }

    struct Sampler: TelemetrySampler {
        let source: CountingSource
        func state(now: ContinuousClock.Instant) -> TelemetryState {
            source.calls.withLock { $0.states += 1 }
            return source.current.withLock { $0 }
        }
        func tick(now: ContinuousClock.Instant) -> TelemetryTick {
            let count = source.calls.withLock { $0.ticks += 1; return $0.ticks }
            return TelemetryTick(tsMs: Int64(count), state: source.current.withLock { $0 })
        }
    }
}

private func text(_ frame: Data?) -> String { String(decoding: frame ?? Data(), as: UTF8.self) }

@Suite("Telemetry hub", .serialized)
struct TelemetryHubTests {
    private static let quick = TelemetryHub.Timing(
        active: .milliseconds(5), idle: .seconds(60), keepAlive: .seconds(60))

    @Test func nothingIsSampledWithoutAClient() async throws {
        let source = CountingSource()
        let hub = TelemetryHub(source: source, timing: Self.quick)
        try await Task.sleep(for: .milliseconds(60))
        #expect(source.calls.withLock { $0 } == .init())

        source.current.withLock { $0 = .decoding }
        let client = hub.subscribe {}
        #expect(hub.connectedClients == 1)
        #expect(text(await client.outbox.next()).hasPrefix("event: init\ndata: {"))
        #expect(text(await client.outbox.next()).hasPrefix("event: tick\ndata: {"))

        hub.unsubscribe(client.id)
        #expect(hub.connectedClients == 0)
        // One reading may have been under way; after it nothing moves.
        try await Task.sleep(for: .milliseconds(40))
        let settled = source.calls.withLock { $0 }
        try await Task.sleep(for: .milliseconds(80))
        #expect(source.calls.withLock { $0 } == settled)
    }

    /// Clients share one loop, and each reading is taken once for all of them.
    @Test func clientsShareTheReadings() async throws {
        let source = CountingSource()
        source.current.withLock { $0 = .prefill }
        let hub = TelemetryHub(source: source, timing: Self.quick)
        let first = hub.subscribe {}
        let second = hub.subscribe {}
        _ = await first.outbox.next()
        _ = await second.outbox.next()
        #expect(await first.outbox.next() == second.outbox.next())
        #expect(source.calls.withLock { $0.samplers } == 1)
        hub.unsubscribe(first.id)
        #expect(text(await second.outbox.next()).hasPrefix("event: tick"))
        hub.unsubscribe(second.id)
    }

    /// The next frame that is not a keep-alive.
    private func nextEvent(_ client: TelemetryHub.Subscription) async -> String {
        var frame = text(await client.outbox.next())
        while frame.hasPrefix(":") { frame = text(await client.outbox.next()) }
        return frame
    }

    /// Idle: one tick, then nothing but keep-alives until the state changes,
    /// which is sent without waiting for the idle interval. On a slow machine
    /// the first keep-alive can fall due before that tick, so it may come first.
    @Test func idleSendsKeepAlivesAndAChangeAtOnce() async throws {
        let source = CountingSource()
        let hub = TelemetryHub(source: source, timing: .init(
            active: .milliseconds(5), idle: .seconds(60), keepAlive: .milliseconds(30)))
        let client = hub.subscribe {}
        _ = await client.outbox.next()
        #expect(await nextEvent(client).contains(#""state":"idle""#))
        #expect(text(await client.outbox.next()) == ": keep-alive\n\n")
        #expect(text(await client.outbox.next()) == ": keep-alive\n\n")
        source.current.withLock { $0 = .prefill }
        #expect(await nextEvent(client).contains(#""state":"prefill""#))
        hub.unsubscribe(client.id)
    }

    @Test func anotherModelSendsInitAgain() async throws {
        let source = CountingSource()
        let hub = TelemetryHub(source: source, timing: Self.quick)
        let client = hub.subscribe {}
        #expect(text(await client.outbox.next()).contains("model-1"))
        _ = await client.outbox.next()
        source.generation.withLock { $0 = 2 }
        let again = text(await client.outbox.next())
        #expect(again.hasPrefix("event: init"))
        #expect(again.contains("model-2"))
        hub.unsubscribe(client.id)
    }

    /// A client that reads nothing is let go, and with it the loop.
    @Test func aClientTooFarBehindIsDisconnected() async throws {
        let source = CountingSource()
        source.current.withLock { $0 = .decoding }
        let hub = TelemetryHub(source: source, timing: .init(
            active: .milliseconds(1), idle: .seconds(60), keepAlive: .seconds(60)))
        let (dropped, signal) = AsyncStream<Void>.makeStream()
        let client = hub.subscribe { signal.finish() }
        for await _ in dropped {}
        #expect(hub.connectedClients == 0)
        var frames = 0
        while await client.outbox.next() != nil { frames += 1 }
        #expect(frames == TelemetryHub.maximumPendingFrames)
    }
}

@Suite("Telemetry over HTTP", .serialized)
struct TelemetryHTTPTests {
    private struct Event {
        let name: String
        let data: Data
    }

    /// Reads events until `count` have come.
    private func read(_ count: Int, from bytes: URLSession.AsyncBytes) async throws -> [Event] {
        var events: [Event] = []
        var name = ""
        for try await line in bytes.lines {
            if line.hasPrefix("event: ") { name = String(line.dropFirst(7)) }
            if line.hasPrefix("data: ") {
                events.append(Event(name: name, data: Data(line.dropFirst(6).utf8)))
                if events.count == count { break }
            }
        }
        return events
    }

    private func waitForClients(_ count: Int, _ server: TinyTitanHTTPServer) async throws -> Bool {
        for _ in 0..<200 {
            if server.telemetry.connectedClients == count { return true }
            try await Task.sleep(for: .milliseconds(10))
        }
        return false
    }

    @Test func streamsInitThenTicksAndNoticesTheClientLeave() async throws {
        let server = TinyTitanHTTPServer(
            modelID: MockTelemetrySource.modelID, queueLimit: 1, backend: MockTelemetryBackend(),
            telemetry: TelemetryHub(source: MockTelemetrySource(),
                                    timing: .init(active: .milliseconds(10), idle: .milliseconds(10))))
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        let session = URLSession(configuration: .ephemeral)
        let (bytes, response) = try await session.bytes(
            from: URL(string: "http://127.0.0.1:\(port)/v1/telemetry")!)
        let http = try #require(response as? HTTPURLResponse)
        #expect(http.statusCode == 200)
        #expect(http.value(forHTTPHeaderField: "Content-Type") == "text/event-stream; charset=utf-8")
        #expect(http.value(forHTTPHeaderField: "Cache-Control") == "no-cache")
        #expect(http.value(forHTTPHeaderField: "X-Accel-Buffering") == "no")
        #expect(http.value(forHTTPHeaderField: "Access-Control-Allow-Origin") == "*")

        let events = try await read(4, from: bytes)
        #expect(events.map(\.name) == ["init", "tick", "tick", "tick"])
        let opening = try JSONDecoder().decode(TelemetryInit.self, from: events[0].data)
        #expect(opening == MockTelemetrySource().makeInit())
        for event in events.dropFirst() {
            let tick = try JSONDecoder().decode(TelemetryTick.self, from: event.data)
            #expect(tick.layers.activeSlots.count == opening.model.numLayers)
            #expect(tick.layers.exactHits.count == opening.model.numLayers)
            #expect(tick.layers.misses.count == opening.model.numLayers)
            #expect(tick.layers.misses.count == opening.model.numLayers)
            #expect(tick.layers.hotrodStandins.count == opening.model.numLayers)
        }
        #expect(server.telemetry.connectedClients == 1)
        session.invalidateAndCancel()
        #expect(try await waitForClients(0, server))
        try await server.shutdown()
    }

    /// A server stopping must not wait for its telemetry clients to leave.
    @Test func shutdownEndsAnOpenStream() async throws {
        let server = TinyTitanHTTPServer.mockTelemetry()
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        let session = URLSession(configuration: .ephemeral)
        let (bytes, _) = try await session.bytes(
            from: URL(string: "http://127.0.0.1:\(port)/v1/telemetry")!)
        _ = try await read(1, from: bytes)
        #expect(server.telemetry.connectedClients == 1)
        try await server.shutdown()
        #expect(server.telemetry.connectedClients == 0)
        session.invalidateAndCancel()
    }

    @Test func onlyGETIsAnswered() async throws {
        let server = TinyTitanHTTPServer.mockTelemetry()
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        var request = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/v1/telemetry")!)
        request.httpMethod = "POST"
        let (_, response) = try await URLSession.shared.data(for: request)
        #expect((response as? HTTPURLResponse)?.statusCode == 405)
        try await server.shutdown()
    }
}
