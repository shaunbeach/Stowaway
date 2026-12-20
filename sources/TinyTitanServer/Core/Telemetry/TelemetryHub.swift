import Foundation
import Synchronization

/// Where `GET /v1/telemetry` gets its readings: the running engine
/// (`LiveTelemetrySource`) or a simulation (`MockTelemetrySource`).
protocol TelemetrySource: Sendable {
    /// Moves when another model is loaded, so connected clients get a new `init`.
    var modelGeneration: Int { get }
    func makeInit() -> TelemetryInit
    /// A sampler whose counts start now.
    func makeSampler(now: ContinuousClock.Instant) -> any TelemetrySampler
}

/// Takes the readings for one run of the hub's loop, and keeps what the next
/// one is compared with. Only that loop touches it.
protocol TelemetrySampler {
    /// Cheap: asked several times a second while the server is idle.
    mutating func state(now: ContinuousClock.Instant) -> TelemetryState
    mutating func tick(now: ContinuousClock.Instant) -> TelemetryTick
}

/// Sends telemetry to every connected client.
///
/// The sampling loop exists only while a client is connected: the first one
/// starts it and the last one to leave cancels it. With nobody connected there
/// is no timer, no system call and no JSON. Each reading is taken and encoded
/// once, on a background task, however many clients receive it.
final class TelemetryHub: Sendable {
    struct Timing: Sendable {
        /// Between ticks while reading or writing, and how often an idle
        /// server is checked for a change of state.
        var active: Duration = .milliseconds(400)
        /// Between ticks while idle.
        var idle: Duration = .seconds(2)
        /// Between `: keep-alive` comments while idle.
        var keepAlive: Duration = .seconds(15)
    }

    struct Subscription: Sendable {
        let id: UUID
        let outbox: SSEOutbox
    }

    private struct Subscriber {
        let outbox: SSEOutbox
        var generation: Int
        /// Closes the connection of a client too slow to keep.
        let onOverflow: @Sendable () -> Void
    }

    private struct State {
        var subscribers: [UUID: Subscriber] = [:]
        var loop: Task<Void, Never>?
    }

    /// Frames a client may fall behind by before it is disconnected (about 25
    /// seconds of ticks). Skipping frames instead would lose the counts in them.
    static let maximumPendingFrames = 64

    private let source: any TelemetrySource
    private let timing: Timing
    private let state = Mutex(State())

    init(source: any TelemetrySource, timing: Timing = Timing()) {
        self.source = source
        self.timing = timing
    }

    var connectedClients: Int { state.withLock { $0.subscribers.count } }

    /// Adds a client. Its outbox already holds the `init` event.
    func subscribe(onOverflow: @escaping @Sendable () -> Void) -> Subscription {
        let outbox = SSEOutbox(capacity: Self.maximumPendingFrames)
        // Read before the contents: a model loaded in between leaves the older
        // number here, and the loop then sends this client the newer init.
        let generation = source.modelGeneration
        if let frame = TelemetryFrame.encode("init", source.makeInit()) {
            _ = outbox.enqueue(frame)
        }
        let id = UUID()
        state.withLock { state in
            state.subscribers[id] = Subscriber(outbox: outbox, generation: generation,
                                               onOverflow: onOverflow)
            if state.loop == nil {
                state.loop = Task(priority: .utility) { await self.run() }
            }
        }
        return Subscription(id: id, outbox: outbox)
    }

    func unsubscribe(_ id: UUID) {
        _ = remove(id)
    }

    private func remove(_ id: UUID) -> Subscriber? {
        state.withLock { state in
            guard let removed = state.subscribers.removeValue(forKey: id) else { return nil }
            if state.subscribers.isEmpty {
                state.loop?.cancel()
                state.loop = nil
            }
            return removed
        }
    }

    private func run() async {
        var sampler = source.makeSampler(now: .now)
        var lastState: TelemetryState?
        var lastTick = ContinuousClock.now
        var quietSince = lastTick
        while true {
            // A cancelled sleep throws: the last client has gone.
            guard (try? await Task.sleep(for: timing.active)) != nil, !Task.isCancelled else { return }
            let now = ContinuousClock.now
            resendInit()
            let current = sampler.state(now: now)
            if current != .idle {
                quietSince = now
            } else if quietSince.duration(to: now) >= timing.keepAlive {
                quietSince = now
                broadcast(TelemetryFrame.keepAlive)
            }
            // A change of state is sent at once; only an unchanged idle waits.
            guard current != .idle || lastState != .idle
                    || lastTick.duration(to: now) >= timing.idle else { continue }
            lastState = current
            lastTick = now
            if let frame = TelemetryFrame.encode("tick", sampler.tick(now: now)) {
                broadcast(frame)
            }
        }
    }

    /// Sends `init` again to clients that were told about another model.
    private func resendInit() {
        let generation = source.modelGeneration
        let stale = state.withLock { state in
            let stale = state.subscribers.filter { $0.value.generation != generation }
            for id in stale.keys { state.subscribers[id]?.generation = generation }
            return stale
        }
        guard !stale.isEmpty, let frame = TelemetryFrame.encode("init", source.makeInit()) else { return }
        for (id, subscriber) in stale { send(frame, to: subscriber, id: id) }
    }

    private func broadcast(_ frame: Data) {
        for (id, subscriber) in state.withLock({ $0.subscribers }) {
            send(frame, to: subscriber, id: id)
        }
    }

    private func send(_ frame: Data, to subscriber: Subscriber, id: UUID) {
        if subscriber.outbox.enqueue(frame) { return }
        guard remove(id) != nil else { return }
        subscriber.outbox.enqueueTerminal([], closeWhenDrained: true)
        subscriber.onOverflow()
    }
}
