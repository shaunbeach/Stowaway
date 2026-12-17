import Foundation
import NIOCore
import NIOEmbedded
import Synchronization
import Testing
@testable import TinyTitan
@testable import TinyTitanServerCore

/// What the SSE drainer does when a write fails. It runs on the cooperative
/// pool, while the request count and the channel pipeline belong to the event
/// loop, so the cancel and the close must both happen there.
@Suite struct OutboxDrainFailureTests {
    private struct IdleBackend: ServerInferenceBackend {
        func generate(
            _ request: ValidatedChatRequest,
            onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
        ) async throws -> ServerCompletion {
            throw CancellationError()
        }
    }

    private struct BrokenSocket: Error {}

    private struct Close: Equatable {
        let onEventLoop: Bool
        let generationCancelled: Bool
    }

    /// Fails every write, as a socket does once the client is gone, and notes
    /// for each close where it arrived and whether the generation had been
    /// cancelled by then (the close itself cancels it, in `channelInactive`).
    ///
    /// unchecked-invariant: one immutable task and a `Mutex`.
    private final class FailingWrites: ChannelOutboundHandler, @unchecked Sendable {
        typealias OutboundIn = Any
        let generation: Task<Void, Never>
        let closes = Mutex<[Close]>([])

        init(generation: Task<Void, Never>) { self.generation = generation }

        func write(context: ChannelHandlerContext, data: NIOAny, promise: EventLoopPromise<Void>?) {
            promise?.fail(BrokenSocket())
        }

        func close(context: ChannelHandlerContext, mode: CloseMode, promise: EventLoopPromise<Void>?) {
            let seen = Close(onEventLoop: context.eventLoop.inEventLoop,
                             generationCancelled: generation.isCancelled)
            closes.withLock { $0.append(seen) }
            context.close(mode: mode, promise: promise)
        }
    }

    /// With one request in flight the failed stream's generation is
    /// cancelled. With a pipelined request behind it, `activeTask` is already
    /// that request's and must be left to the close.
    @Test(.timeLimit(.minutes(1)), arguments: [(1, true), (2, false)])
    func aFailedWriteCancelsAndClosesOnTheEventLoop(inFlight: Int, cancels: Bool) async throws {
        let channel = NIOAsyncTestingChannel()
        let loop = channel.testingEventLoop
        let generation = Task<Void, Never> { try? await Task.sleep(for: .seconds(600)) }
        defer { generation.cancel() }
        let failing = FailingWrites(generation: generation)
        let handler = ServerHTTPHandler(
            modelID: "test", backend: IdleBackend(),
            coordinator: ServerCoordinator(queueLimit: 1),
            heartbeatInterval: .seconds(5), reasoningProfile: .default,
            router: nil, childChannels: ChildChannelRegistry(maximumChannels: 4),
            responseStore: ResponseStore())
        let box = try await loop.executeInContext {
            try channel.pipeline.syncOperations.addHandlers([failing, handler])
            handler.inFlightRequests = inFlight
            handler.activeTask = generation
            return SendableContext(try channel.pipeline.syncOperations.context(handler: handler))
        }

        let outbox = SSEOutbox(capacity: 4)
        #expect(outbox.enqueue(Data("data: x\n\n".utf8)))
        let drained = Mutex(false)
        let drainer = Task {
            await handler.drainOutbox(box.value, outbox: outbox, streamState: StreamState())
            drained.withLock { $0 = true }
        }
        while !drained.withLock({ $0 }) {
            await loop.run()
            await Task.yield()
        }
        await drainer.value
        // What the drainer left queued on the loop.
        await loop.run()

        #expect(failing.closes.withLock { $0 }
                == [Close(onEventLoop: true, generationCancelled: cancels)])
    }
}
