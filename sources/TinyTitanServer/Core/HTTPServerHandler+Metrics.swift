//
//  HTTPServerHandler+Metrics.swift
//  TinyTitanServer
//
//  Per-request timings and the `GET /metrics` endpoint.
//

import Foundation
import NIOCore
import NIOHTTP1
import TinyTitan

extension ServerHTTPHandler {
    /// The path each API surface is counted under in `/metrics`.
    static func metricsEndpoint(_ surface: APISurface) -> String {
        switch surface {
        case .chat: "/v1/chat/completions"
        case .responses: "/v1/responses"
        case .anthropic: "/v1/messages"
        }
    }

    /// Close a finished request's books: its timings from arrival to now,
    /// recorded in `/metrics` and logged on the `completed` line. Returns the
    /// timings so the chat surface can also put them in its response.
    @discardableResult
    func settleRequest(id: String,
                       surface: APISurface,
                       streaming: Bool,
                       arrivedAt: ContinuousClock.Instant,
                       admittedAt: ContinuousClock.Instant,
                       workspace: String? = nil,
                       client: String? = nil,
                       completion: ServerCompletion) -> RequestTimings {
        let completedAt = ContinuousClock.now
        let timings = RequestTimings(arrivedAt: arrivedAt, admittedAt: admittedAt,
                                     completedAt: completedAt,
                                     generation: completion.timings)
        ServerLog.completed(id: id, duration: arrivedAt.duration(to: completedAt),
                            completion: completion, timings: timings)
        metrics.recordCompleted(id: id, endpoint: Self.metricsEndpoint(surface),
                                model: responseModelID, streaming: streaming,
                                arrivedAt: arrivedAt,
                                workspace: workspace, client: client,
                                completion: completion, timings: timings)
        return timings
    }

    /// Runs one request's generation with its progress listed under
    /// `in_flight` in `/metrics` until it returns or throws. The session finds
    /// the progress object through `GenerationProgress.current`.
    func trackingProgress<T>(id: String,
                             _ generation: () async throws -> T) async throws -> T {
        let progress = metrics.inFlight.begin(id: id, model: responseModelID)
        if metrics.recorder != nil { progress.notePowerSource(HostPower.source()) }
        defer { metrics.inFlight.end(progress) }
        return try await GenerationProgress.$current.withValue(progress) {
            try await generation()
        }
    }

    /// `GET /metrics`: lifetime totals, the coordinator's live queue, memory,
    /// and the last `ServerMetrics.recentLimit` requests with their timings.
    func handleMetrics(context: ChannelHandlerContext) {
        let contextBox = SendableContext(context)
        let served = router?.servedModels.map(\.id) ?? [modelID, modelID + "-fast"]
        activeTask = childChannels.startTask {
            let running = await self.coordinator.runningCount
            let queued = await self.coordinator.queuedCount
            let object = self.metrics.snapshot(
                modelID: self.modelID, servedModels: served, imageInput: self.imageInput,
                running: running, queued: queued)
            self.writeJSON(contextBox.value, status: .ok, object: object)
        }
    }
}
