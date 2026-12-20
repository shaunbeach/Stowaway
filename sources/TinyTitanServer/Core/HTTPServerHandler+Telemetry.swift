//
//  HTTPServerHandler+Telemetry.swift
//  TinyTitanServer
//
//  `GET /v1/telemetry`: live readings as server-sent events.
//

import Foundation
import NIOCore
import NIOHTTP1
import TinyTitan

extension ServerHTTPHandler {
    /// Streams `init`, then a `tick` at every reading, until the client leaves
    /// or the server stops. Read-only: it starts no model work and takes no
    /// place in the generation queue.
    ///
    /// This is the one route that lets a web page on another origin read it
    /// (`Access-Control-Allow-Origin: *`), so a dashboard can be served by its
    /// own dev server. It carries speeds, sizes and the model's name, never a
    /// prompt or a reply.
    func handleTelemetry(context: ChannelHandlerContext) {
        let contextBox = SendableContext(context)
        activeTask = childChannels.startTask {
            let head = self.writeStreamHead(
                contextBox.value,
                contentType: "text/event-stream; charset=utf-8",
                initialFrames: Data(),
                extraHeaders: [("x-accel-buffering", "no"),
                               ("access-control-allow-origin", "*")])
            guard (try? await head.get()) != nil, !Task.isCancelled else { return }
            let client = self.telemetry.subscribe {
                // Too far behind: the write it is stuck on never finishes, so
                // only closing the connection ends it.
                contextBox.value.eventLoop.execute { contextBox.value.close(promise: nil) }
            }
            defer { self.telemetry.unsubscribe(client.id) }
            await self.drainOutbox(contextBox.value, outbox: client.outbox,
                                   streamState: StreamState())
        }
    }
}
