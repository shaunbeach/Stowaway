//
//  HTTPServerHandler+Dashboard.swift
//  TinyTitanServer
//
//  The built web dashboard, served at `/` when there is one.
//

import Foundation
import NIOCore
import NIOHTTP1
import StowawayPage
import TinyTitan

extension ServerHTTPHandler {
    /// Whether a path no API route took may name a dashboard file. `/v1/` never
    /// does: an unknown API path stays a JSON 404.
    func mayServeDashboard(_ method: HTTPMethod, segments: [String]) -> Bool {
        method == .GET && segments.first != "v1" && dashboard != nil
    }

    /// Answers with the dashboard file at `path`, or the ordinary 404. Read off
    /// the event loop, which also carries every reply being streamed.
    func handleDashboard(path: String, anthropic: Bool, context: ChannelHandlerContext) {
        let contextBox = SendableContext(context)
        activeTask = childChannels.startTask {
            guard let file = self.dashboard?.file(at: path) else {
                self.writeRouteNotFound(contextBox.value, anthropic: anthropic)
                return
            }
            self.writeData(contextBox.value, status: .ok, data: file.data,
                           contentType: file.contentType, extraHeaders: [
                               ("cache-control", file.cacheControl),
                               ("x-content-type-options", "nosniff"),
                               ("referrer-policy", "no-referrer"),
                               // Its own files only; the stream may come from
                               // another Stowaway, typed in by the reader.
                               ("content-security-policy",
                                "default-src 'self'; connect-src 'self' http: https:; "
                                    + "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"),
                           ])
        }
    }

    func writeRouteNotFound(_ context: ChannelHandlerContext, anthropic: Bool) {
        writeRequestError(context, .notFound(message: "route not found", param: nil),
                          status: .notFound, surface: anthropic ? .anthropic : .chat)
    }
}
