import Foundation
import NIOCore
import StowawayPage
import Testing

@testable import TinyTitan
@testable import TinyTitanServerCore

@Suite("Dashboard files")
struct DashboardFilesTests {
    /// A checkout with a built page, and a file beside the page's folder that
    /// must never be served.
    private static func withCheckout<T>(_ body: (URL) async throws -> T) async throws -> T {
        let files = FileManager.default
        let checkout = files.temporaryDirectory.appendingPathComponent("dashboard-\(UUID().uuidString)")
        let dist = checkout.appendingPathComponent("ui/dist")
        try files.createDirectory(at: dist.appendingPathComponent("assets"), withIntermediateDirectories: true)
        defer { try? files.removeItem(at: checkout) }
        try Data("<p>page</p>".utf8).write(to: dist.appendingPathComponent("index.html"))
        try Data("let a".utf8).write(to: dist.appendingPathComponent("assets/index-abc.js"))
        try Data("hidden".utf8).write(to: dist.appendingPathComponent(".env.json"))
        try Data("odd".utf8).write(to: dist.appendingPathComponent("notes.txt"))
        try Data("secret".utf8).write(to: checkout.appendingPathComponent("ui/secret.json"))
        try Data().write(to: checkout.appendingPathComponent("Package.swift"))
        try files.createSymbolicLink(at: dist.appendingPathComponent("link.json"),
                                     withDestinationURL: checkout.appendingPathComponent("ui/secret.json"))
        return try await body(checkout)
    }

    @Test func servesThePageAndItsAssets() async throws {
        try await Self.withCheckout { checkout in
            let files = try #require(DashboardFiles(directory: checkout.appendingPathComponent("ui/dist")))
            let page = try #require(files.file(at: "/"))
            #expect(page.data == Data("<p>page</p>".utf8))
            #expect(page.contentType == "text/html; charset=utf-8")
            #expect(page.cacheControl == "no-cache")
            let script = try #require(files.file(at: "/assets/index-abc.js"))
            #expect(script.contentType == "text/javascript; charset=utf-8")
            #expect(script.cacheControl.contains("immutable"))
        }
    }

    @Test(arguments: [
        "", "index.html", "//", "/assets", "/assets/", "/missing.js", "/notes.txt",
        "/.env.json", "/%2eenv.json", "/link.json", "/../secret.json", "/%2e%2e/secret.json",
        "/..%2fsecret.json", "/assets/../../secret.json", "/assets/%2e%2e%2f%2e%2e%2fsecret.json",
        "/index.html%00.js", "/%zz",
    ])
    func servesNothingElse(path: String) async throws {
        try await Self.withCheckout { checkout in
            let files = try #require(DashboardFiles(directory: checkout.appendingPathComponent("ui/dist")))
            #expect(files.file(at: path) == nil)
        }
    }

    @Test func isFoundFromTheEnvironmentOrTheCheckout() async throws {
        try await Self.withCheckout { checkout in
            let dist = checkout.appendingPathComponent("ui/dist")
            let built = checkout.appendingPathComponent(".build/release/TinyTitanServer")
            let elsewhere = URL(fileURLWithPath: "/usr/bin/true")
            let root = dist.resolvingSymlinksInPath().path
            #expect(DashboardFiles.locate(environment: [:], executable: built)?.root.path == root)
            #expect(DashboardFiles.locate(environment: [:], executable: elsewhere) == nil)
            let named = [DashboardFiles.environmentKey: dist.path]
            #expect(DashboardFiles.locate(environment: named, executable: elsewhere)?.root.path == root)
            // A name that holds no page is not quietly replaced by another.
            let wrong = [DashboardFiles.environmentKey: checkout.path]
            #expect(DashboardFiles.locate(environment: wrong, executable: built) == nil)
        }
    }

    @Test func isServedBehindTheAPI() async throws {
        try await Self.withCheckout { checkout in
            let dist = checkout.appendingPathComponent("ui/dist")
            // Files named after API routes must not shadow them.
            try FileManager.default.createDirectory(at: dist.appendingPathComponent("v1"),
                                                    withIntermediateDirectories: true)
            try Data("{}".utf8).write(to: dist.appendingPathComponent("v1/extra.json"))
            let server = TinyTitanHTTPServer.mockTelemetry(dashboard: DashboardFiles(directory: dist))
            let channel = try await server.start(port: 0)
            let port = try #require(channel.localAddress?.port)
            func get(_ path: String, method: String = "GET") async throws -> (Data, HTTPURLResponse) {
                var request = URLRequest(url: URL(string: "http://127.0.0.1:\(port)\(path)")!)
                request.httpMethod = method
                let (data, response) = try await URLSession.shared.data(for: request)
                return (data, try #require(response as? HTTPURLResponse))
            }
            let (page, response) = try await get("/?from=bookmark")
            #expect(response.statusCode == 200)
            #expect(page == Data("<p>page</p>".utf8))
            #expect(response.value(forHTTPHeaderField: "Content-Type") == "text/html; charset=utf-8")
            #expect(response.value(forHTTPHeaderField: "Content-Security-Policy")?.contains("default-src 'self'") == true)
            #expect(response.value(forHTTPHeaderField: "Access-Control-Allow-Origin") == nil)
            #expect(try await get("/v1/models").1.value(forHTTPHeaderField: "Content-Type") == "application/json")
            #expect(try await get("/health").0 == Data(#"{"status":"ok"}"#.utf8))
            for (path, method) in [("/v1/extra.json", "GET"), ("/missing.js", "GET"), ("/", "POST")] {
                let (body, refused) = try await get(path, method: method)
                #expect(refused.statusCode == 404)
                #expect(String(decoding: body, as: UTF8.self).contains("route not found"))
            }
            try await server.shutdown()
        }
    }

    @Test func withoutABuiltPageTheRootIsStillNotFound() async throws {
        let server = TinyTitanHTTPServer.mockTelemetry()
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        let (_, response) = try await URLSession.shared.data(from: URL(string: "http://127.0.0.1:\(port)/")!)
        #expect((response as? HTTPURLResponse)?.statusCode == 404)
        try await server.shutdown()
    }
}
