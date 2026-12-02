//
//  GenerationProgressTests.swift
//  TinyTitanServer
//
//  A generation's progress while it runs, and `in_flight` in `GET /metrics`.
//

import Foundation
import NIOCore
import Synchronization
import Testing
@testable import TinyTitan
@testable import TinyTitanServerCore

@Suite("Generation progress")
struct GenerationProgressTests {
    @Test func phasesFollowPrefillThenTokens() {
        let start = ContinuousClock.now
        let progress = GenerationProgress(id: "r1", model: "m", startedAt: start)
        #expect(progress.jsonObject(now: start)["phase"] as? String == "starting")
        progress.notePrefill(done: 4096, total: 17070)
        let prefill = progress.jsonObject(now: start + .seconds(1))
        #expect(prefill["phase"] as? String == "prefill")
        #expect(prefill["prefill_done"] as? Int == 4096)
        #expect(prefill["prefill_total"] as? Int == 17070)
        #expect(prefill["decode_tok_s"] == nil)
        progress.noteToken(reasoning: true, at: start + .seconds(2))
        #expect(progress.jsonObject(now: start + .seconds(2))["phase"] as? String == "decoding")
    }

    /// Tokens after the first over the time since it: the finished request's
    /// decode speed is measured the same way.
    @Test func decodeSpeedCountsFromTheFirstToken() {
        let start = ContinuousClock.now
        let progress = GenerationProgress(id: "r1", model: "m", startedAt: start)
        progress.noteToken(reasoning: true, at: start + .seconds(10))
        progress.noteToken(reasoning: true, at: start + .seconds(11))
        progress.noteToken(reasoning: false, at: start + .seconds(12))
        let object = progress.jsonObject(now: start + .seconds(12))
        #expect(object["generated_tokens"] as? Int == 3)
        #expect(object["reasoning_tokens"] as? Int == 2)
        #expect(object["decode_tok_s"] as? Double == 1)
        #expect(object["decode_ms"] as? Double == 2000)
        #expect(object["elapsed_ms"] as? Double == 12000)
    }

    @Test func oneTokenIsNotYetASpeed() {
        let start = ContinuousClock.now
        let progress = GenerationProgress(id: "r1", model: "m", startedAt: start)
        progress.noteToken(reasoning: false, at: start)
        #expect(progress.jsonObject(now: start + .seconds(1))["decode_tok_s"] as? Double == 0)
    }

    @Test func registryListsUntilEnded() {
        let registry = InFlightGenerations()
        let a = registry.begin(id: "a", model: "m")
        let b = registry.begin(id: "b", model: "m")
        #expect(registry.jsonObjects().compactMap { $0["id"] as? String } == ["a", "b"])
        registry.end(a)
        #expect(registry.jsonObjects().compactMap { $0["id"] as? String } == ["b"])
        registry.end(b)
        #expect(registry.jsonObjects().isEmpty)
    }

    @Test func metricsAlwaysCarriesInFlight() {
        let metrics = ServerMetrics()
        func inFlight() -> [[String: Any]]? {
            metrics.snapshot(modelID: "m", servedModels: ["m"], imageInput: false,
                             running: 0, queued: 0)["in_flight"] as? [[String: Any]]
        }
        #expect(inFlight()?.isEmpty == true)
        let progress = metrics.inFlight.begin(id: "r1", model: "m")
        #expect(inFlight()?.first?["id"] as? String == "r1")
        metrics.inFlight.end(progress)
        #expect(inFlight()?.isEmpty == true)
    }

    /// The session reads `current` from inside an actor, as the GPU session
    /// does: the binding must survive the hop.
    @Test func currentReachesAnActor() async {
        actor Reader {
            func read() -> String? { GenerationProgress.current?.id }
        }
        let progress = GenerationProgress(id: "r9", model: "m")
        let seen = await GenerationProgress.$current.withValue(progress) {
            await Reader().read()
        }
        #expect(seen == "r9")
        #expect(await Reader().read() == nil)
    }
}

/// Counts three tokens into whatever progress it is handed, then holds the
/// request open long enough for the test to read `/metrics` mid-turn.
private final class ProgressBackend: ServerInferenceBackend {
    let sawProgress = Mutex<String?>(nil)

    func generate(
        _ request: ValidatedChatRequest,
        onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
    ) async throws -> ServerCompletion {
        let progress = GenerationProgress.current
        sawProgress.withLock { $0 = progress?.id }
        progress?.notePrefill(done: 10, total: 10)
        for _ in 0..<3 { progress?.noteToken(reasoning: false) }
        try await Task.sleep(for: .milliseconds(600))
        onEvent(.content("hi"))
        return ServerCompletion(
            content: "hi", toolCalls: [], finishReason: "stop",
            usage: OpenAIUsage(promptTokens: 10, completionTokens: 3, totalTokens: 13))
    }
}

@Suite("In-flight generations over HTTP", .serialized)
struct GenerationProgressHTTPTests {
    private func metrics(_ port: Int) async throws -> [String: Any] {
        let data = try await URLSession.shared.data(
            from: URL(string: "http://127.0.0.1:\(port)/metrics")!).0
        return try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
    }

    @Test func aRunningChatRequestIsListedThenDropped() async throws {
        let backend = ProgressBackend()
        let server = TinyTitanHTTPServer(modelID: "test-model", queueLimit: 1, backend: backend)
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        let request = Task {
            var post = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
            post.httpMethod = "POST"
            post.setValue("application/json", forHTTPHeaderField: "content-type")
            post.httpBody = Data(#"{"model":"test-model","messages":[{"role":"user","content":"hi"}]}"#.utf8)
            let (data, response) = try await URLSession.shared.data(for: post)
            return (data, (response as? HTTPURLResponse)?.statusCode ?? 0)
        }
        var listed: [String: Any]?
        for _ in 0..<50 where listed == nil {
            try await Task.sleep(for: .milliseconds(20))
            listed = (try await metrics(port)["in_flight"] as? [[String: Any]])?.first
        }
        let entry = try #require(listed)
        #expect(entry["model"] as? String == "test-model")
        #expect(entry["phase"] as? String == "decoding")
        #expect(entry["generated_tokens"] as? Int == 3)
        let (data, status) = try await request.value
        #expect(status == 200)
        let id = try #require((JSONSerialization.jsonObject(with: data) as? [String: Any])?["id"] as? String)
        #expect(entry["id"] as? String == id)
        #expect(backend.sawProgress.withLock { $0 } == id)
        #expect((try await metrics(port)["in_flight"] as? [[String: Any]])?.isEmpty == true)
        try await server.shutdown()
    }
}
