//
//  ServerMetricsTests.swift
//  TinyTitanServer
//
//  Request timings, the `timings` object on chat completions, and `GET /metrics`.
//

import Foundation
import NIOCore
import Testing
@testable import TinyTitan
@testable import TinyTitanServerCore

/// A backend that reports fixed session timings, as the GPU session does,
/// so the HTTP layer's arithmetic and wire shapes can be checked exactly.
private struct TimedBackend: ServerInferenceBackend {
    /// How long the stub "generates", so the arrival-relative times are
    /// visibly larger than zero.
    var sleep: Duration = .milliseconds(20)

    func generate(
        _ request: ValidatedChatRequest,
        onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
    ) async throws -> ServerCompletion {
        let started = ContinuousClock.now
        try await Task.sleep(for: sleep)
        onEvent(.content("hello"))
        let first = ContinuousClock.now
        return ServerCompletion(
            content: "hello", toolCalls: [], finishReason: "stop",
            usage: OpenAIUsage(promptTokens: 1000, completionTokens: 50, totalTokens: 1050,
                               cachedTokens: 800, reasoningTokens: 10),
            timings: GenerationTimings(
                sessionStartedAt: started,
                generationStartedAt: started + .milliseconds(5),
                firstTokenAt: first,
                firstContentAt: first,
                finishedAt: ContinuousClock.now,
                prepareSeconds: 0.002,
                cacheLookupSeconds: 0.003,
                prefillSeconds: 0.5,
                decodeSeconds: 2.5,
                promptTokens: 1000,
                cachedTokens: 800,
                prefilledTokens: 200,
                generatedTokens: 50,
                cacheTier: "ram",
                expertHits: 900,
                expertMisses: 100,
                expertBytesRead: 50 * 1_048_576,
                expertStandIns: 200))
    }
}

/// A backend that fails every request, for the failure counters.
private struct FailingBackend: ServerInferenceBackend {
    func generate(
        _ request: ValidatedChatRequest,
        onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
    ) async throws -> ServerCompletion {
        throw ServerRequestError.invalid(message: "nope", param: nil, code: "test_failure")
    }
}

@Suite("Request timings")
struct RequestTimingsTests {
    private func sample(firstToken: Bool = true) -> RequestTimings {
        let arrived = ContinuousClock.now
        let admitted = arrived + .milliseconds(100)
        let session = admitted + .milliseconds(2000)
        let generation = GenerationTimings(
            sessionStartedAt: session,
            generationStartedAt: session + .milliseconds(50),
            firstTokenAt: firstToken ? session + .milliseconds(600) : nil,
            firstContentAt: firstToken ? session + .milliseconds(900) : nil,
            finishedAt: session + .milliseconds(3000),
            prepareSeconds: 0.01, cacheLookupSeconds: 0.03, visionSeconds: 0,
            prefillSeconds: 0.5, decodeSeconds: 2.4,
            promptTokens: 1200, cachedTokens: 1000, prefilledTokens: 200,
            generatedTokens: 48, cacheTier: "disk",
            expertHits: 3, expertMisses: 1, expertBytesRead: 1_048_576, expertStandIns: 1,
            draftedTokens: 30, acceptedDraftTokens: 21)
        return RequestTimings(arrivedAt: arrived, admittedAt: admitted,
                              completedAt: session + .milliseconds(3010),
                              generation: generation)
    }

    /// The time to first token runs from arrival, so it includes the queue
    /// and the model load, not just prefill.
    @Test func timeToFirstTokenIncludesQueueAndLoad() throws {
        let t = sample()
        #expect(abs(t.queueSeconds - 0.1) < 1e-9)
        #expect(abs(try #require(t.loadSeconds) - 2.0) < 1e-9)
        #expect(abs(try #require(t.timeToFirstTokenSeconds) - 2.7) < 1e-9)
        #expect(abs(try #require(t.timeToFirstContentSeconds) - 3.0) < 1e-9)
        #expect(abs(t.totalSeconds - 5.11) < 1e-9)
    }

    /// The llama.cpp names carry llama.cpp's meanings: `prompt_n` counts the
    /// tokens actually prefilled, and the cached ones are `cache_n`.
    @Test func jsonUsesLlamaCppFieldMeanings() {
        let json = sample().jsonObject
        #expect(json["prompt_n"] as? Int == 200)
        #expect(json["prompt_ms"] as? Double == 500)
        #expect(json["prompt_per_second"] as? Double == 400)
        #expect(json["prompt_per_token_ms"] as? Double == 2.5)
        #expect(json["predicted_n"] as? Int == 48)
        #expect(json["predicted_ms"] as? Double == 2400)
        #expect(json["predicted_per_second"] as? Double == 20)
        #expect(json["predicted_per_token_ms"] as? Double == 50)
        #expect(json["cache_n"] as? Int == 1000)
        #expect(json["draft_n"] as? Int == 30)
        #expect(json["draft_n_accepted"] as? Int == 21)
        #expect(json["queue_ms"] as? Double == 100)
        #expect(json["load_ms"] as? Double == 2000)
        #expect(json["ttft_ms"] as? Double == 2700)
        #expect(json["first_content_ms"] as? Double == 3000)
        #expect(json["setup_ms"] as? Double == 50)
        #expect(json["cache_tier"] as? String == "disk")
        #expect(json["expert_hit_rate"] as? Double == 0.75)
        // One of the three hits was a HotRod stand-in.
        #expect(json["expert_stand_ins"] as? UInt64 == 1)
        #expect(json["expert_exact_hit_rate"] as? Double == 0.5)
        #expect(json["ssd_read_mib"] as? Double == 1)
    }

    /// Unknown values are left out, not sent as zero: a zero TTFT would read
    /// as a measurement.
    @Test func unknownValuesAreOmitted() {
        let none = sample(firstToken: false).jsonObject
        #expect(none["ttft_ms"] == nil)
        #expect(none["first_content_ms"] == nil)
        let now = ContinuousClock.now
        let bare = RequestTimings(arrivedAt: now, admittedAt: now, completedAt: now,
                                  generation: nil).jsonObject
        #expect(Set(bare.keys) == ["queue_ms", "total_ms"])
    }

    @Test func rateOfNothingIsZero() {
        #expect(RequestTimings.rate(10, 0) == 0)
        #expect(RequestTimings.perToken(1, 0) == 0)
    }
}

@Suite("Generation marks")
struct GenerationMarksTests {
    /// Thought counts toward the first token but not the first content.
    @Test func reasoningIsNotContent() {
        let marks = GenerationMarks()
        marks.noteToken()
        marks.note(.reasoning("thinking"))
        #expect(marks.firstToken != nil)
        #expect(marks.firstContent == nil)
        marks.note(.content("answer"))
        #expect(marks.firstContent != nil)
    }

    /// Only the first token stores a time.
    @Test func laterTokensDoNotMoveTheMark() throws {
        let marks = GenerationMarks()
        marks.noteToken()
        let first = try #require(marks.firstToken)
        marks.noteToken()
        #expect(marks.firstToken == first)
    }

    /// A tail flushed with no token callback still has a first token, never
    /// later than its first content.
    @Test func contentWithoutTokenSetsBoth() throws {
        let marks = GenerationMarks()
        marks.note(.toolCall(ParsedToolCall(id: "c", name: "f", arguments: .object([:]),
                                             argumentsJSON: "{}")))
        let token = try #require(marks.firstToken)
        let content = try #require(marks.firstContent)
        #expect(token <= content)
    }
}

@Suite("Server metrics over HTTP", .serialized)
struct ServerMetricsHTTPTests {
    private func post(_ port: Int, _ path: String, _ body: String,
                      headers: [String: String] = [:]) async throws -> (Data, Int) {
        var request = URLRequest(url: URL(string: "http://127.0.0.1:\(port)\(path)")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        for (name, value) in headers { request.setValue(value, forHTTPHeaderField: name) }
        request.httpBody = Data(body.utf8)
        let (data, response) = try await URLSession.shared.data(for: request)
        return (data, (response as? HTTPURLResponse)?.statusCode ?? 0)
    }

    private func metrics(_ port: Int) async throws -> [String: Any] {
        let data = try await URLSession.shared.data(
            from: URL(string: "http://127.0.0.1:\(port)/metrics")!).0
        return try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
    }

    @Test func chatCompletionCarriesTimings() async throws {
        let server = TinyTitanHTTPServer(modelID: "test-model", queueLimit: 1,
                                         backend: TimedBackend())
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        let (data, status) = try await post(port, "/v1/chat/completions", #"""
        {"model":"test-model","messages":[{"role":"user","content":"hi"}]}
        """#)
        #expect(status == 200)
        let object = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
        let timings = try #require(object["timings"] as? [String: Any])
        #expect(timings["prompt_n"] as? Int == 200)
        #expect(timings["cache_n"] as? Int == 800)
        #expect(timings["predicted_per_second"] as? Double == 20)
        #expect(timings["cache_tier"] as? String == "ram")
        // Arrival to first token covers the stub's 20 ms of "work".
        #expect(try #require(timings["ttft_ms"] as? Double) >= 20)
        try await server.shutdown()
    }

    /// The timings ride on the finish_reason chunk, with or without
    /// stream_options.include_usage.
    @Test func streamCarriesTimingsOnTheFinishChunk() async throws {
        let server = TinyTitanHTTPServer(modelID: "test-model", queueLimit: 1,
                                         backend: TimedBackend())
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        let (data, status) = try await post(port, "/v1/chat/completions", #"""
        {"model":"test-model","messages":[{"role":"user","content":"hi"}],"stream":true}
        """#)
        #expect(status == 200)
        let chunks = String(decoding: data, as: UTF8.self)
            .components(separatedBy: "\n\n")
            .filter { $0.hasPrefix("data: {") }
            .compactMap { try? JSONSerialization.jsonObject(
                with: Data($0.dropFirst(6).utf8)) as? [String: Any] }
        let withTimings = chunks.filter { $0["timings"] != nil }
        #expect(withTimings.count == 1)
        let choices = try #require(withTimings.first?["choices"] as? [[String: Any]])
        #expect(choices.first?["finish_reason"] as? String == "stop")
        try await server.shutdown()
    }

    /// The Messages and Responses bodies stay exactly what their clients
    /// expect; their timings are read from /metrics instead.
    @Test func otherSurfacesKeepTheirBodiesAndReachMetrics() async throws {
        let server = TinyTitanHTTPServer(modelID: "test-model", queueLimit: 1,
                                         backend: TimedBackend())
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        let (anthropic, aStatus) = try await post(port, "/v1/messages", #"""
        {"model":"test-model","max_tokens":64,"messages":[{"role":"user","content":"hi"}]}
        """#, headers: ["anthropic-version": "2023-06-01"])
        #expect(aStatus == 200)
        let message = try #require(JSONSerialization.jsonObject(with: anthropic) as? [String: Any])
        #expect(message["timings"] == nil)
        let messageID = try #require(message["id"] as? String)

        let (responses, rStatus) = try await post(port, "/v1/responses", #"""
        {"model":"test-model","input":"hi"}
        """#)
        #expect(rStatus == 200)
        let response = try #require(JSONSerialization.jsonObject(with: responses) as? [String: Any])
        #expect(response["timings"] == nil)

        let snapshot = try await metrics(port)
        let requests = try #require(snapshot["requests"] as? [String: Any])
        #expect(requests["completed"] as? Int == 2)
        let byEndpoint = try #require(requests["by_endpoint"] as? [String: Int])
        #expect(byEndpoint == ["/v1/messages": 1, "/v1/responses": 1])
        let recent = try #require(snapshot["recent_requests"] as? [[String: Any]])
        #expect(recent.first?["id"] as? String == messageID)
        let timings = try #require(recent.first?["timings"] as? [String: Any])
        #expect(timings["prompt_n"] as? Int == 200)
        try await server.shutdown()
    }

    @Test func metricsAddsUpRequests() async throws {
        let server = TinyTitanHTTPServer(modelID: "test-model", queueLimit: 1,
                                         backend: TimedBackend())
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        let empty = try await metrics(port)
        #expect(empty["last_request"] is NSNull)
        for _ in 0..<2 {
            _ = try await post(port, "/v1/chat/completions", #"""
            {"model":"test-model","messages":[{"role":"user","content":"hi"}]}
            """#)
        }
        let snapshot = try await metrics(port)
        #expect(snapshot["object"] as? String == "stowaway.metrics")
        let server_ = try #require(snapshot["server"] as? [String: Any])
        #expect(server_["name"] as? String == "Stowaway")
        let tokens = try #require(snapshot["tokens"] as? [String: Any])
        #expect(tokens["prompt"] as? Int == 2000)
        #expect(tokens["prefilled"] as? Int == 400)
        #expect(tokens["generated"] as? Int == 100)
        #expect(tokens["reasoning"] as? Int == 20)
        let averages = try #require(snapshot["averages"] as? [String: Any])
        #expect(averages["prefill_tok_s"] as? Double == 400)
        #expect(averages["decode_tok_s"] as? Double == 20)
        #expect(averages["cached_prompt_fraction"] as? Double == 0.8)
        let cache = try #require(snapshot["prompt_cache"] as? [String: Any])
        #expect(cache["by_tier"] as? [String: Int] == ["ram": 2])
        let experts = try #require(snapshot["experts"] as? [String: Any])
        #expect(experts["hit_rate"] as? Double == 0.9)
        #expect(experts["stand_ins"] as? Int == 400)
        #expect(experts["exact_hit_rate"] as? Double == 0.7)
        #expect(experts["ssd_read_mib"] as? Double == 100)
        let requests = try #require(snapshot["requests"] as? [String: Any])
        #expect(requests["running"] as? Int == 0)
        #expect(requests["queued"] as? Int == 0)
        let last = try #require(snapshot["last_request"] as? [String: Any])
        #expect(last["status"] as? String == "completed")
        #expect(last["endpoint"] as? String == "/v1/chat/completions")
        try await server.shutdown()
    }

    @Test func failuresAreCounted() async throws {
        let server = TinyTitanHTTPServer(modelID: "test-model", queueLimit: 1,
                                         backend: FailingBackend())
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        let (_, status) = try await post(port, "/v1/chat/completions", #"""
        {"model":"test-model","messages":[{"role":"user","content":"hi"}]}
        """#)
        #expect(status == 400)
        let snapshot = try await metrics(port)
        let requests = try #require(snapshot["requests"] as? [String: Any])
        #expect(requests["failed"] as? Int == 1)
        #expect(requests["completed"] as? Int == 0)
        let last = try #require(snapshot["last_request"] as? [String: Any])
        #expect(last["status"] as? String == "failed")
        #expect(last["error_code"] as? String == "test_failure")
        try await server.shutdown()
    }

    @Test func metricsRefusesOtherMethods() async throws {
        let server = TinyTitanHTTPServer(modelID: "test-model", queueLimit: 1,
                                         backend: TimedBackend())
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        let (_, status) = try await post(port, "/metrics", "{}")
        #expect(status == 405)
        try await server.shutdown()
    }

    /// Only the last `recentLimit` requests are kept.
    @Test func recentHistoryIsBounded() {
        let metrics = ServerMetrics()
        for index in 0..<(ServerMetrics.recentLimit + 5) {
            metrics.recordFailed(id: "r\(index)", endpoint: "/v1/chat/completions",
                                 model: "m", streaming: false, phase: "generating",
                                 status: 500, code: "x", cancelled: index % 2 == 0)
        }
        let snapshot = metrics.snapshot(modelID: "m", servedModels: ["m"], imageInput: false,
                                        running: 0, queued: 0)
        let recent = snapshot["recent_requests"] as? [[String: Any]] ?? []
        #expect(recent.count == ServerMetrics.recentLimit)
        #expect(recent.first?["id"] as? String == "r5")
        let requests = snapshot["requests"] as? [String: Any] ?? [:]
        #expect(requests["finished"] as? Int == ServerMetrics.recentLimit + 5)
        #expect(requests["cancelled"] as? Int == 19)
    }
}
