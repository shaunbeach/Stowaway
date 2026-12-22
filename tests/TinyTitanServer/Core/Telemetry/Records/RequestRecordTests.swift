import Foundation
import NIOCore
import Testing

@testable import TinyTitan
@testable import TinyTitanServerCore

/// Reads a prompt, writes three tokens and then does as told, reporting its
/// progress and what the engine did the way the session does.
private struct ReportingBackend: ServerInferenceBackend {
    enum Ending { case finish, fail, cancel }
    var ending = Ending.finish

    static let usage = EngineUsage(
        loaded: nil,
        layers: [.init(hits: 90, misses: 10, standIns: 4, demandBytesRead: 1_000,
                       prefetchBytesRead: 200, activeSlots: 96),
                 .init(hits: 50, misses: 50, standIns: 0, demandBytesRead: 5_000,
                       prefetchBytesRead: 0, activeSlots: 90)],
        routes: [.init(lookups: 60, distinctExperts: 20, entropyBits: 4, churn: 0.5),
                 .init(lookups: 60, distinctExperts: 9, entropyBits: 2, churn: nil)],
        streaming: .zero, prefetchIssued: 7, prefetchUsed: 3,
        stageMilliseconds: ["ssd_load": 12.5], exposedLoadMilliseconds: nil,
        kvBytes: 1_024, expertCacheBytes: 2_048)

    func generate(
        _ request: ValidatedChatRequest,
        onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
    ) async throws -> ServerCompletion {
        let started = ContinuousClock.now
        let progress = try #require(GenerationProgress.current)
        defer { progress.noteEngine(Self.usage) }
        progress.beginPrefill(cached: 800)
        progress.notePrefill(done: 1_000, total: 1_000)
        for _ in 0..<3 {
            try await Task.sleep(for: .milliseconds(4))
            progress.noteToken(reasoning: true)
        }
        onEvent(.content("the reply text"))
        switch ending {
        case .finish: break
        case .fail: throw ServerRequestError.invalid(message: "secret detail", param: nil, code: "test_failure")
        case .cancel: throw CancellationError()
        }
        return ServerCompletion(
            content: "the reply text", toolCalls: [], finishReason: "stop",
            usage: OpenAIUsage(promptTokens: 1_000, completionTokens: 3, totalTokens: 1_003,
                               cachedTokens: 800, reasoningTokens: 3),
            timings: GenerationTimings(
                sessionStartedAt: started, generationStartedAt: started,
                firstTokenAt: started + .milliseconds(4), firstContentAt: nil,
                finishedAt: .now, prepareSeconds: 0.002, cacheLookupSeconds: 0.003,
                prefillSeconds: 0.5, decodeSeconds: 0.15, promptTokens: 1_000, cachedTokens: 800,
                prefilledTokens: 200, generatedTokens: 3, cacheTier: nil,
                expertHits: 140, expertMisses: 60, expertBytesRead: 0, expertStandIns: 4))
    }
}

@Suite("Telemetry request records")
struct RequestRecordTests {
    private static let prompt = "a very private question"

    /// Sends one request to a server with a recorder and gives back its
    /// records, and the file's text.
    private func exchange(_ ending: ReportingBackend.Ending,
                          stream: Bool = false) async throws -> (records: [[String: Any]], text: String) {
        let folder = RecordFolder()
        let recorder = TelemetryRecorder(
            store: RecordStore(directory: folder.url),
            facts: RunFacts(arguments: ["--hotrod"], environment: ["TINYTITAN_X": "1"]), port: 9)
        let server = TinyTitanHTTPServer(modelID: "test-model", queueLimit: 1,
                                         backend: ReportingBackend(ending: ending), recorder: recorder)
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        var request = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        request.httpMethod = "POST"
        request.timeoutInterval = 2
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.httpBody = Data(#"""
        {"model":"test-model","stream":\#(stream),"messages":[{"role":"user","content":"\#(Self.prompt)"}]}
        """#.utf8)
        // A cancelled request is not answered, so this one ends by itself.
        _ = try? await URLSession.shared.data(for: request)
        try await server.shutdown()
        recorder.flush()
        let text = try String(contentsOf: folder.url.appending(path: "server.jsonl"), encoding: .utf8)
        return (try folder.records(), text)
    }

    @Test func aFinishedRequestHasItsTimesCountsAndLayers() async throws {
        let (records, text) = try await exchange(.finish)
        #expect(records.map { $0["record"] as? String } == ["run", "request"])
        let run = records[0], request = records[1]
        #expect(run["run_id"] as? String == request["run_id"] as? String)
        #expect(run["flags"] as? [String] == ["--hotrod"])
        #expect(run["env"] as? [String: String] == ["TINYTITAN_X": "1"])
        #expect((run["ram_bytes"] as? Int ?? 0) > 1 << 30)
        // No model is loaded in a test, and an unknown field says so.
        #expect(run["manifest_sha256"] is NSNull && run["hotrod"] is NSNull)
        #expect(run["schema_version"] as? Int == 1 && run["backfilled"] as? Bool == false)

        #expect(request["status"] as? String == "completed")
        #expect(request["cached_tokens"] as? Int == 800 && request["prefill_tokens"] as? Int == 200)
        #expect(request["decode_tok_s"] as? Double == 20)
        #expect(request["cache_tier"] as? String == "none")
        #expect((request["ttft_ms"] as? Double ?? 0) >= 4)
        #expect(request["shared_engine"] as? Bool == false)
        let itl = try #require(request["itl"] as? [String: Any])
        #expect(itl["count"] as? Int == 2)
        #expect((itl["p50_ms"] as? Double ?? 0) >= 4)
        let experts = try #require(request["experts"] as? [String: Any])
        #expect(experts["exact_hits"] as? Int == 136 && experts["hotrod_standins"] as? Int == 4)
        #expect(experts["misses"] as? Int == 60 && experts["decode_lookups"] as? Int == 120)
        #expect(experts["exact_hit_rate"] as? Double == 0.68 && experts["miss_rate"] as? Double == 0.3)
        #expect(experts["usage_entropy_bits"] as? Double == 3 && experts["churn"] as? Double == 0.5)
        #expect(experts["prefetch_issued"] as? Int == 7 && experts["prefetch_used"] as? Int == 3)
        let ssd = try #require(request["ssd"] as? [String: Any])
        #expect(ssd["demand_read_bytes"] as? Int == 6_000 && ssd["prefetch_read_bytes"] as? Int == 200)
        #expect(ssd["load_p50_ms"] is NSNull)
        let layers = try #require(request["layers"] as? [String: Any])
        #expect(layers["exact_hits"] as? [Int] == [86, 50])
        #expect(layers["active_slots"] as? [Int] == [96, 90])
        #expect((layers["churn"] as? [Any])?.last is NSNull)
        #expect((request["host"] as? [String: Any])?["low_power_mode"] is Bool)
        for words in [Self.prompt, "private", "reply text"] { #expect(!text.contains(words)) }
    }

    @Test func aFailedRequestSaysHowFarItGot() async throws {
        let (records, text) = try await exchange(.fail)
        let request = try #require(records.last)
        #expect(request["status"] as? String == "failed")
        #expect(request["error_code"] as? String == "test_failure" && request["http_status"] as? Int == 400)
        #expect(request["prompt_tokens"] as? Int == 1_000 && request["cached_tokens"] as? Int == 800)
        #expect(request["completion_tokens"] as? Int == 3)
        #expect((request["ttft_ms"] as? Double ?? 0) >= 4 && (request["total_ms"] as? Double ?? 0) >= 12)
        #expect((request["experts"] as? [String: Any])?["misses"] as? Int == 60)
        // The message may quote the prompt; its code cannot.
        #expect(!text.contains("secret detail") && !text.contains(Self.prompt))
    }

    @Test func aCancelledRequestIsKeptApartFromAFailedOne() async throws {
        let request = try #require(try await exchange(.cancel, stream: true).records.last)
        #expect(request["status"] as? String == "cancelled" && request["streaming"] as? Bool == true)
        #expect(request["error_code"] is NSNull && request["http_status"] is NSNull)
        #expect(request["completion_tokens"] as? Int == 3)
    }

    /// The same settings loaded again go on with their run; other ones start one.
    @Test func aRunIsASetOfSettings() throws {
        let folder = RecordFolder()
        let recorder = TelemetryRecorder(store: RecordStore(directory: folder.url),
                                         facts: RunFacts(arguments: [], environment: [:]))
        func fail(_ model: String) {
            recorder.record(RequestOutcome(id: "x", endpoint: "/v1/responses", model: model, streaming: false,
                                           arrivedAt: nil,
                                           ending: .failed(phase: "queued", status: 429, code: "queue_full")),
                            progress: nil)
        }
        fail("a"); fail("b"); fail("a")
        recorder.flush()
        let records = try folder.records()
        let requests = records.filter { $0["record"] as? String == "request" }
        #expect(requests[0]["run_id"] as? String == requests[2]["run_id"] as? String)
        #expect(requests[0]["run_id"] as? String != requests[1]["run_id"] as? String)
        // One that never ran has no measurements, rather than zeros.
        for field in ["total_ms", "ttft_ms", "prompt_tokens", "itl", "layers", "shared_engine"] {
            #expect(requests[0][field] is NSNull, "\(field)")
        }
    }
}
