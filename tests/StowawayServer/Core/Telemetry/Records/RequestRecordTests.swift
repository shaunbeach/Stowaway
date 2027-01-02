import Foundation
import NIOCore
import Testing

@testable import Stowaway
@testable import StowawayServerCore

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
        let progress = GenerationProgress.current
        defer { progress?.noteEngine(Self.usage) }
        progress?.beginPrefill(cached: 800)
        progress?.notePrefill(done: 1_000, total: 1_000)
        for _ in 0..<3 {
            try await Task.sleep(for: .milliseconds(4))
            progress?.noteToken(reasoning: true)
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
            facts: RunFacts(arguments: ["--tempo"], environment: ["STOWAWAY_X": "1"]), port: 9)
        let server = StowawayHTTPServer(modelID: "test-model", queueLimit: 1,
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
        #expect(run["flags"] as? [String] == ["--tempo"])
        #expect(run["env"] as? [String: String] == ["STOWAWAY_X": "1"])
        #expect((run["ram_bytes"] as? Int ?? 0) > 1 << 30)
        // No model is loaded in a test, and an unknown field says so.
        #expect(run["manifest_sha256"] is NSNull && run["tempo"] is NSNull)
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
        #expect(experts["exact_hits"] as? Int == 136 && experts["tempo_standins"] as? Int == 4)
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

    @Test func workspaceClientHeadersAndRunMetadataAreRecorded() async throws {
        let folder = RecordFolder()
        let recorder = TelemetryRecorder(
            store: RecordStore(directory: folder.url),
            facts: RunFacts(arguments: ["--tempo"], environment: [:]), port: 9)
        let server = StowawayHTTPServer(modelID: "test-model", queueLimit: 1,
                                         backend: ReportingBackend(ending: .finish), recorder: recorder)
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        var request = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        request.httpMethod = "POST"
        request.timeoutInterval = 2
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.setValue("stowaway-dev", forHTTPHeaderField: "x-stowaway-workspace")
        request.setValue("codex-cli/1.2.3 (darwin)", forHTTPHeaderField: "user-agent")
        request.httpBody = Data(#"""
        {"model":"test-model","stream":false,"messages":[{"role":"user","content":"hi"}]}
        """#.utf8)
        _ = try await URLSession.shared.data(for: request)
        try await server.shutdown()
        recorder.flush()
        let req = try #require(try folder.records().last)
        #expect(req["workspace"] as? String == "stowaway-dev")
        #expect(req["client"] as? String == "codex-cli")
    }

    @Test func loadedModelTelemetryClearAndCurrentRunIDAnnouncesRun() throws {
        let folder = RecordFolder()
        let recorder = TelemetryRecorder(
            store: RecordStore(directory: folder.url),
            facts: RunFacts(arguments: [], environment: [:]), port: 8081)
        let counters = ModelTelemetry(layers: [LayerTelemetry(slots: 64, slotBytes: 4096)])
        let details = LoadedModelDetails(
            manifestSHA256: "abc", sourceSnapshotHash: "def", family: "qwen38flash",
            expertFormats: ["gguf_q4_k"], kvBits: 8, promptCacheMode: "multi-prefix",
            thinking: "off", reasoningEffort: nil, tempo: true, tempoMinRank: 1,
            sequences: 1, slotLayout: "qwen4-sensitivity", baseExpertSlots: 96,
            tempoFlags: .init(knapsack: true, regretPromote: true, ghostLFU: true,
                               prefillSeed: true, prefetchGateThreshold: 0.15, byteScale: true))
        let loaded = LoadedModelTelemetry(
            model: .init(name: "custom-model", architecture: "qwen4_moe", numLayers: 1,
                         numExperts: 256, activeExperts: 8, layerTypes: ["deltanet"]),
            config: .init(tempoBudget: 0.03, elasticSlots: false, ramCapBytes: nil,
                          maxContext: 32768, slotsPerLayer: [144]),
            pinnedBytes: 1024, counters: counters, details: details)
        let beforeGen = LoadedModelTelemetry.current.generation
        LoadedModelTelemetry.publish(loaded)
        defer { LoadedModelTelemetry.clear() }
        let runID = try #require(recorder.currentRunID)
        #expect(recorder.currentRunID == runID)
        recorder.flush()
        let records = try folder.records()
        #expect(records.count == 1)
        let run = records[0]
        #expect(run["run_id"] as? String == runID)
        #expect(run["model_id"] as? String == "custom-model")
        #expect(run["expert_slots"] as? Int == 144)
        #expect(run["base_expert_slots"] as? Int == 96)
        #expect(run["slot_layout"] as? String == "qwen4-sensitivity")
        #expect(run["tempo"] as? Bool == true)
        #expect(run["tempo_min_rank"] as? Int == 1)
        #expect(run["tempo_knapsack"] as? Bool == true)
        #expect(run["tempo_regret_promote"] as? Bool == true)
        #expect(run["tempo_ghost_lfu"] as? Bool == true)
        #expect(run["tempo_prefill_seed"] as? Bool == true)
        #expect(run["tempo_prefetch_gate_threshold"] as? Double == 0.15)
        #expect(run["tempo_byte_scale"] as? Bool == true)

        LoadedModelTelemetry.clear()
        #expect(LoadedModelTelemetry.current.loaded == nil)
        #expect(LoadedModelTelemetry.current.generation == beforeGen + 2)
        #expect(recorder.currentRunID == nil)
    }

    @Test func multiRoundProgressAccumulatesEngineUsageAndResetsITLBetweenRounds() throws {
        let progress = GenerationProgress(id: "req-multi", model: "test-model")
        let t0 = ContinuousClock.now
        progress.beginPrefill(cached: 0, at: t0)
        progress.noteToken(reasoning: false, at: t0 + .milliseconds(10))
        progress.noteToken(reasoning: false, at: t0 + .milliseconds(20))
        progress.noteEngine(ReportingBackend.usage)

        // Simulate a 2-second memory tool call + round-2 prefill before round-2 tokens.
        progress.beginPrefill(cached: 100, at: t0 + .seconds(2))
        progress.noteToken(reasoning: false, at: t0 + .seconds(2) + .milliseconds(15))
        progress.noteToken(reasoning: false, at: t0 + .seconds(2) + .milliseconds(25))
        progress.noteEngine(ReportingBackend.usage)

        let obs = progress.observations
        let summary = try #require(obs.latency.summary)
        #expect(summary.count == 2)
        #expect(summary.max < 50)
        #expect(summary.stalls == 0)

        let engine = try #require(obs.engine)
        #expect(engine.prefetchIssued == 14)
        #expect(engine.prefetchUsed == 6)
        #expect(engine.layers[0].hits == 180)
        #expect(engine.layers[0].demandBytesRead == 2_000)
        #expect(engine.stageMilliseconds["ssd_load"] == 25.0)
    }

    @Test func serverArgumentsTempoBudgetImpliesTempoAndRejectsInfinity() throws {
        let parsed = try ServerArguments.parse(["--model", "/tmp/m", "--tempo-budget", "0.02"])
        #expect(parsed.tempo == true)
        #expect(parsed.tempoBudget == 0.02)

        let parsedRank = try ServerArguments.parse(["--model", "/tmp/m", "--tempo-min-rank", "2"])
        #expect(parsedRank.tempo == true)
        #expect(parsedRank.tempoMinRank == 2)

        #expect(throws: ServerArgumentError.self) {
            _ = try ServerArguments.parse(["--model", "/tmp/m", "--tempo-budget", "inf"])
        }
        #expect(throws: ServerArgumentError.self) {
            _ = try ServerArguments.parse(["--model", "/tmp/m", "--tempo-budget", "nan"])
        }

        let withLayout = try ServerArguments.parse(["--model", "/tmp/m", "--slot-layout", "cpp-code"])
        #expect(withLayout.slotLayout == "cpp-code")
        #expect(throws: ServerArgumentError.self) {
            _ = try ServerArguments.parse(["--model", "/tmp/m", "--slot-layout", "   "])
        }

        let baseline = try ServerArguments.parse(["--model", "/tmp/m"])
        #expect(!baseline.tempoRollback)
        #expect(baseline.tempoRollbackP == nil)

        let rb = try ServerArguments.parse([
            "--model", "/tmp/m", "--tempo-rollback", "--tempo-rollback-p", "0.55",
        ])
        #expect(rb.tempo)
        #expect(rb.tempoRollback)
        #expect(rb.tempoRollbackP == 0.55)

        for bad in ["0", "1.5", "nan"] {
            #expect(throws: ServerArgumentError.self) {
                _ = try ServerArguments.parse(["--model", "/tmp/m", "--tempo-rollback-p", bad])
            }
        }
    }

    @Test func compactFailureRecordsCompactEndpointModelAndTiming() async throws {
        let folder = RecordFolder()
        let recorder = TelemetryRecorder(
            store: RecordStore(directory: folder.url),
            facts: RunFacts(arguments: [], environment: [:]), port: 9)
        let server = StowawayHTTPServer(modelID: "compact-model", queueLimit: 1,
                                         backend: ReportingBackend(ending: .fail), recorder: recorder)
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        var request = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/v1/responses/compact")!)
        request.httpMethod = "POST"
        request.timeoutInterval = 2
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.setValue("ws-compact", forHTTPHeaderField: "x-stowaway-workspace")
        request.setValue("curl/8.7.1", forHTTPHeaderField: "user-agent")
        request.httpBody = Data(#"""
        {"model":"compact-model","input":[{"role":"user","content":"hello"}]}
        """#.utf8)
        _ = try? await URLSession.shared.data(for: request)
        try await server.shutdown()
        recorder.flush()
        let req = try #require(try folder.records().last)
        #expect(req["endpoint"] as? String == "/v1/responses/compact")
        #expect(req["model_id"] as? String == "compact-model")
        #expect(req["status"] as? String == "failed")
        #expect(req["error_phase"] as? String == "compact")
        #expect(req["started_ts_ms"] is Int)
        #expect((req["total_ms"] as? Double ?? -1) >= 0)
        #expect(req["workspace"] as? String == "ws-compact")
        #expect(req["client"] as? String == "curl")
    }
}
