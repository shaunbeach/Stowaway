import Foundation
import Testing

@testable import TinyTitan
@testable import TinyTitanServerCore

@Suite("Telemetry readings")
struct TelemetryReadingTests {
    private func object(_ event: String, _ value: some Encodable) throws -> [String: Any] {
        let frame = try #require(TelemetryFrame.encode(event, value))
        let text = String(decoding: frame, as: UTF8.self)
        let prefix = "event: \(event)\ndata: "
        #expect(text.hasPrefix(prefix) && text.hasSuffix("\n\n"))
        let json = text.dropFirst(prefix.count).dropLast(2)
        // A line break inside the data would end the event early.
        #expect(!json.contains("\n"))
        return try #require(JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any])
    }

    @Test func theEventsHaveTheAgreedKeys() throws {
        var sample = MockTelemetrySource().makeInit()
        sample.config.hotrodBudget = nil
        sample.config.ramCapBytes = nil
        let opening = try object("init", sample)
        #expect(Set(opening.keys) == ["schema_version", "model", "config", "hardware"])
        #expect(opening["schema_version"] as? Int == 2)
        let model = try #require(opening["model"] as? [String: Any])
        #expect(Set(model.keys) == ["name", "architecture", "num_layers", "num_experts",
                                    "active_experts", "layer_types"])
        let config = try #require(opening["config"] as? [String: Any])
        #expect(Set(config.keys) == ["hotrod_budget", "elastic_slots", "ram_cap_bytes",
                                     "max_context", "slots_per_layer"])
        #expect(config["hotrod_budget"] is NSNull)
        #expect(config["ram_cap_bytes"] is NSNull)
        #expect(Set(try #require(opening["hardware"] as? [String: Any]).keys)
            == ["total_ram_bytes", "wired_limit_bytes"])

        let tick = try object("tick", TelemetryTick(tsMs: 1_766_234_400_250, state: .prefill))
        #expect(Set(tick.keys) == ["ts_ms", "state", "perf", "memory", "layers"])
        #expect(tick["ts_ms"] as? Int == 1_766_234_400_250)
        #expect(tick["state"] as? String == "prefill")
        #expect(Set(try #require(tick["perf"] as? [String: Any]).keys)
            == ["tok_per_sec", "prompt_tok_per_sec", "context_used",
                "ssd_demand_bytes_per_sec", "ssd_prefetch_bytes_per_sec",
                "ssd_demand_bytes_total", "ssd_prefetch_bytes_total"])
        #expect(Set(try #require(tick["memory"] as? [String: Any]).keys)
            == ["footprint_bytes", "pinned_non_experts_bytes", "expert_cache_bytes", "kv_cache_bytes",
                "swap_used_bytes", "pressure"])
        #expect(Set(try #require(tick["layers"] as? [String: Any]).keys)
            == ["active_slots", "exact_hits", "hotrod_standins", "misses"])
    }

    @Test func countsAreSinceTheLastTick() {
        var deltas = ExpertTrafficDeltas(from: [.init(hits: 100, misses: 100, standIns: 5,
                                                      demandBytesRead: 1_000, prefetchBytesRead: 40)])
        let later = LayerTelemetrySnapshot(hits: 109, misses: 101, standIns: 8,
                                           demandBytesRead: 1_500, prefetchBytesRead: 100, activeSlots: 96)
        var reading = deltas.advance(to: [later])
        // Nine lookups were answered from memory, three of them by a stand-in.
        #expect(reading.layers.exactHits == [6])
        #expect(reading.layers.hotrodStandins == [3])
        #expect(reading.layers.misses == [1])
        #expect(reading.layers.activeSlots == [96])
        #expect(reading.demandBytes == 500 && reading.totalDemandBytes == 1_500)
        #expect(reading.prefetchBytes == 60 && reading.totalPrefetchBytes == 100)
        // Nothing since.
        reading = deltas.advance(to: [later])
        #expect(reading.layers.exactHits == [0] && reading.layers.misses == [0])
        #expect(reading.demandBytes == 0 && reading.totalDemandBytes == 1_500)
        // The model was released.
        reading = deltas.advance(to: [])
        #expect(reading.layers == .init() && reading.demandBytes == 0 && reading.totalDemandBytes == 0)
    }

    @Test func progressGivesTheReadingSpeedAndContext() {
        let start = ContinuousClock.now
        let progress = GenerationProgress(id: "a", model: "m", startedAt: start)
        #expect(LiveTelemetrySampler.state(of: []) == .idle)
        #expect(LiveTelemetrySampler.state(of: [progress.snapshot]) == .prefill)
        progress.beginPrefill(cached: 1_000, at: start)
        #expect(progress.snapshot.contextTokens == 1_000)
        #expect(progress.snapshot.promptTokensPerSecond == 0)
        // Cached tokens were not read, so they are not in the speed.
        progress.notePrefill(done: 5_000, total: 5_000, at: start + .seconds(10))
        #expect(progress.snapshot.promptTokensPerSecond == 400)
        progress.noteToken(reasoning: false, at: start + .seconds(11))
        #expect(progress.snapshot.contextTokens == 5_001)
        #expect(LiveTelemetrySampler.state(of: [progress.snapshot]) == .decoding)
    }

    @Test func writingSpeedIsSteadyAndStopsWithTheTokens() {
        let start = ContinuousClock.now
        let progress = GenerationProgress(id: "a", model: "m", startedAt: start)
        var rates = TokenRates()
        #expect(rates.tokensPerSecond([progress.snapshot], now: start) == 0)
        // 16 tokens a second, read every 400 ms: 6.4 tokens a tick, always 16.
        for token in 0..<96 {
            let at = start + .microseconds(62_500 * token)
            progress.noteToken(reasoning: false, at: at)
            if token > 0, token.isMultiple(of: 6) {
                #expect(abs(rates.tokensPerSecond([progress.snapshot], now: at) - 16) < 0.01)
            }
        }
        #expect(rates.tokensPerSecond([progress.snapshot], now: start + .seconds(30)) == 0)
        #expect(rates.tokensPerSecond([], now: start + .seconds(30)) == 0)
    }

    @Test func layerTypesFollowTheArchitecture() throws {
        let qwen = TelemetryArchitecture.layerTypes(.qwen38FlashNext)
        #expect(Array(qwen.prefix(4)) == ["deltanet", "deltanet", "deltanet", "qsa"])
        #expect(Set(qwen) == ["deltanet", "qsa"])
        #expect(TelemetryArchitecture.name(.qwen38flash) == "qwen4_moe")
        let gemma = TelemetryArchitecture.layerTypes(.gemma4_26B_A4B)
        #expect(gemma.indices.filter { gemma[$0] == "global" } == [5, 11, 17, 23, 29])
        #expect(TelemetryArchitecture.layerTypes(.inkling2_mini)
            == [String](repeating: "unique", count: 6) + [String](repeating: "looped", count: 12)
                + ["unique", "unique"] + [String](repeating: "mxfp8_tail", count: 4))
        for (_, arch) in ArchConfig.knownArchitectures {
            #expect(TelemetryArchitecture.layerTypes(arch).count == arch.numLayers)
        }
        #expect(Set(TelemetryArchitecture.layerTypes(.qwen36_35B_A3B)) == ["moe"])
    }

    /// Before a model is loaded, and after: no engine here, so this is the
    /// shape alone, with the Mac's own figures.
    @Test func aServerWithoutAModelStillAnswers() {
        let source = LiveTelemetrySource(inFlight: InFlightGenerations(), modelID: "m",
                                         maximumContext: 4_096)
        let opening = source.makeInit()
        #expect(opening.model.name == "m")
        #expect(opening.hardware.totalRAMBytes > 0)
        var sampler = source.makeSampler(now: .now)
        let tick = sampler.tick(now: .now)
        #expect(tick.state == .idle)
        #expect(tick.memory.footprintBytes > 0)
        #expect(tick.memory.swapUsedBytes >= 0)
    }

    @Test func pressureLevels() {
        #expect([1, 2, 4].map(HostTelemetry.pressure(level:)) == [.green, .yellow, .red])
    }

    @Test func theMockRunsThroughEveryStateAndRepeats() {
        func run() -> [TelemetryTick] {
            let start = ContinuousClock.now
            var sampler = MockTelemetrySampler(now: start)
            return (1...1_500).map {
                var tick = sampler.tick(now: start + .milliseconds(400 * $0))
                tick.tsMs = 0
                return tick
            }
        }
        let ticks = run()
        #expect(Set(ticks.map(\.state)) == [.idle, .prefill, .decoding])
        #expect(Set(ticks.map(\.memory.pressure)) == [.green, .yellow, .red])
        // Slots go back as the chat grows, and return with a new one.
        let slots = ticks.map { $0.layers.activeSlots[0] }
        #expect(slots.first == 96 && slots.min()! < 93)
        #expect(zip(slots, slots.dropFirst()).contains { $0 < $1 })
        #expect(ticks.allSatisfy { tick in
            (tick.layers.exactHits + tick.layers.hotrodStandins + tick.layers.misses).allSatisfy { $0 >= 0 }
        })
        #expect(run() == ticks)
    }

    @Test func theFlagNeedsNoModel() throws {
        let arguments = try ServerArguments.parse(["--mock-telemetry", "--port", "9001"], environment: [:])
        #expect(arguments.mockTelemetry && arguments.port == 9_001)
        #expect(throws: ServerArgumentError.self) { try ServerArguments.parse([], environment: [:]) }
    }
}
