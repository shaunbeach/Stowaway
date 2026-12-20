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
        sample.config.ramCapGB = nil
        let opening = try object("init", sample)
        #expect(Set(opening.keys) == ["schema_version", "model", "config", "hardware"])
        #expect(opening["schema_version"] as? Int == 1)
        let model = try #require(opening["model"] as? [String: Any])
        #expect(Set(model.keys) == ["name", "architecture", "num_layers", "num_experts",
                                    "active_experts", "layer_types"])
        let config = try #require(opening["config"] as? [String: Any])
        #expect(Set(config.keys) == ["hotrod_budget", "elastic_slots", "ram_cap_gb",
                                     "max_context", "slots_per_layer"])
        #expect(config["hotrod_budget"] is NSNull)
        #expect(config["ram_cap_gb"] is NSNull)
        #expect(Set(try #require(opening["hardware"] as? [String: Any]).keys)
            == ["total_ram_gb", "wired_limit_gb"])

        let tick = try object("tick", TelemetryTick(tsMs: 1_766_234_400_250, state: .prefill))
        #expect(Set(tick.keys) == ["ts_ms", "state", "perf", "memory", "layers"])
        #expect(tick["ts_ms"] as? Int == 1_766_234_400_250)
        #expect(tick["state"] as? String == "prefill")
        #expect(Set(try #require(tick["perf"] as? [String: Any]).keys)
            == ["tok_per_sec", "prompt_tok_per_sec", "context_used", "ssd_read_mb_s", "ssd_read_total_mb"])
        #expect(Set(try #require(tick["memory"] as? [String: Any]).keys)
            == ["wired_gb", "pinned_non_experts_gb", "expert_cache_gb", "kv_cache_gb",
                "swap_used_mb", "pressure"])
        #expect(Set(try #require(tick["layers"] as? [String: Any]).keys)
            == ["active_slots", "hit_rate", "lookups", "ssd_misses", "hotrod_standins"])
    }

    @Test func countsAreSinceTheLastTick() {
        var deltas = ExpertTrafficDeltas(from: [.init(hits: 100, misses: 100, standIns: 5, bytesRead: 1_000)])
        var (layers, read, total) = deltas.advance(
            to: [.init(hits: 109, misses: 101, standIns: 8, bytesRead: 1_500, activeSlots: 96)])
        #expect(layers.hitRate == [0.9])
        #expect(layers.lookups == [10])
        #expect(layers.ssdMisses == [1])
        #expect(layers.hotrodStandins == [3])
        #expect(layers.activeSlots == [96])
        #expect(read == 500 && total == 1_500)
        // No lookups: the counts are 0 and the rate stays what it was.
        (layers, read, total) = deltas.advance(
            to: [.init(hits: 109, misses: 101, standIns: 8, bytesRead: 1_500, activeSlots: 93)])
        #expect(layers.hitRate == [0.9])
        #expect(layers.lookups == [0])
        #expect(layers.ssdMisses == [0] && layers.hotrodStandins == [0])
        #expect(layers.activeSlots == [93])
        #expect(read == 0 && total == 1_500)
        // The model was released.
        (layers, read, total) = deltas.advance(to: [])
        #expect(layers == .init() && read == 0 && total == 0)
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
        #expect(opening.hardware.totalRAMGB > 0)
        var sampler = source.makeSampler(now: .now)
        let tick = sampler.tick(now: .now)
        #expect(tick.state == .idle)
        #expect(tick.memory.wiredGB > 0)
        #expect(tick.memory.swapUsedMB >= 0)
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
        #expect(ticks.allSatisfy { $0.layers.hitRate.allSatisfy((0...1).contains) })
        #expect(ticks.allSatisfy { zip($0.layers.ssdMisses, $0.layers.lookups).allSatisfy { (0...$1).contains($0) } })
        #expect(ticks.allSatisfy { $0.layers.hotrodStandins.allSatisfy { $0 >= 0 } })
        #expect(run() == ticks)
    }

    @Test func theFlagNeedsNoModel() throws {
        let arguments = try ServerArguments.parse(["--mock-telemetry", "--port", "9001"], environment: [:])
        #expect(arguments.mockTelemetry && arguments.port == 9_001)
        #expect(throws: ServerArgumentError.self) { try ServerArguments.parse([], environment: [:]) }
    }
}
