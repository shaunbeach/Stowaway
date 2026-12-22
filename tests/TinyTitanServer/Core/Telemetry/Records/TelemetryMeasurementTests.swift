import Foundation
import Testing

@testable import TinyTitan
@testable import TinyTitanServerCore

@Suite("Telemetry record measurements")
struct TelemetryMeasurementTests {
    private func latency(_ gaps: [Int]) -> TokenLatency {
        var latency = TokenLatency()
        let start = ContinuousClock.now
        for gap in gaps { latency.note(from: start, to: start + .milliseconds(gap)) }
        return latency
    }

    @Test func latencyPercentilesAreGapsThatHappened() throws {
        #expect(TokenLatency().summary == nil)
        let summary = try #require(latency(Array(1...100).reversed()).summary)
        #expect(summary.count == 100)
        #expect([summary.p50, summary.p95, summary.p99, summary.max] == [50, 95, 99, 100])
        #expect(summary.stalls == 0)
        #expect(summary.buckets.reduce(0, +) == 100)
        #expect(summary.buckets.prefix(4) == [5, 5, 10, 10])
        let one = try #require(latency([700]).summary)
        #expect([one.p50, one.p99, one.max] == [700, 700, 700] && one.stalls == 1)
    }

    @Test func aGapPastTheLastEdgeIsStillCounted() throws {
        let summary = try #require(latency([5, 500, 20_000]).summary)
        #expect(summary.buckets.count == TokenLatency.bucketEdges.count + 1)
        #expect(summary.buckets.first == 1 && summary.buckets.last == 1)
        #expect(summary.stalls == 2)
    }

    @Test func thermalTimeIsSharedOutByLevel() throws {
        let start = ContinuousClock.now
        let history = ThermalHistory()
        #expect(history.summary(from: start, to: start + .seconds(1)) == nil)
        history.note(level: 0, at: start)
        history.note(level: 0, at: start + .seconds(1))
        history.note(level: 2, at: start + .seconds(4))
        history.note(level: 1, at: start + .seconds(6))
        #expect(history.summary(from: start + .seconds(2), to: start + .seconds(7))
            == .init(start: "nominal", worst: "heavy",
                     milliseconds: ["nominal": 2_000, "heavy": 2_000, "moderate": 1_000]))
        #expect(history.summary(from: start + .seconds(8), to: start + .seconds(9))
            == .init(start: "moderate", worst: "moderate", milliseconds: ["moderate": 1_000]))
        // Asked about a time before the first reading: that one stands for it.
        #expect(history.summary(from: start - .seconds(1), to: start + .seconds(1))?.worst == "nominal")
    }

    @Test func wordingSecretsAndTheHomeFolderStayOut() {
        let home = NSHomeDirectory()
        let facts = RunFacts(
            arguments: ["--model", home + "/models/m", "--reasoning-budget-message", "Stop thinking now.",
                        "--port", "8081"],
            environment: ["TINYTITAN_HOTROD_BUDGET": "0.04", "TINYTITAN_API_KEY": "abc",
                          "TINYTITAN_UI_DIR": home + "/ui", "HOME": home, "AWS_SECRET": "x"])
        #expect(facts.arguments == ["--model", "~/models/m", "--reasoning-budget-message",
                                    "<18 characters>", "--port", "8081"])
        #expect(facts.environment == ["TINYTITAN_HOTROD_BUDGET": "0.04", "TINYTITAN_API_KEY": "<hidden>",
                                      "TINYTITAN_UI_DIR": "~/ui"])
    }

    @Test func expertFormatsAreSummedUp() {
        var details = LoadedModelDetails(family: "qwen", expertFormats: ["gguf_q5_k", "gguf_q4_k", "gguf_q4_k"],
                                         kvBits: 8, promptCacheMode: "multi-prefix", thinking: "on", sequences: 1)
        #expect(details.quant == "q4_k x2, q5_k x1")
        details.expertFormats = []
        #expect(details.quant == "")
    }

    @Test func theBuildSaysWhatItIs() {
        #expect(BuildIdentity.uuid?.count == 36)
        #expect(HostIdentity.sysctl("hw.model")?.isEmpty == false)
        #expect(HostIdentity.sysctl("no.such.name") == nil)
        if let sha = BuildStamp.gitSHA { #expect(sha.count == 40) }
    }

    @Test func recordsCanBeTurnedOffAndCapped() throws {
        func parse(_ extra: [String], _ environment: [String: String] = [:]) throws -> ServerArguments {
            try ServerArguments.parse(["--mock-telemetry"] + extra, environment: environment)
        }
        #expect(try parse([]).telemetryRecordsDirectory == ServerArguments.defaultTelemetryRecordsDirectory)
        #expect(try parse([]).telemetryRecordsLimitMiB == 256)
        #expect(try parse(["--telemetry-records", "off"]).telemetryRecordsDirectory == nil)
        for value in ["off", "0"] {
            #expect(try parse([], ["TINYTITAN_TELEMETRY_RECORDS": value]).telemetryRecordsDirectory == nil)
        }
        // The flag is nearer than the environment.
        #expect(try parse(["--telemetry-records", "/tmp/r"], ["TINYTITAN_TELEMETRY_RECORDS": "off"])
            .telemetryRecordsDirectory == "/tmp/r")
        #expect(try parse(["--telemetry-records-mib", "64"]).telemetryRecordsLimitMiB == 64)
        for wrong in ["7", "many", "65537"] {
            #expect(throws: ServerArgumentError.self) { try parse(["--telemetry-records-mib", wrong]) }
        }
    }
}
