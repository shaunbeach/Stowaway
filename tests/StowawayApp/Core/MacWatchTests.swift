import Foundation
import Testing

@testable import StowawayAppCore

@Suite("Stowaway app: readings of the Mac")
struct MacWatchTests {
    private static let metrics = Data("""
        {"object": "stowaway.metrics", "server": {"run_id": "run-1"}, "model": {"id": "qwen4"},
         "requests": {"running": 1, "queued": 0}, "in_flight": [{"decode_tok_s": 15.5}],
         "memory": {"footprint_mib": 2048, "target_mib": 10240, "weights_mib": 1024, "expert_cache_mib": 512,
                    "kv_mib": 64, "prompt_cache_ram_mib": 32, "vision_mib": 0, "other_mib": 416}}
        """.utf8)
    private static let hour = Date(timeIntervalSince1970: 1_797_800_000)

    private static func makeFolder() -> URL {
        FileManager.default.temporaryDirectory.appendingPathComponent("stowaway-samples-\(UUID().uuidString)")
    }

    private static func records(_ folder: URL) throws -> [[String: Any]] {
        try String(contentsOf: folder.appending(path: SampleLog.fileName), encoding: .utf8).split(separator: "\n")
            .map { try #require(try JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any]) }
    }

    private static func sample(at: Date = hour) throws -> SampleRecord {
        SampleRecord(at: at, server: try #require(ServerReading(port: 8081, metrics: metrics)),
                     mac: MacReading(usedBytes: 7, heat: .init(gpuCelsius: 71.5)))
    }

    @Test func theMacAnswers() {
        let reading = MacReading.now(heat: nil)
        let ram = Int(ProcessInfo.processInfo.physicalMemory)
        #expect((reading.usedBytes ?? 0) > 0 && (reading.usedBytes ?? ram) < ram)
        #expect((reading.usedBytes ?? 0) + (reading.availableBytes ?? 0) == ram)
        #expect((0...100).contains(reading.pressurePercent ?? -1))
    }

    @Test func aSampleHasTheRecordsFields() async throws {
        let folder = Self.makeFolder()
        defer { try? FileManager.default.removeItem(at: folder) }
        var log = SampleLog(folder: folder)
        #expect(try log.append([Self.sample()], now: Self.hour) == .written)
        let record = try #require(try Self.records(folder).first)
        #expect(record["record"] as? String == "sample" && record["source"] as? String == "app")
        #expect(record["ts_ms"] as? Int == 1_797_800_000_000 && record["run_id"] as? String == "run-1")
        #expect(record["footprint_bytes"] as? Int == 2_147_483_648 && record["live_tok_s"] as? Double == 15.5)
        #expect(record["mac_used_bytes"] as? Int == 7 && record["gpu_temp_c"] as? Double == 71.5)
        // Not measured is left out, not zero.
        #expect(record["cpu_temp_c"] == nil && record["thermal_level"] == nil)
        let mode = try FileManager.default.attributesOfItem(atPath: folder.appending(path: SampleLog.fileName).path)
        #expect(mode[.posixPermissions] as? Int == 0o600)
    }

    @Test func onlyAStowawayServerIsRead() {
        #expect(ServerReading(port: 8081, metrics: Data(#"{"object": "something"}"#.utf8)) == nil)
        #expect(ServerReading(port: 8081, metrics: Data("<html>".utf8)) == nil)
        // An old server gives less, and is still a server.
        #expect(ServerReading(port: 8081, metrics: Data(#"{"object": "stowaway.metrics"}"#.utf8))?.runID == nil)
    }

    @Test func itLeavesTheFileToAnotherProgramThatIsWriting() throws {
        let folder = Self.makeFolder()
        defer { try? FileManager.default.removeItem(at: folder) }
        let now = Date()
        var monitor = SampleLog(folder: folder)
        var app = SampleLog(folder: folder)
        #expect(try monitor.append([Self.sample()], now: now) == .written)
        #expect(try app.append([Self.sample()], now: now) == .leftToAnother)
        #expect(try monitor.append([Self.sample()], now: now) == .written)
        // The other one has stopped.
        #expect(try app.append([Self.sample()], now: now.addingTimeInterval(60)) == .written)
        #expect(try Self.records(folder).count == 3)
    }

    @Test func fullFilesAreSetAsideAndTheOldestGo() throws {
        let folder = Self.makeFolder()
        defer { try? FileManager.default.removeItem(at: folder) }
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try Data("mine".utf8).write(to: folder.appending(path: "server.jsonl"))
        var log = SampleLog(folder: folder)
        log.fileLimit = 1_000
        log.totalLimit = 3_000
        for second in 0..<12 {
            _ = try log.append([Self.sample()], now: Self.hour.addingTimeInterval(Double(second)))
        }
        let names = try FileManager.default.contentsOfDirectory(atPath: folder.path)
        let samples = names.filter { $0.hasPrefix("samples") }
        #expect((2...3).contains(samples.count))
        let sizes = try samples.map { try Data(contentsOf: folder.appending(path: $0)).count }
        #expect(sizes.reduce(0, +) <= 3_000 && sizes.allSatisfy { $0 <= 1_000 })
        #expect(try Data(contentsOf: folder.appending(path: "server.jsonl")) == Data("mine".utf8))
    }

    @Test func theSettingMovesTheRecordsOrTurnsThemOff() {
        #expect(SampleLog.place(["TINYTITAN_TELEMETRY_RECORDS": "off"]) == nil)
        #expect(SampleLog.place(["TINYTITAN_TELEMETRY_RECORDS": "/tmp/x"])?.path == "/tmp/x")
        #expect(SampleLog.place([:])?.path.hasSuffix("/.tinytitan/telemetry") == true)
    }

    @Test func nothingIsRecordedWithoutAServerOrWhenTurnedOff() async throws {
        let folder = Self.makeFolder()
        defer { try? FileManager.default.removeItem(at: folder) }
        let watch = MacWatch(recording: true, folder: folder, macmon: nil)
        await watch.note(MacReading(), servers: [], at: Self.hour)
        await watch.record(false)
        let server = try #require(ServerReading(port: 8081, metrics: Self.metrics))
        await watch.note(MacReading(), servers: [server], at: Self.hour)
        #expect(!FileManager.default.fileExists(atPath: folder.path))
        #expect(await watch.answer(following: nil).recording == .off)
        await watch.record(true)
        for second in 0..<130 {
            await watch.note(MacReading(), servers: [server], at: Self.hour.addingTimeInterval(Double(second)))
        }
        #expect(try Self.records(folder).count == 130)
        let answer = await watch.answer(following: 9_000)
        #expect(answer.recording == .on && answer.moments.count == MacWatch.kept && answer.servers.count == 1)
    }

    @Test func onlyTheUsualPortAndTheFollowedOneAreAsked() async {
        let watch = MacWatch(recording: false, folder: nil, macmon: nil)
        #expect(await watch.ports == [8081])
        _ = await watch.answer(following: 9_000)
        #expect(await watch.ports == [8081, 9_000])
        // The one followed before is let go, and nonsense changes nothing.
        _ = await watch.answer(following: 8081)
        _ = await watch.answer(following: 70_000)
        #expect(await watch.ports == [8081])
        // Switching to a remote host (`nil`) drops a previously followed local port.
        _ = await watch.answer(following: 9_001)
        #expect(await watch.ports == [8081, 9_001])
        _ = await watch.answer(following: nil)
        #expect(await watch.ports == [8081])
    }

    @Test func stopCancelsPollingTask() async {
        let watch = MacWatch(recording: false, folder: nil, macmon: nil)
        await watch.start()
        #expect(await watch.isPolling)
        watch.stop()
        #expect(await !watch.isPolling)
    }

    @Test func macmonLines() {
        let line = #"{"temp": {"cpu_temp_avg": 47.4, "gpu_temp_avg": 0}, "cpu_power": 1.5, "gpu_power": 0.1}"#
        #expect(Macmon.reading(line: Data(line.utf8)) == .init(cpuCelsius: 47.4, cpuWatts: 1.5, gpuWatts: 0.1))
        #expect(Macmon.reading(line: Data(#"{"temp": {"cpu_temp_avg": 0}}"#.utf8)) == nil)
        #expect(Macmon.reading(line: Data("not a reading".utf8)) == nil)
        #expect(Macmon(places: ["/nowhere/macmon"], interval: 1_000) == nil)
    }

    @Test func macmonRunsUntilStopped() async throws {
        let folder = Self.makeFolder()
        defer { try? FileManager.default.removeItem(at: folder) }
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let program = folder.appending(path: "macmon")
        try Data("""
            #!/bin/sh
            echo $$ > "$(dirname "$0")/pid"
            echo '{"temp": {"cpu_temp_avg": 50'
            echo '{"temp": {"cpu_temp_avg": 50, "gpu_temp_avg": 60}}'
            exec sleep 60
            """.utf8).write(to: program)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: program.path)
        let macmon = try #require(Macmon(places: [program.path], interval: 1_000))
        macmon.start()
        for _ in 0..<100 where macmon.latest() == nil { try await Task.sleep(for: .milliseconds(50)) }
        #expect(macmon.latest() == .init(cpuCelsius: 50, gpuCelsius: 60))
        // An old reading does not pass for the present one.
        #expect(macmon.latest(at: .now + .seconds(6)) == nil)
        let text = try String(contentsOf: folder.appending(path: "pid"), encoding: .utf8)
        let pid = try #require(Int32(text.trimmingCharacters(in: .whitespacesAndNewlines)))
        macmon.stop()
        for _ in 0..<100 where kill(pid, 0) == 0 { try await Task.sleep(for: .milliseconds(50)) }
        #expect(kill(pid, 0) != 0)
    }
}
