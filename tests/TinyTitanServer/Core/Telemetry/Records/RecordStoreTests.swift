import Foundation
import Testing

@testable import TinyTitan
@testable import TinyTitanServerCore

/// A new folder for one test, gone with it.
final class RecordFolder {
    let url = FileManager.default.temporaryDirectory
        .appending(path: "telemetry-records-\(UUID().uuidString)")

    deinit { try? FileManager.default.removeItem(at: url) }

    /// The records of every file whose name starts with `prefix`.
    func records(_ prefix: String = "server") throws -> [[String: Any]] {
        try files(prefix).flatMap { try lines(of: $0) }
    }

    func files(_ prefix: String = "server") throws -> [String] {
        try FileManager.default.contentsOfDirectory(atPath: url.path)
            .filter { $0.hasPrefix(prefix) }.sorted()
    }

    func lines(of name: String) throws -> [[String: Any]] {
        try String(contentsOf: url.appending(path: name), encoding: .utf8)
            .split(separator: "\n")
            .compactMap { try? JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any] }
    }
}

@Suite("Telemetry record store")
struct RecordStoreTests {
    private func run(_ id: String) -> Data { Data(#"{"record":"run","run_id":"\#(id)"}"#.utf8) }
    private func request(_ id: Int, of run: String) -> Data {
        Data(#"{"record":"request","request_id":"\#(id)","run_id":"\#(run)"}"#.utf8)
    }

    @Test func aRunIsWrittenOnceAheadOfItsRequests() throws {
        let folder = RecordFolder()
        let store = RecordStore(directory: folder.url)
        store.append(runID: "a", run: run("a"))
        for id in 0..<3 { store.append(runID: "a", run: run("a"), line: request(id, of: "a")) }
        store.append(runID: "b", run: run("b"), line: request(3, of: "b"))
        store.flush()
        let records = try folder.records()
        #expect(records.compactMap { $0["record"] as? String }
            == ["run", "request", "request", "request", "run", "request"])
    }

    @Test func onlyTheOwnerCanReadIt() throws {
        let folder = RecordFolder()
        let store = RecordStore(directory: folder.url)
        store.append(runID: "a", run: run("a"))
        store.flush()
        func mode(_ url: URL) throws -> Int? {
            try FileManager.default.attributesOfItem(atPath: url.path)[.posixPermissions] as? Int
        }
        #expect(try mode(folder.url) == 0o700)
        #expect(try mode(folder.url.appending(path: "server.jsonl")) == 0o600)
    }

    /// Every file must be readable without the others, as the oldest go first.
    @Test func everyFileHoldsTheRunOfItsRequestsAndTheTotalStaysUnderTheCap() throws {
        let folder = RecordFolder()
        let store = RecordStore(directory: folder.url, totalLimit: 4_000, fileLimit: 1_000)
        try FileManager.default.createDirectory(at: folder.url, withIntermediateDirectories: true)
        let others = ["samples.jsonl", "samples-20261201T000000Z.jsonl", "backfill.jsonl", "server-notes.jsonl"]
        for name in others { try Data("{}\n".utf8).write(to: folder.url.appending(path: name)) }

        for id in 0..<200 { store.append(runID: "a", run: run("a"), line: request(id, of: "a")) }
        store.flush()
        let files = try folder.files().filter { $0 != "server-notes.jsonl" }
        #expect(files.count > 2)
        var total = 0
        for name in files {
            let records = try folder.lines(of: name)
            #expect(records.first?["record"] as? String == "run")
            #expect(records.count { $0["record"] as? String == "run" } == 1)
            total += try Data(contentsOf: folder.url.appending(path: name)).count
        }
        #expect(total <= 4_000)
        // The newest are the ones kept, in order across the files.
        let kept = try files.sorted { $0.dropLast(6) < $1.dropLast(6) }
            .filter { $0 != "server.jsonl" }.flatMap { try folder.lines(of: $0) }
            + folder.lines(of: "server.jsonl")
        let ids = kept.compactMap { ($0["request_id"] as? String).flatMap(Int.init) }
        #expect(ids == Array((200 - ids.count)..<200))
        for name in others { #expect(FileManager.default.fileExists(atPath: folder.url.appending(path: name).path)) }
    }

    /// Two servers, one folder: no line is lost or cut, whoever rotates.
    @Test func twoServersShareAFolder() throws {
        let folder = RecordFolder()
        let stores = ["a", "b"].map { ($0, RecordStore(directory: folder.url, totalLimit: 1_000_000, fileLimit: 2_000)) }
        for id in 0..<150 {
            for (name, store) in stores { store.append(runID: name, run: run(name), line: request(id, of: name)) }
        }
        for (_, store) in stores { store.flush() }
        #expect(try folder.records().count { $0["record"] as? String == "request" } == 300)
        for name in try folder.files() {
            let records = try folder.lines(of: name)
            let text = try String(contentsOf: folder.url.appending(path: name), encoding: .utf8)
            #expect(text.split(separator: "\n").count == records.count)
            let runs = Set(records.filter { $0["record"] as? String == "run" }.compactMap { $0["run_id"] as? String })
            #expect(Set(records.compactMap { $0["run_id"] as? String }) == runs)
        }
    }

    @Test func aHalfLineOfAKilledServerCostsOnlyItself() throws {
        let folder = RecordFolder()
        try FileManager.default.createDirectory(at: folder.url, withIntermediateDirectories: true)
        try Data(#"{"record":"requ"#.utf8).write(to: folder.url.appending(path: "server.jsonl"))
        let store = RecordStore(directory: folder.url)
        store.append(runID: "a", run: run("a"), line: request(1, of: "a"))
        store.flush()
        #expect(try folder.records().count == 2)
    }

    @Test func aLinkInThePlaceOfTheFileIsNotFollowed() throws {
        let folder = RecordFolder()
        try FileManager.default.createDirectory(at: folder.url, withIntermediateDirectories: true)
        let target = folder.url.appending(path: "precious.txt")
        try Data("keep".utf8).write(to: target)
        try FileManager.default.createSymbolicLink(at: folder.url.appending(path: "server.jsonl"),
                                                   withDestinationURL: target)
        let store = RecordStore(directory: folder.url)
        store.append(runID: "a", run: run("a"))
        store.flush()
        #expect(try String(contentsOf: target, encoding: .utf8) == "keep")
    }
}
