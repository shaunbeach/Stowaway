import Foundation
import Testing
import TinyTitanFormat

@testable import TinyTitan

/// An install may keep its n-gram table on another drive, named by an
/// `ngram_table.location` sidecar. The rules that keep that as strict as the
/// rest of an install: the install's own table wins, the named file must be a
/// regular file at an absolute path, and a link is never followed.
@Suite("n-gram table location")
struct NgramTableLocationTests {
    static func directory() throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("ngram-loc-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    @Test func theInstallsOwnTableWins() throws {
        let install = try Self.directory(), elsewhere = try Self.directory()
        defer { try? FileManager.default.removeItem(at: install); try? FileManager.default.removeItem(at: elsewhere) }
        try Data([1, 2]).write(to: install.appendingPathComponent("ngram_table.bin"))
        try Data([3, 4]).write(to: elsewhere.appendingPathComponent("t.bin"))
        try (elsewhere.path + "/t.bin").write(to: install.appendingPathComponent("ngram_table.location"),
                                             atomically: true, encoding: .utf8)
        #expect(try NgramTableLocation.resolve(installDirectory: install.path)
                == install.path + "/ngram_table.bin")
    }

    @Test func aSidecarNamesATableOnAnotherDrive() throws {
        let install = try Self.directory(), elsewhere = try Self.directory()
        defer { try? FileManager.default.removeItem(at: install); try? FileManager.default.removeItem(at: elsewhere) }
        let table = elsewhere.appendingPathComponent("model.ngram_table.bin").path
        try Data([3, 4]).write(to: URL(fileURLWithPath: table))
        try (table + "\n").write(to: install.appendingPathComponent("ngram_table.location"),
                                 atomically: true, encoding: .utf8)
        #expect(try NgramTableLocation.resolve(installDirectory: install.path) == table)
    }

    @Test func noTableAndNoSidecarIsNil() throws {
        let install = try Self.directory()
        defer { try? FileManager.default.removeItem(at: install) }
        #expect(try NgramTableLocation.resolve(installDirectory: install.path) == nil)
    }

    @Test func badSidecarsAreRefusedByName() throws {
        let install = try Self.directory(), elsewhere = try Self.directory()
        defer { try? FileManager.default.removeItem(at: install); try? FileManager.default.removeItem(at: elsewhere) }
        let real = elsewhere.appendingPathComponent("real.bin").path
        try Data([1]).write(to: URL(fileURLWithPath: real))
        let link = elsewhere.appendingPathComponent("link.bin").path
        try FileManager.default.createSymbolicLink(atPath: link, withDestinationPath: real)
        let sidecar = install.appendingPathComponent("ngram_table.location")
        let cases: [(String, NgramTableLocation.Failure)] = [
            ("relative/table.bin", .notAnAbsolutePath("relative/table.bin")),
            ("/Volumes/External/../etc/table.bin", .notAnAbsolutePath("/Volumes/External/../etc/table.bin")),
            (link, .notARegularFile(link)),
            (elsewhere.path, .notARegularFile(elsewhere.path)),
            (elsewhere.path + "/missing.bin", .notARegularFile(elsewhere.path + "/missing.bin")),
        ]
        for (content, failure) in cases {
            try content.write(to: sidecar, atomically: true, encoding: .utf8)
            #expect(throws: failure, "\(content)") {
                _ = try NgramTableLocation.resolve(installDirectory: install.path)
            }
        }
        try String(repeating: "/a", count: 3_000).write(to: sidecar, atomically: true, encoding: .utf8)
        #expect(throws: NgramTableLocation.Failure.unreadableSidecar(sidecar.path)) {
            _ = try NgramTableLocation.resolve(installDirectory: install.path)
        }
    }

    /// The reader refuses a link as the table itself, as the rest of an
    /// install's reads do.
    @Test func theReaderDoesNotFollowALink() throws {
        let dir = try Self.directory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let real = dir.appendingPathComponent("real.bin").path
        try Data(count: 64).write(to: URL(fileURLWithPath: real))
        let link = dir.appendingPathComponent("ngram_table.bin").path
        try FileManager.default.createSymbolicLink(atPath: link, withDestinationPath: real)
        #expect(throws: (any Error).self) { _ = try NgramTableReader(path: link, rowDim: 8, rowCount: 4) }
        _ = try NgramTableReader(path: real, rowDim: 8, rowCount: 4)
    }
}
