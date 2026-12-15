import Foundation
import Testing
@testable import TinyTitan

@Suite("Standard error")
struct StandardErrorTests {
    /// `FileHandle.write(_:)` raises an exception here, which ends the process.
    @Test func aWriteThatFailsIsDropped() throws {
        let readOnly = try #require(FileHandle(forReadingAtPath: "/dev/null"))
        StandardError.write(Data("lost\n".utf8), to: readOnly)
    }

    @Test func aWriteThatSucceedsArrives() throws {
        let pipe = Pipe()
        StandardError.write(Data("kept\n".utf8), to: pipe.fileHandleForWriting)
        try pipe.fileHandleForWriting.close()
        #expect(try pipe.fileHandleForReading.readToEnd() == Data("kept\n".utf8))
    }
}
