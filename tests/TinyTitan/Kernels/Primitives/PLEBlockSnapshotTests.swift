import Testing
import Foundation
import Metal
@testable import TinyTitan

/// A prompt-cache snapshot carries the n-gram block's convolution window, so
/// a restored conversation's next token convolves with its own history.
@Suite("PLE block snapshot")
struct PLEBlockSnapshotTests {
    /// Qwen4's geometry: 2048-wide, four streams, kernel 4, dilation 3.
    private static func makeBlock() throws -> PLEBlock {
        try PLEBlock(context: try MetalContext(), dim: 2_048, streams: 4, embedDim: 2_048,
                     kernelSize: 4, dilation: 3)
    }

    @Test("The window is history rows of the wide residual")
    func windowBytes() throws {
        let block = try Self.makeBlock()
        #expect(block.history == 9)
        #expect(block.snapshotWindowBytes == 9 * 2_048 * 4 * 2)
    }

    @Test("A restored window is the one written back")
    func roundTrip() throws {
        let block = try Self.makeBlock()
        let count = block.snapshotWindowBytes / 2
        let window = (0..<count).map { Float16(Float($0 % 1_021) * 0.125) }
        window.withUnsafeBytes { block.restoreSnapshotWindow(from: $0.baseAddress!) }
        let back = UnsafeMutableRawPointer.allocate(byteCount: block.snapshotWindowBytes,
                                                    alignment: 16)
        defer { back.deallocate() }
        #expect(block.writeSnapshotWindow(to: back) == block.snapshotWindowBytes)
        let restored = Array(UnsafeBufferPointer(
            start: back.bindMemory(to: Float16.self, capacity: count), count: count))
        #expect(restored == window)

        // A reset clears it, as between completions.
        block.resetState()
        _ = block.writeSnapshotWindow(to: back)
        let cleared = UnsafeBufferPointer(
            start: back.bindMemory(to: Float16.self, capacity: count), count: count)
        #expect(cleared.allSatisfy { $0 == 0 })
    }
}
