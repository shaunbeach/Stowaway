import Testing
import Foundation
import Metal
@testable import TinyTitan

/// The pointer writers `captureInferenceState` uses for every family write the
/// same bytes, in the same order, as the `Data`-appending path the prompt
/// cache's restore was written against. Since 2026-12-07 a snapshot's payload
/// is always a mapping (returned to the system when freed); before, only
/// Inkling 2 took that path and Qwen4's malloc'd payloads stayed resident.
@Suite struct SnapshotPayloadWriterTests {

    /// Fills `length` bytes of `buffer` with a pattern that differs per
    /// buffer, so a swapped or misplaced segment cannot compare equal.
    private func fill(_ buffer: MTLBuffer, seed: UInt8) {
        let bytes = buffer.contents().assumingMemoryBound(to: UInt8.self)
        for i in 0..<buffer.length { bytes[i] = UInt8(truncatingIfNeeded: i &* 31) &+ seed }
    }

    @Test func gdnPointerWriterMatchesAppend() throws {
        let ctx = try MetalContext()
        let config = ArchConfig.qwen36_35B_A3B
        let gdn = try GDNStateManager(device: ctx.device, config: config, slots: 1)
        var seed: UInt8 = 1
        for layer in 0..<config.stateLayerCount where gdn.isLinear(layer: layer) {
            fill(gdn.stateBuffer(layer: layer), seed: seed)
            fill(gdn.convTailBuffer(layer: layer), seed: seed &+ 101)
            seed &+= 7
        }
        let lengths = gdn.snapshotSegmentLengths()
        #expect(!lengths.isEmpty)
        var appended = Data()
        try gdn.appendSnapshotPayload(to: &appended, segmentLengths: lengths)
        var written = Data(count: lengths.reduce(0, +))
        let count = try written.withUnsafeMutableBytes {
            try gdn.writeSnapshotPayload(to: $0.baseAddress!, segmentLengths: lengths)
        }
        #expect(count == appended.count)
        #expect(written == appended)
    }

    @Test func shortConvPointerWriterMatchesAppend() throws {
        let ctx = try MetalContext()
        let config = ArchConfig.lfm2_8B_A1B
        let conv = try ShortConvStateManager(device: ctx.device, config: config, slots: 1)
        let lengths = conv.snapshotSegmentLengths()
        #expect(!lengths.isEmpty)
        // Distinct contents per layer through the restore path, which writes
        // the same buffers the writers read.
        var source = Data(count: lengths.reduce(0, +))
        source.withUnsafeMutableBytes { raw in
            let bytes = raw.bindMemory(to: UInt8.self)
            for i in 0..<bytes.count { bytes[i] = UInt8(truncatingIfNeeded: i &* 13 &+ i / 4096) }
        }
        var offset = 0
        try source.withUnsafeBytes { try conv.restoreSnapshot(segmentLengths: lengths, bytes: $0, offset: &offset) }
        var appended = Data()
        try conv.appendSnapshotPayload(to: &appended, segmentLengths: lengths)
        var written = Data(count: lengths.reduce(0, +))
        let count = try written.withUnsafeMutableBytes {
            try conv.writeSnapshotPayload(to: $0.baseAddress!, segmentLengths: lengths)
        }
        #expect(count == appended.count)
        #expect(written == appended)
        #expect(appended == source)
    }

    @Test func writersRejectAForeignLayout() throws {
        let ctx = try MetalContext()
        let gdn = try GDNStateManager(device: ctx.device, config: .qwen36_35B_A3B, slots: 1)
        var scratch = Data(count: 64)
        #expect(throws: InferenceStateSnapshotError.self) {
            try scratch.withUnsafeMutableBytes {
                try gdn.writeSnapshotPayload(to: $0.baseAddress!, segmentLengths: [64])
            }
        }
    }
}
