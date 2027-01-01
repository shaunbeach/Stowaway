import Testing
import Foundation
import Metal
@testable import Stowaway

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

    @Test func streamingWriterAndReaderMatchPointerWriterAcrossKVGDNAndQSA() throws {
        let ctx = try MetalContext()
        let config = ArchConfig.qwen36_35B_A3B
        let kv = try KVCacheManager(device: ctx.device, config: config, maxContext: 512)
        let gdn = try GDNStateManager(device: ctx.device, config: config, slots: 1)
        let pos = 12
        for layer in 0..<config.kvLayersCount where kv.layerKind(layer) != .linear {
            for p in 0..<pos {
                let kSlot = kv.kSlot(layer: layer, position: p)
                let vSlot = kv.vSlot(layer: layer, position: p)
                memset(kSlot.buffer.contents() + kSlot.offset, Int32((layer * 7 + p) & 0xff), kv.stride(layer: layer))
                memset(vSlot.buffer.contents() + vSlot.offset, Int32((layer * 13 + p + 3) & 0xff), kv.stride(layer: layer))
            }
        }
        kv.advance(by: pos)
        var seed: UInt8 = 5
        for layer in 0..<config.stateLayerCount where gdn.isLinear(layer: layer) {
            fill(gdn.stateBuffer(layer: layer), seed: seed)
            fill(gdn.convTailBuffer(layer: layer), seed: seed &+ 53)
            seed &+= 11
        }

        let kvLengths = try kv.snapshotSegmentLengths(at: pos)
        let gdnLengths = gdn.snapshotSegmentLengths(precision: .q8_0)
        let total = (kvLengths + gdnLengths).reduce(0, +)

        // Build in-memory reference payload.
        var reference = Data(count: total)
        try reference.withUnsafeMutableBytes { raw in
            var used = try kv.writeSnapshotPayload(to: raw.baseAddress!, segmentLengths: kvLengths)
            used += try gdn.writeSnapshotPayload(
                to: raw.baseAddress! + used, segmentLengths: gdnLengths, precision: .q8_0)
            #expect(used == total)
        }

        // Stream directly to disk with F_NOCACHE + running SHA-256.
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("stowaway-stream-snapshot-\(UUID().uuidString).bin")
        defer { try? FileManager.default.removeItem(at: url) }
        let writer = try SnapshotStreamWriter(url: url)
        let streamedKV = try kv.writeSnapshotPayload(to: writer, segmentLengths: kvLengths)
        let streamedGDN = try gdn.writeSnapshotPayload(
            to: writer, segmentLengths: gdnLengths, precision: .q8_0)
        let finished = try writer.finish()
        #expect(streamedKV + streamedGDN == total)
        #expect(finished.bytesWritten == total)
        #expect(try Data(contentsOf: url) == reference)

        // Stream directly back into fresh KV + GDN managers and verify exact match.
        let kv2 = try KVCacheManager(device: ctx.device, config: config, maxContext: 512)
        let gdn2 = try GDNStateManager(device: ctx.device, config: config, slots: 1)
        let reader = try SnapshotStreamReader(url: url)
        try kv2.restoreSnapshot(position: pos, segmentLengths: kvLengths, from: reader)
        try gdn2.restoreSnapshot(segmentLengths: gdnLengths, from: reader, precision: .q8_0)
        let verifiedDigest = try reader.verifyAndFinish(
            expectedBytes: total, expectedSHA256: finished.sha256)
        #expect(verifiedDigest == finished.sha256)
        #expect(kv2.position == pos)

        var roundTripped = Data(count: total)
        try roundTripped.withUnsafeMutableBytes { raw in
            var used = try kv2.writeSnapshotPayload(to: raw.baseAddress!, segmentLengths: kvLengths)
            used += try gdn2.writeSnapshotPayload(
                to: raw.baseAddress! + used, segmentLengths: gdnLengths, precision: .q8_0)
            #expect(used == total)
        }
        #expect(roundTripped == reference)

        // Corrupt digest fails closed with checksumMismatch.
        let badReader = try SnapshotStreamReader(url: url)
        try kv2.restoreSnapshot(position: pos, segmentLengths: kvLengths, from: badReader)
        try gdn2.restoreSnapshot(segmentLengths: gdnLengths, from: badReader, precision: .q8_0)
        #expect(throws: InferenceStateSnapshotError.checksumMismatch(
            expected: "0000", actual: finished.sha256)) {
            _ = try badReader.verifyAndFinish(expectedBytes: total, expectedSHA256: "0000")
        }
    }
}
