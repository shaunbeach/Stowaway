import Testing
import Foundation
import Metal
@testable import Stowaway

/// Tests `GDNStateManager`'s per-slot layout. The delta-rule state and conv
/// tail are fixed-size per sequence, so batching multiplies them by `slots` and
/// puts each sequence's copy in its own region; at one slot every region is at
/// offset 0 exactly as before.
@Suite struct GDNStateManagerTests {

    private let config = ArchConfig.qwen36_35B_A3B

    private func makeManager(slots: Int) throws -> (MetalContext, GDNStateManager) {
        let ctx = try MetalContext()
        let gdn = try GDNStateManager(device: ctx.device, config: config, slots: slots)
        return (ctx, gdn)
    }

    /// A linear layer to address; the config interleaves them with KV layers.
    private func linearLayer(_ gdn: GDNStateManager) -> Int? {
        (0..<config.numLayers).first(where: { gdn.isLinear(layer: $0) })
    }

    /// One slot is exactly the pre-slot layout: region base 0 and buffers sized
    /// for a single sequence.
    @Test func oneSlotKeepsTheOriginalLayout() throws {
        let (_, gdn) = try makeManager(slots: 1)
        guard let layer = linearLayer(gdn) else {
            Issue.record("config has no linear-attention layer"); return
        }
        #expect(gdn.slots == 1)
        #expect(gdn.stateOffset(layer: layer, slot: 0) == 0)
        #expect(gdn.convTailOffset(layer: layer, slot: 0) == 0)
        #expect(gdn.stateBuffer(layer: layer).length == gdn.stateBytesPerLayer)
        #expect(gdn.convTailBuffer(layer: layer).length == gdn.convTailBytesPerLayer)
    }

    /// Each slot owns a disjoint region, one per-slot size apart.
    @Test func slotsGetDisjointRegions() throws {
        let (_, gdn) = try makeManager(slots: 3)
        guard let layer = linearLayer(gdn) else {
            Issue.record("config has no linear-attention layer"); return
        }
        #expect(gdn.stateBuffer(layer: layer).length == 3 * gdn.stateBytesPerLayer)
        #expect(gdn.convTailBuffer(layer: layer).length == 3 * gdn.convTailBytesPerLayer)
        for slot in 0..<3 {
            #expect(gdn.stateOffset(layer: layer, slot: slot)
                        == slot * gdn.stateBytesPerLayer)
            #expect(gdn.convTailOffset(layer: layer, slot: slot)
                        == slot * gdn.convTailBytesPerLayer)
            let state = gdn.stateSlot(layer: layer, slot: slot)
            let tail = gdn.convTailSlot(layer: layer, slot: slot)
            #expect(state.buffer === gdn.stateBuffer(layer: layer))
            #expect(state.offset == slot * gdn.stateBytesPerLayer)
            #expect(tail.offset == slot * gdn.convTailBytesPerLayer)
        }
    }

    /// Resetting one slot zeroes only that slot's state and tail.
    @Test func resettingOneSlotClearsOnlyThatSlot() throws {
        let (_, gdn) = try makeManager(slots: 2)
        guard let layer = linearLayer(gdn) else {
            Issue.record("config has no linear-attention layer"); return
        }
        let state = gdn.stateBuffer(layer: layer)
        let tail = gdn.convTailBuffer(layer: layer)
        memset(state.contents(), 0xFF, state.length)
        memset(tail.contents(), 0xFF, tail.length)

        gdn.reset(slot: 1)

        let statePtr = state.contents().bindMemory(to: UInt8.self, capacity: state.length)
        for i in 0..<gdn.stateBytesPerLayer {
            #expect(statePtr[i] == 0xFF, "slot 0 state byte \(i) was cleared")
            #expect(statePtr[gdn.stateBytesPerLayer + i] == 0,
                    "slot 1 state byte \(i) survived the reset")
        }
        let tailPtr = tail.contents().bindMemory(to: UInt8.self, capacity: tail.length)
        for i in 0..<gdn.convTailBytesPerLayer {
            #expect(tailPtr[i] == 0xFF, "slot 0 tail byte \(i) was cleared")
            #expect(tailPtr[gdn.convTailBytesPerLayer + i] == 0,
                    "slot 1 tail byte \(i) survived the reset")
        }
    }

    /// Q8_0 snapshot compression cuts Qwen4's 30-layer GDN snapshot base from
    /// ~64.4 MB (~61.4 MiB) down to ~18.2 MB (~17.3 MiB) while leaving live
    /// state buffers in FP32.
    @Test func q8SnapshotSizeReductionMatchesQwen4Geometry() throws {
        let (_, gdn) = try makeManager(slots: 1)
        let linearLayers = (0..<config.stateLayerCount).filter { gdn.isLinear(layer: $0) }.count
        #expect(linearLayers == 30)
        #expect(gdn.supportsQ8Snapshot)
        #expect(gdn.stateBytesPerLayer == 32 * 128 * 128 * 4)
        #expect(gdn.stateSnapshotBytesPerLayer(precision: .fp32) == 2_097_152)
        #expect(gdn.stateSnapshotBytesPerLayer(precision: .q8_0) == 557_056)

        let fp32Bytes = gdn.snapshotSegmentLengths(precision: .fp32).reduce(0, +)
        let q8Bytes = gdn.snapshotSegmentLengths(precision: .q8_0).reduce(0, +)
        #expect(fp32Bytes == 30 * (2_097_152 + 49_152))
        #expect(q8Bytes == 30 * (557_056 + 49_152))
        // ~61.4 MiB -> ~17.3 MiB (~71.8% reduction on GDN snapshot payload).
        #expect(Double(q8Bytes) / Double(fp32Bytes) < 0.29)
    }

    /// Capturing a Q8_0 GDN snapshot leaves live FP32 state untouched,
    /// round-trips S within Q8_0 quantization tolerance, keeps conv tails
    /// bit-exact FP16, and rejects mismatched precision on restore.
    @Test func q8SnapshotRoundTripsAndKeepsLiveStateFP32() throws {
        let (_, saver) = try makeManager(slots: 1)
        let stateCount = saver.stateBytesPerLayer / MemoryLayout<Float>.size
        var originalFirstLayer = [Float](repeating: 0, count: stateCount)
        var originalFirstTail = [UInt8](repeating: 0, count: saver.convTailBytesPerLayer)

        var layerIndex = 0
        for layer in 0..<config.stateLayerCount where saver.isLinear(layer: layer) {
            let state = saver.stateBuffer(layer: layer).contents()
                .assumingMemoryBound(to: Float.self)
            let tail = saver.convTailBuffer(layer: layer).contents()
                .assumingMemoryBound(to: UInt8.self)
            for i in 0..<stateCount {
                // Keep block 1 all zeros to verify zero-block handling; vary
                // dynamic range across blocks elsewhere.
                let block = i / GDNStateManager.q8BlockElements
                let val: Float
                if block == 1 {
                    val = 0
                } else {
                    let scale: Float = (block % 3 == 0) ? 12.0 : ((block % 3 == 1) ? 0.05 : 1.5)
                    let wave = Float(((i &* 17 &+ layerIndex &* 31) % 255) - 127) / 127.0
                    val = wave * scale
                }
                state[i] = val
                if layerIndex == 0 { originalFirstLayer[i] = val }
            }
            for i in 0..<saver.convTailBytesPerLayer {
                let b = UInt8(truncatingIfNeeded: i &* 29 &+ layerIndex &* 13 &+ 7)
                tail[i] = b
                if layerIndex == 0 { originalFirstTail[i] = b }
            }
            layerIndex += 1
        }

        let q8Lengths = saver.snapshotSegmentLengths(precision: .q8_0)
        var appended = Data()
        try saver.appendSnapshotPayload(to: &appended, segmentLengths: q8Lengths, precision: .q8_0)
        var written = Data(count: q8Lengths.reduce(0, +))
        let bytesWritten = try written.withUnsafeMutableBytes { raw in
            try saver.writeSnapshotPayload(to: raw.baseAddress!, segmentLengths: q8Lengths,
                                           precision: .q8_0)
        }
        #expect(bytesWritten == appended.count)
        #expect(written == appended)

        // Live FP32 state in saver must remain bit-exact after Q8_0 snapshot write.
        let firstLayer = try #require(linearLayer(saver))
        let livePtr = saver.stateBuffer(layer: firstLayer).contents()
            .assumingMemoryBound(to: Float.self)
        for i in 0..<stateCount {
            #expect(livePtr[i].bitPattern == originalFirstLayer[i].bitPattern)
        }

        // Restoring into a fresh manager unpacks Q8_0 -> FP32 accurately.
        let (_, receiver) = try makeManager(slots: 1)
        var offset = 0
        try written.withUnsafeBytes { bytes in
            try receiver.restoreSnapshot(segmentLengths: q8Lengths, bytes: bytes,
                                         offset: &offset, precision: .q8_0)
        }
        #expect(offset == written.count)
        #expect(receiver.stateBuffer(layer: firstLayer).length == receiver.stateBytesPerLayer)

        let restoredState = receiver.stateBuffer(layer: firstLayer).contents()
            .assumingMemoryBound(to: Float.self)
        let blocks = stateCount / GDNStateManager.q8BlockElements
        for block in 0..<blocks {
            let base = block * GDNStateManager.q8BlockElements
            var blockMax: Float = 0
            for i in 0..<GDNStateManager.q8BlockElements {
                blockMax = max(blockMax, abs(originalFirstLayer[base + i]))
            }
            // Theoretical max error: half-step (blockMax / 254) + FP16 scale rounding.
            let tol = blockMax == 0 ? 0 : (blockMax / 254.0 + blockMax * 1.5e-3 + 1e-6)
            for i in 0..<GDNStateManager.q8BlockElements {
                let got = restoredState[base + i]
                let expected = originalFirstLayer[base + i]
                #expect(got.isFinite)
                #expect(abs(got - expected) <= tol,
                        "block \(block) idx \(i): got \(got) expected \(expected) tol \(tol)")
            }
        }
        let restoredTail = receiver.convTailBuffer(layer: firstLayer).contents()
            .assumingMemoryBound(to: UInt8.self)
        for i in 0..<receiver.convTailBytesPerLayer {
            #expect(restoredTail[i] == originalFirstTail[i])
        }

        // Mismatched precision on restore is rejected fail-closed.
        var badOffset = 0
        #expect(throws: InferenceStateSnapshotError.invalidLayout) {
            try written.withUnsafeBytes { bytes in
                try receiver.restoreSnapshot(segmentLengths: q8Lengths, bytes: bytes,
                                             offset: &badOffset, precision: .fp32)
            }
        }
    }

    /// Descriptor metadata lets restore auto-detect FP32 vs Q8_0 across
    /// serialized JSON without needing the restore-side CLI flag to match.
    @Test func descriptorAutoDetectsFP32AndQ8OnRestore() throws {
        let (_, saver) = try makeManager(slots: 1)
        let firstLayer = try #require(linearLayer(saver))
        let state = saver.stateBuffer(layer: firstLayer).contents()
            .assumingMemoryBound(to: Float.self)
        state[0] = 3.25
        state[31] = -1.75

        for precision in [GDNSnapshotPrecision.fp32, .q8_0] {
            let lengths = saver.snapshotSegmentLengths(precision: precision)
            var payload = Data()
            try saver.appendSnapshotPayload(to: &payload, segmentLengths: lengths,
                                            precision: precision)
            let descriptor = InferenceStateSnapshotDescriptor(
                position: 4, kvSegmentLengths: [], gdnSegmentLengths: lengths,
                payloadBytes: payload.count, gdnStateFormat: precision.label)
            let encoded = try JSONEncoder().encode(descriptor)
            let decoded = try JSONDecoder().decode(InferenceStateSnapshotDescriptor.self,
                                                   from: encoded)
            let detected = try #require(decoded.resolvedGDNSnapshotPrecision)
            #expect(detected == precision)

            let (_, receiver) = try makeManager(slots: 1)
            var offset = 0
            try payload.withUnsafeBytes { bytes in
                try receiver.restoreSnapshot(segmentLengths: decoded.gdnSegmentLengths,
                                             bytes: bytes, offset: &offset, precision: detected)
            }
            #expect(offset == payload.count)
            let restored = receiver.stateBuffer(layer: firstLayer).contents()
                .assumingMemoryBound(to: Float.self)
            let tol: Float = precision == .fp32 ? 0 : 0.03
            #expect(abs(restored[0] - 3.25) <= tol)
            #expect(abs(restored[31] - (-1.75)) <= tol)
        }
    }
}
