import Foundation
import Metal
import Testing

@testable import TinyTitan

/// The counters `/v1/telemetry` reads agree with the streamer's own
/// statistics, and count the prefetches those leave out.
extension PreadExpertStreamerTests {
    @Test func telemetryCountsLookupsBytesAndSlots() throws {
        let url = try Self.writeSyntheticLayer()
        defer { try? FileManager.default.removeItem(at: url) }
        let device = try MetalContext().device
        let telemetry = LayerTelemetry(slots: 3, slotBytes: Self.expertStride)
        let streamer = try PreadExpertStreamer(
            layout: Self.makeLayout(path: url.path), device: device, slotCount: 3,
            cachePolicy: .lfu, elasticSlots: true, telemetry: telemetry)
        _ = try streamer.loadExpertsCached(experts: [0, 1])
        _ = try streamer.loadExpertsCached(experts: [1, 2])
        let statistics = streamer.statistics()
        #expect(telemetry.snapshot == LayerTelemetrySnapshot(
            hits: statistics.hits, misses: statistics.misses, demandBytesRead: statistics.bytesRead,
            activeSlots: 3))
        #expect(telemetry.snapshot.hits == 1 && telemetry.snapshot.misses == 3)

        // A prefetch is an SSD read, but no lookup.
        let buffer = try #require(device.makeBuffer(length: Self.expertStride))
        try streamer.beginPrefetch(experts: [3], destinations: [buffer.contents()]).wait()
        #expect(telemetry.snapshot.prefetchBytesRead == UInt64(Self.expertStride))
        #expect(telemetry.snapshot.demandBytesRead == statistics.bytesRead)
        // Prefill staging reads the same way, for a step that is waiting.
        try streamer.beginPrefetch(experts: [2], destinations: [buffer.contents()],
                                   purpose: .demand).wait()
        #expect(telemetry.snapshot.prefetchBytesRead == UInt64(Self.expertStride))
        #expect(telemetry.snapshot.demandBytesRead == statistics.bytesRead + UInt64(Self.expertStride))
        #expect(telemetry.snapshot.misses == 3)

        #expect(streamer.setRetiredSlots(2, minimumActive: 1) == 2)
        #expect(telemetry.snapshot.activeSlots == 1)
        #expect(ModelTelemetry(layers: [telemetry]).expertCacheBytes == Self.expertStride)
        #expect(streamer.setRetiredSlots(0, minimumActive: 1) == 0)
        #expect(telemetry.snapshot.activeSlots == 3)
    }
}
