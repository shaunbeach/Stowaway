import Testing
import Foundation
import Metal
@testable import Stowaway

/// KV storage grows on demand instead of reserving `maxContext`.
///
/// Reserving the maximum cost throughput even when unused: at 262144 tokens a
/// full reservation is 512 MiB per layer and 20 GiB across 40, and on a 24 GB
/// machine the same 25-token prompt measured 13.80 s of decode at maxContext 8192
/// against 22.44 s at 262144. What these tests protect is the part that could go
/// wrong silently -- growth must carry the existing KV forward, or a long
/// conversation would keep generating from subtly corrupted history.
@Suite struct KVCacheGrowthTests {
    private static func make(maxContext: Int) throws -> KVCacheManager? {
        guard let device = MTLCreateSystemDefaultDevice() else { return nil }
        return try KVCacheManager(device: device,
                                  config: .qwen36_35B_A3B,
                                  maxContext: maxContext)
    }

    /// Qwen 3.6 interleaves linear-attention layers, which hold a page-sized
    /// placeholder and a capacity of zero. Growth only concerns the full layers,
    /// so every test has to find one rather than assume layer 0.
    private static func fullLayer(_ kv: KVCacheManager) -> Int? {
        (0..<ArchConfig.qwen36_35B_A3B.numLayers)
            .first { kv.layerKind($0) == .full }
    }

    /// The whole point: a large advertised limit must not be allocated up front.
    @Test func initialCapacityIgnoresALargeMaxContext() throws {
        guard let kv = try Self.make(maxContext: 262_144) else { return }
        guard let L = Self.fullLayer(kv) else { return }
        #expect(kv.capacity(layer: L) == KVCacheManager.initialCapacityTokens)
        #expect(kv.capacity(layer: L) < 262_144)
    }

    /// A view past the grown capacity would let a kernel write beyond the
    /// buffer (SimdPartialAttentionTests once filled 20,000 rows into 8,192
    /// and got answers that depended on the tests before it). Debug builds
    /// stop it at the view; after `reserve` the same view is fine.
    @Test func aViewPastTheCapacityTrapsUntilReserved() async throws {
        await #expect(processExitsWith: .failure) {
            guard let device = MTLCreateSystemDefaultDevice(),
                  let kv = try? KVCacheManager(device: device, config: .qwen36_35B_A3B,
                                               maxContext: 20_000),
                  let L = (0..<ArchConfig.qwen36_35B_A3B.numLayers)
                    .first(where: { kv.layerKind($0) == .full }) else { exit(1) }
            _ = kv.keyView(layer: L, validTokenCount: 20_000)
        }
        guard let kv = try Self.make(maxContext: 20_000), let L = Self.fullLayer(kv) else { return }
        try kv.reserve(tokens: 20_000)
        #expect(kv.keyView(layer: L, validTokenCount: 20_000).validTokenCount == 20_000)
    }

    @Test func smallMaxContextIsNotRoundedUp() throws {
        guard let kv = try Self.make(maxContext: 1_024) else { return }
        guard let L = Self.fullLayer(kv) else { return }
        #expect(kv.capacity(layer: L) == 1_024)
    }

    @Test func reserveGrowsByDoublingAndStopsAtMaxContext() throws {
        guard let kv = try Self.make(maxContext: 262_144) else { return }
        guard let L = Self.fullLayer(kv) else { return }
        let start = kv.capacity(layer: L)
        try kv.reserve(tokens: start + 1)
        #expect(kv.capacity(layer: L) == start * 2)
        try kv.reserve(tokens: 262_144)
        #expect(kv.capacity(layer: L) == 262_144)
        // Asking past the ceiling must clamp, not overshoot or throw.
        try kv.reserve(tokens: 999_999)
        #expect(kv.capacity(layer: L) == 262_144)
    }

    @Test func reserveBelowCurrentCapacityIsANoOp() throws {
        guard let kv = try Self.make(maxContext: 262_144) else { return }
        guard let L = Self.fullLayer(kv) else { return }
        let before = kv.capacity(layer: L)
        let buffer = kv.kSlot(layer: L, position: 0).buffer
        try kv.reserve(tokens: 8)
        #expect(kv.capacity(layer: L) == before)
        // Same buffer object: a needless reallocation would discard live KV.
        #expect(kv.kSlot(layer: L, position: 0).buffer === buffer)
    }

    /// The failure this exists to catch: growth that loses history.
    @Test func growthPreservesWrittenTokens() throws {
        guard let kv = try Self.make(maxContext: 262_144) else { return }
        guard let L = Self.fullLayer(kv) else { return }
        let stride = kv.stride(layer: L)
        let start = kv.capacity(layer: L)
        // Write a recognisable byte per token across the first 64 positions.
        for position in 0..<64 {
            let slot = kv.kSlot(layer: L, position: position)
            slot.buffer.contents().advanced(by: slot.offset)
                .assumingMemoryBound(to: UInt8.self)
                .pointee = UInt8(position % 251)
            kv.advance(by: 1)
        }
        try kv.reserve(tokens: start + 1)
        #expect(kv.capacity(layer: L) == start * 2)
        for position in 0..<64 {
            let slot = kv.kSlot(layer: L, position: position)
            let byte = slot.buffer.contents().advanced(by: slot.offset)
                .assumingMemoryBound(to: UInt8.self).pointee
            #expect(byte == UInt8(position % 251),
                    "token \(position) lost across growth")
        }
        #expect(kv.stride(layer: L) == stride, "stride must not change")
    }

    @Test func repeatedReserveIsIdempotent() throws {
        guard let kv = try Self.make(maxContext: 262_144) else { return }
        guard let L = Self.fullLayer(kv) else { return }
        try kv.reserve(tokens: 20_000)
        let capacity = kv.capacity(layer: L)
        let buffer = kv.kSlot(layer: L, position: 0).buffer
        try kv.reserve(tokens: 20_000)
        #expect(kv.capacity(layer: L) == capacity)
        #expect(kv.kSlot(layer: L, position: 0).buffer === buffer)
    }

    /// Past 32k the store grows in 16k steps, not by doubling: a store that
    /// doubled to 131k for a 77.6k-token Inkling run held 4.2 GiB of K/V
    /// where 2.5 GiB would have done.
    @Test func growthStepsPastTheDoublingLimit() throws {
        guard let kv = try Self.make(maxContext: 262_144) else { return }
        guard let L = Self.fullLayer(kv) else { return }
        try kv.reserve(tokens: 20_000)
        #expect(kv.capacity(layer: L) == 32_768)
        try kv.reserve(tokens: 32_769)
        #expect(kv.capacity(layer: L) == 49_152)
        try kv.reserve(tokens: 77_570)
        #expect(kv.capacity(layer: L) == 81_920)
        #expect(KVCacheManager.capacity(toHold: 300_000, maxContext: 262_144) == 262_144)
        #expect(KVCacheManager.capacity(toHold: 5, maxContext: 1_024) == 1_024)
    }

    /// Writes a recognisable byte for each of the first `count` positions.
    private static func stamp(_ kv: KVCacheManager, layer: Int, count: Int) {
        for position in 0..<count {
            let slot = kv.kSlot(layer: layer, position: position)
            slot.buffer.contents().advanced(by: slot.offset)
                .assumingMemoryBound(to: UInt8.self).pointee = UInt8(position % 251)
            kv.advance(by: 1)
        }
    }

    /// A client that trims its context (Arc compacting back to 13k) starts the
    /// next request far below the grown store; the store shrinks to fit and
    /// keeps every live row.
    @Test func aTrimShrinksTheStoreAndKeepsLiveRows() throws {
        guard let kv = try Self.make(maxContext: 262_144) else { return }
        guard let L = Self.fullLayer(kv) else { return }
        try kv.reserve(tokens: 80_000)
        #expect(kv.capacity(layer: L) == 81_920)
        Self.stamp(kv, layer: L, count: 64)
        try kv.reserve(tokens: 64 + 4_096)
        #expect(kv.capacity(layer: L) == KVCacheManager.initialCapacityTokens)
        for position in 0..<64 {
            let slot = kv.kSlot(layer: L, position: position)
            let byte = slot.buffer.contents().advanced(by: slot.offset)
                .assumingMemoryBound(to: UInt8.self).pointee
            #expect(byte == UInt8(position % 251), "token \(position) lost across the shrink")
        }
    }

    /// Ordinary turns never shrink and regrow: less than 32k of spare room is
    /// kept, and a store never shrinks below a slot's cursor.
    @Test func noShrinkWithoutSlackOrBelowALiveCursor() throws {
        guard let kv = try Self.make(maxContext: 262_144) else { return }
        guard let L = Self.fullLayer(kv) else { return }
        try kv.reserve(tokens: 60_000)
        let buffer = kv.kSlot(layer: L, position: 0).buffer
        try kv.reserve(tokens: 40_000)
        #expect(kv.capacity(layer: L) == 65_536)
        #expect(kv.kSlot(layer: L, position: 0).buffer === buffer)
        // A cursor at 60k pins the store even when asked for a little.
        kv.advance(by: 60_000)
        try kv.reserve(tokens: 10)
        #expect(kv.capacity(layer: L) == 65_536)
    }

    /// A new conversation gives back what the last one grew.
    @Test func resetShrinksAGrownStore() throws {
        guard let kv = try Self.make(maxContext: 262_144) else { return }
        guard let L = Self.fullLayer(kv) else { return }
        try kv.reserve(tokens: 100_000)
        kv.advance(by: 100_000)
        kv.reset()
        #expect(kv.position == 0)
        #expect(kv.capacity(layer: L) == KVCacheManager.initialCapacityTokens)
    }

    /// A replaced store is emptied once the queue is done with it, even while
    /// something still holds the object: under the server's prompt cache the
    /// 8k-48k stores of an 80k-token prompt otherwise stayed resident until
    /// the request ended.
    @Test func aReplacedStoreIsEmptiedWhileStillReferenced() throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue(),
              let kv = try Self.make(maxContext: 262_144),
              let L = Self.fullLayer(kv) else { return }
        kv.retireQueue = queue
        let old = kv.kSlot(layer: L, position: 0).buffer
        try kv.reserve(tokens: KVCacheManager.initialCapacityTokens + 1)
        #expect(kv.kSlot(layer: L, position: 0).buffer !== old)
        // A marker after the retire blit: once it completes, so has the retire.
        let marker = queue.makeCommandBuffer()
        marker?.commit()
        marker?.waitUntilCompleted()
        var state = MTLPurgeableState.nonVolatile
        for _ in 0..<200 {
            state = old.setPurgeableState(.keepCurrent)
            if state == .empty { break }
            Thread.sleep(forTimeInterval: 0.01)
        }
        #expect(state == .empty)
        #expect(kv.kSlot(layer: L, position: 0).buffer.setPurgeableState(.keepCurrent) != .empty)
    }

    /// Synchronous purge on resize: once `reserve` finishes draining
    /// `retireQueue` and copying each layer, every replaced K and V buffer is
    /// already `.empty` on return — peak memory spikes by one layer instead of
    /// all layers at once.
    @Test func reservePurgesReplacedLayersSynchronously() throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue(),
              let kv = try Self.make(maxContext: 262_144) else { return }
        kv.retireQueue = queue
        let fullLayers = (0..<ArchConfig.qwen36_35B_A3B.numLayers)
            .filter { kv.layerKind($0) == .full }
        #expect(fullLayers.count > 1)
        let oldBuffers = fullLayers.flatMap { layer in
            [kv.kSlot(layer: layer, position: 0).buffer,
             kv.vSlot(layer: layer, position: 0).buffer]
        }
        try kv.reserve(tokens: KVCacheManager.initialCapacityTokens + 1)
        for old in oldBuffers {
            #expect(old.setPurgeableState(.keepCurrent) == .empty)
        }
    }
}
