import Foundation
import Metal
import Testing
@testable import TinyTitan

/// Compact rings: Inkling's sliding-window visits keep only their window
/// between prompt chunks and read each chunk against one shared ring laid out
/// as every ring used to be.
@Suite struct KVCacheCompactRingTests {
    private let cfg = ArchConfig.inkling2_mini
    private let ring = 0, full = 5

    private func manager(compact: Bool, slots: Int = 1,
                         device: MTLDevice) throws -> KVCacheManager {
        try KVCacheManager(device: device, config: cfg, maxContext: 16_384, slots: slots,
                           fp16RingEnabled: true, slidingWindow: cfg.slidingWindow,
                           maxPrefillChunkTokens: 4096, snapshotsKeepWindowOnly: true,
                           compactRings: compact)
    }

    @Test func onlyRingLayersShrink() throws {
        let device = try MetalContext().device
        let window = cfg.slidingWindow
        let compact = try manager(compact: true, device: device)
        let wide = try manager(compact: false, device: device)
        #expect(compact.usesCompactRings && !wide.usesCompactRings)
        #expect(compact.capacity(layer: ring) == window + KVCacheManager.compactRingMarginRows)
        #expect(compact.ringCapacity(layer: ring) == window + KVCacheManager.compactRingMarginRows)
        #expect(wide.capacity(layer: ring) == window + 4096)
        #expect(compact.prefillRingCapacity == window + 4096)
        #expect(compact.capacity(layer: full) == wide.capacity(layer: full))
        #expect(compact.ringCapacity(layer: full) == 0)
        #expect(wide.prefillRingBufferLength == 0)
    }

    /// Gemma 4's sliding layers take compact rings too (its 8-bit rows), and
    /// its full-attention layers stay linear.
    @Test func gemmaSlidingLayersGetCompactRings() throws {
        let gemma = ArchConfig.gemma4_26B_A4B
        #expect(KVCacheManager.usesCompactRings(family: .gemma4, environment: [:]))
        #expect(!KVCacheManager.usesCompactRings(family: .gemma4,
                                                 environment: ["TINYTITAN_COMPACT_RINGS": "0"]))
        #expect(!KVCacheManager.usesCompactRings(family: .qwen36, environment: [:]))
        let kv = try KVCacheManager(device: try MetalContext().device, config: gemma,
                                    maxContext: 16_384, fp16RingEnabled: true,
                                    precision: .int8, slidingWindow: gemma.slidingWindow,
                                    maxPrefillChunkTokens: 4096, compactRings: true)
        let sliding = try #require((0..<gemma.kvLayersCount).first { kv.layerKind($0) == .swa })
        let full = try #require((0..<gemma.kvLayersCount).first { kv.layerKind($0) == .full })
        #expect(kv.capacity(layer: sliding) == gemma.slidingWindow + KVCacheManager.compactRingMarginRows)
        #expect(kv.prefillRingCapacity == gemma.slidingWindow + 4096)
        #expect(kv.ringCapacity(layer: full) == 0)
    }

    /// The formula the server's memory budget uses agrees with what is
    /// allocated, shared ring included.
    @Test func worstCaseMatchesTheAllocatedLayout() throws {
        let device = try MetalContext().device
        let slots = 2
        let kv = try KVCacheManager(device: device, config: cfg, maxContext: 8_192, slots: slots,
                                    fp16RingEnabled: true, slidingWindow: cfg.slidingWindow,
                                    maxPrefillChunkTokens: 4096, compactRings: true)
        try kv.reserve(tokens: 8_192)
        var allocated = 2 * kv.prefillRingBufferLength
        for layer in 0..<cfg.kvLayersCount where kv.layerKind(layer) != .linear {
            allocated += kv.bufferLength(layer: layer) * 2
        }
        let predicted = KVCacheManager.worstCaseBytes(
            config: cfg, maxContext: 8_192, precision: .fp16, slots: slots,
            fp16RingEnabled: true, slidingWindow: cfg.slidingWindow,
            maxPrefillChunkTokens: 4096, compactRings: true)
        #expect(predicted == allocated)
    }

    /// Staging copies each window row to its place in the shared ring, and
    /// unstaging copies the window a chunk leaves behind back, across the wrap
    /// of both rings, for a slot that is not the first.
    @Test(arguments: [(0, 900), (700, 4096), (5000, 3000), (9100, 4096)])
    func transfersPutEveryRowWhereItsRingKeepsIt(_ start: Int, _ count: Int) throws {
        let ctx = try MetalContext()
        let slot = 1
        let kv = try manager(compact: true, slots: 2, device: ctx.device)
        let window = cfg.slidingWindow
        let ringCap = kv.capacity(layer: ring), sharedCap = kv.prefillRingCapacity
        let stride = kv.stride(layer: ring)
        func tag(_ key: Int, _ salt: Int) -> UInt8 { UInt8(truncatingIfNeeded: key &* 31 &+ salt) }
        let ringK = kv.keyBuffer(layer: ring, validTokenCount: 0).contents()
        let ringV = kv.valueBuffer(layer: ring, validTokenCount: 0).contents()
        let shared = kv.prefillRingViews(layer: ring, slot: slot, validTokenCount: 0)
        let sharedK = shared.key.buffer.contents() + shared.key.offset
        let sharedV = shared.value.buffer.contents() + shared.value.offset
        let ringBase = slot * ringCap * stride

        // The window before the chunk, where the compact ring keeps it.
        let staged = max(0, start - window)..<start
        for key in staged {
            memset(ringK + ringBase + (key % ringCap) * stride, Int32(tag(key, 1)), stride)
            memset(ringV + ringBase + (key % ringCap) * stride, Int32(tag(key, 2)), stride)
        }
        var cb = try #require(ctx.queue.makeCommandBuffer())
        try kv.encodeRingTransfer(commandBuffer: cb, layer: ring, slot: slot, keys: staged,
                                  toPrefillRing: true)
        cb.commit(); cb.waitUntilCompleted()
        for key in staged {
            #expect((sharedK + (key % sharedCap) * stride).load(as: UInt8.self) == tag(key, 1))
            #expect((sharedV + (key % sharedCap) * stride + stride - 1)
                .load(as: UInt8.self) == tag(key, 2))
        }

        // The chunk lands in the shared ring; its trailing window goes back.
        for key in start..<(start + count) {
            memset(sharedK + (key % sharedCap) * stride, Int32(tag(key, 3)), stride)
            memset(sharedV + (key % sharedCap) * stride, Int32(tag(key, 4)), stride)
        }
        let end = start + count
        let leftBehind = max(0, end - window)..<end
        cb = try #require(ctx.queue.makeCommandBuffer())
        try kv.encodeRingTransfer(commandBuffer: cb, layer: ring, slot: slot, keys: leftBehind,
                                  toPrefillRing: false)
        cb.commit(); cb.waitUntilCompleted()
        for key in leftBehind {
            let fromChunk = key >= start
            #expect((ringK + ringBase + (key % ringCap) * stride).load(as: UInt8.self)
                    == tag(key, fromChunk ? 3 : 1))
            #expect((ringV + ringBase + (key % ringCap) * stride + stride - 1).load(as: UInt8.self)
                    == tag(key, fromChunk ? 4 : 2))
        }
    }

    /// The snapshot format does not change: a compact ring's snapshot holds
    /// the same rows as a full ring's, so prompt-cache snapshots stay valid.
    @Test(arguments: [500, 1024, 1100, 5200, 9000])
    func snapshotLayoutIsUnchanged(_ position: Int) throws {
        let device = try MetalContext().device
        let compact = try manager(compact: true, device: device)
        let wide = try manager(compact: false, device: device)
        try compact.reserve(tokens: position); compact.advance(by: position)
        try wide.reserve(tokens: position); wide.advance(by: position)
        #expect(try compact.snapshotSegmentLengths(at: position)
                == wide.snapshotSegmentLengths(at: position))
    }
}
