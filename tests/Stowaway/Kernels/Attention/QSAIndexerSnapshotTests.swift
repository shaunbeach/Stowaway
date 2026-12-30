import Testing
import Foundation
import Metal
@testable import Stowaway

/// A prompt-cache snapshot carries the indexer's key caches, so a restored
/// Qwen4 conversation ranks the same blocks a live one would.
@Suite("QSA indexer snapshot")
struct QSAIndexerSnapshotTests {
    private static let headDim = 128
    private static let config = SparseIndexerConfig(
        numHeads: 4, numKVHeads: 1, headDim: headDim,
        budget: 64, compressRatio: 4)

    private static func makeIndexer(capacity: Int = 100_000) throws -> QSAIndexer {
        try QSAIndexer(context: try MetalContext(), config: config,
                       ropeTheta: 10_000_000, rotaryDim: 64, capacity: capacity)
    }

    /// A payload as `snapshotSegmentLengths` lays it out, every fp16 value
    /// distinct per layer and per cache so a swapped or shifted copy shows.
    private static func payload(position: Int, layers: [Int], lengths: [Int]) -> Data {
        var data = Data()
        for (index, layer) in layers.enumerated() {
            for (cache, length) in [(0, lengths[2 * index]), (1, lengths[2 * index + 1])] {
                let values = (0..<length / 2).map {
                    Float16(Float(($0 + 31 * layer + 7 * cache) % 2039) * 0.25)
                }
                values.withUnsafeBytes { data.append(contentsOf: $0) }
            }
        }
        return data
    }

    private static func roundTrip(position: Int, layers: [Int]) throws {
        let source = try makeIndexer()
        let lengths = try source.snapshotSegmentLengths(at: position, layers: layers)
        let rawRows = position % 4
        let blocks = (position + 3) / 4
        #expect(lengths == layers.flatMap { _ in [rawRows * headDim * 2, blocks * headDim * 2] })
        let data = payload(position: position, layers: layers, lengths: lengths)

        var offset = 0
        try data.withUnsafeBytes {
            try source.restoreSnapshot(position: position, layers: layers,
                                       segmentLengths: lengths, bytes: $0, offset: &offset)
        }
        #expect(offset == data.count)
        #expect(source.snapshotLayers == layers.sorted())
        #expect(source.reservedTokens >= position)

        // What was restored is read back byte for byte.
        let back = UnsafeMutableRawPointer.allocate(byteCount: data.count, alignment: 16)
        defer { back.deallocate() }
        let written = try source.writeSnapshotPayload(to: back, position: position,
                                                      layers: layers, segmentLengths: lengths)
        #expect(written == data.count)
        #expect(Data(bytes: back, count: written) == data)

        // And it is what the attention reads: partial-block raw rows and pooled blocks.
        let first = layers[0]
        if rawRows > 0 {
            let partialStart = (position / 4) * 4
            let row = try #require(source.debugRawKeyRow(layer: first, position: partialStart))
            let expectedRaw: [Float] = (0..<5).map { (i: Int) -> Float in
                Float(Float16(Float((i + 31 * first) % 2039) * 0.25))
            }
            #expect(Array(row.prefix(5)) == expectedRaw)
        }
        let pooled = try #require(source.debugPooled(layer: first, blocks: blocks))
        let expectedPooled = Float(Float16(Float((31 * first + 7) % 2039) * 0.25))
        #expect(pooled[0] == expectedPooled)
    }

    @Test("A snapshot round-trips across partial, ring-end and exact-boundary blocks")
    func roundTripPartialBlock() throws {
        // 1027 -> partial block at ring slots 0..2; 1023 -> ring slots 60..62;
        // 1024 -> exact block boundary (0 raw bytes).
        for position in [1_023, 1_024, 1_027] {
            try Self.roundTrip(position: position, layers: [3, 7, 11])
        }
    }

    @Test("Restoring past the initial size grows the caches first")
    func roundTripPastInitialSize() throws {
        try Self.roundTrip(position: 9_001, layers: [3, 39])
    }

    @Test("Restore drops the previous sequence's layers")
    func restoreReplacesLayers() throws {
        let indexer = try Self.makeIndexer()
        _ = try indexer.rawKeyDestination(layer: 5, startPosition: 0)
        let lengths = try indexer.snapshotSegmentLengths(at: 64, layers: [3])
        let data = Self.payload(position: 64, layers: [3], lengths: lengths)
        var offset = 0
        try data.withUnsafeBytes {
            try indexer.restoreSnapshot(position: 64, layers: [3],
                                        segmentLengths: lengths, bytes: $0, offset: &offset)
        }
        #expect(indexer.snapshotLayers == [3])
    }

    @Test("A layout that does not fit (including pre-compact full-raw snapshots) is refused")
    func mismatchedLayoutThrows() throws {
        let indexer = try Self.makeIndexer()
        let lengths = try indexer.snapshotSegmentLengths(at: 64, layers: [3])
        let data = Self.payload(position: 64, layers: [3], lengths: lengths)
        var offset = 0
        // Lengths for another position.
        #expect(throws: InferenceStateSnapshotError.self) {
            try data.withUnsafeBytes {
                try indexer.restoreSnapshot(position: 65, layers: [3],
                                            segmentLengths: lengths, bytes: $0, offset: &offset)
            }
        }
        // A legacy full-raw layout (64 raw rows instead of 0) is refused cleanly.
        let legacyLengths = [64 * Self.headDim * 2, 16 * Self.headDim * 2]
        let legacyData = Self.payload(position: 64, layers: [3], lengths: legacyLengths)
        offset = 0
        #expect(throws: InferenceStateSnapshotError.self) {
            try legacyData.withUnsafeBytes {
                try indexer.restoreSnapshot(position: 64, layers: [3],
                                            segmentLengths: legacyLengths, bytes: $0, offset: &offset)
            }
        }
        // A payload shorter than its lengths.
        offset = 0
        #expect(throws: InferenceStateSnapshotError.self) {
            try data.prefix(data.count - 2).withUnsafeBytes {
                try indexer.restoreSnapshot(position: 64, layers: [3],
                                            segmentLengths: lengths, bytes: $0, offset: &offset)
            }
        }
        // No layers at all.
        offset = 0
        #expect(throws: InferenceStateSnapshotError.self) {
            try data.withUnsafeBytes {
                try indexer.restoreSnapshot(position: 64, layers: [],
                                            segmentLengths: [], bytes: $0, offset: &offset)
            }
        }
    }

    /// Builds deterministic BF16 identity projection & unit norm weights so
    /// GPU pooling/norm/rope runs identically across chunked prefill, decode,
    /// snapshot restore and speculative rollback.
    private static func makeIdentityWeights(device: MTLDevice) throws -> QSAIndexer.Weights {
        let oneBF16 = UInt16(0x3F80)
        var eye = [UInt16](repeating: 0, count: headDim * headDim)
        for i in 0..<headDim { eye[i * headDim + i] = oneBF16 }
        let keyBuf = try #require(eye.withUnsafeBytes {
            device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)
        })
        let normVals = [UInt16](repeating: oneBF16, count: headDim)
        let normBuf = try #require(normVals.withUnsafeBytes {
            device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)
        })
        let keyView = TensorView(
            buffer: keyBuf, offset: 0, length: UInt64(keyBuf.length),
            scaleOffset: 0, scaleLength: 0, biasOffset: 0, biasLength: 0,
            shape: (UInt32(headDim), UInt32(headDim), 1, 1), dtype: 1)
        let normView = TensorView(
            buffer: normBuf, offset: 0, length: UInt64(normBuf.length),
            scaleOffset: 0, scaleLength: 0, biasOffset: 0, biasLength: 0,
            shape: (UInt32(headDim), 1, 1, 1), dtype: 1)
        return QSAIndexer.Weights(queryProjection: keyView, keyProjection: keyView,
                                  queryNorm: normView, keyNorm: normView)
    }

    private static func rawRows(count: Int) -> [Float16] {
        (0..<(count * headDim)).map { idx in
            let row = idx / headDim
            let col = idx % headDim
            return Float16(Float(((row * 37 + col * 13 + 5) % 97) - 48) * 0.03)
        }
    }

    private static func prefillChunk(_ indexer: QSAIndexer, ctx: MetalContext,
                                     weights: QSAIndexer.Weights, layer: Int,
                                     allRaw: [Float16], start: Int, count: Int) throws {
        let dest = try indexer.rawKeyDestination(layer: layer, startPosition: start, tokens: count)
        let slice = Array(allRaw[(start * headDim)..<((start + count) * headDim)])
        slice.withUnsafeBytes { src in
            _ = memcpy(dest.buffer.contents() + dest.offset, src.baseAddress!, src.count)
        }
        let cb = try #require(ctx.queue.makeCommandBuffer())
        try indexer.encodePoolPrefill(commandBuffer: cb, weights: weights, layer: layer,
                                      startPosition: start, tokens: count, eps: 1e-6)
        cb.commit()
        cb.waitUntilCompleted()
        #expect(cb.status == .completed)
    }

    private static func pooledBits(_ indexer: QSAIndexer, layer: Int, blocks: Int) throws -> [UInt16] {
        let pool = try #require(indexer.debugLayerBuffers(layer: layer)).pooled
        let ptr = pool.contents().bindMemory(to: UInt16.self, capacity: blocks * headDim)
        return Array(UnsafeBufferPointer(start: ptr, count: blocks * headDim))
    }

    @Test("Chunked prefill straddling blocks and ring wraps matches single-shot prefill bit-identically")
    func chunkedPrefillRingMatchesSingleShot() throws {
        let ctx = try MetalContext()
        let weights = try Self.makeIdentityWeights(device: ctx.device)
        let total = 140 // > 2x rawRingCapacity (64), 35 blocks
        let blocks = (total + 3) / 4
        let raw = Self.rawRows(count: total)

        let ref = try QSAIndexer(context: ctx, config: Self.config,
                                 ropeTheta: 10_000_000, rotaryDim: 64, capacity: 512)
        try Self.prefillChunk(ref, ctx: ctx, weights: weights, layer: 3,
                              allRaw: raw, start: 0, count: total)

        // Split across mid-block and ring-wrap boundaries (64, 128).
        let chunked = try QSAIndexer(context: ctx, config: Self.config,
                                     ropeTheta: 10_000_000, rotaryDim: 64, capacity: 512)
        for (start, count) in [(0, 13), (13, 49), (62, 5), (67, 63), (130, 10)] {
            try Self.prefillChunk(chunked, ctx: ctx, weights: weights, layer: 3,
                                  allRaw: raw, start: start, count: count)
        }
        #expect(try Self.pooledBits(chunked, layer: 3, blocks: blocks)
                == Self.pooledBits(ref, layer: 3, blocks: blocks))
    }

    @Test("Mid-block snapshot restore continues prefill bit-identically")
    func snapshotRestoreContinuesMidBlock() throws {
        let ctx = try MetalContext()
        let weights = try Self.makeIdentityWeights(device: ctx.device)
        let total = 140
        let split = 130 // block 32 has 2 tokens (128, 129)
        let blocks = (total + 3) / 4
        let raw = Self.rawRows(count: total)

        let ref = try QSAIndexer(context: ctx, config: Self.config,
                                 ropeTheta: 10_000_000, rotaryDim: 64, capacity: 512)
        try Self.prefillChunk(ref, ctx: ctx, weights: weights, layer: 3,
                              allRaw: raw, start: 0, count: total)

        let producer = try QSAIndexer(context: ctx, config: Self.config,
                                      ropeTheta: 10_000_000, rotaryDim: 64, capacity: 512)
        try Self.prefillChunk(producer, ctx: ctx, weights: weights, layer: 3,
                              allRaw: raw, start: 0, count: split)
        let lengths = try producer.snapshotSegmentLengths(at: split, layers: [3])
        var payload = Data(count: lengths.reduce(0, +))
        let written = try payload.withUnsafeMutableBytes { dst in
            try producer.writeSnapshotPayload(to: dst.baseAddress!, position: split,
                                              layers: [3], segmentLengths: lengths)
        }
        #expect(written == payload.count)

        let resumed = try QSAIndexer(context: ctx, config: Self.config,
                                     ropeTheta: 10_000_000, rotaryDim: 64, capacity: 512)
        var offset = 0
        try payload.withUnsafeBytes { src in
            try resumed.restoreSnapshot(position: split, layers: [3],
                                        segmentLengths: lengths, bytes: src, offset: &offset)
        }
        try Self.prefillChunk(resumed, ctx: ctx, weights: weights, layer: 3,
                              allRaw: raw, start: split, count: total - split)
        #expect(try Self.pooledBits(resumed, layer: 3, blocks: blocks)
                == Self.pooledBits(ref, layer: 3, blocks: blocks))
    }

    @Test("Decode append across ring wrap and mid-block speculative rollback matches prefill")
    func decodeAppendWrapAndRollback() throws {
        let ctx = try MetalContext()
        let weights = try Self.makeIdentityWeights(device: ctx.device)
        let total = 72 // wraps past 64-row ring; block 17 = positions 68..71
        let blocks = total / 4
        let raw = Self.rawRows(count: total)
        let rowBuf = try #require(ctx.device.makeBuffer(
            length: Self.headDim * 2, options: .storageModeShared))

        let ref = try QSAIndexer(context: ctx, config: Self.config,
                                 ropeTheta: 10_000_000, rotaryDim: 64, capacity: 512)
        try Self.prefillChunk(ref, ctx: ctx, weights: weights, layer: 3,
                              allRaw: raw, start: 0, count: total)

        let dec = try QSAIndexer(context: ctx, config: Self.config,
                                 ropeTheta: 10_000_000, rotaryDim: 64, capacity: 512)
        func appendOne(pos: Int, values: ArraySlice<Float16>) throws {
            let ptr = rowBuf.contents().bindMemory(to: Float16.self, capacity: Self.headDim)
            for (i, v) in values.enumerated() { ptr[i] = v }
            let cb = try #require(ctx.queue.makeCommandBuffer())
            try dec.encodeAppendKey(commandBuffer: cb, hidden: rowBuf, weights: weights,
                                    layer: 3, position: pos, eps: 1e-6)
            cb.commit()
            cb.waitUntilCompleted()
            #expect(cb.status == .completed)
        }

        for pos in 0..<70 {
            try appendOne(pos: pos, values: raw[(pos * Self.headDim)..<((pos + 1) * Self.headDim)])
        }
        // Speculative overrun at 70..75 with bogus rows, then rollback to 70
        // (mid-block 17: positions 68 & 69 must still survive in ring slots 4 & 5).
        let bogus = [Float16](repeating: Float16(3.5), count: Self.headDim)
        for pos in 70..<76 {
            try appendOne(pos: pos, values: bogus[...])
        }
        for pos in 70..<72 {
            try appendOne(pos: pos, values: raw[(pos * Self.headDim)..<((pos + 1) * Self.headDim)])
        }
        #expect(try Self.pooledBits(dec, layer: 3, blocks: blocks)
                == Self.pooledBits(ref, layer: 3, blocks: blocks))
    }
}
