import Foundation
import Metal

/// Reads a prefill layer's missing routed experts while that layer's attention
/// runs, into a small pool of buffers outside the slot cache.
///
/// A long prefill chunk routes nearly every expert in a layer (246 of 256 on
/// Ornith at 4,096 tokens), but which ones is known only after the router, and
/// until then the SSD sits idle: the tiles' demand reads start only once the
/// routes are back. Measured on an 11.8k-token prompt, the tiles then waited
/// ~8 s on reads that could have run during attention. The experts not
/// resident in the layer's cache are the best guess before routing, so the
/// first `capacity` of them, in the order the tiles will consume them, are
/// read into the pool as soon as the attention command buffer is committed.
/// A tile binds a staged expert straight from its pool buffer (no copy), and
/// plans the cache only for the rest.
///
/// The bytes a tile reads are the expert's bytes from the same file whether
/// they come from a slot or from the pool, so staging cannot change output.
/// Staged experts do not enter the cache; the cache keeps what the demand
/// path loads, which is what the next chunk's resident-first order uses.
///
/// Lifetime: the pool is refilled for a layer only after every read issued
/// for the previous layer has finished, and the runner drains a layer's
/// tiles before its tail, so no buffer is rewritten while a tile can read it.
///
/// Layer/chunk boundary invariant: `finishLayer()` must run once a layer's
/// tiles and optional cache seeding (`completedPointers(forLayer:)`) are
/// complete, before the next chunk can start without calling `begin(...)`.
/// `completedPointers(forLayer:)` drains and clears `operations` via
/// `finishOutstandingReads()`. If `layer` and `staged` remained populated
/// across chunks, a subsequent tail chunk shorter than
/// `minimumChunkTokens(for:)` would skip `begin(...)` on every layer, match
/// `layer == self.layer` on the previous chunk's last routed layer, and trap
/// in `views(for:layer:)` indexing empty `operations` (or, with cache seeding
/// disabled, falsely bypass the cache and double-count misses).
final class PrefillExpertStager {
    /// TINYTITAN_PREFILL_STAGING=<experts> sizes the pool; 0 turns staging
    /// off. Each entry is one expert stride (1.69 MiB on the 35B-A3B models),
    /// held only while a prompt is read. Measured on Ornith 1.5 4-bit at 96
    /// slots, 11.8k / 3.3k-token prompts, two rounds, identical output:
    /// 0 -> 59.6 / 15.3 s; 64 -> 57.4 / 14.5 s; 128 -> 55.0 / 13.5 s;
    /// 192 -> 53.0 / 12.6 s, for +110 / +220 / +320 MiB of peak RSS, with
    /// ~96% of staged experts used at every size.
    static let defaultCapacity = 192
    static let configuredCapacity: Int = {
        guard let raw = ProcessInfo.processInfo.environment["TINYTITAN_PREFILL_STAGING"],
              let value = Int(raw) else { return defaultCapacity }
        return max(0, value)
    }()
    /// Below this many tokens a chunk may route only part of a layer, so a
    /// guess of "every non-resident expert" would mostly be wasted reads.
    static let minimumChunkTokens = 256
    /// Inkling 2's core layers run three times a chunk and route a narrower set
    /// each time, so about half of that guess is wasted until the chunk is much
    /// longer. Measured 2026-11-24, two rounds, staged / not. 48 slots: 276
    /// tokens 9.2 / 5.8 s, 398 9.0 / 6.1 s, 641 9.0 / 7.2 s, 924 9.3 / 8.7 s,
    /// 1297 10.0 / 10.6 s. 72 slots: 276 6.6 / 4.4 s, 398 6.4 / 4.7 s,
    /// 641 6.7 / 6.2 s, 924 6.9 / 7.8 s. More slots leave fewer to guess, so
    /// the break-even falls; 768 loses to staging at no size measured.
    static let inklingMinimumChunkTokens = 768
    /// Qwen4, measured 2026-12-16 at 88 slots in a live chat, two rounds,
    /// staged / not: 323 tokens 7.1 / 5.8 s, 394 7.1 / 5.8, 474 7.1 / 6.7,
    /// 652 7.2 / 7.9, 1035 7.9 / 9.8, 1424 8.7 / 11.6. Qwen3.8 shares the
    /// family and was not measured.
    static let qwen38FlashMinimumChunkTokens = 512

    static func minimumChunkTokens(for family: ModelFamily) -> Int {
        if let configuredMinimumChunkTokens { return configuredMinimumChunkTokens }
        switch family {
        case .inkling2: return inklingMinimumChunkTokens
        case .qwen38flash: return qwen38FlashMinimumChunkTokens
        default: return minimumChunkTokens
        }
    }
    /// TINYTITAN_PREFILL_STAGING_MIN=<tokens> overrides it for every family.
    private static let configuredMinimumChunkTokens =
        ProcessInfo.processInfo.environment["TINYTITAN_PREFILL_STAGING_MIN"].flatMap { Int($0) }
    /// Reads per storage operation: a tile waits only for the batch holding
    /// its experts, not for the whole pool.
    static let batchSize = 8

    let capacity: Int
    private var buffers: [MTLBuffer] = []
    private var staged: [Int: (index: Int, batch: Int)] = [:]
    private var operations: [ExpertLoadOperation] = []
    /// This layer's expert stride: the size of each staged view.
    private var stride = 0
    /// Each pool buffer's length: the model's largest routed-expert stride.
    private var bufferLength = 0
    private(set) var layer = -1
    /// The layer's counters: a staged expert is an SSD read the cache never sees.
    private var telemetry: LayerTelemetry?
    /// Per-prefill counts for the phase report.
    private(set) var stagedCount = 0
    private(set) var usedCount = 0

    init(capacity: Int) {
        self.capacity = max(0, capacity)
    }

    /// Starts reading `experts` (at most `capacity`) of `layer`. Waits first
    /// for every read still running from the previous layer.
    func begin(model: Model, device: MTLDevice, layer: Int, experts: [Int]) throws {
        try finishLayer()
        self.layer = layer
        telemetry = model.telemetry.layers[layer]
        let chosen = Array(experts.prefix(capacity))
        guard !chosen.isEmpty else { return }
        stride = try model.routedExpertByteStride(layer: layer)
        // Every buffer is the model's largest stride, so one pool serves every
        // layer. A GGUF import packs each layer at its own stride (GSQ-RCO
        // IQ3_S: ten sizes, changing at almost every layer). Rebuilding the
        // pool whenever the stride changed piled up freed pools faster than
        // the memory came back: a 1.9k-token prompt took the IQ3_S server
        // from 8.6 to 14 GB at --ram 10 (8.9 GB with staging off).
        let bufferLength = model.routedExpertMaxByteStride
        if bufferLength != self.bufferLength {
            buffers.removeAll()
            self.bufferLength = bufferLength
        }
        while buffers.count < chosen.count {
            guard let buffer = device.makeBuffer(length: bufferLength, options: .storageModeShared) else {
                throw ModelError.residentBufferWrapFailed
            }
            buffer.label = "prefill.staging.\(buffers.count)"
            buffers.append(buffer)
        }
        var start = 0
        while start < chosen.count {
            let end = min(chosen.count, start + Self.batchSize)
            let batch = Array(chosen[start..<end])
            let operation = try model.beginRoutedExpertPrefetch(
                layer: layer, experts: batch, into: Array(buffers[start..<end]),
                purpose: .demand)
            for (offset, expert) in batch.enumerated() {
                staged[expert] = (start + offset, operations.count)
            }
            operations.append(operation)
            start = end
        }
        stagedCount += chosen.count
    }

    /// The experts of `ids` this layer staged.
    func stagedExperts(in ids: [Int], layer: Int) -> Set<Int> {
        guard layer == self.layer else { return [] }
        return Set(ids.filter { staged[$0] != nil })
    }

    /// Views of staged experts, once their reads have landed.
    func views(for experts: some Sequence<Int>, layer: Int) async throws -> [Int: TensorView] {
        var views: [Int: TensorView] = [:]
        for expert in experts {
            guard layer == self.layer, let entry = staged[expert] else { continue }
            // `finishOutstandingReads()` (invoked by `completedPointers`)
            // waits for every batch and clears `operations` once all reads
            // succeed, so an out-of-range batch index here means that batch
            // already completed. Failed waits drop `staged`/`layer` in
            // `finishOutstandingReads()`, preventing reads of partial buffers.
            if entry.batch < operations.count {
                try await operations[entry.batch].completion()
            }
            views[expert] = Model.routedExpertView(buffer: buffers[entry.index], offset: 0,
                                                   size: UInt64(stride), layer: layer,
                                                   expert: expert)
            usedCount += 1
            telemetry?.noteLookups(hits: 0, misses: 1)
        }
        return views
    }

    /// Raw pointers to every expert staged for `layer`, once all staged reads
    /// have landed. Used to seed the expert cache from already-read buffers
    /// without issuing any additional SSD I/O.
    ///
    /// Callers must finish the layer (`finishLayer()`) once the returned
    /// pointers are copied so stale `layer`/`staged` entries cannot carry into
    /// a later unstaged chunk.
    func completedPointers(forLayer layer: Int) throws -> [Int: UnsafeMutableRawPointer] {
        guard layer == self.layer, !staged.isEmpty else { return [:] }
        try finishOutstandingReads()
        var result: [Int: UnsafeMutableRawPointer] = [:]
        result.reserveCapacity(staged.count)
        for (expert, entry) in staged {
            result[expert] = buffers[entry.index].contents()
        }
        return result
    }

    /// Ends the current layer's staging window: waits for any unread batches
    /// and clears the layer binding (`layer = -1`, `staged`, `operations`,
    /// `telemetry`) while keeping the Metal buffer pool allocated and
    /// preserving cumulative `stagedCount`/`usedCount` across prefill chunks.
    func finishLayer() throws {
        var finishError: Error?
        do {
            try finishOutstandingReads()
        } catch {
            finishError = error
        }
        staged.removeAll(keepingCapacity: true)
        operations.removeAll(keepingCapacity: true)
        layer = -1
        telemetry = nil
        if let finishError { throw finishError }
    }

    /// Waits for every issued read, so no buffer is still being written.
    func finishOutstandingReads() throws {
        var firstError: Error?
        for operation in operations {
            do { try operation.wait() } catch { firstError = firstError ?? error }
        }
        operations.removeAll(keepingCapacity: true)
        if let firstError {
            // A failed read leaves staged buffers incomplete; drop the active
            // layer binding so no subsequent lookup can serve partial bytes.
            staged.removeAll(keepingCapacity: true)
            layer = -1
            telemetry = nil
            throw firstError
        }
    }

    /// End of a prefill: wait for stray reads, then give the memory back so
    /// decode runs with the footprint it had before staging existed.
    func release() {
        try? finishLayer()
        buffers.removeAll()
        bufferLength = 0
        stagedCount = 0
        usedCount = 0
    }
}
