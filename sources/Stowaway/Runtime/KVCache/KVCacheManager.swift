import Foundation
import Darwin
import Metal

/// Which attention variant a layer runs. Qwen 3.6 interleaves 30
/// gated-DeltaNet linear-attention layers with 10 full-attention layers;
/// linear layers keep a fixed-size recurrent state (owned by
/// `GDNStateManager`) instead of per-token K/V rows. Sourced from
/// `ArchConfig.fullAttentionLayerMask` (0 = swa, 1 = full, 2 = linear).
public enum LayerKind: Sendable { case swa, full, linear }

/// A read view the attention kernels bind. `offset` stays 0; ring-enabled SWA
/// layers expose the physical start slot for diagnostics while kernels map
/// logical positions with the supplied ring capacity.
/// unchecked-invariant: every stored property is a `let`. The type is only
/// @unchecked because MTLBuffer is not Sendable; the struct itself is a
/// read-only descriptor of a range, and callers that write through it are
/// serialised by whoever owns the buffer.
public struct KVView: @unchecked Sendable {
    public let buffer: MTLBuffer
    /// Byte offset of logical position 0. Zero for slot 0 -- and so always zero
    /// when there is a single slot -- and the slot's region base otherwise.
    public let offset: Int
    /// Bytes per token, including affine metadata for quantized storage.
    public let stride: Int
    /// Number of valid positions written so far (== `position`), i.e. an
    /// exclusive bound: attention reads `[0, validTokenCount)`.
    ///
    /// Stated as a count because that is what it is and what every kernel
    /// iterates (`p < seqLen`). It is deliberately *not* "the index of the last
    /// valid token", which is `validTokenCount - 1`: the decode path passes
    /// `position + 1` and prefill passes `startPosition + t` precisely so the
    /// just-written token is included. The `keyView(layer:)` /
    /// `valueView(layer:)` convenience overloads default to `position`, which
    /// before `advance()` is one *fewer* than that — correct for a caller reading
    /// everything but the token it is about to write, and not a bound to copy
    /// into a new call site without knowing which of the two it wants.
    public let validTokenCount: Int
    public let precision: KVCachePrecision
    public let valueBytes: Int
    public let groupSize: Int
}

/// Per-layer K/V storage for the decode loop.
///
/// One K buffer and one V buffer per layer, allocated once in `init` — the
/// decode hot path never allocates. Linear storage sizes every layer for
/// `maxContext`; ring storage caps SWA layers to their physical capacity
/// while full-attention layers remain linear. With more than one slot the
/// layer buffer holds `slots` contiguous regions of that same capacity, one per
/// concurrent sequence, and every accessor takes the slot whose region it means.
///
/// The K/V projection GEMV writes straight into the slot returned by
/// `kSlot`/`vSlot` (no separate `kv_write` kernel); the runner then norms +
/// optionally RoPE's each slot in place. `advance()` bumps the cursor once
/// both are written.
///
/// 8 GB rule: storage is bounded by per-layer physical capacity. Linear
/// stores grow with the sequence and shrink again when a much shorter one
/// replaces it (`reserve`, `reset()`), so the footprint follows the context
/// in use rather than the longest one seen.
public final class KVCacheManager {
    public let config: ArchConfig
    public let maxContext: Int
    public let fp16RingEnabled: Bool
    /// Whether a snapshot of a ring layer holds only its sliding window.
    private let snapshotsKeepWindowOnly: Bool
    private let slidingWindowRows: Int
    /// Whether sliding-window rings hold only the window (plus
    /// `compactRingMarginRows`) between prompt chunks, with one shared
    /// `prefillRing` standing in while a chunk is read. See `compactRings`
    /// on `init`.
    public let usesCompactRings: Bool
    /// Rows of the shared prompt-reading ring: the window plus one prefill
    /// chunk, which is what every ring held before compact rings. Zero when
    /// `usesCompactRings` is false.
    public let prefillRingCapacity: Int
    private let prefillRingK: MTLBuffer?
    private let prefillRingV: MTLBuffer?
    private let prefillRingKStride: Int
    private let prefillRingVStride: Int
    public let keyPrecision: KVCachePrecision
    public let valuePrecision: KVCachePrecision
    /// Symmetric shorthand (equal to `keyPrecision`). Callers supporting
    /// asymmetric K/V should read `keyPrecision` and `valuePrecision`.
    public var precision: KVCachePrecision { keyPrecision }
    public var isQuantized: Bool { keyPrecision.isQuantized || valuePrecision.isQuantized }
    /// Retained so `reserve` can allocate; init-only allocation was the previous
    /// invariant and growth deliberately relaxes it.
    private let device: MTLDevice

    /// The queue the runner encodes K/V work on. When set, a resize empties
    /// the stores it replaces as soon as that queue has finished every use of
    /// them, instead of trusting the last reference to go away.
    ///
    /// Under the server's prompt cache something kept replaced stores alive
    /// until the next resize or the end of the request (the one-shot
    /// `StowawayBench kvdump` path freed them at once): an 80k-token prompt
    /// held its 8k, 16k, 32k and 48k stores beside the 64k one, 3.3 GiB that
    /// macOS compressed into swap. Emptying is safe whoever holds the object,
    /// because nothing reads a replaced store: every caller fetches buffers
    /// through the accessors at use time.
    public var retireQueue: MTLCommandQueue?

    private var kBuffers: [MTLBuffer]
    private var vBuffers: [MTLBuffer]
    private let kStrides: [Int]         // bytes per token for K, per layer
    private let vStrides: [Int]         // bytes per token for V, per layer
    private let kinds:    [LayerKind]
    private var capacityTokens: [Int]
    private let kValueBytes: [Int]
    private let vValueBytes: [Int]

    /// How many independent sequences share these stores. Each slot owns its own
    /// contiguous region of every layer buffer and its own cursor, so a batched
    /// decode step writes one token per slot without aliasing. Defaults to one:
    /// at `slots == 1` every offset here is exactly what it was before slots
    /// existed, which is what keeps the single-sequence path byte-identical.
    public let slots: Int

    /// Hard cap, so a bad argument cannot ask for an absurd allocation.
    ///
    /// Not the practical limit: what a machine can actually hold is decided per
    /// load by `BatchedMemoryBudget`, which clamps the width to the worst-case
    /// per-slot stores and logs what it built. This is the ceiling that keeps the
    /// multiplication below in a sane range for a number someone typed.
    public static let maximumSlots = 256

    /// Logical token cursor per slot. `position` is slot 0's -- the
    /// single-sequence case every existing caller uses.
    private var positions: [Int]

    /// Slot 0's cursor.
    public var position: Int { positions[0] }

    private static let fp16Size = 2
    public static let quantizationGroupSize = 64

    /// lint:allow-long sizes and allocates each layer's buffers in one pass.
    public init(device: MTLDevice,
                config: ArchConfig,
                maxContext: Int,
                slots: Int = 1,
                fp16RingEnabled: Bool = false,
                precision: KVCachePrecision = .fp16,
                keyPrecision: KVCachePrecision? = nil,
                valuePrecision: KVCachePrecision? = nil,
                slidingWindow: Int? = nil,
                maxPrefillChunkTokens: Int = 128,
                snapshotsKeepWindowOnly: Bool = false,
                compactRings: Bool = false) throws {
        precondition(maxContext > 0, "maxContext must be positive")
        precondition(maxPrefillChunkTokens > 0, "maxPrefillChunkTokens must be positive")
        precondition(slots > 0 && slots <= Self.maximumSlots,
                     "slots must be between 1 and \(Self.maximumSlots)")
        let pair = try KVCachePrecisionPair(
            key: keyPrecision ?? precision,
            value: valuePrecision ?? precision)
        self.device = device
        self.config = config
        self.maxContext = maxContext
        self.slots = slots
        self.positions = Array(repeating: 0, count: slots)
        self.keyPrecision = pair.key
        self.valuePrecision = pair.value
        let ringEnabled = fp16RingEnabled
        self.fp16RingEnabled = ringEnabled
        self.snapshotsKeepWindowOnly = snapshotsKeepWindowOnly
        self.slidingWindowRows = slidingWindow ?? config.slidingWindow

        let swaStride  = config.numKVHeads     * config.headDim     * Self.fp16Size
        let fullStride = config.numFullKVHeads * config.fullHeadDim  * Self.fp16Size
        let window = slidingWindow ?? config.slidingWindow
        let swaCapacity = min(maxContext, max(1, window + maxPrefillChunkTokens))
        // Compact rings pay only when they are smaller than the window plus a
        // chunk; a tiny context or chunk leaves them as they were.
        let compactCapacity = min(maxContext, max(1, window + Self.compactRingMarginRows))
        let compact = compactRings && ringEnabled && compactCapacity < swaCapacity
        self.usesCompactRings = compact

        var ks: [MTLBuffer] = []
        var vs: [MTLBuffer] = []
        var kSt: [Int] = []
        var vSt: [Int] = []
        var kd: [LayerKind] = []
        var caps: [Int] = []
        var kValueByteCounts: [Int] = []
        var vValueByteCounts: [Int] = []
        ks.reserveCapacity(config.kvLayersCount)
        vs.reserveCapacity(config.kvLayersCount)
        kSt.reserveCapacity(config.kvLayersCount)
        vSt.reserveCapacity(config.kvLayersCount)
        kd.reserveCapacity(config.kvLayersCount)
        caps.reserveCapacity(config.kvLayersCount)
        kValueByteCounts.reserveCapacity(config.kvLayersCount)
        vValueByteCounts.reserveCapacity(config.kvLayersCount)

        // Linear-attention layers keep no per-token K/V rows; they share one
        // page-sized placeholder so the parallel arrays stay non-optional.
        var linearPlaceholder: MTLBuffer? = nil

        for layer in 0..<config.kvLayersCount {
            let maskValue = config.maskForKVLayer(layer)
            // Gated-DeltaNet (2) and short-convolution (3) layers carry their
            // own recurrent state and keep no per-token K/V rows.
            if ArchConfig.maskKeepsNoKV(maskValue) {
                let placeholder: MTLBuffer
                if let existing = linearPlaceholder {
                    placeholder = existing
                } else {
                    guard let made = device.makeBuffer(length: Int(getpagesize()),
                                                       options: .storageModeShared) else {
                        throw ModelError.residentBufferWrapFailed
                    }
                    made.label = "kv.linear-placeholder"
                    linearPlaceholder = made
                    placeholder = made
                }
                ks.append(placeholder)
                vs.append(placeholder)
                kSt.append(0)
                vSt.append(0)
                kd.append(.linear)
                caps.append(0)
                kValueByteCounts.append(0)
                vValueByteCounts.append(0)
                continue
            }
            let isFull = maskValue != 0
            let fp16Stride = isFull ? fullStride : swaStride
            let elements = fp16Stride / Self.fp16Size
            let kLayout = Self.rowLayout(elements: elements, precision: pair.key)
            let vLayout = Self.rowLayout(elements: elements, precision: pair.value)
            // Linear layers start at `initialCapacityTokens` and grow on demand
            // rather than reserving `maxContext` up front. At 262144 tokens a
            // full reservation is 512 MiB per layer, 20 GiB across 40 -- lazily
            // touched, so it barely shows in RSS, but on a 24 GB machine the
            // mappings alone cost throughput: the same 25-token prompt measured
            // 13.80 s of decode at maxContext 8192 against 22.44 s at 262144.
            // Growing keeps a short conversation at a short conversation's cost
            // while leaving the advertised limit reachable.
            let capacity = ringEnabled && !isFull
                ? (compact ? compactCapacity : swaCapacity)
                : min(maxContext, Self.initialCapacityTokens)
            let kLength = slots * capacity * kLayout.stride
            let vLength = slots * capacity * vLayout.stride

            guard let kBuf = device.makeBuffer(length: kLength, options: .storageModeShared) else {
                throw ModelError.residentBufferWrapFailed
            }
            kBuf.label = "kv.K.layer\(layer)"
            ks.append(kBuf)

            guard let vBuf = device.makeBuffer(length: vLength, options: .storageModeShared) else {
                throw ModelError.residentBufferWrapFailed
            }
            vBuf.label = "kv.V.layer\(layer)"
            vs.append(vBuf)

            kSt.append(kLayout.stride)
            vSt.append(vLayout.stride)
            kd.append(isFull ? .full : .swa)
            caps.append(capacity)
            kValueByteCounts.append(kLayout.valueBytes)
            vValueByteCounts.append(vLayout.valueBytes)
        }

        self.kBuffers = ks
        self.vBuffers = vs
        self.kStrides = kSt
        self.vStrides = vSt
        self.kinds    = kd
        self.capacityTokens = caps
        self.kValueBytes = kValueByteCounts
        self.vValueBytes = vValueByteCounts

        // One shared prompt-reading ring, sized as every ring used to be. A
        // layer copies its window in before reading a chunk and the window back
        // out after, so all ring layers share one chunk's worth of room instead
        // of each keeping its own.
        let ringKStride = zip(kd, kSt).filter { $0.0 == .swa }.map(\.1).max() ?? 0
        let ringVStride = zip(kd, vSt).filter { $0.0 == .swa }.map(\.1).max() ?? 0
        if compact, ringKStride > 0, ringVStride > 0 {
            let kLength = slots * swaCapacity * ringKStride
            let vLength = slots * swaCapacity * ringVStride
            guard let k = device.makeBuffer(length: kLength, options: .storageModeShared),
                  let v = device.makeBuffer(length: vLength, options: .storageModeShared) else {
                throw ModelError.residentBufferWrapFailed
            }
            k.label = "kv.K.prefill-ring"
            v.label = "kv.V.prefill-ring"
            self.prefillRingK = k
            self.prefillRingV = v
            self.prefillRingCapacity = swaCapacity
            self.prefillRingKStride = ringKStride
            self.prefillRingVStride = ringVStride
        } else {
            self.prefillRingK = nil
            self.prefillRingV = nil
            self.prefillRingCapacity = 0
            self.prefillRingKStride = 0
            self.prefillRingVStride = 0
        }
    }

    /// Whether `family` runs with compact rings. Inkling 2's 40 sliding-window
    /// visits keep only their 1,024-row window (plus a small margin) between
    /// prompt chunks and read each chunk against one shared ring, instead of
    /// a window + 4,096-row ring each: about 600 MiB less once a conversation
    /// passes ~5,000 tokens, output identical. `STOWAWAY_COMPACT_RINGS=0`
    /// restores a full ring per visit. Gemma 4's 25 sliding-window layers
    /// take the same layout through the shared prefill path (about 400 MiB
    /// at its 8-bit rows).
    public static func usesCompactRings(
        family: ModelFamily,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        (family == .inkling2 || family == .gemma4) && environment["STOWAWAY_COMPACT_RINGS"] != "0"
    }

    /// Rows a compact ring keeps beyond the sliding window. Decode writes a
    /// token before attending to it and reads at most `window` keys counting
    /// that one, so the window alone is exact; the margin keeps a short rewind
    /// from reading a row that was already overwritten.
    public static let compactRingMarginRows = 64

    /// Tokens each linear layer is sized for before any growth.
    ///
    /// 8192 because it measured as fast as any smaller reservation and holds an
    /// ordinary conversation without a single grow. Capacity doubles from here.
    public static let initialCapacityTokens = 8_192

    /// Worst-case bytes `slots` sequences' K/V stores can occupy at
    /// `maxContext`, without allocating anything.
    ///
    /// Worst case means every slot grown to the advertised context: growth is
    /// lazy, so this is the ceiling a batched session must be able to hold, not
    /// what it maps at load. It mirrors the layout `init` builds, and a test
    /// compares the two against each other so a storage-format change cannot
    /// leave the formula quietly wrong.
    public static func worstCaseBytes(config: ArchConfig,
                                      maxContext: Int,
                                      precision: KVCachePrecision = .fp16,
                                      keyPrecision: KVCachePrecision? = nil,
                                      valuePrecision: KVCachePrecision? = nil,
                                      slots: Int = 1,
                                      fp16RingEnabled: Bool = false,
                                      slidingWindow: Int? = nil,
                                      maxPrefillChunkTokens: Int = 128,
                                      compactRings: Bool = false) -> Int {
        precondition(maxContext > 0, "maxContext must be positive")
        precondition(slots > 0, "slots must be positive")
        let resolvedK = keyPrecision ?? precision
        let resolvedV = valuePrecision ?? precision
        let window = slidingWindow ?? config.slidingWindow
        let swaCapacity = min(maxContext, max(1, window + maxPrefillChunkTokens))
        let compactCapacity = min(maxContext, max(1, window + compactRingMarginRows))
        let compact = compactRings && fp16RingEnabled && compactCapacity < swaCapacity
        var ringKStride = 0
        var ringVStride = 0
        var total = 0
        for layer in 0..<config.kvLayersCount {
            let maskValue = config.maskForKVLayer(layer)
            if ArchConfig.maskKeepsNoKV(maskValue) { continue }
            let isFull = maskValue != 0
            let elements = isFull
                ? config.numFullKVHeads * config.fullHeadDim
                : config.numKVHeads * config.headDim
            let kStride = rowLayout(elements: elements, precision: resolvedK).stride
            let vStride = rowLayout(elements: elements, precision: resolvedV).stride
            let capacity: Int
            if fp16RingEnabled && !isFull {
                capacity = compact ? compactCapacity : swaCapacity
                ringKStride = max(ringKStride, kStride)
                ringVStride = max(ringVStride, vStride)
            } else {
                capacity = maxContext
            }
            // One K buffer and one V buffer per layer, at their own precisions.
            total += slots * capacity * (kStride + vStride)
        }
        if compact, ringKStride > 0, ringVStride > 0 {
            // The shared prompt-reading ring, K and V.
            total += slots * swaCapacity * (ringKStride + ringVStride)
        }
        return total
    }

    /// Capacity doubles from `initialCapacityTokens` up to this many tokens,
    /// then grows in `growthStepTokens` steps. Doubling to 32k costs three
    /// small copies and matches the K/V a `--ram` target plans for; past it,
    /// doubling overshot by up to half: an Inkling 2 agent run that reached
    /// 77.6k tokens held room for 131k, 4.2 GiB of 16-bit K/V where 2.5 GiB
    /// would have done, and the excess came out of a 16 GB machine's headroom.
    public static let doublingLimitTokens = 32_768
    /// Growth step past `doublingLimitTokens`. Each step copies the live
    /// rows once (a few hundred milliseconds at 80k tokens of 16-bit Inkling
    /// K/V), which is noise beside the minutes of decode between steps.
    public static let growthStepTokens = 16_384
    /// Spare capacity a store may keep before `reserve` shrinks it. When a
    /// client trims its context (Arc compacting a long conversation back to
    /// 13k tokens), the next request starts far below what the store grew to,
    /// and without shrinking the peak's K/V stayed allocated for the rest of
    /// the session. 32k of slack means an ordinary turn never shrinks and
    /// regrows; only a real trim or a new conversation gives memory back.
    public static let shrinkSlackTokens = 32_768

    /// The capacity a linear store needs to hold `tokens`: the doubling
    /// ladder from `initialCapacityTokens` to `doublingLimitTokens`, then the
    /// next multiple of `growthStepTokens`, never past `maxContext`.
    static func capacity(toHold tokens: Int, maxContext: Int) -> Int {
        var target = min(initialCapacityTokens, maxContext)
        while target < tokens && target < doublingLimitTokens { target *= 2 }
        if target < tokens {
            target = (tokens + growthStepTokens - 1) / growthStepTokens * growthStepTokens
        }
        return min(target, maxContext)
    }

    /// Grows linear layers so every one can hold `tokens`, copying what is
    /// already stored, and shrinks them when they hold far more than any slot
    /// needs.
    ///
    /// Must be called before writing at a position beyond the current capacity.
    /// Ring-backed SWA layers are never resized -- their capacity is the window
    /// and is deliberate. See `doublingLimitTokens` and `shrinkSlackTokens`
    /// for the sizes chosen.
    ///
    /// Buffers are `storageModeShared`, so the copy is a plain `memcpy`; callers
    /// fetch buffers through the accessors at use time and never cache them
    /// across tokens, which is what makes swapping them safe here. A replaced
    /// buffer goes back to the system once nothing references it: Metal returns
    /// a released buffer's pages within a few seconds (measured on this
    /// machine; `madvise` on Metal memory returns nothing).
    public func reserve(tokens: Int) throws {
        try reserve(tokens: tokens, slot: 0)
    }

    /// Whether `reserve(tokens:slot:)` will grow any linear layer. Zero
    /// allocations, just an integer check per layer.
    public func willGrow(forTokens tokens: Int) -> Bool {
        let needed = min(max(tokens, 1), maxContext)
        for layer in 0..<kinds.count {
            guard kinds[layer] != .linear else { continue }
            if fp16RingEnabled && kinds[layer] == .swa { continue }
            if capacityTokens[layer] < needed { return true }
        }
        return false
    }

    /// Resizes the stores so slot `slot` can hold `tokens`, copying every
    /// slot's live rows. All slots share one allocation per layer, so a resize
    /// is all-or-nothing even though only one cursor motivated it. A store
    /// shrinks only when every slot's cursor fits the smaller size, so no live
    /// row is ever dropped.
    ///
    /// Drains `retireQueue` once before the resize loop and purges each layer's
    /// old K/V buffers synchronously right after `memcpy` so peak memory spikes
    /// by only one layer instead of all layers simultaneously.
    public func reserve(tokens: Int, slot: Int) throws {
        validateSlot(slot)
        let needed = min(max(tokens, 1), maxContext)
        let mustHold = max(needed, positions.max() ?? 0)
        let fit = Self.capacity(toHold: mustHold, maxContext: maxContext)
        var pending: [(layer: Int, target: Int)] = []
        pending.reserveCapacity(kinds.count)
        for layer in 0..<kinds.count {
            guard kinds[layer] != .linear else { continue }
            if fp16RingEnabled && kinds[layer] == .swa { continue }
            let current = capacityTokens[layer]
            let target: Int
            if current < needed {
                target = Self.capacity(toHold: needed, maxContext: maxContext)
            } else if current - fit >= Self.shrinkSlackTokens {
                target = fit
            } else {
                continue
            }
            pending.append((layer: layer, target: target))
        }
        guard !pending.isEmpty else { return }
        // Wait once for all previously submitted GPU work on `retireQueue` to
        // finish reading/writing old KV buffers, then purge each replaced layer
        // immediately after its `memcpy` before allocating the next layer.
        let drained = drainRetireQueue()
        for item in pending {
            try resize(layer: item.layer, to: item.target, purgeSynchronously: drained)
        }
    }

    /// Replaces `layer`'s K and V stores with `target`-token ones, carrying
    /// each slot's live rows across.
    private func resize(layer: Int, to target: Int, purgeSynchronously: Bool = false) throws {
        let current = capacityTokens[layer]
        let kStride = kStrides[layer]
        let vStride = vStrides[layer]
        let kLength = slots * target * kStride
        let vLength = slots * target * vStride
        guard let newK = device.makeBuffer(length: kLength, options: .storageModeShared),
              let newV = device.makeBuffer(length: vLength, options: .storageModeShared) else {
            throw ModelError.residentBufferWrapFailed
        }
        newK.label = "kv.K.layer\(layer)"
        newV.label = "kv.V.layer\(layer)"
        // Each slot's live rows move from its old region to its new one.
        // At one slot this is the original single `memcpy` from the base.
        for s in 0..<slots {
            let rows = min(current, target, positions[s])
            guard rows > 0 else { continue }
            memcpy(newK.contents() + s * target * kStride,
                   kBuffers[layer].contents() + s * current * kStride, rows * kStride)
            memcpy(newV.contents() + s * target * vStride,
                   vBuffers[layer].contents() + s * current * vStride, rows * vStride)
        }
        let retired = [kBuffers[layer], vBuffers[layer]]
        kBuffers[layer] = newK
        vBuffers[layer] = newV
        capacityTokens[layer] = target
        resizeCount &+= 1
        if purgeSynchronously {
            for buffer in retired where buffer.length >= 4 && buffer.heap == nil {
                _ = buffer.setPurgeableState(.empty)
            }
        } else {
            retire(retired)
        }
    }

    /// Waits for every command buffer already committed on `retireQueue`.
    /// Returns true if a queue was present and drained.
    private func drainRetireQueue() -> Bool {
        guard let queue = retireQueue,
              let commandBuffer = queue.makeCommandBuffer() else { return false }
        commandBuffer.label = "kv.retire.drain"
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        return true
    }

    /// Empties `buffers` once `retireQueue` has finished with them. A one-word
    /// blit fill into each is ordered after every earlier read and write of
    /// that buffer on the queue (buffers are hazard-tracked), so its
    /// completion means the GPU is done with them; their pages are then
    /// discarded at once (`.empty`), not whenever the object is released.
    private func retire(_ buffers: [MTLBuffer]) {
        guard let queue = retireQueue, let commandBuffer = queue.makeCommandBuffer(),
              let blit = commandBuffer.makeBlitCommandEncoder() else { return }
        for buffer in buffers where buffer.length >= 4 {
            blit.fill(buffer: buffer, range: 0..<4, value: 0)
        }
        blit.endEncoding()
        commandBuffer.label = "kv.retire"
        // Handed to the completion handler and touched only there: nothing
        // else holds these stores' role any more.
        nonisolated(unsafe) let retired = buffers
        commandBuffer.addCompletedHandler { _ in
            for buffer in retired { _ = buffer.setPurgeableState(.empty) }
        }
        commandBuffer.commit()
    }

    public func layerKind(_ layer: Int) -> LayerKind { kinds[layer] }

    /// Bytes per token for `layer`'s K cache (symmetric shorthand).
    public func stride(layer: Int) -> Int { kStrides[layer] }

    /// Bytes per token for `layer`'s K cache.
    public func keyStride(layer: Int) -> Int { kStrides[layer] }

    /// Bytes per token for `layer`'s V cache.
    public func valueStride(layer: Int) -> Int { vStrides[layer] }

    /// Physical token capacity for `layer`. Ring-enabled SWA layers can be
    /// smaller than `maxContext`; full layers and ring-off storage stay linear.
    public func capacity(layer: Int) -> Int { capacityTokens[layer] }

    public func ringCapacity(layer: Int) -> Int {
        guard fp16RingEnabled, kinds[layer] == .swa else { return 0 }
        return capacityTokens[layer]
    }

    /// Bytes the K/V stores hold right now: every layer's K and V buffers
    /// (linear layers grow, so this rises with the conversation) and the
    /// shared prompt-reading ring.
    public var allocatedBytes: Int {
        var seen = Set<ObjectIdentifier>()
        var total = prefillRingTotalBytes
        for buffer in kBuffers + vBuffers where seen.insert(ObjectIdentifier(buffer)).inserted {
            total += buffer.length
        }
        return total
    }

    /// Times a store was resized: a cheap sign that `allocatedBytes` moved.
    public private(set) var resizeCount = 0

    /// What `allocatedBytes` would be with every growing store sized to hold
    /// `tokens` (the ladder `reserve` uses); fixed stores (sliding-window
    /// rings, linear layers) count as they are. Elastic expert slots compare
    /// this at the `--ram` plan's covered context with what is held now.
    public func allocatedBytes(holding tokens: Int) -> Int {
        let held = Self.capacity(toHold: max(tokens, 1), maxContext: maxContext)
        var seen = Set<ObjectIdentifier>()
        var total = prefillRingTotalBytes
        for layer in 0..<kinds.count {
            let grows = kinds[layer] != .linear && !(fp16RingEnabled && kinds[layer] == .swa)
            if seen.insert(ObjectIdentifier(kBuffers[layer])).inserted {
                total += grows ? slots * held * kStrides[layer] : kBuffers[layer].length
            }
            if seen.insert(ObjectIdentifier(vBuffers[layer])).inserted {
                total += grows ? slots * held * vStrides[layer] : vBuffers[layer].length
            }
        }
        return total
    }

    /// Bytes of the shared prompt-reading ring's K buffer; zero without
    /// compact rings.
    public var prefillRingBufferLength: Int { prefillRingK?.length ?? 0 }

    /// Bytes of the shared prompt-reading ring's V buffer; zero without
    /// compact rings.
    public var prefillRingVBufferLength: Int { prefillRingV?.length ?? 0 }

    /// Total bytes of the shared prompt-reading ring (K + V).
    public var prefillRingTotalBytes: Int {
        (prefillRingK?.length ?? 0) + (prefillRingV?.length ?? 0)
    }

    /// Rows a sliding-window layer can read back: the window itself.
    public var layerSlidingWindowRows: Int { slidingWindowRows }

    /// The shared prompt-reading ring's K and V regions for `slot`, laid out
    /// as `layer`'s ring would be at `prefillRingCapacity` rows. Only for ring
    /// layers while `usesCompactRings`.
    public func prefillRingViews(layer: Int, slot: Int,
                                 validTokenCount: Int) -> (key: KVView, value: KVView) {
        precondition(usesCompactRings && kinds[layer] == .swa,
                     "layer \(layer) has no compact ring")
        precondition(kStrides[layer] <= prefillRingKStride && vStrides[layer] <= prefillRingVStride,
                     "ring stride exceeds the shared ring's")
        validateSlot(slot)
        validateValidTokenCount(validTokenCount)
        let kOffset = slot * prefillRingCapacity * kStrides[layer]
        let vOffset = slot * prefillRingCapacity * vStrides[layer]
        // `usesCompactRings` with a ring layer means both buffers exist.
        guard let k = prefillRingK, let v = prefillRingV else {
            preconditionFailure("compact rings without a prefill ring")
        }
        return (makeKeyView(buffer: k, layer: layer, offset: kOffset,
                            validTokenCount: validTokenCount),
                makeValueView(buffer: v, layer: layer, offset: vOffset,
                              validTokenCount: validTokenCount))
    }

    /// `prefillRingRange` as K and V views of `count` rows, for a writer that
    /// needs the row layout (the 8-bit/4-bit quantizer).
    public func prefillRingRangeViews(layer: Int, start: Int, count: Int,
                                      slot: Int = 0) -> (key: KVView, value: KVView) {
        let range = prefillRingRange(layer: layer, start: start, count: count, slot: slot)
        return (makeKeyView(buffer: range.k, layer: layer, offset: range.kOffset, validTokenCount: count),
                makeValueView(buffer: range.v, layer: layer, offset: range.vOffset, validTokenCount: count))
    }

    /// Where logical rows `start..<start+count` of `layer` land in the shared
    /// prompt-reading ring for `slot`. The range must not wrap the ring.
    public func prefillRingRange(layer: Int, start: Int, count: Int,
                                 slot: Int = 0) -> (k: MTLBuffer, v: MTLBuffer, kOffset: Int, vOffset: Int) {
        precondition(usesCompactRings && kinds[layer] == .swa,
                     "layer \(layer) has no compact ring")
        validateSlot(slot)
        validateRange(start: start, count: count)
        let physicalStart = start % prefillRingCapacity
        precondition(physicalStart + count <= prefillRingCapacity,
                     "range \(start)..<\(start + count) wraps the prefill ring")
        guard let k = prefillRingK, let v = prefillRingV else {
            preconditionFailure("compact rings without a prefill ring")
        }
        let token = slot * prefillRingCapacity + physicalStart
        return (k, v, token * kStrides[layer], token * vStrides[layer])
    }

    /// Copies logical rows `keys` of `layer` (K and V) between its compact ring
    /// and the shared prompt-reading ring, each row to its own position modulo
    /// that ring's capacity. Encoded into `commandBuffer`, so it orders with
    /// the kernels around it: a layer stages its window in before a chunk
    /// (`toPrefillRing: true`) and copies the window back out after.
    public func encodeRingTransfer(commandBuffer: MTLCommandBuffer,
                                   layer: Int, slot: Int, keys: Range<Int>,
                                   toPrefillRing: Bool) throws {
        precondition(usesCompactRings && kinds[layer] == .swa,
                     "layer \(layer) has no compact ring")
        validateSlot(slot)
        guard !keys.isEmpty else { return }
        let ringCap = capacityTokens[layer]
        let sharedCap = prefillRingCapacity
        precondition(keys.count <= ringCap, "transfer of \(keys.count) rows exceeds the ring")
        guard let sharedK = prefillRingK, let sharedV = prefillRingV,
              let blit = commandBuffer.makeBlitCommandEncoder() else {
            throw ModelError.residentBufferWrapFailed
        }
        blit.label = toPrefillRing ? "kv.ring-stage" : "kv.ring-unstage"
        let kStride = kStrides[layer]
        let vStride = vStrides[layer]
        let ringBase = slot * ringCap
        let sharedBase = slot * sharedCap
        var key = keys.lowerBound
        while key < keys.upperBound {
            let ringRow = key % ringCap
            let sharedRow = key % sharedCap
            let run = min(keys.upperBound - key, ringCap - ringRow, sharedCap - sharedRow)
            for (ring, shared, stride) in [(kBuffers[layer], sharedK, kStride),
                                           (vBuffers[layer], sharedV, vStride)] {
                let ringOffset = (ringBase + ringRow) * stride
                let sharedOffset = (sharedBase + sharedRow) * stride
                if toPrefillRing {
                    blit.copy(from: ring, sourceOffset: ringOffset,
                              to: shared, destinationOffset: sharedOffset, size: run * stride)
                } else {
                    blit.copy(from: shared, sourceOffset: sharedOffset,
                              to: ring, destinationOffset: ringOffset, size: run * stride)
                }
            }
            key += run
        }
        blit.endEncoding()
    }

    /// Total bytes of the K buffer for `layer`, across all slots.
    public func bufferLength(layer: Int) -> Int {
        keyBufferLength(layer: layer)
    }

    /// Total bytes of the K buffer for `layer`, across all slots.
    public func keyBufferLength(layer: Int) -> Int {
        slots * capacityTokens[layer] * kStrides[layer]
    }

    /// Total bytes of the V buffer for `layer`, across all slots.
    public func valueBufferLength(layer: Int) -> Int {
        slots * capacityTokens[layer] * vStrides[layer]
    }

    /// First token index of slot `slot`'s region within a layer buffer.
    private func regionBase(layer: Int, slot: Int) -> Int {
        validateSlot(slot)
        return slot * capacityTokens[layer]
    }

    /// Write target for this layer's K projection at `position` in `slot`.
    public func kSlot(layer: Int, position: Int,
                      slot: Int = 0) -> (buffer: MTLBuffer, offset: Int) {
        precondition(kinds[layer] != .linear, "linear layers have no KV slots")
        validateRange(start: position, count: 1)
        let token = regionBase(layer: layer, slot: slot)
            + physicalSlot(layer: layer, position: position)
        return (kBuffers[layer], token * kStrides[layer])
    }

    /// Write target for this layer's V projection at `position` in `slot`.
    /// Always distinct from `kSlot`: K runs per-head k_norm + RoPE while V is
    /// normed differently, so the two buffers cannot alias.
    public func vSlot(layer: Int, position: Int,
                      slot: Int = 0) -> (buffer: MTLBuffer, offset: Int) {
        precondition(kinds[layer] != .linear, "linear layers have no KV slots")
        validateRange(start: position, count: 1)
        let token = regionBase(layer: layer, slot: slot)
            + physicalSlot(layer: layer, position: position)
        return (vBuffers[layer], token * vStrides[layer])
    }

    public func kRange(layer: Int, start: Int, count: Int,
                       slot: Int = 0) -> (buffer: MTLBuffer, offset: Int, stride: Int) {
        validateRange(start: start, count: count)
        validateContiguousPhysicalRange(layer: layer, start: start, count: count)
        let token = regionBase(layer: layer, slot: slot)
            + physicalSlot(layer: layer, position: start)
        return (kBuffers[layer], token * kStrides[layer], kStrides[layer])
    }

    public func vRange(layer: Int, start: Int, count: Int,
                       slot: Int = 0) -> (buffer: MTLBuffer, offset: Int, stride: Int) {
        validateRange(start: start, count: count)
        validateContiguousPhysicalRange(layer: layer, start: start, count: count)
        let token = regionBase(layer: layer, slot: slot)
            + physicalSlot(layer: layer, position: start)
        return (vBuffers[layer], token * vStrides[layer], vStrides[layer])
    }

    public func keyView(layer: Int) -> KVView {
        keyView(layer: layer, slot: 0, validTokenCount: positions[0])
    }

    public func keyView(layer: Int, validTokenCount: Int) -> KVView {
        keyView(layer: layer, slot: 0, validTokenCount: validTokenCount)
    }

    public func keyView(layer: Int, slot: Int, validTokenCount: Int) -> KVView {
        validateSlot(slot)
        validateValidTokenCount(validTokenCount)
        return makeKeyView(buffer: kBuffers[layer], layer: layer,
                           offset: regionBase(layer: layer, slot: slot) * kStrides[layer],
                           validTokenCount: validTokenCount)
    }

    public func valueView(layer: Int) -> KVView {
        valueView(layer: layer, slot: 0, validTokenCount: positions[0])
    }

    func keyBuffer(layer: Int, validTokenCount: Int) -> MTLBuffer {
        keyView(layer: layer, validTokenCount: validTokenCount).buffer
    }

    func valueBuffer(layer: Int, validTokenCount: Int) -> MTLBuffer {
        valueView(layer: layer, validTokenCount: validTokenCount).buffer
    }

    public func valueView(layer: Int, validTokenCount: Int) -> KVView {
        valueView(layer: layer, slot: 0, validTokenCount: validTokenCount)
    }

    public func valueView(layer: Int, slot: Int, validTokenCount: Int) -> KVView {
        validateSlot(slot)
        validateValidTokenCount(validTokenCount)
        return makeValueView(buffer: vBuffers[layer], layer: layer,
                             offset: regionBase(layer: layer, slot: slot) * vStrides[layer],
                             validTokenCount: validTokenCount)
    }

    public func keyRangeView(layer: Int, start: Int, count: Int,
                             slot: Int = 0) -> KVView {
        let range = kRange(layer: layer, start: start, count: count, slot: slot)
        return makeKeyView(buffer: range.buffer, layer: layer, offset: range.offset,
                           validTokenCount: count)
    }

    public func valueRangeView(layer: Int, start: Int, count: Int,
                               slot: Int = 0) -> KVView {
        let range = vRange(layer: layer, start: start, count: count, slot: slot)
        return makeValueView(buffer: range.buffer, layer: layer, offset: range.offset,
                             validTokenCount: count)
    }

    /// Advance slot 0's cursor once the current token's K/V are written across
    /// all layers.
    public func advance() { advance(slot: 0, by: 1) }

    public func advance(by count: Int) { advance(slot: 0, by: count) }

    public func advance(slot: Int, by count: Int) {
        validateSlot(slot)
        precondition(count >= 0, "advance count must be non-negative")
        precondition(positions[slot] + count <= maxContext,
                     "advance would exceed maxContext")
        positions[slot] += count
    }

    /// Slot `slot`'s logical cursor.
    public func position(slot: Int) -> Int {
        validateSlot(slot)
        return positions[slot]
    }

    /// Rewind the logical cursor without copying KV. Speculative rows are
    /// append-only and become unreachable immediately; a later pass
    /// overwrites them.
    /// Ring-backed draft KV is safe because MTP verification never rewinds by
    /// more than its two-token proposal depth.
    func rewind(to newPosition: Int) throws {
        try rewind(slot: 0, to: newPosition)
    }

    func rewind(slot: Int, to newPosition: Int) throws {
        validateSlot(slot)
        guard newPosition >= 0, newPosition <= positions[slot] else {
            throw InferenceStateSnapshotError.invalidPosition(newPosition)
        }
        positions[slot] = newPosition
    }

    /// Drop all cached positions and give back what a long sequence grew.
    ///
    /// No buffer zeroing — the attention kernels read only `[0, validTokenCount]`,
    /// and `validTokenCount` is now 0. Stores grown past `shrinkSlackTokens`
    /// shrink to the initial size. (This used to `MADV_DONTNEED` the stores,
    /// which returns nothing for Metal memory: measured, the footprint did not
    /// move.) A failed allocation keeps the larger store, which is still valid.
    public func reset() {
        for slot in 0..<slots { positions[slot] = 0 }
        try? reserve(tokens: 1)
    }

    /// Reset one slot's cursor without touching the others.
    ///
    /// The rows are neither zeroed nor returned to the OS: a recycled batch slot
    /// overwrites them before they can become visible again (attention reads
    /// only `[0, validTokenCount)`), and the whole-store `reset()` is what
    /// releases pages between generations.
    public func reset(slot: Int) {
        validateSlot(slot)
        positions[slot] = 0
    }

    func snapshotSegmentLengths(at snapshotPosition: Int) throws -> [Int] {
        guard snapshotPosition > 0, snapshotPosition <= maxContext else {
            throw InferenceStateSnapshotError.invalidPosition(snapshotPosition)
        }
        var lengths: [Int] = []
        lengths.reserveCapacity(config.kvLayersCount * 2)
        // One sequence's worth: the snapshot is a prefix of a single slot and is
        // captured/restored at slot 0's region base (offset 0), which is what the
        // prompt cache keys on. A batched slot's payload is a later phase.
        for layer in 0..<config.kvLayersCount where kinds[layer] != .linear {
            let storedTokens = snapshotRows(layer: layer, at: snapshotPosition).count
            let (kLength, kOverflow) = storedTokens.multipliedReportingOverflow(
                by: kStrides[layer])
            let (vLength, vOverflow) = storedTokens.multipliedReportingOverflow(
                by: vStrides[layer])
            guard !kOverflow, !vOverflow else {
                throw InferenceStateSnapshotError.integerOverflow
            }
            lengths.append(kLength)
            lengths.append(vLength)
        }
        return lengths
    }

    func appendSnapshotPayload(to payload: inout Data,
                               segmentLengths: [Int]) throws {
        let expected = try snapshotSegmentLengths(at: position)
        guard segmentLengths == expected else {
            throw InferenceStateSnapshotError.invalidLayout
        }
        for layer in 0..<config.kvLayersCount where kinds[layer] != .linear {
            let rows = snapshotRows(layer: layer, at: position)
            for (buffer, stride) in [(kBuffers[layer], kStrides[layer]),
                                     (vBuffers[layer], vStrides[layer])] {
                for span in physicalSpans(layer: layer, rows: rows, stride: stride) {
                    payload.append(buffer.contents().advanced(by: span.offset)
                        .assumingMemoryBound(to: UInt8.self), count: span.length)
                }
            }
        }
    }

    /// `appendSnapshotPayload` into memory the caller sized from
    /// `segmentLengths`. Returns the bytes written.
    func writeSnapshotPayload(to base: UnsafeMutableRawPointer,
                              segmentLengths: [Int]) throws -> Int {
        guard segmentLengths == (try snapshotSegmentLengths(at: position)) else {
            throw InferenceStateSnapshotError.invalidLayout
        }
        var offset = 0
        for layer in 0..<config.kvLayersCount where kinds[layer] != .linear {
            let rows = snapshotRows(layer: layer, at: position)
            for (buffer, stride) in [(kBuffers[layer], kStrides[layer]),
                                     (vBuffers[layer], vStrides[layer])] {
                for span in physicalSpans(layer: layer, rows: rows, stride: stride) {
                    memcpy(base + offset, buffer.contents() + span.offset, span.length)
                    offset += span.length
                }
            }
        }
        return offset
    }

    /// Streams each K/V segment directly from `.storageModeShared` buffers
    /// into `writer` without allocating a contiguous payload buffer.
    func writeSnapshotPayload(to writer: SnapshotStreamWriter,
                              segmentLengths: [Int]) throws -> Int {
        guard segmentLengths == (try snapshotSegmentLengths(at: position)) else {
            throw InferenceStateSnapshotError.invalidLayout
        }
        var written = 0
        for layer in 0..<config.kvLayersCount where kinds[layer] != .linear {
            let rows = snapshotRows(layer: layer, at: position)
            for (buffer, stride) in [(kBuffers[layer], kStrides[layer]),
                                     (vBuffers[layer], vStrides[layer])] {
                for span in physicalSpans(layer: layer, rows: rows, stride: stride) {
                    try writer.write(from: buffer.contents() + span.offset, count: span.length)
                    written += span.length
                }
            }
        }
        return written
    }

    /// Streams each K/V segment directly from `reader` into `.storageModeShared`
    /// buffers without allocating an intermediate full-payload `Data`.
    func restoreSnapshot(position snapshotPosition: Int,
                         segmentLengths: [Int],
                         from reader: SnapshotStreamReader) throws {
        try reserve(tokens: snapshotPosition)
        let expected = try snapshotSegmentLengths(at: snapshotPosition)
        guard segmentLengths == expected else {
            throw InferenceStateSnapshotError.invalidLayout
        }
        for slot in 0..<slots { positions[slot] = 0 }
        for layer in 0..<config.kvLayersCount where kinds[layer] != .linear {
            let rows = snapshotRows(layer: layer, at: snapshotPosition)
            for (buffer, stride) in [(kBuffers[layer], kStrides[layer]),
                                     (vBuffers[layer], vStrides[layer])] {
                for span in physicalSpans(layer: layer, rows: rows, stride: stride) {
                    guard span.offset >= 0,
                          span.length <= buffer.length - span.offset else {
                        throw InferenceStateSnapshotError.invalidLayout
                    }
                    try reader.read(into: buffer.contents().advanced(by: span.offset),
                                    count: span.length)
                }
            }
        }
        positions[0] = snapshotPosition
    }

    /// The logical rows of `layer` a snapshot at `position` holds. A ring layer
    /// of a model that opted in (`snapshotsKeepWindowOnly`) holds only the rows
    /// its sliding window can still read: the ring also has room for a prefill
    /// chunk, five times the window on Inkling 2, and nothing ever reads that.
    private func snapshotRows(layer: Int, at position: Int) -> Range<Int> {
        let stored = min(position, capacityTokens[layer])
        guard snapshotsKeepWindowOnly, fp16RingEnabled, kinds[layer] == .swa,
              position > slidingWindowRows else {
            return 0..<stored
        }
        return (position - slidingWindowRows)..<position
    }

    /// Where `rows` lie in slot 0's region, in row order: two spans when a ring
    /// wraps between them. A whole prefix is copied as stored.
    private func physicalSpans(layer: Int, rows: Range<Int>,
                               stride: Int) -> [(offset: Int, length: Int)] {
        let capacity = capacityTokens[layer]
        let start = rows.lowerBound % capacity
        let first = min(rows.count, capacity - start)
        var spans = [(offset: start * stride, length: first * stride)]
        if first < rows.count { spans.append((offset: 0, length: (rows.count - first) * stride)) }
        return spans
    }

    func restoreSnapshot(position snapshotPosition: Int,
                         segmentLengths: [Int],
                         bytes: UnsafeRawBufferPointer,
                         offset: inout Int) throws {
        // Grow to the snapshot's position *before* computing the expected
        // lengths, because those lengths are a function of capacity:
        // `snapshotSegmentLengths` records `min(position, capacity)`. The saving
        // runner had grown to hold its prefix; a fresh receiver's full-attention
        // layers start at `initialCapacityTokens` (8192), so any snapshot past
        // that produced a different set of lengths and was refused as
        // `invalidLayout`. The restore could therefore never succeed for a long
        // prefix — which is the case the disk tier exists for, and why the
        // feature appeared simply not to work.
        try reserve(tokens: snapshotPosition)
        let expected = try snapshotSegmentLengths(at: snapshotPosition)
        guard segmentLengths == expected else {
            throw InferenceStateSnapshotError.invalidLayout
        }
        // Cursors only: `reset()` would shrink the stores this restore just
        // grew to hold the snapshot.
        for slot in 0..<slots { positions[slot] = 0 }
        for layer in 0..<config.kvLayersCount where kinds[layer] != .linear {
            let rows = snapshotRows(layer: layer, at: snapshotPosition)
            for (buffer, stride) in [(kBuffers[layer], kStrides[layer]),
                                     (vBuffers[layer], vStrides[layer])] {
                for span in physicalSpans(layer: layer, rows: rows, stride: stride) {
                    try copySnapshotSegment(bytes: bytes,
                                            offset: &offset,
                                            length: span.length,
                                            destination: buffer,
                                            destinationOffset: span.offset)
                }
            }
        }
        positions[0] = snapshotPosition
    }

    private func copySnapshotSegment(bytes: UnsafeRawBufferPointer,
                                     offset: inout Int,
                                     length: Int,
                                     destination: MTLBuffer,
                                     destinationOffset: Int) throws {
        guard destinationOffset >= 0,
              length <= destination.length - destinationOffset,
              offset >= 0,
              length >= 0,
              offset <= bytes.count - length,
              let source = bytes.baseAddress?.advanced(by: offset) else {
            throw InferenceStateSnapshotError.invalidLayout
        }
        memcpy(destination.contents().advanced(by: destinationOffset), source, length)
        offset += length
    }

    private func validateRange(start: Int, count: Int) {
        precondition(count >= 0, "count must be non-negative")
        precondition(start >= 0, "start must be non-negative")
        precondition(start + count <= maxContext,
                     "range \(start)..<\(start + count) exceeds maxContext \(maxContext)")
    }

    private func makeKeyView(buffer: MTLBuffer, layer: Int, offset: Int,
                             validTokenCount: Int) -> KVView {
        makeView(buffer: buffer, layer: layer, offset: offset,
                 validTokenCount: validTokenCount,
                 precision: keyPrecision, stride: kStrides[layer],
                 valueBytes: kValueBytes[layer])
    }

    private func makeValueView(buffer: MTLBuffer, layer: Int, offset: Int,
                               validTokenCount: Int) -> KVView {
        makeView(buffer: buffer, layer: layer, offset: offset,
                 validTokenCount: validTokenCount,
                 precision: valuePrecision, stride: vStrides[layer],
                 valueBytes: vValueBytes[layer])
    }

    private func makeView(buffer: MTLBuffer, layer: Int, offset: Int,
                          validTokenCount: Int,
                          precision: KVCachePrecision,
                          stride: Int,
                          valueBytes: Int) -> KVView {
        // A linear store holds `capacityTokens` rows until `reserve` grows it;
        // a view past that lets a kernel read or write beyond the buffer, and
        // what it then finds depends on whatever was allocated next. (A ring
        // layer indexes modulo its capacity and may cover more tokens.)
        assert(kinds[layer] == .linear || (fp16RingEnabled && kinds[layer] == .swa)
                   || validTokenCount <= capacityTokens[layer],
               "view of \(validTokenCount) tokens on layer \(layer), which holds "
                   + "\(capacityTokens[layer]); call reserve(tokens:) first")
        return KVView(buffer: buffer, offset: offset, stride: stride,
                      validTokenCount: validTokenCount, precision: precision,
                      valueBytes: valueBytes, groupSize: Self.quantizationGroupSize)
    }

    private static func rowLayout(elements: Int,
                                  precision: KVCachePrecision) -> (stride: Int, valueBytes: Int) {
        if precision == .fp16 {
            return (elements * fp16Size, elements * fp16Size)
        }
        let packed = (elements * precision.rawValue + 7) / 8
        let alignedPacked = (packed + 1) & ~1
        let groups = (elements + quantizationGroupSize - 1) / quantizationGroupSize
        return (alignedPacked + groups * 2 * fp16Size, alignedPacked)
    }

    private func validateValidTokenCount(_ count: Int) {
        precondition(count >= 0, "validTokenCount must be non-negative")
        precondition(count <= maxContext,
                     "validTokenCount \(count) exceeds maxContext \(maxContext)")
    }

    private func validateSlot(_ slot: Int) {
        precondition(slot >= 0 && slot < slots,
                     "slot \(slot) is out of range 0..<\(slots)")
    }

    private func physicalSlot(layer: Int, position: Int) -> Int {
        precondition(capacityTokens[layer] > 0, "layer has no KV storage")
        return position % capacityTokens[layer]
    }

    private func validateContiguousPhysicalRange(layer: Int, start: Int, count: Int) {
        guard count > 0, fp16RingEnabled, kinds[layer] == .swa else { return }
        let capacity = capacityTokens[layer]
        let physicalStart = start % capacity
        precondition(physicalStart + count <= capacity,
                     "range \(start)..<\(start + count) wraps KV ring capacity \(capacity)")
    }
}
