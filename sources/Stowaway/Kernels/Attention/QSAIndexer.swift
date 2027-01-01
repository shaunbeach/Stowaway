import Foundation
import Metal

/// Qwen Sparse Attention's block indexer.
///
/// A small head set (4 heads of 128 against the attention's 24 of 256) scores
/// mean-pooled blocks of keys, and the attention is then restricted to the
/// highest-scoring blocks plus the ragged tail of the current query's own
/// block. Below `QSAExactness.maximumExactVisibleKeys` the selection is
/// vacuous and dense attention computes the same thing; past it, this is what
/// makes the model faithful rather than merely fluent.
///
/// Two caches, both per QSA layer:
///
/// - a small **raw-key tail ring** (`rawRingCapacity` rows, a multiple of
///   `compressRatio`, default 64 = 16 KiB per layer), cached before norm and
///   rope exactly as the reference does, because a block's pooled vector is
///   the mean of raw members and normalizing first would change what is
///   averaged. Completed blocks are never repooled, so raw keys older than
///   the ring are discarded instead of growing with the context; prefill
///   chunks stage through one shared `prefillRawBuf` across layers;
/// - the **pooled** block vectors, post-norm and post-rope. Only the block
///   holding the newest token changes on a decode step, so a step repools one
///   block and leaves the history alone.
///
/// The block's rope position is `blockIndex * compressRatio` -- the position
/// of its first member, not the query's.
///
/// Rope covers the first `rotaryDim` dims of each indexer head: the main
/// attention's rotary width (`head_dim * partial_rotary_factor`, 64 for
/// Qwen3.8 and Qwen4), not the indexer's own head width. Transformers'
/// `qwen4_exp` and `qwen4_moe` hand the indexer the attention's cos/sin, and
/// `apply_rotary_pos_emb` rotates `cos.shape[-1]` dims; llama.cpp's
/// `qwen4exp` ropes it with the model's `n_rot`. The rest pass through.
public final class QSAIndexer {
    /// Where rope positions come from when they are not the KV index.
    ///
    /// After an image a token's rotary position is its index plus the slot's
    /// mRoPE delta (`offset`); while a prompt with images is prefilled, every
    /// row has its own (temporal, height, width) position instead (`mrope`).
    /// The indexer turns with the attention's cos/sin in both cases, as
    /// Transformers' `Qwen4MoeTextQSAIndexer` does, and a pooled block takes
    /// its first member's position, all three components of it.
    struct RopePositions {
        /// Added to every 1-D position.
        var offset: Int = 0
        var mrope: MRoPE?

        struct MRoPE {
            /// The chunk's rows, one `SIMD4<Int32>` each.
            let rows: MRoPEChunkPositions
            /// Indexed by absolute block number: each block's first member.
            let blocks: MTLBuffer
        }
    }

    struct Weights {
        let queryProjection: TensorView
        let keyProjection: TensorView
        let queryNorm: TensorView
        let keyNorm: TensorView
    }

    let heads: Int
    let headDim: Int
    let compressRatio: Int
    let budget: Int
    let ropeTheta: Float
    let rotaryDim: Int
    /// Rows held per layer in the raw-key tail ring (a multiple of
    /// `compressRatio`, at least `rawRingMinRows`), so a single block never
    /// wraps across the end of the ring and a short speculative rollback keeps
    /// the partial block intact.
    let rawRingCapacity: Int

    /// Minimum raw-key rows kept per layer between turns (16 KiB at D=128,
    /// matching one Apple Silicon VM page and covering speculative rollbacks).
    static let rawRingMinRows = 64

    /// Raw-key tail-ring rows for `compressRatio`: always a multiple of
    /// `compressRatio` so no block straddles the ring wrap boundary.
    static func rawRingRows(compressRatio: Int) -> Int {
        precondition(compressRatio > 0)
        return ((max(rawRingMinRows, compressRatio) + compressRatio - 1)
                / compressRatio) * compressRatio
    }

    private let ctx: MetalContext
    private let poolPSO: MTLComputePipelineState
    private let poolRangePSO: MTLComputePipelineState
    private let scorePSO: MTLComputePipelineState
    private let scoreRowsPSO: MTLComputePipelineState
    /// Decode selection on the GPU; nil when the kernel is unavailable.
    private let selectPSO: MTLComputePipelineState?
    /// Prefill selection on the GPU, one threadgroup per query row; nil when
    /// the kernel is unavailable.
    private let selectRowsPSO: MTLComputePipelineState?
    private let rms: RMSNorm
    private let rope: RoPE
    /// The interleaved-mRoPE kernel the attention uses, for image prompts.
    private let mrope: PrefillRoPE
    private let gemv: SlotGEMV

    /// The queue the runner encodes indexer work on. When set, replaced or
    /// dropped buffers are emptied as soon as that queue has finished every
    /// use of them, instead of trusting the last reference to go away.
    var retireQueue: MTLCommandQueue?

    /// `[heads * headDim]` query scratch, normed and roped in place.
    private let queryBuf: MTLBuffer
    /// One token's raw key, before it joins the cache.
    private let keyBuf: MTLBuffer
    /// Per layer: `[rawRingCapacity, headDim]` raw-key tail ring and
    /// `[reservedTokens / compressRatio + 1, headDim]` pooled blocks.
    private var rawKeys: [Int: MTLBuffer] = [:]
    private var pooled: [Int: MTLBuffer] = [:]
    /// Shared across layers for prefill chunk raw-key projections:
    /// `[tokens + compressRatio - 1, headDim]` FP16, grown on demand.
    private var prefillRawBuf: MTLBuffer?
    /// `[n_blocks]` float scores, and the `[capacity]` byte selection.
    /// Bytes of the prefill scratch currently held (scores, selection mask,
    /// compacted indices, chunk queries and raw-key staging), for
    /// STOWAWAY_PREFILL_MEMTRACE.
    var prefillScratchBytes: Int {
        scoresBuf.length + keepBuf.length + (queryRowsBuf?.length ?? 0)
            + (prefillRawBuf?.length ?? 0)
            + (keepIndexBuf?.length ?? 0) + (keepCountBuf?.length ?? 0)
    }
    private var scoresBuf: MTLBuffer
    private var keepBuf: MTLBuffer
    /// Compacted selection: `selectionWidth` ascending key indices per query,
    /// plus how many of them are valid. The mask form costs the attention
    /// kernel one byte-load per *visible* key per query per head, which is
    /// O(context) work to discover an O(budget) answer -- measured at 4.53s per
    /// layer-chunk at 10k context against 1.42s at 2.4k, where context and
    /// budget coincide. Compacted, the loop is the budget regardless of depth.
    private var keepIndexBuf: MTLBuffer?
    private var keepCountBuf: MTLBuffer?
    /// The most positions the caches may ever hold (the runner's context).
    private(set) var capacity: Int
    /// Positions every layer's caches have room for now; see `reserve`.
    private(set) var reservedTokens: Int
    /// Chunk-sized scratch, grown on demand: a prefill chunk needs a query
    /// row and a selection row per token, which decode does not.
    private var queryRowsBuf: MTLBuffer?
    private var lastScoredBlocks = 0
    /// Blocks scored per query row by the most recent chunk pass.
    var scoredBlocksPerRow: Int { lastScoredBlocks }

    /// Cells a query keeps: the budget plus the tail block's extra members.
    var selectionWidth: Int { budget + compressRatio - 1 }

    init(context: MetalContext, config: SparseIndexerConfig,
         budget: Int? = nil,
         ropeTheta: Float, rotaryDim: Int, capacity: Int, weightBits: Int = 4) throws {
        precondition(config.enabled, "QSAIndexer requires a configured indexer")
        precondition(capacity > 0)
        precondition(rotaryDim > 0 && rotaryDim <= config.headDim && rotaryDim.isMultiple(of: 2),
                     "indexer rotary width \(rotaryDim) must be even and within its \(config.headDim)-wide heads")
        self.ctx = context
        self.heads = config.numHeads
        self.headDim = config.headDim
        self.compressRatio = config.compressRatio
        self.budget = budget ?? config.budget
        self.ropeTheta = ropeTheta
        self.rotaryDim = rotaryDim
        self.rawRingCapacity = Self.rawRingRows(compressRatio: config.compressRatio)
        self.capacity = capacity
        self.reservedTokens = Self.initialTokens(capacity: capacity)
        self.poolPSO = try context.pipeline("qsa_pool_block")
        self.poolRangePSO = try context.pipeline("qsa_pool_blocks")
        self.scorePSO = try context.pipeline("qsa_block_scores")
        self.scoreRowsPSO = try context.pipeline("qsa_block_scores_rows")
        self.selectPSO = try? context.pipeline("qsa_select_decode")
        self.selectRowsPSO = try? context.pipeline("qsa_select_prefill_rows")
        self.rms = try RMSNorm(context: context)
        self.rope = try RoPE(context: context)
        self.mrope = try PrefillRoPE(context: context)
        self.gemv = try SlotGEMV(context: context, weightBits: weightBits)
        let f16 = MemoryLayout<Float16>.stride
        guard let query = context.device.makeBuffer(
                  length: heads * headDim * f16, options: .storageModeShared),
              let key = context.device.makeBuffer(
                  length: headDim * f16, options: .storageModeShared),
              let scores = context.device.makeBuffer(
                  length: max(1, capacity / compressRatio + 1)
                      * MemoryLayout<Float>.stride,
                  options: .storageModeShared),
              let keep = context.device.makeBuffer(
                  length: capacity, options: .storageModeShared) else {
            throw MetalError.bufferAllocationFailed("QSA indexer scratch")
        }
        self.queryBuf = query
        self.keyBuf = key
        self.scoresBuf = scores
        self.keepBuf = keep
    }

    /// The most recent selection and the scores behind it, for A/B-ing two
    /// paths that should agree.
    /// The pooled block cache for one layer, post-norm and post-rope.
    func debugPooled(layer: Int, blocks: Int) -> [Float]? {
        guard let pool = pooled[layer] else { return nil }
        let ptr = pool.contents().bindMemory(to: Float16.self,
                                             capacity: blocks * headDim)
        return (0..<blocks * headDim).map { Float(ptr[$0]) }
    }

    /// Raw indexer keys currently held in `layer`'s tail ring (at most
    /// `rawRingCapacity` rows, ordered by ring slot), before norm and rope.
    func debugRawKeys(layer: Int, count: Int) -> [Float]? {
        guard let raw = rawKeys[layer] else { return nil }
        let rows = min(max(count, 0), rawRingCapacity)
        let ptr = raw.contents().bindMemory(to: Float16.self,
                                            capacity: rows * headDim)
        return (0..<rows * headDim).map { Float(ptr[$0]) }
    }

    /// One raw indexer key row from `layer`'s tail ring at logical `position`.
    func debugRawKeyRow(layer: Int, position: Int) -> [Float]? {
        guard let raw = rawKeys[layer], position >= 0 else { return nil }
        let slot = position % rawRingCapacity
        let ptr = raw.contents().bindMemory(to: Float16.self,
                                            capacity: rawRingCapacity * headDim)
        let base = slot * headDim
        return (0..<headDim).map { Float(ptr[base + $0]) }
    }

    func debugSnapshot(cells: Int, blocks: Int) -> (keep: [UInt8], scores: [Float]) {
        let k = keepBuf.contents().bindMemory(to: UInt8.self, capacity: cells)
        let sc = scoresBuf.contents().bindMemory(to: Float.self, capacity: blocks)
        return ((0..<cells).map { k[$0] }, (0..<blocks).map { sc[$0] })
    }

    /// The block-score scratch, so a test can drive the selection with known
    /// rankings instead of whatever the scoring kernel happens to produce.
    var scoresForTesting: MTLBuffer { scoresBuf }

    /// The raw-key and pooled-block buffers for one layer, for tests.
    func debugLayerBuffers(layer: Int) -> (raw: MTLBuffer, pooled: MTLBuffer)? {
        guard let raw = rawKeys[layer], let pool = pooled[layer] else { return nil }
        return (raw, pool)
    }

    /// The selection buffer the attention reads, or nil when every visible
    /// key is kept and the mask would be a no-op.
    var keepMask: MTLBuffer { keepBuf }

    /// Drops every layer's caches; the next sequence starts at the initial size.
    func reset() {
        let retired = Array(rawKeys.values) + Array(pooled.values)
        rawKeys.removeAll()
        pooled.removeAll()
        reservedTokens = Self.initialTokens(capacity: capacity)
        retire(retired)
    }

    /// Bytes one layer's raw-key tail ring and pooled-block cache take for `tokens`.
    static func layerBytes(headDim: Int, compressRatio: Int, tokens: Int) -> Int {
        let f16 = MemoryLayout<Float16>.stride
        return (rawRingRows(compressRatio: compressRatio) + tokens / compressRatio + 1)
            * headDim * f16
    }

    /// Bytes the key caches of every sparse-attention layer hold once a
    /// sequence of `tokens` has been reserved: the same capacity ladder as the
    /// K/V cache (`KVCacheManager.capacity(toHold:maxContext:)`). Zero for a
    /// model without the indexer. For the `--ram` planner, which budgets the
    /// conversation it covers rather than the advertised context.
    public static func plannedBytes(config: ArchConfig, tokens: Int, maxContext: Int) -> Int {
        let indexer = config.sparseIndexer
        guard indexer.enabled, tokens > 0, maxContext > 0 else { return 0 }
        let layers = config.fullAttentionLayerMask.filter { $0 == 1 }.count
        let held = KVCacheManager.capacity(toHold: min(tokens, maxContext), maxContext: maxContext)
        return layers * layerBytes(headDim: indexer.headDim,
                                   compressRatio: indexer.compressRatio, tokens: held)
    }

    /// Bytes the layers' key caches hold now.
    var allocatedBytes: Int {
        rawKeys.values.reduce(0) { $0 + $1.length } + pooled.values.reduce(0) { $0 + $1.length }
    }

    /// What `allocatedBytes` would be with the layers made so far sized to
    /// hold `tokens`: the K/V cache's `allocatedBytes(holding:)` for the key
    /// caches.
    func allocatedBytes(holding tokens: Int) -> Int {
        let held = KVCacheManager.capacity(toHold: min(max(tokens, 1), capacity),
                                           maxContext: capacity)
        return rawKeys.count * Self.layerBytes(headDim: headDim, compressRatio: compressRatio,
                                               tokens: held)
    }

    /// The size a sequence starts at: the K/V cache's first step.
    private static func initialTokens(capacity: Int) -> Int {
        KVCacheManager.capacity(toHold: 1, maxContext: capacity)
    }

    /// Whether `reserve(tokens:)` will grow the reserved caches.
    func willGrow(forTokens tokens: Int) -> Bool {
        let needed = min(max(tokens, 1), capacity)
        return reservedTokens < needed
    }

    /// Makes room for positions `0..<tokens` in every layer's caches, copying
    /// what they hold, and gives memory back when they hold far more than the
    /// sequence needs. The same sizes and slack as the K/V cache's `reserve`,
    /// and called where it is, before anything for these positions is
    /// encoded: at that point no command buffer still writes these caches, so
    /// the copy is a plain `memcpy` (the buffers are shared). Encoders fetch
    /// the buffers per call through `layerBuffers` and never keep them across
    /// tokens. Rows at and past `tokens` are not live -- a prefill starting
    /// there overwrites them -- so a shrink keeps only what fits.
    func reserve(tokens: Int) throws {
        let needed = min(max(tokens, 1), capacity)
        let fit = KVCacheManager.capacity(toHold: needed, maxContext: capacity)
        let target: Int
        if reservedTokens < needed {
            target = fit
        } else if reservedTokens - fit >= KVCacheManager.shrinkSlackTokens {
            target = fit
        } else {
            return
        }
        let kept = min(reservedTokens, target)
        let layers = Array(pooled.keys)
        // Drain `retireQueue` once before the resize loop so every replaced
        // pooled buffer can be purged synchronously right after its `memcpy`,
        // capping the resize memory spike to one layer instead of all layers.
        let drained = layers.isEmpty ? false : drainRetireQueue()
        for layer in layers {
            guard let oldPool = pooled[layer] else { continue }
            let pool = try makePooledBuffer(layer, tokens: target)
            let f16 = MemoryLayout<Float16>.stride
            memcpy(pool.contents(), oldPool.contents(),
                   min((kept / compressRatio + 1) * headDim * f16, oldPool.length, pool.length))
            pooled[layer] = pool
            if drained {
                if oldPool.length >= 4 && oldPool.heap == nil
                    && oldPool.hazardTrackingMode != .untracked {
                    _ = oldPool.setPurgeableState(.empty)
                }
            } else {
                retire([oldPool])
            }
        }
        reservedTokens = target
    }

    private func drainRetireQueue() -> Bool {
        guard let queue = retireQueue,
              let commandBuffer = queue.makeCommandBuffer() else { return false }
        commandBuffer.label = "qsa.retire.drain"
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
        let eligible = buffers.filter {
            $0.length >= 4 && $0.heap == nil && $0.hazardTrackingMode != .untracked
        }
        guard !eligible.isEmpty, let queue = retireQueue,
              let commandBuffer = queue.makeCommandBuffer(),
              let blit = commandBuffer.makeBlitCommandEncoder() else { return }
        for buffer in eligible {
            blit.fill(buffer: buffer, range: 0..<4, value: 0)
        }
        blit.endEncoding()
        commandBuffer.label = "qsa.retire"
        // Handed to the completion handler and touched only there: nothing
        // else holds these buffers' role any more.
        nonisolated(unsafe) let retired = eligible
        commandBuffer.addCompletedHandler { _ in
            for buffer in retired { _ = buffer.setPurgeableState(.empty) }
        }
        commandBuffer.commit()
    }

    private func makePooledBuffer(_ layer: Int, tokens: Int) throws -> MTLBuffer {
        let f16 = MemoryLayout<Float16>.stride
        guard let pool = ctx.device.makeBuffer(
                  length: (tokens / compressRatio + 1) * headDim * f16,
                  options: .storageModeShared) else {
            throw MetalError.bufferAllocationFailed("QSA indexer pooled layer \(layer)")
        }
        pool.label = "qsa.pooled.L\(layer)"
        return pool
    }

    private func makeLayerBuffers(_ layer: Int, tokens: Int) throws
        -> (raw: MTLBuffer, pooled: MTLBuffer) {
        let f16 = MemoryLayout<Float16>.stride
        guard let raw = ctx.device.makeBuffer(
                  length: rawRingCapacity * headDim * f16, options: .storageModeShared) else {
            throw MetalError.bufferAllocationFailed("QSA indexer raw ring layer \(layer)")
        }
        raw.label = "qsa.rawRing.L\(layer)"
        let pool = try makePooledBuffer(layer, tokens: tokens)
        return (raw, pool)
    }

    /// A layer's caches, made at the reserved size on first use. They used to
    /// be sized to the full context (262,144 tokens: ~84 MB a layer, ~0.8 GiB
    /// over Qwen4's ten sparse layers) outside the `--ram` plan; now they grow
    /// with `reserve`, as the K/V cache does.
    private func layerBuffers(_ layer: Int) throws -> (raw: MTLBuffer, pooled: MTLBuffer) {
        if let raw = rawKeys[layer], let pool = pooled[layer] {
            return (raw, pool)
        }
        let made = try makeLayerBuffers(layer, tokens: reservedTokens)
        rawKeys[layer] = made.raw
        pooled[layer] = made.pooled
        return made
    }

    /// Throws unless `reserve` has made room for positions `0..<tokens`.
    private func requireReserved(_ tokens: Int) throws {
        guard tokens <= reservedTokens else {
            throw MetalError.bufferAllocationFailed(
                "QSA indexer holds \(reservedTokens) positions, \(tokens) needed: reserve first")
        }
    }

    /// Appends this token's raw indexer key and repools the block it lands
    /// in. `position` is the token's absolute position.
    func encodeAppendKey(commandBuffer: MTLCommandBuffer,
                         hidden: MTLBuffer, hiddenOffset: Int = 0,
                         weights: Weights, layer: Int, position: Int, ropeOffset: Int = 0,
                         eps: Float) throws {
        precondition(position < capacity,
                     "QSA indexer capacity \(capacity) exceeded at \(position)")
        try requireReserved(position + 1)
        let buffers = try layerBuffers(layer)
        let key = weights.keyProjection
        let ringSlot = position % rawRingCapacity
        try gemv.encode(commandBuffer: commandBuffer,
                        weights: key.buffer, weightsOffset: Int(key.offset),
                        scales: key.buffer, scalesOffset: Int(key.scaleOffset),
                        biases: key.buffer, biasesOffset: Int(key.biasOffset),
                        x: hidden, xOffset: hiddenOffset,
                        y: buffers.raw,
                        yOffset: ringSlot * headDim * MemoryLayout<Float16>.stride,
                        m: UInt32(headDim), n: UInt32(hiddenColumns(key)),
                        isBF16: key.dtype == 1)

        // Repool the block this token joined. Members present is what the
        // mean divides by, so a tail block is not diluted by absent members.
        // Because `rawRingCapacity` is a multiple of `compressRatio`, the
        // block's slots `[first % rawRingCapacity ..< +count]` never wrap.
        let block = position / compressRatio
        let first = block * compressRatio
        let count = position - first + 1
        try encodePool(commandBuffer: commandBuffer, buffers: buffers,
                       block: block, first: first % rawRingCapacity, count: count)
        try rms.encodeBF16W(commandBuffer: commandBuffer,
                            x: buffers.pooled,
                            xOffset: block * headDim * MemoryLayout<Float16>.stride,
                            weight: weights.keyNorm.buffer,
                            weightOffset: Int(weights.keyNorm.offset),
                            out: buffers.pooled,
                            outOffset: block * headDim * MemoryLayout<Float16>.stride,
                            d: UInt32(headDim), eps: eps)
        try rope.encodeNeoxSubdim(commandBuffer: commandBuffer,
                              data: buffers.pooled,
                              dataOffset: block * headDim * MemoryLayout<Float16>.stride,
                              position: UInt32(first + ropeOffset),
                              headDim: UInt32(headDim), numHeads: UInt32(1),
                              rotaryDim: UInt32(rotaryDim), theta: ropeTheta)
    }

    /// Columns of a `[rows, columns]` projection, from the recorded shape.
    private func hiddenColumns(_ view: TensorView) -> Int {
        Int(view.shape.1)
    }

    private func encodePool(commandBuffer: MTLCommandBuffer,
                            buffers: (raw: MTLBuffer, pooled: MTLBuffer),
                            block: Int, first: Int, count: Int) throws {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        enc.setComputePipelineState(poolPSO)
        enc.setBuffer(buffers.raw, offset: 0, index: 0)
        enc.setBuffer(buffers.pooled, offset: 0, index: 1)
        var d = UInt32(headDim), b = UInt32(block)
        var f = UInt32(first), c = UInt32(count)
        enc.setBytes(&d, length: MemoryLayout<UInt32>.size, index: 2)
        enc.setBytes(&b, length: MemoryLayout<UInt32>.size, index: 3)
        enc.setBytes(&f, length: MemoryLayout<UInt32>.size, index: 4)
        enc.setBytes(&c, length: MemoryLayout<UInt32>.size, index: 5)
        let w = min(poolPSO.maxTotalThreadsPerThreadgroup, 256)
        enc.dispatchThreads(MTLSize(width: headDim, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: w, height: 1, depth: 1))
        enc.endEncoding()
    }

    /// The first block of a chunk may already hold members from the previous
    /// one, and the last may be ragged; repooling from
    /// `startPosition / compressRatio` through the end covers both without a
    /// special case for either.
    /// Repools every block a prefill chunk touched. The caller has already
    /// projected the chunk's raw keys into the cache at
    /// `rawKeyDestination(layer:startPosition:)`.
    func encodePoolPrefill(commandBuffer: MTLCommandBuffer,
                           weights: Weights, layer: Int,
                           startPosition: Int, tokens: Int,
                           eps: Float, rope positions: RopePositions = RopePositions()) throws {
        precondition(tokens > 0, "QSA prefill pooling requires at least one token")
        precondition(startPosition + tokens <= capacity,
                     "QSA indexer capacity \(capacity) exceeded at "
                         + "\(startPosition + tokens)")
        try requireReserved(startPosition + tokens)
        let buffers = try layerBuffers(layer)
        guard let prefillRaw = prefillRawBuf else {
            throw MetalError.commandEncoderFailed
        }
        let f16 = MemoryLayout<Float16>.stride
        let rowBytes = headDim * f16
        let endPosition = startPosition + tokens
        let firstBlock = startPosition / compressRatio
        let lastBlock = (endPosition - 1) / compressRatio
        let blockCount = lastBlock - firstBlock + 1
        let firstBlockPos = firstBlock * compressRatio
        let prefixCount = startPosition - firstBlockPos
        if prefixCount > 0 {
            try encodeCopyRawPrefix(commandBuffer: commandBuffer, from: buffers.raw,
                                    to: prefillRaw, firstBlockPos: firstBlockPos,
                                    prefixCount: prefixCount, rowBytes: rowBytes)
        }
        try encodePoolRange(commandBuffer: commandBuffer, rawKeys: prefillRaw,
                            rawBase: firstBlockPos, pooled: buffers.pooled,
                            firstBlock: firstBlock, blockCount: blockCount,
                            visibleKeys: endPosition)
        try encodeSaveRawTail(commandBuffer: commandBuffer, from: prefillRaw,
                              to: buffers.raw, firstBlockPos: firstBlockPos,
                              endPosition: endPosition, tokens: tokens, rowBytes: rowBytes)
        try rms.encodeBF16WPerHead(commandBuffer: commandBuffer,
                                   x: buffers.pooled,
                                   xOffset: firstBlock * headDim * f16,
                                   weight: weights.keyNorm.buffer,
                                   weightOffset: Int(weights.keyNorm.offset),
                                   out: buffers.pooled,
                                   outOffset: firstBlock * headDim * f16,
                                   headDim: UInt32(headDim),
                                   numHeads: blockCount, eps: eps)
        if let image = positions.mrope {
            try mrope.encodeMRoPENeoxSubdim(
                commandBuffer: commandBuffer,
                data: buffers.pooled,
                dataOffset: firstBlock * headDim * f16,
                positions: image.blocks,
                positionsOffset: firstBlock * MemoryLayout<SIMD4<Int32>>.stride,
                sections: image.rows.sections,
                queryCount: UInt32(blockCount),
                headDim: UInt32(headDim), numHeads: 1,
                rotaryDim: UInt32(rotaryDim),
                tokenStrideElements: UInt32(headDim), theta: ropeTheta)
            return
        }
        try rope.encodeNeoxSubdimStrided(
            commandBuffer: commandBuffer,
            data: buffers.pooled,
            dataOffset: firstBlock * headDim * f16,
            position: UInt32(firstBlock * compressRatio + positions.offset),
            headDim: UInt32(headDim), numHeads: 1,
            rotaryDim: UInt32(rotaryDim), numTokens: UInt32(blockCount),
            stride: UInt32(compressRatio), theta: ropeTheta)
    }

    /// Copies the straddling first block's existing prefix rows from the layer's
    /// tail ring into the start of `prefillRaw`. `firstBlockPos` and
    /// `rawRingCapacity` are both multiples of `compressRatio`, so the prefix
    /// slice never wraps across the end of the ring.
    private func encodeCopyRawPrefix(commandBuffer: MTLCommandBuffer,
                                     from rawRing: MTLBuffer,
                                     to prefillRaw: MTLBuffer,
                                     firstBlockPos: Int, prefixCount: Int,
                                     rowBytes: Int) throws {
        guard let blit = commandBuffer.makeBlitCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        let srcSlot = firstBlockPos % rawRingCapacity
        blit.copy(from: rawRing, sourceOffset: srcSlot * rowBytes,
                  to: prefillRaw, destinationOffset: 0,
                  size: prefixCount * rowBytes)
        blit.endEncoding()
    }

    /// Persists the trailing `min(tokens, rawRingCapacity)` newly projected raw
    /// keys into the layer's tail ring so subsequent chunks, decode steps,
    /// rollbacks and snapshots have the intact tail.
    private func encodeSaveRawTail(commandBuffer: MTLCommandBuffer,
                                   from prefillRaw: MTLBuffer,
                                   to rawRing: MTLBuffer,
                                   firstBlockPos: Int, endPosition: Int,
                                   tokens: Int, rowBytes: Int) throws {
        let copyCount = min(tokens, rawRingCapacity)
        guard copyCount > 0 else { return }
        guard let blit = commandBuffer.makeBlitCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        let copyStart = endPosition - copyCount
        let srcStartRow = copyStart - firstBlockPos
        let dstStart = copyStart % rawRingCapacity
        let firstRun = min(copyCount, rawRingCapacity - dstStart)
        blit.copy(from: prefillRaw, sourceOffset: srcStartRow * rowBytes,
                  to: rawRing, destinationOffset: dstStart * rowBytes,
                  size: firstRun * rowBytes)
        let secondRun = copyCount - firstRun
        if secondRun > 0 {
            blit.copy(from: prefillRaw, sourceOffset: (srcStartRow + firstRun) * rowBytes,
                      to: rawRing, destinationOffset: 0,
                      size: secondRun * rowBytes)
        }
        blit.endEncoding()
    }

    /// The shared raw-key staging slice a prefill chunk's projection should
    /// write into, leaving `startPosition % compressRatio` leading rows for a
    /// straddling first block's prefix from the layer's tail ring.
    func rawKeyDestination(layer: Int, startPosition: Int, tokens: Int = 1) throws
        -> (buffer: MTLBuffer, offset: Int) {
        try requireReserved(startPosition + tokens)
        _ = try layerBuffers(layer)
        let prefixCount = startPosition % compressRatio
        try growPrefillRawScratch(rows: prefixCount + tokens)
        guard let prefillRaw = prefillRawBuf else {
            throw MetalError.bufferAllocationFailed("QSA indexer chunk raw keys")
        }
        return (prefillRaw,
                prefixCount * headDim * MemoryLayout<Float16>.stride)
    }

    private func encodePoolRange(commandBuffer: MTLCommandBuffer,
                                 rawKeys: MTLBuffer, rawBase: Int,
                                 pooled: MTLBuffer,
                                 firstBlock: Int, blockCount: Int,
                                 visibleKeys: Int) throws {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        enc.setComputePipelineState(poolRangePSO)
        enc.setBuffer(rawKeys, offset: 0, index: 0)
        enc.setBuffer(pooled, offset: 0, index: 1)
        var d = UInt32(headDim), fb = UInt32(firstBlock)
        var bc = UInt32(blockCount), r = UInt32(compressRatio)
        var n = UInt32(visibleKeys), base = UInt32(rawBase)
        enc.setBytes(&d, length: MemoryLayout<UInt32>.size, index: 2)
        enc.setBytes(&fb, length: MemoryLayout<UInt32>.size, index: 3)
        enc.setBytes(&bc, length: MemoryLayout<UInt32>.size, index: 4)
        enc.setBytes(&r, length: MemoryLayout<UInt32>.size, index: 5)
        enc.setBytes(&n, length: MemoryLayout<UInt32>.size, index: 6)
        enc.setBytes(&base, length: MemoryLayout<UInt32>.size, index: 7)
        let w = min(poolRangePSO.maxTotalThreadsPerThreadgroup, 256)
        enc.dispatchThreads(
            MTLSize(width: headDim * blockCount, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: w, height: 1, depth: 1))
        enc.endEncoding()
    }

    /// Scores every block against this token's indexer query.
    func encodeScores(commandBuffer: MTLCommandBuffer,
                      hidden: MTLBuffer, hiddenOffset: Int = 0,
                      weights: Weights, layer: Int, position: Int, ropeOffset: Int = 0,
                      eps: Float) throws {
        let buffers = try layerBuffers(layer)
        let query = weights.queryProjection
        try gemv.encode(commandBuffer: commandBuffer,
                        weights: query.buffer, weightsOffset: Int(query.offset),
                        scales: query.buffer, scalesOffset: Int(query.scaleOffset),
                        biases: query.buffer, biasesOffset: Int(query.biasOffset),
                        x: hidden, xOffset: hiddenOffset,
                        y: queryBuf,
                        m: UInt32(heads * headDim), n: UInt32(hiddenColumns(query)),
                        isBF16: query.dtype == 1)
        try rms.encodeBF16WPerHead(commandBuffer: commandBuffer,
                                   x: queryBuf,
                                   weight: weights.queryNorm.buffer,
                                   weightOffset: Int(weights.queryNorm.offset),
                                   out: queryBuf,
                                   headDim: UInt32(headDim), numHeads: heads,
                                   eps: eps)
        try rope.encodeNeoxSubdim(commandBuffer: commandBuffer,
                              data: queryBuf,
                              position: UInt32(position + ropeOffset),
                              headDim: UInt32(headDim), numHeads: UInt32(heads),
                              rotaryDim: UInt32(rotaryDim), theta: ropeTheta)

        let blocks = position / compressRatio + 1
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        enc.setComputePipelineState(scorePSO)
        enc.setBuffer(queryBuf, offset: 0, index: 0)
        enc.setBuffer(buffers.pooled, offset: 0, index: 1)
        enc.setBuffer(scoresBuf, offset: 0, index: 2)
        var d = UInt32(headDim), h = UInt32(heads), b = UInt32(blocks)
        enc.setBytes(&d, length: MemoryLayout<UInt32>.size, index: 3)
        enc.setBytes(&h, length: MemoryLayout<UInt32>.size, index: 4)
        enc.setBytes(&b, length: MemoryLayout<UInt32>.size, index: 5)
        let w = min(scorePSO.maxTotalThreadsPerThreadgroup, 256)
        enc.dispatchThreads(MTLSize(width: blocks, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: w, height: 1, depth: 1))
        enc.endEncoding()
    }

    /// Scores every block against every query in a prefill chunk.
    ///
    /// `blockInput` is the chunk's `[tokens, hidden]` block input; the query
    /// projection, its norm and its rope all run over the whole chunk, with
    /// the rope advancing one position per row.
    func encodeScoresPrefill(commandBuffer: MTLCommandBuffer,
                             blockInput: MTLBuffer,
                             weights: Weights, layer: Int,
                             startPosition: Int, tokens: Int,
                             eps: Float,
                             rope positions: RopePositions = RopePositions(),
                             project: (MTLCommandBuffer, TensorView, MTLBuffer,
                                       MTLBuffer, Int, Int, Int) throws -> Void) throws {
        try encodeQueriesPrefill(commandBuffer: commandBuffer, blockInput: blockInput,
                                 weights: weights, startPosition: startPosition,
                                 tokens: tokens, eps: eps, rope: positions,
                                 project: project)
        let blocks = (startPosition + tokens - 1) / compressRatio + 1
        try growScoreScratch(count: blocks * tokens)
        try encodeScoreRows(commandBuffer: commandBuffer, pooled: try layerBuffers(layer).pooled,
                            blocks: blocks, firstRow: 0, rows: tokens)
        lastScoredBlocks = blocks
    }

    /// The chunk's indexer queries, projected, normed and roped into the
    /// chunk-query scratch: the first half of `encodeScoresPrefill`.
    func encodeQueriesPrefill(commandBuffer: MTLCommandBuffer,
                              blockInput: MTLBuffer,
                              weights: Weights,
                              startPosition: Int, tokens: Int,
                              eps: Float,
                              rope positions: RopePositions = RopePositions(),
                              project: (MTLCommandBuffer, TensorView, MTLBuffer,
                                        MTLBuffer, Int, Int, Int) throws -> Void) throws {
        let query = weights.queryProjection
        try growQueryScratch(rows: tokens)
        try project(commandBuffer, query, blockInput, queryRowsBuf!,
                    heads * headDim, hiddenColumns(query), tokens)
        try rms.encodeBF16WPerHead(commandBuffer: commandBuffer,
                                   x: queryRowsBuf!,
                                   weight: weights.queryNorm.buffer,
                                   weightOffset: Int(weights.queryNorm.offset),
                                   out: queryRowsBuf!,
                                   headDim: UInt32(headDim),
                                   numHeads: heads * tokens, eps: eps)
        if let image = positions.mrope {
            try mrope.encodeMRoPENeoxSubdim(
                commandBuffer: commandBuffer, data: queryRowsBuf!,
                positions: image.rows.buffer, positionsOffset: image.rows.offset,
                sections: image.rows.sections, queryCount: UInt32(tokens),
                headDim: UInt32(headDim), numHeads: UInt32(heads),
                rotaryDim: UInt32(rotaryDim),
                tokenStrideElements: UInt32(heads * headDim), theta: ropeTheta)
        } else {
            try rope.encodeNeoxSubdimStrided(
                commandBuffer: commandBuffer, data: queryRowsBuf!,
                position: UInt32(startPosition + positions.offset),
                headDim: UInt32(headDim), numHeads: UInt32(heads),
                rotaryDim: UInt32(rotaryDim), numTokens: UInt32(tokens),
                stride: 1, theta: ropeTheta)
        }
    }

    /// Scores `blocks` blocks against chunk queries `firstRow..<firstRow+rows`
    /// into the score scratch from its start, `blocks` floats per row. Each
    /// (row, block) score is one thread's own sum, so scoring the chunk in
    /// groups of rows gives the same floats as scoring it at once.
    private func encodeScoreRows(commandBuffer: MTLCommandBuffer, pooled: MTLBuffer,
                                 blocks: Int, firstRow: Int, rows: Int) throws {
        guard let queries = queryRowsBuf else { throw MetalError.commandEncoderFailed }
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        enc.setComputePipelineState(scoreRowsPSO)
        enc.setBuffer(queries, offset: firstRow * heads * headDim * MemoryLayout<Float16>.stride,
                      index: 0)
        enc.setBuffer(pooled, offset: 0, index: 1)
        enc.setBuffer(scoresBuf, offset: 0, index: 2)
        var d = UInt32(headDim), h = UInt32(heads)
        var b = UInt32(blocks), t = UInt32(rows)
        enc.setBytes(&d, length: MemoryLayout<UInt32>.size, index: 3)
        enc.setBytes(&h, length: MemoryLayout<UInt32>.size, index: 4)
        enc.setBytes(&b, length: MemoryLayout<UInt32>.size, index: 5)
        enc.setBytes(&t, length: MemoryLayout<UInt32>.size, index: 6)
        let w = min(scoreRowsPSO.maxTotalThreadsPerThreadgroup, 256)
        enc.dispatchThreads(MTLSize(width: blocks * rows, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: w, height: 1, depth: 1))
        enc.endEncoding()
    }

    var canSelectPrefillOnGPU: Bool { selectRowsPSO != nil }

    /// The most score scratch the GPU prefill selection holds. The chunk is
    /// scored and selected in groups of rows small enough for this, so the
    /// scratch no longer grows with the context: scoring a 4,096-token chunk
    /// at once took 16 MiB more for every 4,096 tokens of context (0.5 GiB at
    /// 128k), and the host selection's byte mask as much again.
    static let prefillScoreScratchBytes = 32 << 20

    /// Rows scored and selected together: the whole chunk when its scores fit
    /// `prefillScoreScratchBytes`, else a multiple of 32 that does (at least 32).
    static func prefillSelectionGroupRows(blocks: Int, tokens: Int) -> Int {
        let perRow = max(1, blocks) * MemoryLayout<Float>.stride
        if perRow * tokens <= prefillScoreScratchBytes { return tokens }
        return max(32, (prefillScoreScratchBytes / perRow) / 32 * 32)
    }

    /// Bytes the GPU prefill selection holds for a chunk of `chunkTokens`
    /// whatever the context: the chunk's queries, shared raw-key staging, its
    /// compacted selection and the score scratch at its cap. For the `--ram`
    /// planner.
    static func prefillScratchBytes(config: SparseIndexerConfig, chunkTokens: Int) -> Int {
        guard config.enabled, chunkTokens > 0 else { return 0 }
        let width = config.budget + config.compressRatio - 1
        let f16 = MemoryLayout<Float16>.stride
        return chunkTokens * config.numHeads * config.headDim * f16
            + (chunkTokens + config.compressRatio - 1) * config.headDim * f16
            + chunkTokens * (width + 1) * MemoryLayout<UInt32>.stride
            + prefillScoreScratchBytes
    }

    /// `encodeQueriesPrefill` must already be on `commandBuffer`. Scores the
    /// chunk and selects every row's keys on the GPU, group by group, and
    /// returns the compacted selection with no mask: what
    /// `selectKeysPrefill` computes on the host, with no wait for the
    /// scores. Nil exactly where `selectKeysPrefill` returns nil.
    func encodeSelectKeysPrefill(commandBuffer: MTLCommandBuffer, layer: Int,
                                 startPosition: Int, tokens: Int) throws -> QSASelection? {
        let lastVisible = startPosition + tokens
        guard lastVisible > selectionWidth else { return nil }
        let pooled = try layerBuffers(layer).pooled
        let blocks = (lastVisible - 1) / compressRatio + 1
        let groupRows = Self.prefillSelectionGroupRows(blocks: blocks, tokens: tokens)
        let selection = try prepareSelectionScratch(blocks: blocks, tokens: tokens,
                                                    groupRows: groupRows)
        var firstRow = 0
        while firstRow < tokens {
            let rows = min(groupRows, tokens - firstRow)
            try encodeScoreRows(commandBuffer: commandBuffer, pooled: pooled,
                                blocks: blocks, firstRow: firstRow, rows: rows)
            try encodeSelectRows(commandBuffer: commandBuffer, startPosition: startPosition,
                                 firstRow: firstRow, rows: rows, blocks: blocks)
            firstRow += rows
        }
        return selection
    }

    /// Sizes the score scratch for `groupRows` rows of `blocks` scores and
    /// the compacted selection for `tokens` rows, and returns the selection
    /// those buffers will hold.
    func prepareSelectionScratch(blocks: Int, tokens: Int, groupRows: Int) throws -> QSASelection {
        try growCompactScratch(rows: tokens, width: selectionWidth)
        guard let indexBuf = keepIndexBuf, let countBuf = keepCountBuf else {
            throw MetalError.bufferAllocationFailed("QSA selection indices")
        }
        try growScoreScratch(count: blocks * groupRows)
        lastScoredBlocks = blocks
        return QSASelection(mask: nil, maskStride: 0,
                            indices: indexBuf, indexStride: selectionWidth,
                            counts: countBuf)
    }

    /// Selects chunk rows `firstRow..<firstRow+rows` from the scores at the
    /// start of the score scratch (`blocks` per row), into those rows of the
    /// compacted selection. Row r of the chunk sees `startPosition + r + 1` keys.
    func encodeSelectRows(commandBuffer: MTLCommandBuffer, startPosition: Int,
                          firstRow: Int, rows: Int, blocks: Int) throws {
        guard let pso = selectRowsPSO else { throw MetalError.commandEncoderFailed }
        guard let indexBuf = keepIndexBuf, let countBuf = keepCountBuf,
              let enc = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        let width = selectionWidth
        let simd = max(1, pso.threadExecutionWidth)
        let threads = max(simd, min(pso.maxTotalThreadsPerThreadgroup, Self.selectThreads) / simd * simd)
        enc.setComputePipelineState(pso)
        enc.setBuffer(scoresBuf, offset: 0, index: 0)
        enc.setBuffer(indexBuf, offset: firstRow * width * MemoryLayout<UInt32>.stride, index: 1)
        enc.setBuffer(countBuf, offset: firstRow * MemoryLayout<UInt32>.stride, index: 2)
        var first = UInt32(startPosition + firstRow + 1)
        var stride = UInt32(blocks), r = UInt32(compressRatio), w = UInt32(width)
        enc.setBytes(&first, length: 4, index: 3)
        enc.setBytes(&stride, length: 4, index: 4)
        enc.setBytes(&r, length: 4, index: 5)
        enc.setBytes(&w, length: 4, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
        enc.endEncoding()
    }

    /// Threads per row of the GPU prefill selection
    /// (`STOWAWAY_QSA_SELECT_THREADS`, for tuning; a multiple of 32, at most 1024).
    static let selectThreads: Int = {
        let asked = Int(ProcessInfo.processInfo.environment["STOWAWAY_QSA_SELECT_THREADS"] ?? "") ?? 256
        return min(1024, max(32, asked / 32 * 32))
    }()

    /// The compacted selection's first `rows` rows as written, for the verify
    /// mode and tests: each row's valid indices.
    func compactedSelection(rows: Int) -> [[UInt32]] {
        guard let indexBuf = keepIndexBuf, let countBuf = keepCountBuf else { return [] }
        let width = selectionWidth
        let indices = indexBuf.contents().bindMemory(to: UInt32.self, capacity: rows * width)
        let counts = countBuf.contents().bindMemory(to: UInt32.self, capacity: rows)
        return (0..<rows).map { row in
            let n = min(Int(counts[row]), width)
            return Array(UnsafeBufferPointer(start: indices + row * width, count: n))
        }
    }

    /// `STOWAWAY_QSA_SELECT_TRACE=1`: how long each selection took on the CPU.
    private static let selectTrace =
        ProcessInfo.processInfo.environment["STOWAWAY_QSA_SELECT_TRACE"] == "1"

    /// The chunk's selection, or nil when every query in the chunk is inside
    /// the dense-exact window. Carries both forms: the mask that existing
    /// callers and the activation dump read, and the compacted index list the
    /// attention kernel loops over.
    ///
    /// Every query gets the same treatment the decode path gives one: its own
    /// ragged tail forced in, then complete blocks by score until the cell
    /// budget runs out. A query inside the window keeps everything it can see.
    func selectKeysPrefill(startPosition: Int, tokens: Int,
                           layer: Int = -1) -> QSASelection? {
        let traceStart = Self.selectTrace
            ? clock_gettime_nsec_np(CLOCK_UPTIME_RAW) : 0
        defer {
            if traceStart != 0 {
                let hostMillis = Double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) &- traceStart) / 1e6
                StandardError.write(Data(String(format:
                    "[qsa-select] layer=%d start=%d tokens=%d host_ms=%.3f\n",
                    layer, startPosition, tokens, hostMillis).utf8))
            }
        }
        let lastVisible = startPosition + tokens
        guard lastVisible > selectionWidth else { return nil }
        let stride = lastVisible
        guard (try? growKeepScratch(count: stride * tokens)) != nil else { return nil }
        // One index slot per key the budget can admit. The dense-window rows
        // keep `visible` keys, which is at most selectionWidth by the guard
        // above, so this width covers both branches.
        let indexWidth = selectionWidth
        guard (try? growCompactScratch(rows: tokens, width: indexWidth)) != nil,
              let indexBuf = keepIndexBuf, let countBuf = keepCountBuf
        else { return nil }
        let keep = keepBuf.contents().bindMemory(to: UInt8.self,
                                                 capacity: stride * tokens)
        let indices = indexBuf.contents().bindMemory(to: UInt32.self,
                                                     capacity: tokens * indexWidth)
        let counts = countBuf.contents().bindMemory(to: UInt32.self, capacity: tokens)
        let scores = scoresBuf.contents().bindMemory(
            to: Float.self, capacity: lastScoredBlocks * tokens)
        for row in 0..<tokens {
            let visible = startPosition + row + 1
            let base = row * stride
            memset(keep + base, 0, stride)
            if visible <= selectionWidth {
                memset(keep + base, 1, visible)
                let out = indices + row * indexWidth
                for key in 0..<visible { out[key] = UInt32(key) }
                counts[row] = UInt32(visible)
                continue
            }
            let completeCells = (visible / compressRatio) * compressRatio
            for cell in completeCells..<visible { keep[base + cell] = 1 }
            var remaining = selectionWidth - (visible - completeCells)
            guard remaining > 0 else { continue }
            let blocks = completeCells / compressRatio
            let rowScores = scores + row * lastScoredBlocks
            let ranked = (0..<blocks).sorted {
                rowScores[$0] == rowScores[$1]
                    ? $0 < $1 : rowScores[$0] > rowScores[$1]
            }
            for block in ranked {
                if remaining <= 0 { break }
                let take = min(compressRatio, remaining)
                let cellBase = base + block * compressRatio
                for offset in 0..<take { keep[cellBase + offset] = 1 }
                remaining -= take
            }
            // Compact ascending. Scanning the row once here is O(visible) on
            // the host and replaces the same scan done once per query *per
            // head* on the GPU; ascending order also keeps the K/V reads
            // sequential, which a score-ordered list would not.
            var written = 0
            let out = indices + row * indexWidth
            for key in 0..<visible where keep[base + key] != 0 {
                if written == indexWidth { break }
                out[written] = UInt32(key)
                written += 1
            }
            counts[row] = UInt32(written)
        }
        return QSASelection(mask: keepBuf, maskStride: stride,
                            indices: indexBuf, indexStride: indexWidth,
                            counts: countBuf)
    }

    private func growPrefillRawScratch(rows: Int) throws {
        let needed = rows * headDim * MemoryLayout<Float16>.stride
        if let existing = prefillRawBuf, existing.length >= needed { return }
        guard let made = ctx.device.makeBuffer(length: needed,
                                               options: .storageModeShared) else {
            throw MetalError.bufferAllocationFailed("QSA indexer chunk raw keys")
        }
        made.label = "qsa.chunkRawKeys"
        let replaced = prefillRawBuf
        prefillRawBuf = made
        if let replaced { retire([replaced]) }
    }

    private func growQueryScratch(rows: Int) throws {
        let needed = rows * heads * headDim * MemoryLayout<Float16>.stride
        if let existing = queryRowsBuf, existing.length >= needed { return }
        guard let made = ctx.device.makeBuffer(length: needed,
                                               options: .storageModeShared) else {
            throw MetalError.bufferAllocationFailed("QSA indexer chunk queries")
        }
        made.label = "qsa.chunkQueries"
        let replaced = queryRowsBuf
        queryRowsBuf = made
        if let replaced { retire([replaced]) }
    }

    private func growScoreScratch(count: Int) throws {
        let needed = count * MemoryLayout<Float>.stride
        if scoresBuf.length >= needed { return }
        guard let made = ctx.device.makeBuffer(length: needed,
                                               options: .storageModeShared) else {
            throw MetalError.bufferAllocationFailed("QSA indexer chunk scores")
        }
        made.label = "qsa.scores"
        let replaced = scoresBuf
        scoresBuf = made
        retire([replaced])
    }

    private func growCompactScratch(rows: Int, width: Int) throws {
        let idxBytes = rows * width * MemoryLayout<UInt32>.stride
        let cntBytes = rows * MemoryLayout<UInt32>.stride
        var retired: [MTLBuffer] = []
        if keepIndexBuf == nil || keepIndexBuf!.length < idxBytes {
            guard let made = ctx.device.makeBuffer(length: idxBytes,
                                                   options: .storageModeShared) else {
                throw MetalError.bufferAllocationFailed("QSA selection indices")
            }
            made.label = "qsa.keep.indices"
            if let old = keepIndexBuf { retired.append(old) }
            keepIndexBuf = made
        }
        if keepCountBuf == nil || keepCountBuf!.length < cntBytes {
            guard let made = ctx.device.makeBuffer(length: cntBytes,
                                                   options: .storageModeShared) else {
                throw MetalError.bufferAllocationFailed("QSA selection counts")
            }
            made.label = "qsa.keep.counts"
            if let old = keepCountBuf { retired.append(old) }
            keepCountBuf = made
        }
        if !retired.isEmpty { retire(retired) }
    }

    private func growKeepScratch(count: Int) throws {
        if keepBuf.length >= count { return }
        guard let made = ctx.device.makeBuffer(length: count,
                                               options: .storageModeShared) else {
            throw MetalError.bufferAllocationFailed("QSA indexer chunk selection")
        }
        made.label = "qsa.keep"
        let replaced = keepBuf
        keepBuf = made
        retire([replaced])
    }

    /// Turns the scored blocks into the per-key selection the attention reads.
    ///
    /// The scores have to be on the host for this: the ordering is
    /// (score descending, index ascending) over cells, every cell in a block
    /// shares its block's score, and the budget can cut a block in half. A
    /// GPU top-k that reproduces that tie-break exactly is the obvious next
    /// step; this is the version that is clearly correct.
    ///
    /// Returns nil when everything visible is kept, so the caller can skip
    /// the mask entirely rather than binding an all-ones buffer.
    func selectKeys(visibleKeys: Int) -> MTLBuffer? {
        guard visibleKeys > selectionWidth else { return nil }
        let keep = keepBuf.contents().bindMemory(to: UInt8.self, capacity: capacity)
        memset(keep, 0, visibleKeys)

        // The ragged tail of the query's own block is always kept: the
        // reference biases it above every score rather than ranking it.
        let completeCells = (visibleKeys / compressRatio) * compressRatio
        for cell in completeCells..<visibleKeys { keep[cell] = 1 }
        var remaining = selectionWidth - (visibleKeys - completeCells)
        guard remaining > 0 else { return keepBuf }

        let blocks = completeCells / compressRatio
        let scores = scoresBuf.contents().bindMemory(to: Float.self,
                                                     capacity: blocks + 1)
        // Descending score, ties to the lower block index -- which is what
        // the reference's stable cell ordering reduces to, because every cell
        // in a block carries the same score.
        let ranked = (0..<blocks).sorted {
            scores[$0] == scores[$1] ? $0 < $1 : scores[$0] > scores[$1]
        }
        for block in ranked {
            if remaining <= 0 { break }
            let take = min(compressRatio, remaining)
            let base = block * compressRatio
            for offset in 0..<take { keep[base + offset] = 1 }
            remaining -= take
        }
        return keepBuf
    }

    var canSelectOnGPU: Bool { selectPSO != nil }

    /// `selectKeys` on the GPU, riding `commandBuffer` after `encodeScores`:
    /// same mask, no readback. Returns nil inside the dense window, exactly
    /// where `selectKeys` does.
    func encodeSelectKeys(commandBuffer: MTLCommandBuffer, visibleKeys: Int) throws -> MTLBuffer? {
        guard visibleKeys > selectionWidth else { return nil }
        guard let pso = selectPSO else { throw MetalError.commandEncoderFailed }
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        enc.setComputePipelineState(pso)
        enc.setBuffer(scoresBuf, offset: 0, index: 0)
        enc.setBuffer(keepBuf, offset: 0, index: 1)
        var v = UInt32(visibleKeys), r = UInt32(compressRatio), w = UInt32(selectionWidth)
        enc.setBytes(&v, length: 4, index: 2)
        enc.setBytes(&r, length: 4, index: 3)
        enc.setBytes(&w, length: 4, index: 4)
        let threads = min(pso.maxTotalThreadsPerThreadgroup, 1024)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
        enc.endEncoding()
        return keepBuf
    }

    /// The keep mask's first `count` bytes, for the verify mode.
    func keepMaskBytes(count: Int) -> [UInt8] {
        let p = keepBuf.contents().bindMemory(to: UInt8.self, capacity: count)
        return Array(UnsafeBufferPointer(start: p, count: count))
    }

}

extension QSAIndexer {
    /// Dims of each indexer head that rope rotates: the main attention's
    /// rotary width, not the indexer's head width (see the type's comment).
    static func rotaryDim(for cfg: ArchConfig) -> Int {
        Int(Double(cfg.fullHeadDim) * cfg.partialRotaryFactor)
    }
}

// MARK: - Prompt-cache snapshots

extension QSAIndexer {
    /// Pooled blocks holding positions `0..<position`: the last one may be
    /// partial, pooled over the members it has so far.
    func snapshotBlocks(at position: Int) -> Int {
        (position + compressRatio - 1) / compressRatio
    }

    /// Raw-key rows in the current partial block at `position`
    /// (`0..<compressRatio`). Completed blocks are already folded into
    /// `pooled`, so only this partial block's raw rows are needed to resume
    /// pooling at `position`.
    func snapshotRawRows(at position: Int) -> Int {
        position % compressRatio
    }

    /// The layers whose key caches a snapshot carries, in payload order. Every
    /// sparse-attention layer appends a key for every token, so after the
    /// first token each one has its caches.
    var snapshotLayers: [Int] { rawKeys.keys.sorted() }

    /// Per layer of `layers`, the partial-block raw-key bytes then the
    /// pooled-block bytes that hold positions `0..<position`.
    func snapshotSegmentLengths(at position: Int, layers: [Int]) throws -> [Int] {
        guard position > 0, position <= capacity else {
            throw InferenceStateSnapshotError.invalidPosition(position)
        }
        let rowBytes = headDim * MemoryLayout<Float16>.stride
        let raw = snapshotRawRows(at: position) * rowBytes
        let pooledBytes = snapshotBlocks(at: position) * rowBytes
        return layers.flatMap { _ in [raw, pooledBytes] }
    }

    /// Copies the key caches of `layers` for positions `0..<position` to
    /// `base`, as `snapshotSegmentLengths` lays them out. Returns the bytes
    /// written. The caller has drained the queue, so no command buffer still
    /// writes these rows; only the partial last block's raw rows (if any) and
    /// every pooled block are saved, so a restore leaves exactly what a live
    /// continuation would read.
    func writeSnapshotPayload(to base: UnsafeMutableRawPointer, position: Int,
                              layers: [Int], segmentLengths: [Int]) throws -> Int {
        guard segmentLengths == (try snapshotSegmentLengths(at: position, layers: layers)),
              position <= reservedTokens else {
            throw InferenceStateSnapshotError.invalidLayout
        }
        let rowBytes = headDim * MemoryLayout<Float16>.stride
        let partialStart = (position / compressRatio) * compressRatio
        let rawOffset = (partialStart % rawRingCapacity) * rowBytes
        var offset = 0
        for (index, layer) in layers.enumerated() {
            guard let raw = rawKeys[layer], let pool = pooled[layer] else {
                throw InferenceStateSnapshotError.invalidLayout
            }
            let rawBytes = segmentLengths[2 * index]
            let pooledBytes = segmentLengths[2 * index + 1]
            guard rawOffset + rawBytes <= raw.length, pooledBytes <= pool.length else {
                throw InferenceStateSnapshotError.invalidLayout
            }
            if rawBytes > 0 {
                memcpy(base + offset, raw.contents() + rawOffset, rawBytes)
                offset += rawBytes
            }
            memcpy(base + offset, pool.contents(), pooledBytes)
            offset += pooledBytes
        }
        return offset
    }

    /// Replaces every layer's key caches with a snapshot's: drops what the
    /// previous sequence left, reserves room for `position`, and makes each
    /// of `layers` and fills its partial-block raw rows and pooled blocks.
    func restoreSnapshot(position: Int, layers: [Int], segmentLengths: [Int],
                         bytes: UnsafeRawBufferPointer, offset: inout Int) throws {
        guard !layers.isEmpty, Set(layers).count == layers.count,
              segmentLengths == (try snapshotSegmentLengths(at: position, layers: layers)) else {
            throw InferenceStateSnapshotError.invalidLayout
        }
        reset()
        try reserve(tokens: position)
        let rowBytes = headDim * MemoryLayout<Float16>.stride
        let partialStart = (position / compressRatio) * compressRatio
        let rawOffset = (partialStart % rawRingCapacity) * rowBytes
        for (index, layer) in layers.enumerated() {
            let (raw, pool) = try layerBuffers(layer)
            let rawBytes = segmentLengths[2 * index]
            let pooledBytes = segmentLengths[2 * index + 1]
            guard rawOffset + rawBytes <= raw.length,
                  pooledBytes <= pool.length,
                  offset >= 0,
                  offset <= bytes.count - rawBytes - pooledBytes else {
                throw InferenceStateSnapshotError.invalidLayout
            }
            if rawBytes > 0 {
                guard let source = bytes.baseAddress?.advanced(by: offset) else {
                    throw InferenceStateSnapshotError.invalidLayout
                }
                memcpy(raw.contents() + rawOffset, source, rawBytes)
                offset += rawBytes
            }
            guard let pooledSource = bytes.baseAddress?.advanced(by: offset) else {
                throw InferenceStateSnapshotError.invalidLayout
            }
            memcpy(pool.contents(), pooledSource, pooledBytes)
            offset += pooledBytes
        }
    }

    func writeSnapshotPayload(to writer: SnapshotStreamWriter, position: Int,
                              layers: [Int], segmentLengths: [Int]) throws -> Int {
        guard segmentLengths == (try snapshotSegmentLengths(at: position, layers: layers)),
              position <= reservedTokens else {
            throw InferenceStateSnapshotError.invalidLayout
        }
        let rowBytes = headDim * MemoryLayout<Float16>.stride
        let partialStart = (position / compressRatio) * compressRatio
        let rawOffset = (partialStart % rawRingCapacity) * rowBytes
        var total = 0
        for (index, layer) in layers.enumerated() {
            guard let raw = rawKeys[layer], let pool = pooled[layer] else {
                throw InferenceStateSnapshotError.invalidLayout
            }
            let rawBytes = segmentLengths[2 * index]
            let pooledBytes = segmentLengths[2 * index + 1]
            guard rawOffset + rawBytes <= raw.length, pooledBytes <= pool.length else {
                throw InferenceStateSnapshotError.invalidLayout
            }
            if rawBytes > 0 {
                try writer.write(from: raw.contents() + rawOffset, count: rawBytes)
                total += rawBytes
            }
            try writer.write(from: pool.contents(), count: pooledBytes)
            total += pooledBytes
        }
        return total
    }

    func restoreSnapshot(position: Int, layers: [Int], segmentLengths: [Int],
                         from reader: SnapshotStreamReader) throws {
        guard !layers.isEmpty, Set(layers).count == layers.count,
              segmentLengths == (try snapshotSegmentLengths(at: position, layers: layers)) else {
            throw InferenceStateSnapshotError.invalidLayout
        }
        reset()
        try reserve(tokens: position)
        let rowBytes = headDim * MemoryLayout<Float16>.stride
        let partialStart = (position / compressRatio) * compressRatio
        let rawOffset = (partialStart % rawRingCapacity) * rowBytes
        for (index, layer) in layers.enumerated() {
            let (raw, pool) = try layerBuffers(layer)
            let rawBytes = segmentLengths[2 * index]
            let pooledBytes = segmentLengths[2 * index + 1]
            guard rawOffset + rawBytes <= raw.length, pooledBytes <= pool.length else {
                throw InferenceStateSnapshotError.invalidLayout
            }
            if rawBytes > 0 {
                try reader.read(into: raw.contents() + rawOffset, count: rawBytes)
            }
            try reader.read(into: pool.contents(), count: pooledBytes)
        }
    }
}
