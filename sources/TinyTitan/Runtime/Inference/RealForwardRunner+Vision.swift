import Foundation
import Metal

/// Images in a prompt: the encoder's rows replace the placeholder tokens'
/// embeddings, and the full-attention layers rotate by multimodal positions
/// (Qwen) or keep ordinary positions while each image's tokens see the whole
/// image on the sliding layers (Gemma 4).
///
/// Images are prefilled on slot 0, from position 0 or continuing a cached
/// sequence. A Qwen image prefill plans its mRoPE positions once, from the
/// rotary position the cached prefix left, and each chunk takes its slice;
/// Gemma's and Inkling's images keep ordinary positions. What
/// outlives the prefill is one number per slot, `ropePositionOffsets`: after
/// a Qwen image a token's rotary position trails its KV index, and decode and
/// any later text prefill add the difference back. It travels with an
/// inference-state snapshot, so a cached image conversation resumes at the
/// right positions. A text-only sequence leaves it at zero, and every rotary
/// call then gets the same position it always did.
extension RealForwardRunner {
    public enum VisionError: Error, Equatable, CustomStringConvertible {
        case unsupportedModel(String)
        case unsupportedPrefill(String)

        public var description: String {
            switch self {
            case .unsupportedModel(let reason):
                "images are not supported by this model: \(reason)"
            case .unsupportedPrefill(let reason):
                "images cannot be prefilled here: \(reason)"
            }
        }
    }

    /// Whether this model's attention can take images: Qwen's gated full
    /// attention with sub-dim rotary (the Qwen 3.5/3.6 family the mmproj
    /// towers belong to), or Gemma 4; neither with hyper-connections or a
    /// sparse indexer.
    public var visionUnsupportedReason: String? {
        // Qwen4 (the Flash-Next family): an image's rows land in the
        // embedding before it is widened into the hyper-connection streams,
        // and the sparse-attention indexer turns with the same mRoPE
        // positions as the attention (`qsaRopePositions`). Other families
        // with either have not been checked.
        let qwen4Exp = cfg.family == .qwen38flash
        if cfg.hyperConnections.enabled && !qwen4Exp { return "it uses hyper-connections" }
        if qsaIndexer != nil && !qwen4Exp { return "it uses sparse attention" }
        if visionUsesOrdinaryPositions { return nil }
        if !cfg.ropeNeoxSubdim { return "its rotary embedding is not the Qwen sub-dim form" }
        if !cfg.attnOutputGate { return "its full attention is not the gated Qwen form" }
        return nil
    }

    /// Gemma 4: images keep 1-D positions, and on the sliding layers an
    /// image's tokens attend to the whole image (`use_bidirectional_attention
    /// = "vision"`); the full-attention layers stay causal.
    public var visionUsesBidirectionalBlocks: Bool { cfg.family == .gemma4 }

    /// Families whose image tokens keep ordinary 1-D positions: Gemma 4, and
    /// Inkling 2, whose images are causal like its text.
    public var visionUsesOrdinaryPositions: Bool {
        visionUsesBidirectionalBlocks || cfg.family == .inkling2
    }

    /// Whether a prefill carrying images may continue the cached tokens
    /// `cachedPrefix` (all of them, from index 0) at `cachedPrefix.count`.
    /// Ordinary positions always can. mRoPE can, given the sparse indexer's
    /// one assumption (`blockPositions`): the cached members of the block the
    /// continuation starts in are text, not image tokens.
    public func visionCanContinue(cachedPrefix: ArraySlice<Int32>, imageTokenID: Int32) -> Bool {
        if visionUsesOrdinaryPositions { return true }
        let start = cachedPrefix.endIndex
        let ratio = qsaIndexer?.compressRatio ?? 1
        let blockStart = max(cachedPrefix.startIndex, start - start % ratio)
        return !cachedPrefix[blockStart..<start].contains(imageTokenID)
    }

    /// Attach images to the next prefill. Consumed by that prefill; any
    /// reset drops it.
    public func attachVision(_ input: VisionPrefillInput) throws {
        if let reason = visionUnsupportedReason {
            throw VisionError.unsupportedModel(reason)
        }
        for image in input.images {
            let needed = image.span.tokenCount * cfg.hiddenSize * MemoryLayout<Float16>.stride
            guard image.embeddings.length >= needed else {
                throw VisionError.unsupportedPrefill(
                    "an image has \(image.embeddings.length) embedding bytes, needs \(needed)")
            }
        }
        pendingVision = input
    }

    /// Drop an attached input that was never prefilled.
    public func detachVision() {
        pendingVision = nil
        activeVisionPositions = nil
        prefillMRoPEChunk = nil
        qsaVisionBlockPositions = nil
        visionPrefillActive = false
        prefillBidirectionalBlock = nil
    }

    func clearVisionState() {
        detachVision()
        ropePositionOffsets = []
        visionKVSlots = []
    }

    func clearVisionState(slot: Int) {
        if slot == 0 { detachVision() }
        setRopePositionOffset(0, slot: slot)
        visionKVSlots.remove(slot)
    }

    func ropePositionOffset(slot: Int) -> Int {
        slot < ropePositionOffsets.count ? ropePositionOffsets[slot] : 0
    }

    func setRopePositionOffset(_ offset: Int, slot: Int) {
        if slot >= ropePositionOffsets.count {
            guard offset != 0 else { return }
            ropePositionOffsets += Array(repeating: 0, count: slot + 1 - ropePositionOffsets.count)
        }
        ropePositionOffsets[slot] = offset
    }

    /// The rotary position of the token at KV index `position` in `slot`.
    func ropePosition(_ position: Int, slot: Int) -> Int {
        position + ropePositionOffset(slot: slot)
    }

    /// True while a slot's KV holds an image. A snapshot carries this (and
    /// the offset); the prompt cache keys such an entry on its images too,
    /// since every image's placeholders are the same tokens.
    public func hasVisionState(slot: Int = 0) -> Bool {
        ropePositionOffset(slot: slot) != 0 || visionKVSlots.contains(slot)
            || (slot == 0 && pendingVision != nil)
    }

    /// Plan the positions for a prefill that carries images. Returns false for
    /// an ordinary prefill.
    func beginVisionPrefill(tokenCount: Int, startPosition: Int, slot: Int) throws -> Bool {
        guard let input = pendingVision else { return false }
        guard slot == 0 else {
            throw VisionError.unsupportedPrefill("only slot 0 prefills images")
        }
        guard input.images.allSatisfy({ $0.span.tokenStart >= startPosition
                                        && $0.span.tokenEnd <= startPosition + tokenCount }) else {
            throw VisionError.unsupportedPrefill("an image lies outside the tokens being prefilled")
        }
        if !visionUsesOrdinaryPositions {
            // A continuation starts where the cached prefix left the rotary
            // position: its index plus the slot's offset (non-zero once an
            // earlier image is in the KV). A prefill from 0 starts at 0.
            let plan = try MRoPEPositions.plan(
                tokenCount: startPosition + tokenCount, images: input.images.map(\.span),
                style: input.style, from: startPosition,
                position: startPosition == 0 ? 0 : ropePosition(startPosition, slot: slot))
            activeVisionPositions = plan
            if let indexer = qsaIndexer {
                qsaVisionBlockPositions = try Self.blockPositions(
                    plan, compressRatio: indexer.compressRatio, device: ctx.device)
            }
        }
        visionPrefillActive = true
        visionKVSlots.insert(slot)
        return true
    }

    /// The prefill's chunks. A model with bidirectional image blocks keeps
    /// each image inside one chunk, one image per chunk, so the attention
    /// kernels see the whole block at once; text shares those chunks, because
    /// every chunk pays a pass over the routed experts.
    func visionPrefillSpans(tokenCount: Int, startPosition: Int,
                            config: PrefillRuntimeConfig) throws -> [PrefillChunkSpan] {
        guard visionPrefillActive, visionUsesBidirectionalBlocks, let input = pendingVision else {
            return PrefillChunkPlanner.spans(tokenCount: tokenCount, startPosition: startPosition,
                                             config: config)
        }
        let chunk = min(config.chunkTokens, PrefillRuntimeConfig.maxChunkTokens)
        if let image = input.images.first(where: { $0.span.tokenCount > chunk }) {
            throw VisionError.unsupportedPrefill(
                "an image of \(image.span.tokenCount) tokens does not fit the \(chunk)-token prefill chunk")
        }
        // The planner works in offsets into the tokens being prefilled.
        return PrefillChunkPlanner.spans(tokenCount: tokenCount, startPosition: startPosition,
                                         chunkTokens: config.chunkTokens,
                                         keepingWhole: input.images.map {
                                             ($0.span.tokenStart - startPosition)..<($0.span.tokenEnd - startPosition)
                                         })
    }

    /// Each indexer block's rope position: its first member's, all three
    /// components (Transformers keeps "group-start M-RoPE"), one
    /// `SIMD4<Int32>` per block, indexed by absolute block number up to the
    /// block holding the plan's last token.
    ///
    /// A continuation's first block may begin in the cached prefix: it is
    /// re-pooled with the new tokens, and roped at its first member's
    /// position. That member is taken to be text after the last cached image
    /// (index plus `prefixDelta`), the same assumption a text continuation
    /// makes; `visionCanContinue` refuses a start where it is not. Blocks
    /// wholly inside the prefix are never read and get the same formula.
    static func blockPositions(_ plan: MRoPEPositions.Plan, compressRatio: Int,
                               device: MTLDevice) throws -> MTLBuffer {
        let end = plan.firstToken + plan.positions.count
        let firsts = stride(from: 0, to: end, by: compressRatio).map { first -> SIMD4<Int32> in
            if first >= plan.firstToken { return plan.position(ofToken: first) }
            let p = Int32(first + plan.prefixDelta)
            return SIMD4(p, p, p, 0)
        }
        guard let buffer = firsts.withUnsafeBytes({
            device.makeBuffer(bytes: $0.baseAddress!, length: max($0.count, 16), options: .storageModeShared)
        }) else {
            throw ModelError.residentBufferWrapFailed
        }
        buffer.label = "qsa.visionBlockPositions"
        return buffer
    }

    /// The indexer's rope positions for the next prefill chunk or decode
    /// step of `slot`: per-row mRoPE while a prompt with images is
    /// prefilled, else the slot's offset (non-zero after an image).
    func qsaRopePositions(slot: Int) -> QSAIndexer.RopePositions {
        if let rows = prefillMRoPEChunk, let blocks = qsaVisionBlockPositions {
            return QSAIndexer.RopePositions(offset: 0, mrope: .init(rows: rows, blocks: blocks))
        }
        return QSAIndexer.RopePositions(offset: ropePositionOffset(slot: slot))
    }

    /// Leave the slot's rotary offset behind for decode and forget the input.
    func finishVisionPrefill(slot: Int) {
        if let plan = activeVisionPositions {
            setRopePositionOffset(plan.delta, slot: slot)
        }
        detachVision()
    }

    /// Stage this chunk's slice of the planned positions for the attention
    /// layers. Clears the chunk when no vision prefill is running.
    func prepareVisionChunk(startPosition: Int, tokenCount: Int) throws {
        prefillBidirectionalBlock = nil
        if visionPrefillActive, visionUsesBidirectionalBlocks, let input = pendingVision {
            let chunk = startPosition..<(startPosition + tokenCount)
            prefillBidirectionalBlock = input.images
                .map { $0.span.tokenStart..<$0.span.tokenEnd }
                .first { chunk.contains($0.lowerBound) }
        }
        guard let plan = activeVisionPositions, let input = pendingVision else {
            prefillMRoPEChunk = nil
            return
        }
        let bytes = tokenCount * MemoryLayout<SIMD4<Int32>>.stride
        let buffer: MTLBuffer
        if let existing = prefillMRoPEBuffer, existing.length >= bytes {
            buffer = existing
        } else {
            guard let made = ctx.device.makeBuffer(length: bytes, options: .storageModeShared) else {
                throw ModelError.residentBufferWrapFailed
            }
            made.label = "prefill.mropePositions"
            prefillMRoPEBuffer = made
            buffer = made
        }
        let lower = startPosition - plan.firstToken
        plan.positions[lower..<(lower + tokenCount)].withUnsafeBytes { raw in
            buffer.contents().copyMemory(from: raw.baseAddress!, byteCount: bytes)
        }
        prefillMRoPEChunk = MRoPEChunkPositions(buffer: buffer, offset: 0,
                                                sections: input.sections)
    }

    /// Overwrite the embedded rows of this chunk that belong to an image with
    /// the encoder's rows. Runs after the token embedding in the same command
    /// buffer, so the first layer reads the replaced rows.
    func encodeVisionEmbeddings(commandBuffer cb: MTLCommandBuffer,
                                target: MTLBuffer,
                                startPosition: Int,
                                tokenCount: Int) throws {
        guard visionPrefillActive, let input = pendingVision else { return }
        let rowBytes = cfg.hiddenSize * MemoryLayout<Float16>.stride
        let chunkEnd = startPosition + tokenCount
        var blit: MTLBlitCommandEncoder?
        for image in input.images {
            let lower = max(startPosition, image.span.tokenStart)
            let upper = min(chunkEnd, image.span.tokenEnd)
            guard lower < upper else { continue }
            if blit == nil {
                guard let made = cb.makeBlitCommandEncoder() else {
                    throw ModelError.residentBufferWrapFailed
                }
                blit = made
            }
            blit?.copy(from: image.embeddings,
                       sourceOffset: (lower - image.span.tokenStart) * rowBytes,
                       to: target,
                       destinationOffset: (lower - startPosition) * rowBytes,
                       size: (upper - lower) * rowBytes)
        }
        blit?.endEncoding()
    }
}
