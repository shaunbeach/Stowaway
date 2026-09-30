import Foundation
import Metal

/// Images in a prompt: the encoder's rows replace the placeholder tokens'
/// embeddings, and the full-attention layers rotate by multimodal positions
/// (Qwen) or keep ordinary positions while each image's tokens see the whole
/// image on the sliding layers (Gemma 4).
///
/// A vision prompt is prefilled whole, from position 0, on slot 0 -- the
/// server never resumes one from the prompt cache -- so the positions are
/// planned once for the prompt and sliced per chunk. What outlives the prefill
/// is one number per slot, `ropePositionOffsets`: after an image a token's
/// rotary position trails its KV index, and decode adds the difference back.
/// A text-only sequence leaves it at zero, and every rotary call then gets the
/// same position it always did.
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
        if cfg.hyperConnections.enabled { return "it uses hyper-connections" }
        if qsaIndexer != nil { return "it uses sparse attention" }
        if visionUsesBidirectionalBlocks { return nil }
        if !cfg.ropeNeoxSubdim { return "its rotary embedding is not the Qwen sub-dim form" }
        if !cfg.attnOutputGate { return "its full attention is not the gated Qwen form" }
        return nil
    }

    /// Gemma 4: images keep 1-D positions, and on the sliding layers an
    /// image's tokens attend to the whole image (`use_bidirectional_attention
    /// = "vision"`); the full-attention layers stay causal.
    public var visionUsesBidirectionalBlocks: Bool { cfg.family == .gemma4 }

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

    /// True while a slot's KV holds an image. Such a state must not be
    /// snapshotted into the prompt cache: the offset is not part of the
    /// snapshot, and the image is not part of its token key.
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
        guard startPosition == 0 else {
            throw VisionError.unsupportedPrefill(
                "an image prompt must be prefilled from position 0, not \(startPosition)")
        }
        if !visionUsesBidirectionalBlocks {
            activeVisionPositions = try MRoPEPositions.plan(
                tokenCount: tokenCount, images: input.images.map(\.span))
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
        return PrefillChunkPlanner.spans(tokenCount: tokenCount, startPosition: startPosition,
                                         chunkTokens: config.chunkTokens,
                                         keepingWhole: input.images.map { $0.span.tokenStart..<$0.span.tokenEnd })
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
        plan.positions[startPosition..<(startPosition + tokenCount)].withUnsafeBytes { raw in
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
