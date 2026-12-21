import Foundation
import Metal
import TinyTitanFormat

/// The drafter's pipelines, compiled from `dflash.metal` on first use.
final class DFlashKernels {
    let tapCopy, embed, rmsF32, rmsF16, headNormRope: MTLComputePipelineState
    /// The 8-bit GEMV by row count 1…8 (index 0 is 1 row), fp16 and fp32 out.
    let gemvF16, gemvF32: [MTLComputePipelineState]
    /// Output rows a simdgroup computes (`TINYTITAN_DFLASH_GEMV_ROWS`, 1, 2 or 4; 2 measured fastest: head 6.0 ms against 16.1 at 1 and 8.0 at 4).
    let gemvRows: Int
    let convF16, convAdd, swiglu, attention, top16: MTLComputePipelineState

    init(context: MetalContext) throws {
        let library = try MetalContext.moduleLibrary(device: context.device, module: "dflash")
        func make(_ name: String) throws -> MTLComputePipelineState {
            guard let function = library.makeFunction(name: name) else {
                throw MetalError.libraryCompileFailed("dflash.metal has no \(name)")
            }
            return try context.device.makeComputePipelineState(function: function)
        }
        tapCopy = try make("dflash_tap_copy")
        let rows = Int(ProcessInfo.processInfo.environment["TINYTITAN_DFLASH_GEMV_ROWS"] ?? "") ?? 2
        let r = [1, 2, 4].contains(rows) ? rows : 2
        gemvRows = r
        gemvF16 = try (1...8).map { try make("dflash_gemv8_half_t\($0)_r\(r)") }
        gemvF32 = try (1...8).map { try make("dflash_gemv8_float_t\($0)_r\(r)") }
        embed = try make("dflash_embed8_f32")
        rmsF32 = try make("dflash_rmsnorm_f32in")
        rmsF16 = try make("dflash_rmsnorm_f16in")
        headNormRope = try make("dflash_head_norm_rope")
        convF16 = try make("dflash_conv_f16")
        convAdd = try make("dflash_conv_add_f32")
        swiglu = try make("dflash_swiglu")
        attention = try make("dflash_block_attention")
        top16 = try make("dflash_top16")
    }
}

/// One draft: the block's tokens after the anchor and what the selector saw.
public struct DFlashDraft: Sendable, Equatable {
    /// Positions `p+1 … p+B-1`.
    public var tokens: [Int32]
    /// Per slot, the largest softmax probability over the 16 walked scores.
    public var confidence: [Float]
    /// Per slot, the head's top candidate (the draft without the selector).
    public var headTop1: [Int32]
    /// Per slot, the head's 16 candidates (best first) and their logits:
    /// slot-major, 16 a slot.
    public var candidates: [Int32]
    public var candidateLogits: [Float]
}

/// The DFlash2 drafter on Metal: the tap ring the target writes, the context
/// rings (K/V per layer for the last `window` committed positions), and the
/// block pass. Follows `benchmark/dflash/dflash_reference.py` operation for
/// operation; see docs/studies/qwen4-dflash.md, "The forward pass".
///
/// Positions are absolute. The rings hold position `t` at slot `t % window`;
/// `committed` is the range whose K/V are present, and a draft at `p` needs
/// it to end at `p` and reach back `window - 1` positions (or to 0).
public final class DFlashDrafter {
    public let weights: DFlashDrafterWeights
    let m: DFlashManifestV1
    let context: MetalContext
    let k: DFlashKernels
    let embedding: TensorView
    let head: TensorView
    let vocab: Int

    let ring: Int
    let tapRing: MTLBuffer
    let ringK: [MTLBuffer]
    let ringV: [MTLBuffer]
    let commitFC: MTLBuffer
    let commitC: MTLBuffer

    let residual, normed, dyn, xc, q, kb, vb, attn, o, gate, up, act, mlp, final: MTLBuffer
    let logits, topIDs, topVals, selectorHidden, tokens: MTLBuffer

    /// Positions whose K/V are in the rings.
    public private(set) var committed: Range<Int> = 0..<0

    public var blockSize: Int { m.blockSize }
    public var targetLayers: [Int] { m.targetLayers }
    public var hiddenSize: Int { m.hiddenSize }

    /// Writes one position's taps (`targetLayers.count` x `hiddenSize`, in
    /// tap order) into the tap ring from the CPU: replaying a dump instead
    /// of running the target. The GPU must not be using that slot.
    public func writeTaps(position: Int, _ values: UnsafeBufferPointer<Float16>) {
        let width = m.targetLayers.count * m.hiddenSize
        precondition(values.count == width, "one position's taps")
        let dst = tapRing.contents().advanced(by: (position % ring) * width * 2)
        dst.copyMemory(from: values.baseAddress!, byteCount: width * 2)
    }

    /// The last draft pass's final-normed block rows (`blockSize` x `hiddenSize`).
    public func finalHiddenRows() -> [Float16] {
        let n = m.blockSize * m.hiddenSize
        return Array(UnsafeBufferPointer(start: final.contents().assumingMemoryBound(to: Float16.self), count: n))
    }

    /// `embedding` and `head` are the target's 8-bit affine views, `vocab`
    /// rows of `hiddenSize`.
    public init(weights: DFlashDrafterWeights, context: MetalContext,
                embedding: TensorView, embeddingBits: Int,
                head: TensorView, headBits: Int, vocab: Int) throws {
        guard embeddingBits == 8, headBits == 8, embedding.dtype == 0, head.dtype == 0 else {
            throw ModelError.unsupportedArchitecture(
                detail: "the DFlash drafter reads an 8-bit affine embedding and head; "
                    + "this target has \(embeddingBits)-bit and \(headBits)-bit")
        }
        let m = weights.manifest
        guard m.headDim == 128, (2...8).contains(m.blockSize), m.convTaps >= 1, m.selectorTopK == 16,
              m.hiddenSize % 256 == 0, m.ffnIntermediate % 256 == 0, m.numHeads % m.numKVHeads == 0 else {
            throw ModelError.unsupportedArchitecture(
                detail: "DFlash kernels need head_dim 128, a block of 2 to 8, 16 candidates and widths in 256s")
        }
        self.weights = weights
        self.m = m
        self.context = context
        self.k = try DFlashKernels(context: context)
        self.embedding = embedding
        self.head = head
        self.vocab = vocab
        let ring = m.slidingWindow
        self.ring = ring
        let device = context.device
        func buffer(_ bytes: Int, _ label: String) throws -> MTLBuffer {
            guard let b = device.makeBuffer(length: max(bytes, 16), options: .storageModeShared) else {
                throw ModelError.residentBufferWrapFailed
            }
            b.label = "dflash.\(label)"
            return b
        }
        let D = m.hiddenSize, B = m.blockSize, kvDim = m.numKVHeads * m.headDim
        let qDim = m.numHeads * m.headDim, F = m.ffnIntermediate, taps = m.targetLayers.count
        let G = D / m.convGroupSize
        tapRing = try buffer(ring * taps * D * 2, "taps")
        ringK = try (0..<m.numLayers).map { try buffer(ring * kvDim * 2, "k\($0)") }
        ringV = try (0..<m.numLayers).map { try buffer(ring * kvDim * 2, "v\($0)") }
        commitFC = try buffer(ring * D * 2, "commit.fc")
        commitC = try buffer(ring * D * 2, "commit.c")
        residual = try buffer(B * D * 4, "residual")
        normed = try buffer(B * D * 2, "normed")
        dyn = try buffer(B * 2 * m.convTaps * G * 2, "dyn")
        xc = try buffer(B * D * 2, "xc")
        q = try buffer(B * qDim * 2, "q")
        kb = try buffer(B * kvDim * 2, "kb")
        vb = try buffer(B * kvDim * 2, "vb")
        attn = try buffer(B * qDim * 2, "attn")
        o = try buffer(B * D * 4, "o")
        gate = try buffer(B * F * 2, "gate")
        up = try buffer(B * F * 2, "up")
        act = try buffer(B * F * 2, "act")
        mlp = try buffer(B * D * 4, "mlp")
        final = try buffer(B * D * 2, "final")
        logits = try buffer((B - 1) * vocab * 4, "logits")
        topIDs = try buffer((B - 1) * 16 * 4, "top.ids")
        topVals = try buffer((B - 1) * 16 * 4, "top.vals")
        selectorHidden = try buffer((B - 1) * m.selectorRank * 4, "selector.h")
        tokens = try buffer(B * 4, "tokens")
    }

    /// The tap index of target layer `layer` (its attention input after the
    /// hyper-connection read), or nil when the drafter does not read it.
    public func tapIndex(forTargetLayer layer: Int) -> Int? {
        m.targetLayers.firstIndex(of: layer)
    }

    // MARK: Taps and context

    /// Copies `rows` rows of the target's block input at layer tap `tap`,
    /// positions `start…`, from `src` into the tap ring.
    public func encodeTapCopy(_ cb: MTLCommandBuffer, tap: Int, src: MTLBuffer, srcOffset: Int = 0,
                              rows: Int, start: Int) throws {
        guard rows > 0, let enc = cb.makeComputeCommandEncoder() else { return }
        enc.label = "dflash.tap"
        enc.setComputePipelineState(k.tapCopy)
        enc.setBuffer(src, offset: srcOffset, index: 0)
        enc.setBuffer(tapRing, offset: 0, index: 1)
        setU32(enc, [m.hiddenSize, tap, m.targetLayers.count, start, ring, rows], from: 2)
        enc.dispatchThreads(MTLSize(width: m.hiddenSize, height: rows, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.endEncoding()
    }

    /// Whether a draft can be anchored at `position`: the context ends there
    /// and covers the attention window.
    public func canDraft(at position: Int) -> Bool {
        committed.upperBound == position
            && committed.lowerBound <= max(0, position - (m.slidingWindow - 1))
    }

    /// Commits `range` (whose taps are in the tap ring) to the context rings:
    /// `c = RMSNorm(fc(taps))`, then per layer `K = rope(k_norm(attn_k c))`,
    /// `V = attn_v c`. Only the last `window` positions of `range` are kept.
    public func encodeCommit(_ cb: MTLCommandBuffer, range requested: Range<Int>) throws {
        let range = max(requested.lowerBound, requested.upperBound - ring)..<requested.upperBound
        guard !range.isEmpty, let enc = cb.makeComputeCommandEncoder() else { return }
        enc.label = "dflash.commit"
        var start = range.lowerBound
        while start < range.upperBound {
            let slot = start % ring
            let n = min(range.upperBound - start, ring - slot)
            try encodeCommitSegment(enc, slot: slot, position: start, rows: n)
            start += n
        }
        enc.endEncoding()
        // Contiguous with (or rewriting the end of) the committed context:
        // extend it, and drop anything past the new end. Otherwise start over.
        if !committed.isEmpty, requested.lowerBound >= committed.lowerBound,
           requested.lowerBound <= committed.upperBound {
            committed = committed.lowerBound..<range.upperBound
        } else {
            committed = range
        }
    }

    /// Forgets the context (a new sequence, or one restored from elsewhere).
    public func resetContext() { committed = 0..<0 }

    private func encodeCommitSegment(_ enc: MTLComputeCommandEncoder,
                                     slot: Int, position: Int, rows n: Int) throws {
        let D = m.hiddenSize, taps = m.targetLayers.count, kvDim = m.numKVHeads * m.headDim
        let fc = try weights.tensor("fc.weight")
        try matrix(enc, fc, x: tapRing, xOffset: slot * taps * D * 2, xStride: taps * D,
                   y: commitFC, yOffset: 0, yStride: D, rows: n, n: D, k: taps * D)
        try rms(enc, f16In: commitFC, weight: weights.tensor("enc.output_norm.weight"), out: commitC, rows: n)
        for l in 0..<m.numLayers {
            let b = "blk.\(l)."
            try matrix(enc, weights.tensor(b + "attn_k.weight"), x: commitC, xOffset: 0, xStride: D,
                       y: ringK[l], yOffset: slot * kvDim * 2, yStride: kvDim, rows: n, n: kvDim, k: D)
            try matrix(enc, weights.tensor(b + "attn_v.weight"), x: commitC, xOffset: 0, xStride: D,
                       y: ringV[l], yOffset: slot * kvDim * 2, yStride: kvDim, rows: n, n: kvDim, k: D)
            try headNormRope(enc, ringK[l], offset: slot * kvDim * 2, weight: weights.tensor(b + "attn_k_norm.weight"),
                             heads: m.numKVHeads, rows: n, position: position)
        }
    }

    // MARK: Draft pass

    /// Encodes the block pass for anchor `token` at `position` (the context
    /// must end there: `canDraft`). Read the result with `readDraft` once
    /// `cb` has completed.
    public func encodeDraft(_ cb: MTLCommandBuffer, anchor token: Int32, position p: Int) throws {
        let D = m.hiddenSize, B = m.blockSize, F = m.ffnIntermediate
        let ids = tokens.contents().assumingMemoryBound(to: UInt32.self)
        ids[0] = UInt32(bitPattern: token)
        for i in 1..<B { ids[i] = UInt32(m.maskTokenID) }
        guard let enc = cb.makeComputeCommandEncoder() else { throw MetalError.commandEncoderFailed }
        enc.label = "dflash.draft"
        enc.setComputePipelineState(k.embed)
        enc.setBuffer(embedding.buffer, offset: Int(embedding.offset), index: 0)
        enc.setBuffer(embedding.buffer, offset: Int(embedding.scaleOffset), index: 1)
        enc.setBuffer(embedding.buffer, offset: Int(embedding.biasOffset), index: 2)
        enc.setBuffer(tokens, offset: 0, index: 3)
        enc.setBuffer(residual, offset: 0, index: 4)
        setU32(enc, [D], from: 5)
        enc.dispatchThreads(MTLSize(width: D, height: B, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        for l in 0..<m.numLayers {
            let b = "blk.\(l)."
            // Attention sublayer, between the two sides of its conv.
            try rms(enc, f32In: residual, weight: weights.tensor(b + "attn_norm.weight"), out: normed, rows: B)
            try gemv(enc, weights.tensor(b + "attn_conv_proj.weight"), x: normed, y: dyn, rows: B)
            let attnBase = try weights.tensor(b + "attn_conv_base")
            conv(enc, x: normed, base: attnBase, out: xc, add: false, side: 0)
            try gemv(enc, weights.tensor(b + "attn_q.weight"), x: xc, y: q, rows: B)
            try gemv(enc, weights.tensor(b + "attn_k.weight"), x: xc, y: kb, rows: B)
            try gemv(enc, weights.tensor(b + "attn_v.weight"), x: xc, y: vb, rows: B)
            try headNormRope(enc, q, offset: 0, weight: weights.tensor(b + "attn_q_norm.weight"),
                             heads: m.numHeads, rows: B, position: p)
            try headNormRope(enc, kb, offset: 0, weight: weights.tensor(b + "attn_k_norm.weight"),
                             heads: m.numKVHeads, rows: B, position: p)
            enc.setComputePipelineState(k.attention)
            for (i, buf) in [q, kb, vb, ringK[l], ringV[l], attn].enumerated() { enc.setBuffer(buf, offset: 0, index: i) }
            setU32(enc, [p, m.slidingWindow, ring, m.numHeads, m.numKVHeads], from: 6)
            enc.dispatchThreadgroups(MTLSize(width: m.numHeads, height: B, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            try gemvF32(enc, weights.tensor(b + "attn_output.weight"), x: attn, xOffset: 0, y: o,
                        rows: B, n: D, k: m.numHeads * m.headDim)
            conv(enc, x: o, base: attnBase, out: residual, add: true, side: 1)
            // MLP sublayer, the same shape.
            try rms(enc, f32In: residual, weight: weights.tensor(b + "ffn_norm.weight"), out: normed, rows: B)
            try gemv(enc, weights.tensor(b + "ffn_conv_proj.weight"), x: normed, y: dyn, rows: B)
            let ffnBase = try weights.tensor(b + "ffn_conv_base")
            conv(enc, x: normed, base: ffnBase, out: xc, add: false, side: 0)
            try gemv(enc, weights.tensor(b + "ffn_gate.weight"), x: xc, y: gate, rows: B)
            try gemv(enc, weights.tensor(b + "ffn_up.weight"), x: xc, y: up, rows: B)
            enc.setComputePipelineState(k.swiglu)
            enc.setBuffer(gate, offset: 0, index: 0)
            enc.setBuffer(up, offset: 0, index: 1)
            enc.setBuffer(act, offset: 0, index: 2)
            setU32(enc, [B * F], from: 3)
            enc.dispatchThreads(MTLSize(width: B * F, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            try gemvF32(enc, weights.tensor(b + "ffn_down.weight"), x: act, xOffset: 0, y: mlp, rows: B, n: D, k: F)
            conv(enc, x: mlp, base: ffnBase, out: residual, add: true, side: 1)
        }
        try rms(enc, f32In: residual, weight: weights.tensor("output_norm.weight"), out: final, rows: B)
        // Slots 1…B-1 against the target's head, then the selector's projection.
        try gemvF32(enc, head, x: final, xOffset: D * 2, y: logits, rows: B - 1, n: vocab, k: D)
        enc.setComputePipelineState(k.top16)
        enc.setBuffer(logits, offset: 0, index: 0)
        enc.setBuffer(topIDs, offset: 0, index: 1)
        enc.setBuffer(topVals, offset: 0, index: 2)
        setU32(enc, [vocab], from: 3)
        enc.dispatchThreadgroups(MTLSize(width: B - 1, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        try gemvF32(enc, weights.tensor("selector_hidden.weight"), x: final, xOffset: D * 2, y: selectorHidden,
                    rows: B - 1, n: m.selectorRank, k: D)
        enc.endEncoding()
    }

    /// The selector walk over the completed draft pass (greedy: the argmax
    /// of `unary + Σ_r pred[prev][r] · h[r] · succ[c][r]` at each slot).
    public func readDraft(anchor token: Int32) throws -> DFlashDraft {
        let S = m.blockSize - 1, K = 16, R = m.selectorRank
        let ids = topIDs.contents().assumingMemoryBound(to: UInt32.self)
        let vals = topVals.contents().assumingMemoryBound(to: Float.self)
        let h = selectorHidden.contents().assumingMemoryBound(to: Float.self)
        let pred = try weights.tensor("selector_predecessor.weight")
        let succ = try weights.tensor("selector_successor.weight")
        var draft = DFlashDraft(tokens: [], confidence: [], headTop1: [],
                                candidates: (0..<(S * K)).map { Int32(bitPattern: ids[$0]) },
                                candidateLogits: (0..<(S * K)).map { vals[$0] })
        var prev = token
        var predRow = [Float](repeating: 0, count: R), succRow = [Float](repeating: 0, count: R)
        for e in 0..<S {
            dequantRow(pred, row: Int(prev), into: &predRow)
            for r in 0..<R { predRow[r] *= h[e * R + r] }
            var scores = [Float](repeating: 0, count: K)
            var best = 0
            for c in 0..<K {
                let id = Int(ids[e * K + c])
                guard id < vocab else { scores[c] = -.infinity; continue }
                dequantRow(succ, row: id, into: &succRow)
                var dot: Float = 0
                for r in 0..<R { dot += predRow[r] * succRow[r] }
                scores[c] = vals[e * K + c] * Float(m.logitScale) + dot
                if scores[c] > scores[best] { best = c }
            }
            let top = scores[best]
            let z = scores.reduce(Float(0)) { $0 + ($1.isFinite ? exp($1 - top) : 0) }
            prev = Int32(bitPattern: ids[e * K + best])
            draft.tokens.append(prev)
            draft.confidence.append(1 / z)
            draft.headTop1.append(Int32(bitPattern: ids[e * K]))
        }
        return draft
    }

    /// GPU milliseconds of the draft pass's parts, each run `iterations`
    /// times in its own command buffer after one full pass at `position`
    /// (the context must reach it). For tuning; not on any serving path.
    public func profile(anchor token: Int32, position p: Int, iterations: Int = 10) throws -> [String: Double] {
        let D = m.hiddenSize, B = m.blockSize, F = m.ffnIntermediate
        func time(_ body: (MTLComputeCommandEncoder) throws -> Void) throws -> Double {
            var total = 0.0
            for _ in 0..<iterations {
                guard let cb = context.queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else {
                    throw MetalError.commandEncoderFailed
                }
                try body(enc)
                enc.endEncoding()
                cb.commit()
                cb.waitUntilCompleted()
                total += cb.gpuEndTime - cb.gpuStartTime
            }
            return total / Double(iterations) * 1e3
        }
        var out: [String: Double] = [:]
        guard let cb = context.queue.makeCommandBuffer() else { throw MetalError.commandEncoderFailed }
        try encodeDraft(cb, anchor: token, position: p)
        cb.commit()
        cb.waitUntilCompleted()
        out["draft"] = (cb.gpuEndTime - cb.gpuStartTime) * 1e3
        out["head"] = try time { try gemvF32($0, head, x: final, xOffset: D * 2, y: logits, rows: B - 1, n: vocab, k: D) }
        out["top16"] = try time { enc in
            enc.setComputePipelineState(k.top16)
            enc.setBuffer(logits, offset: 0, index: 0)
            enc.setBuffer(topIDs, offset: 0, index: 1)
            enc.setBuffer(topVals, offset: 0, index: 2)
            setU32(enc, [vocab], from: 3)
            enc.dispatchThreadgroups(MTLSize(width: B - 1, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
        out["layer0.matrices"] = try time { enc in
            for name in ["attn_conv_proj", "attn_q", "attn_k", "attn_v", "ffn_conv_proj", "ffn_gate", "ffn_up"] {
                try gemv(enc, weights.tensor("blk.0.\(name).weight"), x: normed, y: name.hasPrefix("ffn_g") ? gate : up, rows: B)
            }
            try gemvF32(enc, weights.tensor("blk.0.attn_output.weight"), x: attn, xOffset: 0, y: o, rows: B, n: D,
                        k: m.numHeads * m.headDim)
            try gemvF32(enc, weights.tensor("blk.0.ffn_down.weight"), x: act, xOffset: 0, y: mlp, rows: B, n: D, k: F)
        }
        out["layer0.attention"] = try time { enc in
            enc.setComputePipelineState(k.attention)
            for (i, buf) in [q, kb, vb, ringK[0], ringV[0], attn].enumerated() { enc.setBuffer(buf, offset: 0, index: i) }
            setU32(enc, [p, m.slidingWindow, ring, m.numHeads, m.numKVHeads], from: 6)
            enc.dispatchThreadgroups(MTLSize(width: m.numHeads, height: B, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
        out["selector_hidden"] = try time {
            try gemvF32($0, weights.tensor("selector_hidden.weight"), x: final, xOffset: D * 2, y: selectorHidden,
                        rows: B - 1, n: m.selectorRank, k: D)
        }
        return out
    }

    // MARK: Encoding helpers

    private func setU32(_ enc: MTLComputeCommandEncoder, _ values: [Int], from index: Int) {
        for (i, v) in values.enumerated() {
            var u = UInt32(v)
            enc.setBytes(&u, length: 4, index: index + i)
        }
    }

    private func setF32(_ enc: MTLComputeCommandEncoder, _ value: Float, index: Int) {
        var f = value
        enc.setBytes(&f, length: 4, index: index)
    }

    /// `rows` x `view` (N x K, 8-bit) into fp16, 8 rows a GEMV. A prefill's
    /// commit (up to `window` rows, once a prompt) re-reads the matrices per
    /// 8 rows; a tiled QMM would read them once if that shows up in a profile.
    private func matrix(_ enc: MTLComputeCommandEncoder, _ view: TensorView,
                        x: MTLBuffer, xOffset: Int, xStride: Int, y: MTLBuffer, yOffset: Int, yStride: Int,
                        rows: Int, n: Int, k K: Int) throws {
        var row = 0
        while row < rows {
            let t = min(8, rows - row)
            gemvRaw(enc, k.gemvF16, view, x: x, xOffset: xOffset + row * xStride * 2, xStride: xStride,
                    y: y, yOffset: yOffset + row * yStride * 2, yStride: yStride, rows: t, n: n, k: K)
            row += t
        }
    }

    private func gemv(_ enc: MTLComputeCommandEncoder, _ view: TensorView, x: MTLBuffer, y: MTLBuffer, rows: Int) throws {
        let n = Int(view.shape.0), K = Int(view.shape.1)
        gemvRaw(enc, k.gemvF16, view, x: x, xOffset: 0, xStride: K, y: y, yOffset: 0, yStride: n,
                rows: rows, n: n, k: K)
    }

    private func gemvF32(_ enc: MTLComputeCommandEncoder, _ view: TensorView, x: MTLBuffer, xOffset: Int,
                         y: MTLBuffer, rows: Int, n: Int, k K: Int) throws {
        gemvRaw(enc, k.gemvF32, view, x: x, xOffset: xOffset, xStride: K, y: y, yOffset: 0, yStride: n,
                rows: rows, n: n, k: K)
    }

    private func gemvRaw(_ enc: MTLComputeCommandEncoder, _ psos: [MTLComputePipelineState], _ view: TensorView,
                         x: MTLBuffer, xOffset: Int, xStride: Int, y: MTLBuffer, yOffset: Int, yStride: Int,
                         rows: Int, n: Int, k K: Int) {
        precondition((1...8).contains(rows), "the GEMV takes 1 to 8 rows")
        enc.setComputePipelineState(psos[rows - 1])
        enc.setBuffer(view.buffer, offset: Int(view.offset), index: 0)
        enc.setBuffer(view.buffer, offset: Int(view.scaleOffset), index: 1)
        enc.setBuffer(view.buffer, offset: Int(view.biasOffset), index: 2)
        enc.setBuffer(x, offset: xOffset, index: 3)
        enc.setBuffer(y, offset: yOffset, index: 4)
        setU32(enc, [n, K, xStride, yStride], from: 6)
        let perGroup = 8 * k.gemvRows
        enc.dispatchThreadgroups(MTLSize(width: (n + perGroup - 1) / perGroup, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    private func rms(_ enc: MTLComputeCommandEncoder, f32In x: MTLBuffer, weight: TensorView, out: MTLBuffer, rows: Int) {
        rmsRaw(enc, k.rmsF32, x: x, weight: weight, out: out, rows: rows)
    }

    private func rms(_ enc: MTLComputeCommandEncoder, f16In x: MTLBuffer, weight: TensorView, out: MTLBuffer, rows: Int) {
        rmsRaw(enc, k.rmsF16, x: x, weight: weight, out: out, rows: rows)
    }

    private func rmsRaw(_ enc: MTLComputeCommandEncoder, _ pso: MTLComputePipelineState, x: MTLBuffer,
                        weight: TensorView, out: MTLBuffer, rows: Int) {
        enc.setComputePipelineState(pso)
        enc.setBuffer(x, offset: 0, index: 0)
        enc.setBuffer(weight.buffer, offset: Int(weight.offset), index: 1)
        enc.setBuffer(out, offset: 0, index: 2)
        setU32(enc, [m.hiddenSize], from: 3)
        setF32(enc, Float(m.rmsEps), index: 4)
        enc.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    private func headNormRope(_ enc: MTLComputeCommandEncoder, _ x: MTLBuffer, offset: Int, weight: TensorView,
                              heads: Int, rows: Int, position: Int) {
        enc.setComputePipelineState(k.headNormRope)
        enc.setBuffer(x, offset: offset, index: 0)
        enc.setBuffer(weight.buffer, offset: Int(weight.offset), index: 1)
        setU32(enc, [heads, m.headDim, position], from: 2)
        setF32(enc, Float(m.ropeTheta), index: 5)
        setF32(enc, Float(m.rmsEps), index: 6)
        enc.dispatchThreadgroups(MTLSize(width: heads, height: rows, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: m.headDim / 2, height: 1, depth: 1))
    }

    private func conv(_ enc: MTLComputeCommandEncoder, x: MTLBuffer, base: TensorView, out: MTLBuffer,
                      add: Bool, side: Int) {
        enc.setComputePipelineState(add ? k.convAdd : k.convF16)
        enc.setBuffer(x, offset: 0, index: 0)
        enc.setBuffer(base.buffer, offset: Int(base.offset), index: 1)
        enc.setBuffer(dyn, offset: 0, index: 2)
        enc.setBuffer(out, offset: 0, index: 3)
        setU32(enc, [m.hiddenSize, m.convGroupSize, m.convTaps, side], from: 4)
        enc.dispatchThreads(MTLSize(width: m.hiddenSize, height: m.blockSize, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    /// Row `row` of an 8-bit affine group-64 matrix, dequantized on the CPU.
    private func dequantRow(_ view: TensorView, row: Int, into out: inout [Float]) {
        let cols = Int(view.shape.1), groups = cols / 64
        let base = view.buffer.contents()
        let q = base.advanced(by: Int(view.offset) + row * cols).assumingMemoryBound(to: UInt8.self)
        let s = base.advanced(by: Int(view.scaleOffset) + row * groups * 2).assumingMemoryBound(to: UInt16.self)
        let b = base.advanced(by: Int(view.biasOffset) + row * groups * 2).assumingMemoryBound(to: UInt16.self)
        for g in 0..<groups {
            let scale = Float(bitPattern: UInt32(s[g]) << 16), bias = Float(bitPattern: UInt32(b[g]) << 16)
            for c in 0..<64 { out[g * 64 + c] = Float(q[g * 64 + c]) * scale + bias }
        }
    }
}
