import CoreGraphics
import Foundation
import Metal

/// An image cut for Gemma 4's tower: patches row-major over the grid, each
/// patch's pixels `(row, column, channel)` with the channel innermost, values
/// in [0, 1] -- `Gemma4ImageProcessor`'s layout.
public struct GemmaPreprocessedImage: Sendable, Equatable {
    public let gridHeight: Int
    public let gridWidth: Int
    public let pixels: [Float]
    /// (x = column, y = row) of each patch.
    public let positions: [SIMD2<Int32>]

    public var patchCount: Int { gridHeight * gridWidth }
}

/// `Gemma4ImageProcessor`: resize, keeping the aspect ratio, to the largest
/// size within a patch budget whose sides are multiples of pool x patch, scale
/// to [0, 1] and patchify. There is no normalization; the tower maps [0, 1] to
/// [-1, 1] itself.
///
/// The resampler is Core Graphics' high-quality one rather than PIL's bicubic,
/// so pixels differ from the reference by resampling noise; the size, the
/// patch order and the positions are exact.
public enum GemmaImagePreprocessor {
    /// `get_aspect_ratio_preserving_size`: (height, width).
    public static func targetSize(height: Int, width: Int, config: GemmaVisionConfig,
                                  softTokens: Int) throws -> (height: Int, width: Int) {
        guard height > 0, width > 0 else {
            throw VisionImagePreprocessor.PreprocessError.tooSmall(width: width, height: height)
        }
        let maxPatches = softTokens * config.patchesPerToken
        let targetPixels = Double(maxPatches * config.patchSize * config.patchSize)
        let factor = (targetPixels / Double(height * width)).squareRoot()
        let side = config.sideFactor
        var h = Int((factor * Double(height) / Double(side)).rounded(.down)) * side
        var w = Int((factor * Double(width) / Double(side)).rounded(.down)) * side
        let maxSide = (maxPatches / config.patchesPerToken) * side
        if h == 0 && w == 0 {
            throw VisionImagePreprocessor.PreprocessError.tooSmall(width: width, height: height)
        } else if h == 0 {
            h = side
            w = min(width / height * side, maxSide)
        } else if w == 0 {
            w = side
            h = min(height / width * side, maxSide)
        }
        return (h, w)
    }

    public static func preprocess(data: Data, config: GemmaVisionConfig,
                                  softTokens: Int) throws -> GemmaPreprocessedImage {
        let decoded = try VisionImagePreprocessor.decode(data)
        let size = try targetSize(height: decoded.height, width: decoded.width,
                                  config: config, softTokens: softTokens)
        let rgba = try VisionImagePreprocessor.draw(decoded.image, width: size.width, height: size.height)
        return patchify(rgba: rgba, width: size.width, height: size.height, config: config)
    }

    public static func patchify(rgba: [UInt8], width: Int, height: Int,
                                config: GemmaVisionConfig) -> GemmaPreprocessedImage {
        let p = config.patchSize
        let gridH = height / p
        let gridW = width / p
        var pixels = [Float](repeating: 0, count: gridH * gridW * config.patchPixels)
        var positions: [SIMD2<Int32>] = []
        positions.reserveCapacity(gridH * gridW)
        var i = 0
        for row in 0..<gridH {
            for col in 0..<gridW {
                positions.append(SIMD2(Int32(col), Int32(row)))
                for y in 0..<p {
                    for x in 0..<p {
                        let src = ((row * p + y) * width + col * p + x) * 4
                        for c in 0..<3 { pixels[i] = Float(rgba[src + c]) / 255; i += 1 }
                    }
                }
            }
        }
        return GemmaPreprocessedImage(gridHeight: gridH, gridWidth: gridW,
                                      pixels: pixels, positions: positions)
    }
}

/// Runs a `GemmaVisionPack` on the GPU: patches in, one language-model row
/// per `pool x pool` patch block out.
///
/// The stack is `Gemma4VisionModel` plus `Gemma4MultimodalEmbedder`: a linear
/// patch projection plus a learned per-axis position embedding; `depth`
/// sandwich-normed blocks of bidirectional attention (q/k/v each RMS-normed
/// per head, q/k turned by an axial 2-D rotary, scale 1) and a gelu-tanh gated
/// MLP; an average pool by position scaled by sqrt(hidden) and standardized;
/// then an unweighted RMSNorm and the projection into the language model.
///
/// unchecked-invariant: the pipelines and the pack are immutable after `init`;
/// `encode` allocates its own scratch and waits for its command buffers, so
/// concurrent calls share nothing mutable.
public final class GemmaVisionEncoder: @unchecked Sendable {
    public let pack: GemmaVisionPack
    private let context: MetalContext
    private let rmsNorm: MTLComputePipelineState
    private let rmsResidual: MTLComputePipelineState
    private let qkvNorm: MTLComputePipelineState
    private let attention: MTLComputePipelineState
    private let geluGate: MTLComputePipelineState
    private let gemmBF16F32: MTLComputePipelineState
    private let gemmF16F16: MTLComputePipelineState

    public var config: GemmaVisionConfig { pack.config }

    public init(pack: GemmaVisionPack, context: MetalContext) throws {
        self.pack = pack
        self.context = context
        let library = try MetalContext.moduleLibrary(device: context.device, module: "vision")
        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            guard let function = library.makeFunction(name: name) else {
                throw MetalError.missingFunction(name)
            }
            return try context.device.makeComputePipelineState(function: function)
        }
        rmsNorm = try pipeline("vision_rmsnorm")
        rmsResidual = try pipeline("vision_rms_residual_add")
        qkvNorm = try pipeline("vision_gemma_qkv")
        attention = try pipeline("vision_attention_\(pack.config.headDim)")
        geluGate = try pipeline("vision_gelu_gate_mul")
        gemmBF16F32 = try pipeline("vision_gemm_wbf16_of32")
        gemmF16F16 = try pipeline("vision_gemm_wf16_of16")
    }

    /// Encode one image. Returns half `[patchCount / pool^2, textHiddenSize]`.
    /// lint:allow-long the tower is one ordered sequence of dispatches over
    /// shared scratch -- embed, the blocks, the pool, the projection -- and each
    /// buffer it allocates is only meaningful to the dispatches around it.
    public func encode(_ image: GemmaPreprocessedImage) throws -> MTLBuffer {
        let c = config
        let n = image.patchCount
        let hidden = c.hiddenSize
        let k = c.poolingKernel
        guard n > 0, image.gridHeight % k == 0, image.gridWidth % k == 0,
              image.pixels.count == n * c.patchPixels,
              image.gridHeight <= c.positionTableSize, image.gridWidth <= c.positionTableSize else {
            throw VisionProjectorError.badShape("a \(image.gridHeight)x\(image.gridWidth) grid with \(image.pixels.count) pixels")
        }
        let device = context.device
        func buffer(_ bytes: Int, _ label: String) throws -> MTLBuffer {
            guard let b = device.makeBuffer(length: max(bytes, 16), options: .storageModeShared) else {
                throw VisionProjectorError.metal("cannot allocate \(label) (\(bytes) bytes)")
            }
            b.label = "vision.gemma.\(label)"
            return b
        }
        let f32 = MemoryLayout<Float>.stride
        let f16 = MemoryLayout<Float16>.stride

        // The tower maps [0, 1] to [-1, 1] before projecting.
        let patches = try buffer(image.pixels.count * f16, "patches")
        let patchPointer = patches.contents().assumingMemoryBound(to: Float16.self)
        for (i, v) in image.pixels.enumerated() { patchPointer[i] = Float16(2 * (v - 0.5)) }
        // The residual starts as the two axes' position embeddings; the patch
        // projection accumulates onto it.
        let residual = try buffer(n * hidden * f32, "residual")
        addPositions(image, into: residual.contents().assumingMemoryBound(to: Float.self))
        let positions = try buffer(n * MemoryLayout<SIMD2<Int32>>.stride, "positions")
        let positionPointer = positions.contents().assumingMemoryBound(to: SIMD2<Int32>.self)
        for (i, position) in image.positions.enumerated() { positionPointer[i] = position }

        let normed = try buffer(n * hidden * f16, "normed")
        let qkv = try buffer(n * 3 * hidden * f32, "qkv")
        let q = try buffer(n * hidden * f16, "q")
        let kb = try buffer(n * hidden * f16, "k")
        let v = try buffer(n * hidden * f16, "v")
        let attended = try buffer(n * hidden * f16, "attended")
        let delta = try buffer(n * hidden * f32, "delta")
        let gateUp = try buffer(n * 2 * c.intermediateSize * f32, "gateUp")
        let mlp = try buffer(n * c.intermediateSize * f16, "mlp")

        guard let cb = context.queue.makeCommandBuffer() else {
            throw VisionProjectorError.metal("cannot create a command buffer")
        }
        cb.label = "vision.gemma.tower"
        let mapped = pack.mapped
        try gemm(cb, a: patches, m: n, k: c.patchPixels, weight: mapped, weightOffset: pack.patchProjection,
                 n: hidden, out: residual, accumulate: true)
        for layer in pack.layers {
            try norm(cb, x: residual, weight: layer.inputNorm, out: normed, rows: n)
            for (i, w) in [layer.q, layer.k, layer.v].enumerated() {
                try gemm(cb, a: normed, m: n, k: hidden, weight: mapped, weightOffset: w, n: hidden,
                         out: qkv, outOffset: i * hidden * f32, ldc: 3 * hidden)
            }
            try encodeQKV(cb, qkv: qkv, layer: layer, positions: positions, q: q, k: kb, v: v, tokens: n)
            try encodeAttention(cb, q: q, k: kb, v: v, out: attended, tokens: n)
            try gemm(cb, a: attended, m: n, k: hidden, weight: mapped, weightOffset: layer.o, n: hidden, out: delta)
            try residualAdd(cb, delta: delta, weight: layer.postAttentionNorm, residual: residual, rows: n)
            try norm(cb, x: residual, weight: layer.preFeedForwardNorm, out: normed, rows: n)
            for (i, w) in [layer.gate, layer.up].enumerated() {
                try gemm(cb, a: normed, m: n, k: hidden, weight: mapped, weightOffset: w, n: c.intermediateSize,
                         out: gateUp, outOffset: i * c.intermediateSize * f32, ldc: 2 * c.intermediateSize)
            }
            try encodeGeluGate(cb, gateUp: gateUp, out: mlp, rows: n)
            try gemm(cb, a: mlp, m: n, k: c.intermediateSize, weight: mapped, weightOffset: layer.down,
                     n: hidden, out: delta)
            try residualAdd(cb, delta: delta, weight: layer.postFeedForwardNorm, residual: residual, rows: n)
        }
        cb.commit()
        cb.waitUntilCompleted()
        if let error = cb.error {
            throw VisionProjectorError.metal("the vision tower's command buffer failed: \(error)")
        }

        let tokens = n / c.patchesPerToken
        let pooled = try buffer(tokens * hidden * f32, "pooled")
        pool(image, residual: residual.contents().assumingMemoryBound(to: Float.self),
             into: pooled.contents().assumingMemoryBound(to: Float.self))
        let pooledNormed = try buffer(tokens * hidden * f16, "pooledNormed")
        let output = try buffer(tokens * c.textHiddenSize * f16, "output")
        guard let cb2 = context.queue.makeCommandBuffer() else {
            throw VisionProjectorError.metal("cannot create a command buffer")
        }
        cb2.label = "vision.gemma.embed"
        try norm(cb2, x: pooled, weight: nil, out: pooledNormed, rows: tokens)
        try gemm(cb2, a: pooledNormed, m: tokens, k: hidden, weight: pack.embeddingProjection, weightOffset: 0,
                 n: c.textHiddenSize, out: output, halfWeights: true)
        cb2.commit()
        cb2.waitUntilCompleted()
        if let error = cb2.error {
            throw VisionProjectorError.metal("the vision embedder's command buffer failed: \(error)")
        }
        return output
    }

    /// `x_emb + y_emb`: row x of the table's first axis plus row y of its second.
    func addPositions(_ image: GemmaPreprocessedImage, into out: UnsafeMutablePointer<Float>) {
        let hidden = config.hiddenSize
        let axis = config.positionTableSize * hidden
        let table = (pack.mapped.contents() + pack.positionTable).assumingMemoryBound(to: UInt16.self)
        func value(_ index: Int) -> Float { Float(bitPattern: UInt32(table[index]) << 16) }
        for (i, position) in image.positions.enumerated() {
            let x = Int(position.x) * hidden
            let y = axis + Int(position.y) * hidden
            let dst = out + i * hidden
            for d in 0..<hidden { dst[d] = value(x + d) + value(y + d) }
        }
    }

    /// `Gemma4VisionPooler` then the standardization: the mean of each
    /// `pool x pool` block, row-major over blocks, times sqrt(hidden), then
    /// `(h - std_bias) * std_scale`.
    func pool(_ image: GemmaPreprocessedImage, residual: UnsafePointer<Float>,
              into out: UnsafeMutablePointer<Float>) {
        let hidden = config.hiddenSize
        let k = config.poolingKernel
        let blocksPerRow = image.gridWidth / k
        let tokens = image.patchCount / config.patchesPerToken
        out.update(repeating: 0, count: tokens * hidden)
        let weight = 1 / Float(k * k)
        for (i, position) in image.positions.enumerated() {
            let t = Int(position.x) / k + blocksPerRow * (Int(position.y) / k)
            let src = residual + i * hidden
            let dst = out + t * hidden
            for d in 0..<hidden { dst[d] += src[d] * weight }
        }
        let root = Float(hidden).squareRoot()
        for t in 0..<tokens {
            let dst = out + t * hidden
            for d in 0..<hidden { dst[d] = (dst[d] * root - pack.stdBias[d]) * pack.stdScale[d] }
        }
    }

    // MARK: - Dispatch

    private func encoder(_ cb: MTLCommandBuffer) throws -> MTLComputeCommandEncoder {
        guard let enc = cb.makeComputeCommandEncoder() else { throw MetalError.commandEncoderFailed }
        return enc
    }

    private func setUInt(_ enc: MTLComputeCommandEncoder, _ value: Int, _ index: Int) {
        var v = UInt32(value)
        enc.setBytes(&v, length: 4, index: index)
    }

    private func setFloat(_ enc: MTLComputeCommandEncoder, _ value: Float, _ index: Int) {
        var v = value
        enc.setBytes(&v, length: 4, index: index)
    }

    private func norm(_ cb: MTLCommandBuffer, x: MTLBuffer, weight: Int?, out: MTLBuffer, rows: Int) throws {
        let enc = try encoder(cb)
        enc.setComputePipelineState(rmsNorm)
        enc.setBuffer(x, offset: 0, index: 0)
        enc.setBuffer(pack.floats, offset: (weight ?? 0) * MemoryLayout<Float>.stride, index: 1)
        enc.setBuffer(out, offset: 0, index: 2)
        setUInt(enc, config.hiddenSize, 3)
        setFloat(enc, config.rmsEpsilon, 4)
        setUInt(enc, weight == nil ? 0 : 1, 5)
        enc.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.endEncoding()
    }

    private func residualAdd(_ cb: MTLCommandBuffer, delta: MTLBuffer, weight: Int,
                             residual: MTLBuffer, rows: Int) throws {
        let enc = try encoder(cb)
        enc.setComputePipelineState(rmsResidual)
        enc.setBuffer(delta, offset: 0, index: 0)
        enc.setBuffer(pack.floats, offset: weight * MemoryLayout<Float>.stride, index: 1)
        enc.setBuffer(residual, offset: 0, index: 2)
        setUInt(enc, config.hiddenSize, 3)
        setFloat(enc, config.rmsEpsilon, 4)
        enc.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.endEncoding()
    }

    private struct GemmParams {
        var m: UInt32, n: UInt32, k: UInt32, lda: UInt32, ldc: UInt32
        var activation: UInt32, accumulate: UInt32
    }

    /// `out[m, n] (+)= a[m, k] . weight[n, k]^T`, no bias. Weights are bf16
    /// with a float output, or half (`halfWeights`) with a half output.
    private func gemm(_ cb: MTLCommandBuffer, a: MTLBuffer, m: Int, k: Int, weight: MTLBuffer,
                      weightOffset: Int, n: Int, out: MTLBuffer, outOffset: Int = 0, ldc: Int? = nil,
                      accumulate: Bool = false, halfWeights: Bool = false) throws {
        let enc = try encoder(cb)
        enc.setComputePipelineState(halfWeights ? gemmF16F16 : gemmBF16F32)
        enc.setBuffer(a, offset: 0, index: 0)
        enc.setBuffer(weight, offset: weightOffset, index: 1)
        enc.setBuffer(pack.floats, offset: pack.zeroBias * MemoryLayout<Float>.stride, index: 2)
        enc.setBuffer(out, offset: outOffset, index: 3)
        var params = GemmParams(m: UInt32(m), n: UInt32(n), k: UInt32(k), lda: UInt32(k),
                                ldc: UInt32(ldc ?? n), activation: 0, accumulate: accumulate ? 1 : 0)
        enc.setBytes(&params, length: MemoryLayout<GemmParams>.stride, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: (n + 63) / 64, height: (m + 31) / 32, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.endEncoding()
    }

    private func encodeQKV(_ cb: MTLCommandBuffer, qkv: MTLBuffer, layer: GemmaVisionPack.Layer,
                           positions: MTLBuffer, q: MTLBuffer, k: MTLBuffer, v: MTLBuffer,
                           tokens: Int) throws {
        let f32 = MemoryLayout<Float>.stride
        let enc = try encoder(cb)
        enc.setComputePipelineState(qkvNorm)
        enc.setBuffer(qkv, offset: 0, index: 0)
        enc.setBuffer(pack.floats, offset: layer.qNorm * f32, index: 1)
        enc.setBuffer(pack.floats, offset: layer.kNorm * f32, index: 2)
        enc.setBuffer(positions, offset: 0, index: 3)
        enc.setBuffer(q, offset: 0, index: 4)
        enc.setBuffer(k, offset: 0, index: 5)
        enc.setBuffer(v, offset: 0, index: 6)
        setUInt(enc, tokens, 7)
        setUInt(enc, config.heads, 8)
        setUInt(enc, config.headDim, 9)
        setFloat(enc, config.ropeTheta, 10)
        setFloat(enc, config.rmsEpsilon, 11)
        enc.dispatchThreads(MTLSize(width: tokens * config.heads, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        enc.endEncoding()
    }

    private func encodeAttention(_ cb: MTLCommandBuffer, q: MTLBuffer, k: MTLBuffer,
                                 v: MTLBuffer, out: MTLBuffer, tokens: Int) throws {
        let enc = try encoder(cb)
        enc.setComputePipelineState(attention)
        enc.setBuffer(q, offset: 0, index: 0)
        enc.setBuffer(k, offset: 0, index: 1)
        enc.setBuffer(v, offset: 0, index: 2)
        enc.setBuffer(out, offset: 0, index: 3)
        setUInt(enc, tokens, 4)
        setUInt(enc, config.heads, 5)
        setFloat(enc, 1, 6)
        enc.dispatchThreadgroups(MTLSize(width: (tokens + 31) / 32, height: config.heads, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.endEncoding()
    }

    private func encodeGeluGate(_ cb: MTLCommandBuffer, gateUp: MTLBuffer, out: MTLBuffer, rows: Int) throws {
        let enc = try encoder(cb)
        enc.setComputePipelineState(geluGate)
        enc.setBuffer(gateUp, offset: 0, index: 0)
        enc.setBuffer(out, offset: 0, index: 1)
        setUInt(enc, rows, 2)
        setUInt(enc, config.intermediateSize, 3)
        enc.dispatchThreads(MTLSize(width: rows * config.intermediateSize, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.endEncoding()
    }
}
