import Foundation
import Metal

/// Runs a `VisionProjector` on the GPU: patches in, one language-model row per
/// 2x2 patch block out.
///
/// The stack is Qwen3-VL's vision model (`Qwen3VLVisionModel` in
/// transformers): patch embedding plus a bilinearly interpolated learned
/// position embedding; `depth` pre-norm blocks of bidirectional attention with
/// a 2D rotary embedding and a gelu-tanh MLP; a LayerNorm; and the merger,
/// which concatenates each 2x2 block and projects it through a gelu-erf MLP.
///
/// unchecked-invariant: the pipelines and the projector are immutable after
/// `init`; `encode` allocates its own scratch and waits for its command
/// buffer, so concurrent calls share nothing mutable.
public final class VisionEncoder: @unchecked Sendable {
    public let projector: VisionProjector
    private let context: MetalContext
    private let layerNorm: MTLComputePipelineState
    private let qkvRope: MTLComputePipelineState
    private let attention: MTLComputePipelineState
    private let gemm: [String: MTLComputePipelineState]

    public var config: VisionTowerConfig { projector.config }

    public init(projector: VisionProjector, context: MetalContext) throws {
        self.projector = projector
        self.context = context
        let library = try MetalContext.moduleLibrary(device: context.device, module: "vision")
        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            guard let function = library.makeFunction(name: name) else {
                throw MetalError.missingFunction(name)
            }
            return try context.device.makeComputePipelineState(function: function)
        }
        layerNorm = try pipeline("vision_layernorm")
        qkvRope = try pipeline("vision_qkv_rope")
        attention = try pipeline("vision_attention_\(projector.config.headDim)")
        var gemm: [String: MTLComputePipelineState] = [:]
        for weight in ["bf16", "f16", "f32"] {
            for output in ["f32", "f16"] {
                let name = "vision_gemm_w\(weight)_o\(output)"
                gemm[name] = try pipeline(name)
            }
        }
        self.gemm = gemm
    }

    /// Encode one image. Returns half `[patchCount / 4, projectionDim]`.
    /// lint:allow-long the tower is one ordered sequence of dispatches over
    /// shared scratch -- embed, the blocks, the merger -- and each buffer it
    /// allocates is only meaningful to the dispatches around it.
    public func encode(_ image: PreprocessedImage) throws -> MTLBuffer {
        let c = config
        let n = image.patchCount
        let hidden = c.hiddenSize
        guard n > 0, n % c.mergeUnit == 0, image.patches.count == n * c.patchPixels else {
            throw VisionProjectorError.badShape("a \(image.gridHeight)x\(image.gridWidth) grid with \(image.patches.count) pixels")
        }
        let device = context.device
        func buffer(_ bytes: Int, _ label: String) throws -> MTLBuffer {
            guard let b = device.makeBuffer(length: max(bytes, 16), options: .storageModeShared) else {
                throw VisionProjectorError.metal("cannot allocate \(label) (\(bytes) bytes)")
            }
            b.label = "vision.\(label)"
            return b
        }
        let f32 = MemoryLayout<Float>.stride
        let f16 = MemoryLayout<Float16>.stride

        let patches = try image.patches.withUnsafeBytes { raw -> MTLBuffer in
            guard let b = device.makeBuffer(bytes: raw.baseAddress!, length: raw.count,
                                            options: .storageModeShared) else {
                throw VisionProjectorError.metal("cannot allocate the patches")
            }
            return b
        }
        // The residual stream starts as the position embedding; the patch
        // embedding accumulates onto it.
        let residual = try buffer(n * hidden * f32, "residual")
        interpolatePositions(image, into: residual.contents().assumingMemoryBound(to: Float.self))
        let rope = try buffer(n * MemoryLayout<SIMD2<Float>>.stride, "rope")
        let ropePointer = rope.contents().assumingMemoryBound(to: SIMD2<Float>.self)
        for (i, coordinate) in image.coordinates.enumerated() {
            ropePointer[i] = SIMD2(Float(coordinate.x), Float(coordinate.y))
        }
        let normed = try buffer(n * hidden * f16, "normed")
        let qkv = try buffer(n * 3 * hidden * f32, "qkv")
        let q = try buffer(n * hidden * f16, "q")
        let k = try buffer(n * hidden * f16, "k")
        let v = try buffer(n * hidden * f16, "v")
        let attended = try buffer(n * hidden * f16, "attended")
        let mlp = try buffer(n * c.intermediateSize * f16, "mlp")
        let merged = n / c.mergeUnit
        let mergedWidth = hidden * c.mergeUnit
        let merger = try buffer(merged * mergedWidth * f16, "merger")
        let output = try buffer(merged * c.projectionDim * f16, "output")

        guard let cb = context.queue.makeCommandBuffer() else {
            throw VisionProjectorError.metal("cannot create a command buffer")
        }
        cb.label = "vision.encode"
        let floats = projector.floats
        let mapped = projector.mapped

        try encodeGEMM(cb, a: patches, m: n, k: c.patchPixels,
                       weight: (floats, projector.patchWeightOffset * f32, .f32), n: hidden,
                       bias: projector.patchBias, out: residual, outHalf: false,
                       activation: 0, accumulate: true)
        for block in projector.blocks {
            try encodeLayerNorm(cb, x: residual, weight: block.norm1Weight, bias: block.norm1Bias,
                                out: normed, rows: n)
            try encodeGEMM(cb, a: normed, m: n, k: hidden,
                           weight: (mapped, block.qkv.offset, block.qkv.type), n: 3 * hidden,
                           bias: block.qkvBias, out: qkv, outHalf: false,
                           activation: 0, accumulate: false)
            try encodeQKVRope(cb, qkv: qkv, rope: rope, q: q, k: k, v: v, tokens: n)
            try encodeAttention(cb, q: q, k: k, v: v, out: attended, tokens: n)
            try encodeGEMM(cb, a: attended, m: n, k: hidden,
                           weight: (mapped, block.out.offset, block.out.type), n: hidden,
                           bias: block.outBias, out: residual, outHalf: false,
                           activation: 0, accumulate: true)
            try encodeLayerNorm(cb, x: residual, weight: block.norm2Weight, bias: block.norm2Bias,
                                out: normed, rows: n)
            try encodeGEMM(cb, a: normed, m: n, k: hidden,
                           weight: (mapped, block.up.offset, block.up.type), n: c.intermediateSize,
                           bias: block.upBias, out: mlp, outHalf: true,
                           activation: 1, accumulate: false)
            try encodeGEMM(cb, a: mlp, m: n, k: c.intermediateSize,
                           weight: (mapped, block.down.offset, block.down.type), n: hidden,
                           bias: block.downBias, out: residual, outHalf: false,
                           activation: 0, accumulate: true)
        }
        // The merger normalizes each patch, then reads every run of four
        // patches as one row -- the same bytes, four times as wide.
        try encodeLayerNorm(cb, x: residual, weight: projector.postNormWeight,
                            bias: projector.postNormBias, out: normed, rows: n)
        try encodeGEMM(cb, a: normed, m: merged, k: mergedWidth,
                       weight: (mapped, projector.merger1.offset, projector.merger1.type), n: mergedWidth,
                       bias: projector.merger1Bias, out: merger, outHalf: true,
                       activation: 2, accumulate: false)
        try encodeGEMM(cb, a: merger, m: merged, k: mergedWidth,
                       weight: (mapped, projector.merger2.offset, projector.merger2.type), n: c.projectionDim,
                       bias: projector.merger2Bias, out: output, outHalf: true,
                       activation: 0, accumulate: false)
        cb.commit()
        cb.waitUntilCompleted()
        if let error = cb.error {
            throw VisionProjectorError.metal("the encoder's command buffer failed: \(error)")
        }
        return output
    }

    /// `fast_pos_embed_interpolate`: the learned grid resampled bilinearly to
    /// this image's patch grid (corners aligned), written in merge order.
    func interpolatePositions(_ image: PreprocessedImage, into out: UnsafeMutablePointer<Float>) {
        let hidden = config.hiddenSize
        let side = config.positionGridSide
        let table = projector.positionTable
        func axis(_ count: Int) -> [(lo: Int, hi: Int, frac: Float)] {
            (0..<count).map { i in
                // torch.linspace(0, side - 1, count) in float32.
                let x: Float = count == 1 ? 0 : Float(i) * (Float(side - 1) / Float(count - 1))
                let lo = Int(x)
                return (lo, min(lo + 1, side - 1), x - Float(lo))
            }
        }
        let rows = axis(image.gridHeight)
        let cols = axis(image.gridWidth)
        table.withUnsafeBufferPointer { t in
            for (i, coordinate) in image.coordinates.enumerated() {
                let r = rows[Int(coordinate.x)]
                let c = cols[Int(coordinate.y)]
                let w00 = (1 - r.frac) * (1 - c.frac)
                let w01 = (1 - r.frac) * c.frac
                let w10 = r.frac * (1 - c.frac)
                let w11 = r.frac * c.frac
                let e00 = (r.lo * side + c.lo) * hidden
                let e01 = (r.lo * side + c.hi) * hidden
                let e10 = (r.hi * side + c.lo) * hidden
                let e11 = (r.hi * side + c.hi) * hidden
                let dst = out + i * hidden
                for d in 0..<hidden {
                    dst[d] = t[e00 + d] * w00 + t[e01 + d] * w01 + t[e10 + d] * w10 + t[e11 + d] * w11
                }
            }
        }
    }

    // MARK: - Dispatch

    private func encoder(_ cb: MTLCommandBuffer) throws -> MTLComputeCommandEncoder {
        guard let enc = cb.makeComputeCommandEncoder() else { throw MetalError.commandEncoderFailed }
        return enc
    }

    private func encodeLayerNorm(_ cb: MTLCommandBuffer, x: MTLBuffer, weight: Int, bias: Int,
                                 out: MTLBuffer, rows: Int) throws {
        let enc = try encoder(cb)
        let f32 = MemoryLayout<Float>.stride
        enc.setComputePipelineState(layerNorm)
        enc.setBuffer(x, offset: 0, index: 0)
        enc.setBuffer(projector.floats, offset: weight * f32, index: 1)
        enc.setBuffer(projector.floats, offset: bias * f32, index: 2)
        enc.setBuffer(out, offset: 0, index: 3)
        var columns = UInt32(config.hiddenSize)
        var eps = config.layerNormEpsilon
        enc.setBytes(&columns, length: 4, index: 4)
        enc.setBytes(&eps, length: 4, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.endEncoding()
    }

    private struct GemmParams {
        var m: UInt32, n: UInt32, k: UInt32, lda: UInt32, ldc: UInt32
        var activation: UInt32, accumulate: UInt32
    }

    private func encodeGEMM(_ cb: MTLCommandBuffer, a: MTLBuffer, m: Int, k: Int,
                            weight: (buffer: MTLBuffer, offset: Int, type: GGUFFile.TensorType),
                            n: Int, bias: Int, out: MTLBuffer, outHalf: Bool,
                            activation: UInt32, accumulate: Bool) throws {
        let weightName = switch weight.type {
        case .bf16: "bf16"
        case .f16: "f16"
        case .f32: "f32"
        }
        let name = "vision_gemm_w\(weightName)_o\(outHalf ? "f16" : "f32")"
        guard let pso = gemm[name] else { throw MetalError.missingFunction(name) }
        let enc = try encoder(cb)
        enc.setComputePipelineState(pso)
        enc.setBuffer(a, offset: 0, index: 0)
        enc.setBuffer(weight.buffer, offset: weight.offset, index: 1)
        enc.setBuffer(projector.floats, offset: bias * MemoryLayout<Float>.stride, index: 2)
        enc.setBuffer(out, offset: 0, index: 3)
        var params = GemmParams(m: UInt32(m), n: UInt32(n), k: UInt32(k), lda: UInt32(k),
                                ldc: UInt32(n), activation: activation,
                                accumulate: accumulate ? 1 : 0)
        enc.setBytes(&params, length: MemoryLayout<GemmParams>.stride, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: (n + 63) / 64, height: (m + 31) / 32, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.endEncoding()
    }

    private func encodeQKVRope(_ cb: MTLCommandBuffer, qkv: MTLBuffer, rope: MTLBuffer,
                               q: MTLBuffer, k: MTLBuffer, v: MTLBuffer, tokens: Int) throws {
        let enc = try encoder(cb)
        enc.setComputePipelineState(qkvRope)
        enc.setBuffer(qkv, offset: 0, index: 0)
        enc.setBuffer(rope, offset: 0, index: 1)
        enc.setBuffer(q, offset: 0, index: 2)
        enc.setBuffer(k, offset: 0, index: 3)
        enc.setBuffer(v, offset: 0, index: 4)
        var count = UInt32(tokens)
        var heads = UInt32(config.heads)
        var headDim = UInt32(config.headDim)
        var theta = config.ropeTheta
        enc.setBytes(&count, length: 4, index: 5)
        enc.setBytes(&heads, length: 4, index: 6)
        enc.setBytes(&headDim, length: 4, index: 7)
        enc.setBytes(&theta, length: 4, index: 8)
        let pairs = config.headDim / 2
        enc.dispatchThreads(MTLSize(width: pairs, height: config.heads, depth: tokens),
                            threadsPerThreadgroup: MTLSize(width: pairs, height: 1, depth: 1))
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
        var count = UInt32(tokens)
        var heads = UInt32(config.heads)
        var scale = 1 / Float(config.headDim).squareRoot()
        enc.setBytes(&count, length: 4, index: 4)
        enc.setBytes(&heads, length: 4, index: 5)
        enc.setBytes(&scale, length: 4, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: (tokens + 31) / 32, height: config.heads, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.endEncoding()
    }
}
