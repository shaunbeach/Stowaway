import CoreGraphics
import Foundation
import Metal

/// MiniCPM-V 4.7's vision tower, as llama.cpp packs it into an mmproj
/// (`clip.projector_type = minicpmv4_7`): a SigLIP ViT over 14x14 patches with
/// a learned 70x70 position table, a *window merger* inserted after one block
/// (attention inside each 2x2 patch window, then a 4 -> 1 MLP with a mean
/// shortcut), the remaining blocks on the merged grid, a LayerNorm, and a final
/// 2x2 merger (LayerNorm over the four rows, gelu-erf MLP) into the language
/// model's width. One language-model token covers 4x4 patches: the 16x mode.
///
/// The reference is llama.cpp's `clip_graph_minicpmv4_6` (shared by 4.6 and
/// 4.7) and transformers' `MiniCPMV4_7ForConditionalGeneration`.
public struct MiniCPMVisionConfig: Sendable, Equatable {
    public let hiddenSize: Int
    public let intermediateSize: Int
    public let heads: Int
    public let depth: Int
    public let patchSize: Int
    /// The block after which the window merger runs (`wa_layer_indexes[0]`).
    public let mergerAfterBlock: Int
    /// Sides of the overview image are near `imageSize`^2 in area.
    public let imageSize: Int
    public let projectionDim: Int
    public let positionGridSide: Int
    /// Width of the window merger's MLP.
    public let windowMergerIntermediate: Int
    public let layerNormEpsilon: Float
    public let imageMean: SIMD3<Float>
    public let imageStd: SIMD3<Float>

    public var headDim: Int { hiddenSize / heads }
    public var patchPixels: Int { 3 * patchSize * patchSize }
    /// Image sides are multiples of this: one token is 4x4 patches.
    public var sideFactor: Int { patchSize * 4 }
}

/// A loaded MiniCPM-V 4.7 mmproj. Large matrices stay in the mapped file,
/// the small float tensors are copied out, as `VisionProjector` does.
///
/// unchecked-invariant: every field is set in `init` and never written again;
/// the mapped buffer is read-only for its lifetime.
public final class MiniCPMVisionProjector: @unchecked Sendable {
    public typealias Matrix = VisionProjector.Matrix

    public struct Block {
        public let norm1Weight: Int, norm1Bias: Int
        public let norm2Weight: Int, norm2Bias: Int
        public let q: Matrix, qBias: Int
        public let k: Matrix, kBias: Int
        public let v: Matrix, vBias: Int
        public let out: Matrix, outBias: Int
        public let up: Matrix, upBias: Int
        public let down: Matrix, downBias: Int
    }

    public let config: MiniCPMVisionConfig
    public let mapped: MTLBuffer
    public let floats: MTLBuffer
    public let patchWeight: Matrix, patchBias: Int
    public let positionTable: [Float]
    public let blocks: [Block]
    /// The window merger: its attention (in `Block` form; `up`/`down` are the
    /// 4 -> 1 MLP) and the LayerNorm over four concatenated rows.
    public let windowMerger: Block
    public let windowMergerNormWeight: Int, windowMergerNormBias: Int
    public let postNormWeight: Int, postNormBias: Int
    public let mergerNormWeight: Int, mergerNormBias: Int
    public let mergerUp: Matrix, mergerUpBias: Int
    public let mergerDown: Matrix, mergerDownBias: Int

    /// Whether `url` is a MiniCPM-V 4.7 mmproj, from its metadata alone.
    public static func isMiniCPMV(_ url: URL) -> Bool {
        (try? GGUFFile(url: url))?.metadata["clip.projector_type"]?.string == "minicpmv4_7"
    }

    /// lint:allow-long one straight pass over the tensor directory, as in
    /// `VisionProjector.init`: each tensor is looked up, shape-checked and
    /// placed against the one table of names the tower is defined by.
    public init(url: URL, device: MTLDevice) throws {
        let file = try GGUFFile(url: url)
        let config = try Self.readConfig(file)
        self.config = config
        let mapped = try VisionProjector.map(url: url, fileSize: file.fileSize, device: device)
        self.mapped = mapped

        func info(_ name: String) throws -> GGUFFile.TensorInfo {
            guard let t = file.tensors[name] else { throw VisionProjectorError.missingTensor(name) }
            guard t.type != nil else {
                throw VisionProjectorError.unsupported(
                    "tensor \(name) has ggml type \(t.rawType); only F32, F16 and BF16 mmproj files load")
            }
            return t
        }
        func matrix(_ name: String, rows: Int, columns: Int) throws -> Matrix {
            let t = try info(name)
            guard t.dimensions == [columns, rows] else {
                throw VisionProjectorError.badShape("\(name) is \(t.dimensions), expected [\(columns), \(rows)]")
            }
            guard columns % 4 == 0 else {
                throw VisionProjectorError.badShape("\(name) has \(columns) columns, not a multiple of 4")
            }
            return Matrix(offset: file.dataOffset + t.offset, rows: rows, columns: columns, type: t.type!)
        }
        var small: [Float] = []
        func vector(_ name: String, count: Int) throws -> Int {
            let t = try info(name)
            guard t.elementCount == count else {
                throw VisionProjectorError.badShape("\(name) has \(t.elementCount) values, expected \(count)")
            }
            let offset = small.count
            small += VisionProjector.floats(of: t, in: file, mapped: mapped)
            return offset
        }

        let hidden = config.hiddenSize
        let wide = 4 * hidden
        // [hidden, 3, p, p]: each output row is one patch, channel-major --
        // the order `patchify` writes.
        let patch = try info("v.patch_embd.weight")
        guard patch.dimensions == [config.patchSize, config.patchSize, 3, hidden] else {
            throw VisionProjectorError.badShape("patch embedding is \(patch.dimensions)")
        }
        patchWeight = Matrix(offset: file.dataOffset + patch.offset, rows: hidden,
                             columns: config.patchPixels, type: patch.type!)
        patchBias = try vector("v.patch_embd.bias", count: hidden)
        let positions = try info("v.position_embd.weight")
        let side = config.positionGridSide
        guard positions.dimensions == [hidden, side * side] else {
            throw VisionProjectorError.badShape("position table is \(positions.dimensions)")
        }
        positionTable = VisionProjector.floats(of: positions, in: file, mapped: mapped)

        func block(_ p: String, ln1: String, ln2: String, up: String, down: String,
                   upWidth: Int, inWidth: Int) throws -> Block {
            Block(norm1Weight: try vector(p + ln1 + ".weight", count: hidden),
                  norm1Bias: try vector(p + ln1 + ".bias", count: hidden),
                  norm2Weight: try vector(p + ln2 + ".weight", count: inWidth),
                  norm2Bias: try vector(p + ln2 + ".bias", count: inWidth),
                  q: try matrix(p + "attn_q.weight", rows: hidden, columns: hidden),
                  qBias: try vector(p + "attn_q.bias", count: hidden),
                  k: try matrix(p + "attn_k.weight", rows: hidden, columns: hidden),
                  kBias: try vector(p + "attn_k.bias", count: hidden),
                  v: try matrix(p + "attn_v.weight", rows: hidden, columns: hidden),
                  vBias: try vector(p + "attn_v.bias", count: hidden),
                  out: try matrix(p + "attn_out.weight", rows: hidden, columns: hidden),
                  outBias: try vector(p + "attn_out.bias", count: hidden),
                  up: try matrix(p + up + ".weight", rows: upWidth, columns: inWidth),
                  upBias: try vector(p + up + ".bias", count: upWidth),
                  down: try matrix(p + down + ".weight", rows: hidden, columns: upWidth),
                  downBias: try vector(p + down + ".bias", count: hidden))
        }
        blocks = try (0..<config.depth).map {
            try block("v.blk.\($0).", ln1: "ln1", ln2: "ln2", up: "ffn_up", down: "ffn_down",
                      upWidth: config.intermediateSize, inWidth: hidden)
        }
        windowMerger = try block("v.vit_merger.", ln1: "ln1", ln2: "ds_ln", up: "ds_ffn_up",
                                 down: "ds_ffn_down", upWidth: config.windowMergerIntermediate,
                                 inWidth: wide)
        windowMergerNormWeight = windowMerger.norm2Weight
        windowMergerNormBias = windowMerger.norm2Bias
        postNormWeight = try vector("v.post_ln.weight", count: hidden)
        postNormBias = try vector("v.post_ln.bias", count: hidden)
        mergerNormWeight = try vector("mm.input_norm.weight", count: wide)
        mergerNormBias = try vector("mm.input_norm.bias", count: wide)
        mergerUp = try matrix("mm.up.weight", rows: wide, columns: wide)
        mergerUpBias = try vector("mm.up.bias", count: wide)
        mergerDown = try matrix("mm.down.weight", rows: config.projectionDim, columns: wide)
        mergerDownBias = try vector("mm.down.bias", count: config.projectionDim)

        guard let buffer = small.withUnsafeBytes({
            device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)
        }) else {
            throw VisionProjectorError.metal("cannot allocate the vision float tensors")
        }
        buffer.label = "vision.floats"
        floats = buffer
    }

    static func readConfig(_ file: GGUFFile) throws -> MiniCPMVisionConfig {
        let m = file.metadata
        func int(_ key: String) throws -> Int {
            guard let v = m[key]?.int else { throw VisionProjectorError.unsupported("missing \(key)") }
            return v
        }
        guard m["clip.projector_type"]?.string == "minicpmv4_7" else {
            throw VisionProjectorError.unsupported("not a MiniCPM-V 4.7 mmproj")
        }
        guard (m["clip.vision.projector.scale_factor"]?.int ?? 4) == 4 else {
            throw VisionProjectorError.unsupported(
                "only the 16x mmproj (scale factor 4) is supported; this is the 4x one")
        }
        let hidden = try int("clip.vision.embedding_length")
        let heads = try int("clip.vision.attention.head_count")
        guard heads > 0, hidden % heads == 0, [64, 72, 80].contains(hidden / heads) else {
            throw VisionProjectorError.unsupported("hidden size \(hidden) over \(heads) heads")
        }
        guard let insert = m["clip.vision.wa_layer_indexes"]?.array?.first?.int else {
            throw VisionProjectorError.unsupported("missing clip.vision.wa_layer_indexes")
        }
        let depth = try int("clip.vision.block_count")
        guard (0..<depth).contains(insert) else {
            throw VisionProjectorError.unsupported("window merger after block \(insert) of \(depth)")
        }
        guard let positions = file.tensors["v.position_embd.weight"], positions.dimensions.count == 2,
              let dsUp = file.tensors["v.vit_merger.ds_ffn_up.weight"], dsUp.dimensions.count == 2 else {
            throw VisionProjectorError.missingTensor("v.position_embd.weight / v.vit_merger.ds_ffn_up.weight")
        }
        let side = Int(Double(positions.dimensions[1]).squareRoot().rounded())
        guard side * side == positions.dimensions[1] else {
            throw VisionProjectorError.unsupported("\(positions.dimensions[1]) position embeddings is not a square grid")
        }
        func triple(_ key: String) -> SIMD3<Float> {
            guard let values = m[key]?.array?.compactMap({ $0.double }), values.count == 3 else {
                return SIMD3(repeating: 0.5)
            }
            return SIMD3(Float(values[0]), Float(values[1]), Float(values[2]))
        }
        return MiniCPMVisionConfig(
            hiddenSize: hidden,
            intermediateSize: try int("clip.vision.feed_forward_length"),
            heads: heads,
            depth: depth,
            patchSize: try int("clip.vision.patch_size"),
            mergerAfterBlock: insert,
            imageSize: try int("clip.vision.image_size"),
            projectionDim: try int("clip.vision.projection_dim"),
            positionGridSide: side,
            windowMergerIntermediate: dsUp.dimensions[1],
            layerNormEpsilon: Float(m["clip.vision.attention.layer_norm_epsilon"]?.double ?? 1e-6),
            imageMean: triple("clip.vision.image_mean"),
            imageStd: triple("clip.vision.image_std"))
    }
}

/// Size and patchify an image for the MiniCPM-V tower. Only the overview is
/// made: the whole image resized to about `imageSize`^2 pixels with its
/// aspect ratio kept. MiniCPM's processor also cuts large images into up to
/// nine detail slices; those are not supported here, so a large image is read
/// at overview resolution.
public enum MiniCPMImagePreprocessor {
    /// llama.cpp's `get_best_resize(size, imageSize, 56, upscale)`: scale to
    /// about `imageSize`^2 pixels, each side rounded (half to even, Python's
    /// `round`) to a multiple of the 56-pixel token side.
    public static func targetSize(width: Int, height: Int,
                                  config: MiniCPMVisionConfig) throws -> (width: Int, height: Int) {
        guard width > 0, height > 0 else {
            throw VisionImagePreprocessor.PreprocessError.tooSmall(width: width, height: height)
        }
        let ratio = Double(max(height, width)) / Double(min(height, width))
        guard ratio <= 200 else { throw VisionImagePreprocessor.PreprocessError.aspectRatio(ratio) }
        let r = Float(width) / Float(height)
        let h = Int(Float(config.imageSize) / r.squareRoot())
        let w = Int(Float(h) * r)
        let factor = config.sideFactor
        func align(_ length: Int) -> Int {
            max(Int((Double(length) / Double(factor)).rounded(.toNearestOrEven)) * factor, factor)
        }
        return (align(w), align(h))
    }

    public static func preprocess(data: Data, config: MiniCPMVisionConfig) throws -> PreprocessedImage {
        let decoded = try VisionImagePreprocessor.decode(data)
        let size = try targetSize(width: decoded.width, height: decoded.height, config: config)
        let rgba = try VisionImagePreprocessor.draw(decoded.image, width: size.width, height: size.height)
        return patchify(rgba: rgba, width: size.width, height: size.height, config: config)
    }

    /// Normalized patches in *nested* merge order: 4x4 blocks row-major, each
    /// as its four 2x2 blocks row-major, each as its four patches row-major.
    /// So every run of four rows is one window of the window merger, every run
    /// of four merged rows one 2x2 block of the final merger, and the output
    /// comes out row-major over the token grid.
    public static func patchify(rgba: [UInt8], width: Int, height: Int,
                                config: MiniCPMVisionConfig) -> PreprocessedImage {
        let p = config.patchSize
        let gridH = height / p
        let gridW = width / p
        let pixels = config.patchPixels
        var patches = [Float16](repeating: 0, count: gridH * gridW * pixels)
        var coordinates: [SIMD2<Int32>] = []
        coordinates.reserveCapacity(gridH * gridW)
        let scale = SIMD3<Float>(repeating: 1 / 255) / config.imageStd
        let shift = config.imageMean / config.imageStd
        for outer in 0..<((gridH / 4) * (gridW / 4)) {
            for mid in 0..<4 {
                for inner in 0..<4 {
                    let row = (outer / (gridW / 4)) * 4 + (mid / 2) * 2 + inner / 2
                    let col = (outer % (gridW / 4)) * 4 + (mid % 2) * 2 + inner % 2
                    let base = coordinates.count * pixels
                    coordinates.append(SIMD2(Int32(row), Int32(col)))
                    for y in 0..<p {
                        let pixelRow = (row * p + y) * width
                        for x in 0..<p {
                            let px = (pixelRow + col * p + x) * 4
                            let v = SIMD3<Float>(Float(rgba[px]), Float(rgba[px + 1]), Float(rgba[px + 2]))
                                * scale - shift
                            let offset = y * p + x
                            patches[base + offset] = Float16(v.x)
                            patches[base + p * p + offset] = Float16(v.y)
                            patches[base + 2 * p * p + offset] = Float16(v.z)
                        }
                    }
                }
            }
        }
        return PreprocessedImage(gridHeight: gridH, gridWidth: gridW,
                                 patches: patches, coordinates: coordinates)
    }
}

/// Runs a `MiniCPMVisionProjector` on the GPU with the Qwen tower's kernels
/// (LayerNorm, GEMM, attention) plus three of its own (the window attention,
/// the four-row mean, a LayerNorm over half rows).
///
/// unchecked-invariant: the pipelines and the projector are immutable after
/// `init`; `encode` allocates its own scratch and waits for its command
/// buffer, so concurrent calls share nothing mutable.
public final class MiniCPMVisionEncoder: @unchecked Sendable {
    public let projector: MiniCPMVisionProjector
    private let context: MetalContext
    private let pipelines: [String: MTLComputePipelineState]

    public var config: MiniCPMVisionConfig { projector.config }

    public init(projector: MiniCPMVisionProjector, context: MetalContext) throws {
        self.projector = projector
        self.context = context
        let library = try MetalContext.moduleLibrary(device: context.device, module: "vision")
        var pipelines: [String: MTLComputePipelineState] = [:]
        var names = ["vision_layernorm", "vision_layernorm_h", "vision_qkv_rope", "vision_mean4",
                     "vision_window4_attention", "vision_attention_\(projector.config.headDim)"]
        for weight in ["bf16", "f16", "f32"] {
            for output in ["f32", "f16"] { names.append("vision_gemm_w\(weight)_o\(output)") }
        }
        for name in names {
            guard let function = library.makeFunction(name: name) else {
                throw MetalError.missingFunction(name)
            }
            pipelines[name] = try context.device.makeComputePipelineState(function: function)
        }
        self.pipelines = pipelines
    }

    /// Encode one image. Returns half `[tokens, projectionDim]`, tokens
    /// row-major over the (gridHeight / 4) x (gridWidth / 4) token grid.
    /// lint:allow-long the tower is one ordered sequence of dispatches over
    /// shared scratch -- embed, blocks, window merger, blocks, merger -- and
    /// each buffer is only meaningful to the dispatches around it.
    public func encode(_ image: PreprocessedImage) throws -> MTLBuffer {
        let c = config
        let n = image.patchCount
        let hidden = c.hiddenSize
        guard n > 0, image.gridHeight % 4 == 0, image.gridWidth % 4 == 0,
              image.patches.count == n * c.patchPixels else {
            throw VisionProjectorError.badShape("a \(image.gridHeight)x\(image.gridWidth) grid with \(image.patches.count) pixels")
        }
        let n2 = n / 4
        let tokens = n / 16
        let wide = 4 * hidden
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
        let residual = try buffer(n * hidden * f32, "residual")
        writePositions(image, into: residual.contents().assumingMemoryBound(to: Float.self))
        // Zero rotary coordinates: `vision_qkv_rope` then only splits the
        // fused q|k|v rows into per-head half tensors (cos 0 = 1, sin 0 = 0).
        let noRope = try buffer(n * MemoryLayout<SIMD2<Float>>.stride, "rope")
        let normed = try buffer(n * hidden * f16, "normed")
        let qkv = try buffer(n * 3 * hidden * f32, "qkv")
        let q = try buffer(n * hidden * f16, "q")
        let k = try buffer(n * hidden * f16, "k")
        let v = try buffer(n * hidden * f16, "v")
        let attended = try buffer(n * hidden * f16, "attended")
        let mlp = try buffer(max(n * c.intermediateSize, n2 * c.windowMergerIntermediate) * f16, "mlp")
        let merged = try buffer(n2 * hidden * f32, "merged")
        // The window merger's input: n2 rows of four patches each.
        let wideNormed = try buffer(n2 * wide * f16, "wideNormed")
        let output = try buffer(tokens * c.projectionDim * f16, "output")

        guard let cb = context.queue.makeCommandBuffer() else {
            throw VisionProjectorError.metal("cannot create a command buffer")
        }
        cb.label = "vision.minicpm.encode"
        let mapped = projector.mapped
        func gemm(_ a: MTLBuffer, rows: Int, _ w: VisionProjector.Matrix, bias: Int, out: MTLBuffer,
                  half: Bool, activation: UInt32 = 0, accumulate: Bool = false,
                  outColumn: Int = 0, ldc: Int? = nil, weights: MTLBuffer? = nil) throws {
            try encodeGEMM(cb, a: a, m: rows, k: w.columns, weight: (weights ?? mapped, w.offset, w.type),
                           n: w.rows, bias: bias, out: out, outOffset: outColumn * (half ? f16 : f32),
                           ldc: ldc ?? w.rows, outHalf: half, activation: activation, accumulate: accumulate)
        }
        func attention(_ b: MiniCPMVisionProjector.Block, x: MTLBuffer, rows: Int, windowed: Bool) throws {
            try layerNorm(cb, x: x, half: false, weight: b.norm1Weight, bias: b.norm1Bias,
                          out: normed, rows: rows, columns: hidden)
            for (index, (w, bias)) in [(b.q, b.qBias), (b.k, b.kBias), (b.v, b.vBias)].enumerated() {
                try gemm(normed, rows: rows, w, bias: bias, out: qkv, half: false,
                         outColumn: index * hidden, ldc: 3 * hidden)
            }
            try split(cb, qkv: qkv, rope: noRope, q: q, k: k, v: v, tokens: rows)
            if windowed {
                try windowAttention(cb, q: q, k: k, v: v, out: attended, tokens: rows)
            } else {
                try fullAttention(cb, q: q, k: k, v: v, out: attended, tokens: rows)
            }
            try gemm(attended, rows: rows, b.out, bias: b.outBias, out: x, half: false, accumulate: true)
        }
        func block(_ b: MiniCPMVisionProjector.Block, x: MTLBuffer, rows: Int) throws {
            try attention(b, x: x, rows: rows, windowed: false)
            try layerNorm(cb, x: x, half: false, weight: b.norm2Weight, bias: b.norm2Bias,
                          out: normed, rows: rows, columns: hidden)
            try gemm(normed, rows: rows, b.up, bias: b.upBias, out: mlp, half: true, activation: 1)
            try gemm(mlp, rows: rows, b.down, bias: b.downBias, out: x, half: false, accumulate: true)
        }

        try gemm(patches, rows: n, projector.patchWeight, bias: projector.patchBias, out: residual,
                 half: false, accumulate: true)
        for i in 0...c.mergerAfterBlock {
            try block(projector.blocks[i], x: residual, rows: n)
        }
        // Window merger: attention inside each 2x2 window, then each window's
        // four rows -- read as one row four times as wide -- through the MLP,
        // added to their mean.
        let wm = projector.windowMerger
        try attention(wm, x: residual, rows: n, windowed: true)
        try mean4(cb, x: residual, out: merged, rows: n2, columns: hidden)
        try layerNorm(cb, x: residual, half: false, weight: wm.norm2Weight, bias: wm.norm2Bias,
                      out: wideNormed, rows: n2, columns: wide)
        try gemm(wideNormed, rows: n2, wm.up, bias: wm.upBias, out: mlp, half: true, activation: 1)
        try gemm(mlp, rows: n2, wm.down, bias: wm.downBias, out: merged, half: false, accumulate: true)
        for i in (c.mergerAfterBlock + 1)..<c.depth {
            try block(projector.blocks[i], x: merged, rows: n2)
        }
        // Final merger: post-norm, then each 2x2 block as one wide row.
        try layerNorm(cb, x: merged, half: false, weight: projector.postNormWeight,
                      bias: projector.postNormBias, out: normed, rows: n2, columns: hidden)
        try layerNorm(cb, x: normed, half: true, weight: projector.mergerNormWeight,
                      bias: projector.mergerNormBias, out: wideNormed, rows: tokens, columns: wide)
        try gemm(wideNormed, rows: tokens, projector.mergerUp, bias: projector.mergerUpBias, out: mlp,
                 half: true, activation: 2)
        try gemm(mlp, rows: tokens, projector.mergerDown, bias: projector.mergerDownBias, out: output,
                 half: true)
        cb.commit()
        cb.waitUntilCompleted()
        if let error = cb.error {
            throw VisionProjectorError.metal("the encoder's command buffer failed: \(error)")
        }
        return output
    }

    /// The residual starts as each patch's learned position: SigLIP's bucket
    /// lookup, `floor(side * row / gridHeight) * side + floor(side * col / gridWidth)`.
    func writePositions(_ image: PreprocessedImage, into out: UnsafeMutablePointer<Float>) {
        let hidden = config.hiddenSize
        let side = config.positionGridSide
        projector.positionTable.withUnsafeBufferPointer { table in
            for (i, coordinate) in image.coordinates.enumerated() {
                let r = Int((Double(side) * Double(coordinate.x) / Double(image.gridHeight)).rounded(.down))
                let col = Int((Double(side) * Double(coordinate.y) / Double(image.gridWidth)).rounded(.down))
                let src = (r * side + col) * hidden
                (out + i * hidden).update(from: table.baseAddress! + src, count: hidden)
            }
        }
    }

    // MARK: - Dispatch

    private func pipeline(_ name: String) throws -> MTLComputePipelineState {
        guard let pso = pipelines[name] else { throw MetalError.missingFunction(name) }
        return pso
    }

    private func encoder(_ cb: MTLCommandBuffer, _ name: String) throws -> MTLComputeCommandEncoder {
        guard let enc = cb.makeComputeCommandEncoder() else { throw MetalError.commandEncoderFailed }
        enc.setComputePipelineState(try pipeline(name))
        return enc
    }

    private func layerNorm(_ cb: MTLCommandBuffer, x: MTLBuffer, half: Bool, weight: Int, bias: Int,
                           out: MTLBuffer, rows: Int, columns: Int) throws {
        let enc = try encoder(cb, half ? "vision_layernorm_h" : "vision_layernorm")
        let f32 = MemoryLayout<Float>.stride
        enc.setBuffer(x, offset: 0, index: 0)
        enc.setBuffer(projector.floats, offset: weight * f32, index: 1)
        enc.setBuffer(projector.floats, offset: bias * f32, index: 2)
        enc.setBuffer(out, offset: 0, index: 3)
        var cols = UInt32(columns)
        var eps = config.layerNormEpsilon
        enc.setBytes(&cols, length: 4, index: 4)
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
                            n: Int, bias: Int, out: MTLBuffer, outOffset: Int, ldc: Int,
                            outHalf: Bool, activation: UInt32, accumulate: Bool) throws {
        let weightName = switch weight.type {
        case .bf16: "bf16"
        case .f16: "f16"
        case .f32: "f32"
        }
        let enc = try encoder(cb, "vision_gemm_w\(weightName)_o\(outHalf ? "f16" : "f32")")
        enc.setBuffer(a, offset: 0, index: 0)
        enc.setBuffer(weight.buffer, offset: weight.offset, index: 1)
        enc.setBuffer(projector.floats, offset: bias * MemoryLayout<Float>.stride, index: 2)
        enc.setBuffer(out, offset: outOffset, index: 3)
        var params = GemmParams(m: UInt32(m), n: UInt32(n), k: UInt32(k), lda: UInt32(k),
                                ldc: UInt32(ldc), activation: activation,
                                accumulate: accumulate ? 1 : 0)
        enc.setBytes(&params, length: MemoryLayout<GemmParams>.stride, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: (n + 63) / 64, height: (m + 31) / 32, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.endEncoding()
    }

    private func split(_ cb: MTLCommandBuffer, qkv: MTLBuffer, rope: MTLBuffer,
                       q: MTLBuffer, k: MTLBuffer, v: MTLBuffer, tokens: Int) throws {
        let enc = try encoder(cb, "vision_qkv_rope")
        enc.setBuffer(qkv, offset: 0, index: 0)
        enc.setBuffer(rope, offset: 0, index: 1)
        enc.setBuffer(q, offset: 0, index: 2)
        enc.setBuffer(k, offset: 0, index: 3)
        enc.setBuffer(v, offset: 0, index: 4)
        var count = UInt32(tokens)
        var heads = UInt32(config.heads)
        var headDim = UInt32(config.headDim)
        var theta: Float = 10_000
        enc.setBytes(&count, length: 4, index: 5)
        enc.setBytes(&heads, length: 4, index: 6)
        enc.setBytes(&headDim, length: 4, index: 7)
        enc.setBytes(&theta, length: 4, index: 8)
        let pairs = config.headDim / 2
        enc.dispatchThreads(MTLSize(width: pairs, height: config.heads, depth: tokens),
                            threadsPerThreadgroup: MTLSize(width: pairs, height: 1, depth: 1))
        enc.endEncoding()
    }

    private func fullAttention(_ cb: MTLCommandBuffer, q: MTLBuffer, k: MTLBuffer,
                               v: MTLBuffer, out: MTLBuffer, tokens: Int) throws {
        let enc = try encoder(cb, "vision_attention_\(config.headDim)")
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

    private func windowAttention(_ cb: MTLCommandBuffer, q: MTLBuffer, k: MTLBuffer,
                                 v: MTLBuffer, out: MTLBuffer, tokens: Int) throws {
        let enc = try encoder(cb, "vision_window4_attention")
        enc.setBuffer(q, offset: 0, index: 0)
        enc.setBuffer(k, offset: 0, index: 1)
        enc.setBuffer(v, offset: 0, index: 2)
        enc.setBuffer(out, offset: 0, index: 3)
        var count = UInt32(tokens)
        var heads = UInt32(config.heads)
        var headDim = UInt32(config.headDim)
        var scale = 1 / Float(config.headDim).squareRoot()
        enc.setBytes(&count, length: 4, index: 4)
        enc.setBytes(&heads, length: 4, index: 5)
        enc.setBytes(&headDim, length: 4, index: 6)
        enc.setBytes(&scale, length: 4, index: 7)
        enc.dispatchThreads(MTLSize(width: tokens, height: config.heads, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        enc.endEncoding()
    }

    private func mean4(_ cb: MTLCommandBuffer, x: MTLBuffer, out: MTLBuffer,
                       rows: Int, columns: Int) throws {
        let enc = try encoder(cb, "vision_mean4")
        enc.setBuffer(x, offset: 0, index: 0)
        enc.setBuffer(out, offset: 0, index: 1)
        var r = UInt32(rows)
        var cols = UInt32(columns)
        enc.setBytes(&r, length: 4, index: 2)
        enc.setBytes(&cols, length: 4, index: 3)
        enc.dispatchThreads(MTLSize(width: rows * columns, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.endEncoding()
    }
}
