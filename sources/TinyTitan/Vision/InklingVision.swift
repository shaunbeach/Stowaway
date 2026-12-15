import CoreGraphics
import Foundation
import Metal

/// Inkling 2's vision tower, as llama.cpp packs it into an mmproj
/// (`clip.vision.projector_type = inkling2v`): 20x20 patches plus a learned 32x32
/// position table resampled bilinearly (half-pixel centers), one class token
/// per image, a LayerNorm, `depth` pre-norm blocks with LayerScale, an axial
/// rotary over interleaved channel pairs and gelu-erf MLPs, and a projector
/// that reads each 2x2 patch block as one row. There is no final norm. One
/// language-model token covers 40x40 pixels.
///
/// The reference is transformers' `Inkling2VisionModel`; vLLM, omlx and
/// llama.cpp agree with it. The rows replace *normalized* token embeddings
/// (after `embed_norm`) and are not normalized themselves.
public struct InklingVisionConfig: Sendable, Equatable {
    public let hiddenSize: Int
    public let intermediateSize: Int
    public let heads: Int
    public let depth: Int
    public let patchSize: Int
    public let mergeSize: Int
    public let projectionHidden: Int
    public let projectionDim: Int
    public let positionGridSide: Int
    public let ropeTheta: Float
    public let layerNormEpsilon: Float
    public let imageMean: SIMD3<Float>
    public let imageStd: SIMD3<Float>

    public var headDim: Int { hiddenSize / heads }
    public var patchPixels: Int { 3 * patchSize * patchSize }
    public var mergeUnit: Int { mergeSize * mergeSize }
    /// Side in pixels of one language-model token.
    public var sideFactor: Int { patchSize * mergeSize }
}

/// A loaded Inkling 2 mmproj. Large matrices stay in the mapped file, the
/// small float tensors are copied out, as `VisionProjector` does.
///
/// unchecked-invariant: every field is set in `init` and never written again;
/// the mapped buffer is read-only for its lifetime.
public final class InklingVisionProjector: @unchecked Sendable {
    public typealias Matrix = VisionProjector.Matrix
    public static let projectorType = "inkling2v"

    public struct Block {
        public let norm1Weight: Int, norm1Bias: Int
        public let norm2Weight: Int, norm2Bias: Int
        public let q: Matrix, qBias: Int
        public let k: Matrix, kBias: Int
        public let v: Matrix, vBias: Int
        public let out: Matrix, outBias: Int
        public let up: Matrix, upBias: Int
        public let down: Matrix, downBias: Int
        public let scale1: Int, scale2: Int
    }

    public let config: InklingVisionConfig
    public let mapped: MTLBuffer
    public let floats: MTLBuffer
    public let patchWeight: Matrix
    public let positionTable: [Float]
    /// Class embedding plus its position embedding.
    public let classRow: [Float]
    public let preNormWeight: Int, preNormBias: Int
    public let blocks: [Block]
    public let projIn: Matrix, projOut: Matrix
    /// Offset in `floats` of a run of zeros: the bias of a bias-free matrix.
    public let zeroBias: Int

    /// Whether `url` is an Inkling 2 mmproj, from its metadata alone.
    public static func isInkling(_ url: URL) -> Bool {
        (try? GGUFFile(url: url)).map(isInkling) ?? false
    }

    /// llama.cpp writes the type per modality (`clip.vision.projector_type`)
    /// or for the whole file.
    static func isInkling(_ file: GGUFFile) -> Bool {
        let type = file.metadata["clip.vision.projector_type"] ?? file.metadata["clip.projector_type"]
        return type?.string == projectorType
    }

    public init(url: URL, device: MTLDevice) throws {
        let file = try GGUFFile(url: url)
        let config = try Self.readConfig(file)
        self.config = config
        let mapped = try VisionProjector.map(url: url, fileSize: file.fileSize, device: device)
        self.mapped = mapped
        var reader = TensorReader(file: file, mapped: mapped)

        let hidden = config.hiddenSize
        // [hidden, 3, p, p]: each output row is one patch, channel-major --
        // the order `patchify` writes.
        patchWeight = try reader.matrix("v.patch_embd.weight",
                                        dimensions: [config.patchSize, config.patchSize, 3, hidden],
                                        rows: hidden, columns: config.patchPixels)
        let side = config.positionGridSide
        positionTable = try reader.values("v.position_embd.weight", count: side * side * hidden)
        let cls = try reader.values("v.class_embd", count: hidden)
        let clsPosition = try reader.values("v.class_position_embd.weight", count: hidden)
        classRow = zip(cls, clsPosition).map { $0 + $1 }
        preNormWeight = try reader.vector("v.pre_ln.weight", count: hidden)
        preNormBias = try reader.vector("v.pre_ln.bias", count: hidden)
        var blocks: [Block] = []
        for i in 0..<config.depth {
            let p = "v.blk.\(i)."
            func square(_ name: String) throws -> Matrix {
                try reader.matrix(p + name + ".weight", rows: hidden, columns: hidden)
            }
            blocks.append(Block(
                norm1Weight: try reader.vector(p + "ln1.weight", count: hidden),
                norm1Bias: try reader.vector(p + "ln1.bias", count: hidden),
                norm2Weight: try reader.vector(p + "ln2.weight", count: hidden),
                norm2Bias: try reader.vector(p + "ln2.bias", count: hidden),
                q: try square("attn_q"), qBias: try reader.vector(p + "attn_q.bias", count: hidden),
                k: try square("attn_k"), kBias: try reader.vector(p + "attn_k.bias", count: hidden),
                v: try square("attn_v"), vBias: try reader.vector(p + "attn_v.bias", count: hidden),
                out: try square("attn_out"), outBias: try reader.vector(p + "attn_out.bias", count: hidden),
                up: try reader.matrix(p + "ffn_up.weight", rows: config.intermediateSize, columns: hidden),
                upBias: try reader.vector(p + "ffn_up.bias", count: config.intermediateSize),
                down: try reader.matrix(p + "ffn_down.weight", rows: hidden, columns: config.intermediateSize),
                downBias: try reader.vector(p + "ffn_down.bias", count: hidden),
                scale1: try reader.vector(p + "ls1.weight", count: hidden),
                scale2: try reader.vector(p + "ls2.weight", count: hidden)))
        }
        self.blocks = blocks
        projIn = try reader.matrix("mm.1.weight", rows: config.projectionHidden,
                                   columns: hidden * config.mergeUnit)
        projOut = try reader.matrix("mm.2.weight", rows: config.projectionDim,
                                    columns: config.projectionHidden)
        zeroBias = reader.zeros(max(hidden, config.projectionHidden, config.projectionDim))

        guard let buffer = reader.small.withUnsafeBytes({
            device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)
        }) else {
            throw VisionProjectorError.metal("cannot allocate the vision float tensors")
        }
        buffer.label = "vision.floats"
        floats = buffer
    }

    /// Looks tensors up by name, checks their shape, and collects the small
    /// ones into one float array.
    private struct TensorReader {
        let file: GGUFFile
        let mapped: MTLBuffer
        var small: [Float] = []

        init(file: GGUFFile, mapped: MTLBuffer) {
            self.file = file
            self.mapped = mapped
        }

        func info(_ name: String) throws -> GGUFFile.TensorInfo {
            guard let t = file.tensors[name] else { throw VisionProjectorError.missingTensor(name) }
            guard t.type != nil else {
                throw VisionProjectorError.unsupported(
                    "tensor \(name) has ggml type \(t.rawType); only F32, F16 and BF16 mmproj files load")
            }
            return t
        }

        func matrix(_ name: String, dimensions: [Int]? = nil, rows: Int, columns: Int) throws -> Matrix {
            let t = try info(name)
            let expected = dimensions ?? [columns, rows]
            guard t.dimensions == expected, columns % 4 == 0 else {
                throw VisionProjectorError.badShape("\(name) is \(t.dimensions), expected \(expected)")
            }
            return Matrix(offset: file.dataOffset + t.offset, rows: rows, columns: columns, type: t.type!)
        }

        func values(_ name: String, count: Int) throws -> [Float] {
            let t = try info(name)
            guard t.elementCount == count else {
                throw VisionProjectorError.badShape("\(name) has \(t.elementCount) values, expected \(count)")
            }
            return VisionProjector.floats(of: t, in: file, mapped: mapped)
        }

        mutating func vector(_ name: String, count: Int) throws -> Int {
            let loaded = try values(name, count: count)
            defer { small += loaded }
            return small.count
        }

        mutating func zeros(_ count: Int) -> Int {
            defer { small += [Float](repeating: 0, count: count) }
            return small.count
        }
    }

    static func readConfig(_ file: GGUFFile) throws -> InklingVisionConfig {
        let m = file.metadata
        func int(_ key: String) throws -> Int {
            guard let v = m[key]?.int else { throw VisionProjectorError.unsupported("missing \(key)") }
            return v
        }
        guard isInkling(file) else {
            throw VisionProjectorError.unsupported("not an Inkling 2 mmproj")
        }
        let hidden = try int("clip.vision.embedding_length")
        let heads = try int("clip.vision.attention.head_count")
        guard heads > 0, hidden % heads == 0, [64, 72, 80].contains(hidden / heads) else {
            throw VisionProjectorError.unsupported("hidden size \(hidden) over \(heads) heads")
        }
        let merge = m["clip.vision.spatial_merge_size"]?.int ?? 2
        guard merge == 2 else { throw VisionProjectorError.unsupported("spatial merge \(merge)") }
        guard m["clip.vision.projector.use_bias"]?.bool != true,
              file.tensors["mm.1.bias"] == nil, file.tensors["mm.2.bias"] == nil else {
            throw VisionProjectorError.unsupported("an Inkling 2 projector with biases")
        }
        guard let positions = file.tensors["v.position_embd.weight"], positions.dimensions.count == 2,
              let projIn = file.tensors["mm.1.weight"], projIn.dimensions.count == 2 else {
            throw VisionProjectorError.missingTensor("v.position_embd.weight / mm.1.weight")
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
        return InklingVisionConfig(
            hiddenSize: hidden,
            intermediateSize: try int("clip.vision.feed_forward_length"),
            heads: heads,
            depth: try int("clip.vision.block_count"),
            patchSize: try int("clip.vision.patch_size"),
            mergeSize: merge,
            projectionHidden: projIn.dimensions[1],
            projectionDim: try int("clip.vision.projection_dim"),
            positionGridSide: side,
            ropeTheta: Float(m["clip.vision.rope.freq_base"]?.double ?? 10_000),
            layerNormEpsilon: Float(m["clip.vision.attention.layer_norm_epsilon"]?.double ?? 1e-5),
            imageMean: triple("clip.vision.image_mean"),
            imageStd: triple("clip.vision.image_std"))
    }
}

/// Size, pad and patchify an image for the Inkling 2 tower. The reference
/// never resizes: it pads right and bottom to 40-pixel blocks. Here an image
/// past `maxTokens` is scaled down to fit, and a smaller one is left alone.
public enum InklingImagePreprocessor {
    public struct Plan: Sendable, Equatable {
        /// The (possibly scaled) image, in pixels.
        public let width: Int
        public let height: Int
        /// Language-model tokens.
        public let rows: Int
        public let columns: Int
    }

    public static func plan(width: Int, height: Int, config: InklingVisionConfig,
                            maxTokens: Int) throws -> Plan {
        guard width > 0, height > 0 else {
            throw VisionImagePreprocessor.PreprocessError.tooSmall(width: width, height: height)
        }
        let ratio = Double(max(height, width)) / Double(min(height, width))
        guard ratio <= 200 else { throw VisionImagePreprocessor.PreprocessError.aspectRatio(ratio) }
        let side = config.sideFactor
        func blocks(_ length: Int) -> Int { (length + side - 1) / side }
        var w = width
        var h = height
        if blocks(w) * blocks(h) > maxTokens {
            // The largest scale whose padded grid still fits: the blocks an
            // axis takes only grow with the scale.
            var lo = 0.0
            var hi = 1.0
            for _ in 0..<40 {
                let mid = (lo + hi) / 2
                let tw = max(1, Int(Double(width) * mid))
                let th = max(1, Int(Double(height) * mid))
                if blocks(tw) * blocks(th) <= maxTokens { lo = mid } else { hi = mid }
            }
            w = max(1, Int(Double(width) * lo))
            h = max(1, Int(Double(height) * lo))
        }
        return Plan(width: w, height: h, rows: blocks(h), columns: blocks(w))
    }

    public static func preprocess(data: Data, config: InklingVisionConfig,
                                  maxTokens: Int) throws -> PreprocessedImage {
        let decoded = try VisionImagePreprocessor.decode(data)
        let plan = try plan(width: decoded.width, height: decoded.height, config: config, maxTokens: maxTokens)
        return patchify(rgba: try draw(decoded.image, plan: plan), plan: plan, config: config)
    }

    /// Premultiplied RGBA8 in sRGB, nothing behind transparent pixels.
    static func draw(_ image: CGImage, plan: Plan) throws -> [UInt8] {
        var rgba = [UInt8](repeating: 0, count: plan.width * plan.height * 4)
        let drawn: Bool = rgba.withUnsafeMutableBytes { raw in
            guard let context = CGContext(
                data: raw.baseAddress, width: plan.width, height: plan.height,
                bitsPerComponent: 8, bytesPerRow: plan.width * 4,
                space: CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return false }
            context.interpolationQuality =
                plan.width == image.width && plan.height == image.height ? .none : .high
            context.draw(image, in: CGRect(x: 0, y: 0, width: plan.width, height: plan.height))
            return true
        }
        guard drawn else { throw VisionImagePreprocessor.PreprocessError.context }
        return rgba
    }

    /// Normalized patches in merge order (2x2 blocks row-major). Transparent
    /// pixels show the reference's 8-pixel checkerboard (204/153), and padding
    /// is -1 on the 0-255 scale.
    public static func patchify(rgba: [UInt8], plan: Plan,
                                config: InklingVisionConfig) -> PreprocessedImage {
        let p = config.patchSize
        let m = config.mergeSize
        let gridH = plan.rows * m
        let gridW = plan.columns * m
        let pixels = config.patchPixels
        let scale = SIMD3<Float>(repeating: 1 / 255) / config.imageStd
        let shift = config.imageMean / config.imageStd
        let padding = SIMD3<Float>(repeating: -1) * scale - shift
        var patches = [Float16](repeating: 0, count: gridH * gridW * pixels)
        var coordinates: [SIMD2<Int32>] = []
        coordinates.reserveCapacity(gridH * gridW)
        func pixel(_ x: Int, _ y: Int) -> SIMD3<Float> {
            guard x < plan.width, y < plan.height else { return padding }
            let i = (y * plan.width + x) * 4
            let alpha = Int(rgba[i + 3])
            var rgb = SIMD3<Float>(Float(rgba[i]), Float(rgba[i + 1]), Float(rgba[i + 2]))
            if alpha < 255 {
                let background = (x / 8 + y / 8) % 2 == 0 ? 204 : 153
                let under = (background * (255 - alpha) + 127) / 255
                rgb = SIMD3(rgb.x + Float(under), rgb.y + Float(under), rgb.z + Float(under))
                rgb = rgb.clamped(lowerBound: SIMD3(repeating: 0), upperBound: SIMD3(repeating: 255))
            }
            return rgb * scale - shift
        }
        for block in 0..<(plan.rows * plan.columns) {
            for inner in 0..<(m * m) {
                let row = block / plan.columns * m + inner / m
                let col = block % plan.columns * m + inner % m
                let base = coordinates.count * pixels
                coordinates.append(SIMD2(Int32(row), Int32(col)))
                for y in 0..<p {
                    for x in 0..<p {
                        let v = pixel(col * p + x, row * p + y)
                        let offset = base + y * p + x
                        patches[offset] = Float16(v.x)
                        patches[offset + p * p] = Float16(v.y)
                        patches[offset + 2 * p * p] = Float16(v.z)
                    }
                }
            }
        }
        return PreprocessedImage(gridHeight: gridH, gridWidth: gridW,
                                 patches: patches, coordinates: coordinates)
    }
}

/// Runs an `InklingVisionProjector` on the GPU with the Qwen tower's kernels
/// (LayerNorm, GEMM, attention) plus three of its own.
///
/// unchecked-invariant: the pipelines and the projector are immutable after
/// `init`; `encode` allocates its own scratch and waits for its command
/// buffers, so concurrent calls share nothing mutable.
public final class InklingVisionEncoder: @unchecked Sendable {
    public let projector: InklingVisionProjector
    private let context: MetalContext
    private let pipelines: [String: MTLComputePipelineState]

    public var config: InklingVisionConfig { projector.config }

    public init(projector: InklingVisionProjector, context: MetalContext) throws {
        self.projector = projector
        self.context = context
        let library = try MetalContext.moduleLibrary(device: context.device, module: "vision")
        var pipelines: [String: MTLComputePipelineState] = [:]
        var names = ["vision_layernorm", "vision_qkv_rope_pairs", "vision_layerscale_add",
                     "vision_convert_hf", "vision_convert_fh",
                     "vision_attention_\(projector.config.headDim)"]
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

    /// The buffers one image's blocks share.
    private struct Scratch {
        let residual: MTLBuffer, rope: MTLBuffer, normed: MTLBuffer, qkv: MTLBuffer
        let q: MTLBuffer, k: MTLBuffer, v: MTLBuffer
        let attended: MTLBuffer, mlp: MTLBuffer, branch: MTLBuffer
    }

    /// Encode one image. Returns half `[tokens, projectionDim]`, tokens
    /// row-major over the (gridHeight / 2) x (gridWidth / 2) token grid.
    public func encode(_ image: PreprocessedImage) throws -> MTLBuffer {
        // The scratch is ~200 MB for a full-size screenshot; without a pool it
        // would live until the calling task's thread drains its own.
        try autoreleasepool { try encodePooled(image) }
    }

    private func encodePooled(_ image: PreprocessedImage) throws -> MTLBuffer {
        let c = config
        let n = image.patchCount
        let m = c.mergeSize
        guard n > 0, image.gridHeight % m == 0, image.gridWidth % m == 0,
              image.patches.count == n * c.patchPixels else {
            throw VisionProjectorError.badShape("a \(image.gridHeight)x\(image.gridWidth) grid with \(image.patches.count) pixels")
        }
        let rows = n + 1  // the class token, then the patches
        let hidden = c.hiddenSize
        let tokens = n / c.mergeUnit
        let f32 = MemoryLayout<Float>.stride
        let f16 = MemoryLayout<Float16>.stride
        let patches = try buffer(n * c.patchPixels * f16, "patches")
        image.patches.withUnsafeBytes { patches.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        let s = Scratch(residual: try buffer(rows * hidden * f32, "residual"),
                        rope: try buffer(rows * MemoryLayout<SIMD2<Float>>.stride, "rope"),
                        normed: try buffer(rows * hidden * f16, "normed"),
                        qkv: try buffer(rows * 3 * hidden * f32, "qkv"),
                        q: try buffer(rows * hidden * f16, "q"),
                        k: try buffer(rows * hidden * f16, "k"),
                        v: try buffer(rows * hidden * f16, "v"),
                        attended: try buffer(rows * hidden * f16, "attended"),
                        mlp: try buffer(max(rows * c.intermediateSize, tokens * c.projectionHidden) * f16, "mlp"),
                        branch: try buffer(rows * hidden * f32, "branch"))
        let output = try buffer(tokens * c.projectionDim * f16, "output")
        let residualRows = s.residual.contents().assumingMemoryBound(to: Float.self)
        projector.classRow.withUnsafeBufferPointer { residualRows.update(from: $0.baseAddress!, count: hidden) }
        writePositions(image, into: residualRows + hidden)
        let rope = s.rope.contents().assumingMemoryBound(to: SIMD2<Float>.self)
        rope[0] = SIMD2(0, 0)
        for (i, coordinate) in image.coordinates.enumerated() {
            rope[i + 1] = SIMD2(Float(coordinate.x) + 1, Float(coordinate.y) + 1)
        }

        // One command buffer per block: attention is quadratic in the patches,
        // and a whole tower over a large image could outlast the GPU watchdog.
        var buffers: [MTLCommandBuffer] = []
        func commit(_ label: String, _ encode: (MTLCommandBuffer) throws -> Void) throws {
            guard let cb = context.queue.makeCommandBuffer() else {
                throw VisionProjectorError.metal("cannot create a command buffer")
            }
            cb.label = "vision.inkling.\(label)"
            try encode(cb)
            cb.commit()
            buffers.append(cb)
        }
        try commit("embed") { cb in
            try gemm(cb, patches, rows: n, projector.patchWeight, bias: projector.zeroBias, out: s.residual,
                     outOffset: hidden * f32, half: false, accumulate: true)
            try layerNorm(cb, x: s.residual, weight: projector.preNormWeight, bias: projector.preNormBias,
                          out: s.normed, rows: rows)
            try convert(cb, "vision_convert_hf", s.normed, to: s.residual, count: rows * hidden)
        }
        for (index, block) in projector.blocks.enumerated() {
            try commit("block\(index)") { try encodeBlock($0, block, s, rows: rows) }
        }
        try commit("project") { cb in
            try convert(cb, "vision_convert_fh", s.residual, to: s.normed, count: rows * hidden)
            // Four consecutive patch rows, past the class row, read as one.
            try gemm(cb, s.normed, aOffset: hidden * f16, rows: tokens, projector.projIn,
                     bias: projector.zeroBias, out: s.mlp, half: true, activation: 2)
            try gemm(cb, s.mlp, rows: tokens, projector.projOut, bias: projector.zeroBias, out: output, half: true)
        }
        buffers.last?.waitUntilCompleted()
        for cb in buffers {
            if let error = cb.error {
                throw VisionProjectorError.metal("the encoder's command buffer failed: \(error)")
            }
        }
        return output
    }

    private func encodeBlock(_ cb: MTLCommandBuffer, _ b: InklingVisionProjector.Block, _ s: Scratch,
                             rows: Int) throws {
        let hidden = config.hiddenSize
        try layerNorm(cb, x: s.residual, weight: b.norm1Weight, bias: b.norm1Bias, out: s.normed, rows: rows)
        for (index, (w, bias)) in [(b.q, b.qBias), (b.k, b.kBias), (b.v, b.vBias)].enumerated() {
            try gemm(cb, s.normed, rows: rows, w, bias: bias, out: s.qkv,
                     outOffset: index * hidden * MemoryLayout<Float>.stride, half: false, ldc: 3 * hidden)
        }
        try split(cb, s, tokens: rows)
        try attention(cb, s, tokens: rows)
        try gemm(cb, s.attended, rows: rows, b.out, bias: b.outBias, out: s.branch, half: false)
        try layerScaleAdd(cb, s, scale: b.scale1, rows: rows)
        try layerNorm(cb, x: s.residual, weight: b.norm2Weight, bias: b.norm2Bias, out: s.normed, rows: rows)
        try gemm(cb, s.normed, rows: rows, b.up, bias: b.upBias, out: s.mlp, half: true, activation: 2)
        try gemm(cb, s.mlp, rows: rows, b.down, bias: b.downBias, out: s.branch, half: false)
        try layerScaleAdd(cb, s, scale: b.scale2, rows: rows)
    }

    /// `F.interpolate(mode: bilinear, align_corners: false)` of the learned
    /// grid, read at each patch's coordinate; taps are clamped at the border.
    func writePositions(_ image: PreprocessedImage, into out: UnsafeMutablePointer<Float>) {
        let hidden = config.hiddenSize
        let side = config.positionGridSide
        func axis(_ count: Int) -> [(lo: Int, hi: Int, frac: Float)] {
            (0..<count).map { i in
                let x = (Float(i) + 0.5) * Float(side) / Float(count) - 0.5
                let floor = x.rounded(.down)
                return (min(max(Int(floor), 0), side - 1), min(max(Int(floor) + 1, 0), side - 1), x - floor)
            }
        }
        let rowAxis = axis(image.gridHeight)
        let columnAxis = axis(image.gridWidth)
        projector.positionTable.withUnsafeBufferPointer { t in
            for (i, coordinate) in image.coordinates.enumerated() {
                let r = rowAxis[Int(coordinate.x)]
                let c = columnAxis[Int(coordinate.y)]
                let w00 = (1 - r.frac) * (1 - c.frac), w01 = (1 - r.frac) * c.frac
                let w10 = r.frac * (1 - c.frac), w11 = r.frac * c.frac
                let o00 = (r.lo * side + c.lo) * hidden, o01 = (r.lo * side + c.hi) * hidden
                let o10 = (r.hi * side + c.lo) * hidden, o11 = (r.hi * side + c.hi) * hidden
                for d in 0..<hidden {
                    let top = t[o00 + d] * w00 + t[o01 + d] * w01
                    out[i * hidden + d] = top + t[o10 + d] * w10 + t[o11 + d] * w11
                }
            }
        }
    }

    // MARK: - Dispatch

    private func buffer(_ bytes: Int, _ label: String) throws -> MTLBuffer {
        guard let b = context.device.makeBuffer(length: max(bytes, 16), options: .storageModeShared) else {
            throw VisionProjectorError.metal("cannot allocate \(label) (\(bytes) bytes)")
        }
        b.label = "vision.\(label)"
        return b
    }

    private func encoder(_ cb: MTLCommandBuffer, _ name: String) throws -> MTLComputeCommandEncoder {
        guard let pso = pipelines[name] else { throw MetalError.missingFunction(name) }
        guard let enc = cb.makeComputeCommandEncoder() else { throw MetalError.commandEncoderFailed }
        enc.setComputePipelineState(pso)
        return enc
    }

    private func layerNorm(_ cb: MTLCommandBuffer, x: MTLBuffer, weight: Int, bias: Int,
                           out: MTLBuffer, rows: Int) throws {
        let enc = try encoder(cb, "vision_layernorm")
        let f32 = MemoryLayout<Float>.stride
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

    private func gemm(_ cb: MTLCommandBuffer, _ a: MTLBuffer, aOffset: Int = 0, rows: Int,
                      _ w: VisionProjector.Matrix, bias: Int, out: MTLBuffer, outOffset: Int = 0,
                      half: Bool, activation: UInt32 = 0, accumulate: Bool = false,
                      ldc: Int? = nil) throws {
        let weightName = switch w.type {
        case .bf16: "bf16"
        case .f16: "f16"
        case .f32: "f32"
        }
        let enc = try encoder(cb, "vision_gemm_w\(weightName)_o\(half ? "f16" : "f32")")
        enc.setBuffer(a, offset: aOffset, index: 0)
        enc.setBuffer(projector.mapped, offset: w.offset, index: 1)
        enc.setBuffer(projector.floats, offset: bias * MemoryLayout<Float>.stride, index: 2)
        enc.setBuffer(out, offset: outOffset, index: 3)
        var params = GemmParams(m: UInt32(rows), n: UInt32(w.rows), k: UInt32(w.columns),
                                lda: UInt32(w.columns), ldc: UInt32(ldc ?? w.rows),
                                activation: activation, accumulate: accumulate ? 1 : 0)
        enc.setBytes(&params, length: MemoryLayout<GemmParams>.stride, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: (w.rows + 63) / 64, height: (rows + 31) / 32, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.endEncoding()
    }

    private func split(_ cb: MTLCommandBuffer, _ s: Scratch, tokens: Int) throws {
        let enc = try encoder(cb, "vision_qkv_rope_pairs")
        for (index, b) in [s.qkv, s.rope, s.q, s.k, s.v].enumerated() {
            enc.setBuffer(b, offset: 0, index: index)
        }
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

    private func attention(_ cb: MTLCommandBuffer, _ s: Scratch, tokens: Int) throws {
        let enc = try encoder(cb, "vision_attention_\(config.headDim)")
        for (index, b) in [s.q, s.k, s.v, s.attended].enumerated() {
            enc.setBuffer(b, offset: 0, index: index)
        }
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

    private func layerScaleAdd(_ cb: MTLCommandBuffer, _ s: Scratch, scale: Int, rows: Int) throws {
        let enc = try encoder(cb, "vision_layerscale_add")
        enc.setBuffer(s.residual, offset: 0, index: 0)
        enc.setBuffer(s.branch, offset: 0, index: 1)
        enc.setBuffer(projector.floats, offset: scale * MemoryLayout<Float>.stride, index: 2)
        var count = UInt32(rows * config.hiddenSize)
        var columns = UInt32(config.hiddenSize)
        enc.setBytes(&count, length: 4, index: 3)
        enc.setBytes(&columns, length: 4, index: 4)
        enc.dispatchThreads(MTLSize(width: Int(count), height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.endEncoding()
    }

    private func convert(_ cb: MTLCommandBuffer, _ name: String, _ x: MTLBuffer, to out: MTLBuffer,
                         count: Int) throws {
        let enc = try encoder(cb, name)
        enc.setBuffer(x, offset: 0, index: 0)
        enc.setBuffer(out, offset: 0, index: 1)
        var total = UInt32(count)
        enc.setBytes(&total, length: 4, index: 2)
        enc.dispatchThreads(MTLSize(width: count, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.endEncoding()
    }
}
