import Foundation
import Metal

/// The shape of a Gemma 4 vision tower (`Gemma4VisionModel`), read from the
/// tensors of its pack rather than trusted from a config.
public struct GemmaVisionConfig: Sendable, Equatable {
    public let hiddenSize: Int
    public let intermediateSize: Int
    public let heads: Int
    public let depth: Int
    public let patchSize: Int
    /// Side of the average pool that turns patches into soft tokens.
    public let poolingKernel: Int
    /// Rows of each axis of the position table.
    public let positionTableSize: Int
    /// Width of the language model's hidden state.
    public let textHiddenSize: Int
    public let rmsEpsilon: Float
    public let ropeTheta: Float

    public var headDim: Int { hiddenSize / heads }
    public var patchPixels: Int { 3 * patchSize * patchSize }
    public var patchesPerToken: Int { poolingKernel * poolingKernel }
    /// Image sides are rounded down to a multiple of this.
    public var sideFactor: Int { poolingKernel * patchSize }
}

/// A Gemma 4 vision pack (`<install>.vision.gturbo`): `manifest.json` naming
/// every tensor of the tower and the multimodal embedder, and the tensors in
/// `vision_weights.bin`.
///
/// The matrices stay in the file -- it is mapped read-only and wrapped in one
/// no-copy buffer, so they cost clean, reclaimable pages touched only while an
/// image is encoded. The norms and the standardization vectors are copied out
/// as float, and the 4-bit embedding projection is dequantized to half once.
///
/// unchecked-invariant: every field is set in `init` and never written again;
/// the mapped buffer is read-only and unmapped only by its deallocator.
public final class GemmaVisionPack: @unchecked Sendable {
    public static let magic = "GTURBO-VISION"

    public struct Layer {
        /// Float offsets into `floats`.
        public let inputNorm: Int, postAttentionNorm: Int
        public let preFeedForwardNorm: Int, postFeedForwardNorm: Int
        public let qNorm: Int, kNorm: Int
        /// Byte offsets of bf16 `[out, in]` matrices inside `mapped`.
        public let q: Int, k: Int, v: Int, o: Int
        public let gate: Int, up: Int
        public let down: Int
    }

    public let config: GemmaVisionConfig
    public let url: URL
    /// The install manifest's SHA-256 this pack was built against.
    public let compatibleTextManifestSha256: String?
    public let mapped: MTLBuffer
    public let floats: MTLBuffer
    /// Byte offset of the bf16 patch projection `[hidden, 3 * patch * patch]`.
    public let patchProjection: Int
    /// Byte offset of the bf16 position table `[2, positionTableSize, hidden]`.
    public let positionTable: Int
    public let layers: [Layer]
    public let stdBias: [Float]
    public let stdScale: [Float]
    /// Half `[textHiddenSize, hidden]`.
    public let embeddingProjection: MTLBuffer

    private struct Manifest: Decodable {
        struct Tensor: Decodable {
            let name: String
            let dtype: String
            let shape: [Int]
            let offset: Int
            let size: Int
            let file: String?
        }
        let magic: String
        let tensors: [Tensor]
        let compatibleTextManifestSha256: String?
    }

    /// lint:allow-long one straight pass over the manifest: each tensor is
    /// looked up, shape-checked and placed; splitting it would only scatter the
    /// one table of names the tower is defined by.
    public init(url: URL, device: MTLDevice) throws {
        self.url = url
        let manifestData: Data
        do {
            manifestData = try Data(contentsOf: url.appendingPathComponent("manifest.json"))
        } catch {
            throw VisionProjectorError.unsupported("\(url.path) has no readable manifest.json")
        }
        let manifest: Manifest
        do {
            manifest = try JSONDecoder().decode(Manifest.self, from: manifestData)
        } catch {
            throw VisionProjectorError.unsupported("\(url.lastPathComponent)/manifest.json: \(error)")
        }
        guard manifest.magic == Self.magic else {
            throw VisionProjectorError.unsupported("\(url.lastPathComponent) is not a vision pack (magic \(manifest.magic))")
        }
        compatibleTextManifestSha256 = manifest.compatibleTextManifestSha256
        var byName: [String: Manifest.Tensor] = [:]
        for t in manifest.tensors { byName[t.name] = t }

        let weightsURL = url.appendingPathComponent("vision_weights.bin")
        let fd = open(weightsURL.path, O_RDONLY)
        guard fd >= 0 else { throw VisionProjectorError.metal("cannot open \(weightsURL.path)") }
        defer { close(fd) }
        var st = stat()
        guard fstat(fd, &st) == 0 else { throw VisionProjectorError.metal("cannot stat \(weightsURL.path)") }
        let fileSize = Int(st.st_size)
        let page = Int(getpagesize())
        let length = (fileSize + page - 1) / page * page
        guard let base = mmap(nil, length, PROT_READ, MAP_PRIVATE, fd, 0), base != MAP_FAILED else {
            throw VisionProjectorError.metal("cannot map \(weightsURL.path)")
        }
        guard let mapped = device.makeBuffer(bytesNoCopy: base, length: length,
                                             options: .storageModeShared,
                                             deallocator: { pointer, size in munmap(pointer, size) }) else {
            munmap(base, length)
            throw VisionProjectorError.metal("cannot wrap the mapped vision weights in a Metal buffer")
        }
        mapped.label = "vision.gemma"
        self.mapped = mapped
        let raw = UnsafeRawPointer(base)

        func tensor(_ name: String, _ shape: [Int], dtype: String = "bf16") throws -> Manifest.Tensor {
            guard let t = byName[name] else { throw VisionProjectorError.missingTensor(name) }
            guard t.dtype == dtype else {
                throw VisionProjectorError.unsupported("\(name) is \(t.dtype), expected \(dtype)")
            }
            guard t.shape == shape else {
                throw VisionProjectorError.badShape("\(name) is \(t.shape), expected \(shape)")
            }
            let elementBytes = dtype == "u32" ? 4 : 2
            guard t.offset % 4 == 0, t.size == shape.reduce(1, *) * elementBytes,
                  t.offset + t.size <= fileSize else {
                throw VisionProjectorError.badShape("\(name) lies outside vision_weights.bin")
            }
            return t
        }
        func bf16(_ t: Manifest.Tensor) -> [Float] {
            let p = (raw + t.offset).assumingMemoryBound(to: UInt16.self)
            return (0..<(t.size / 2)).map { Float(bitPattern: UInt32(p[$0]) << 16) }
        }

        // The shape comes from the tensors themselves.
        let prefix = "vision_tower."
        guard let input = byName[prefix + "patch_embedder.input_proj.weight"], input.shape.count == 2,
              let q0 = byName[prefix + "encoder.layers.0.self_attn.q_norm.weight"], q0.shape.count == 1,
              let gate0 = byName[prefix + "encoder.layers.0.mlp.gate_proj.linear.weight"], gate0.shape.count == 2,
              let projection = byName["embed_vision.embedding_projection.weight"], projection.shape.count == 2,
              let table = byName[prefix + "patch_embedder.position_embedding_table"], table.shape.count == 3 else {
            throw VisionProjectorError.unsupported("\(url.lastPathComponent) is not a Gemma 4 vision pack")
        }
        let hidden = input.shape[0]
        let headDim = q0.shape[0]
        var depth = 0
        while byName[prefix + "encoder.layers.\(depth).input_layernorm.weight"] != nil { depth += 1 }
        let patchSize = Int(Double(input.shape[1] / 3).squareRoot().rounded())
        guard headDim > 0, hidden % headDim == 0,
              [64, 72, 80].contains(headDim), depth > 0,
              3 * patchSize * patchSize == input.shape[1] else {
            throw VisionProjectorError.unsupported(
                "hidden \(hidden), head dimension \(headDim), \(depth) layers, patch input \(input.shape[1])")
        }
        let config = GemmaVisionConfig(
            hiddenSize: hidden, intermediateSize: gate0.shape[0], heads: hidden / headDim,
            depth: depth, patchSize: patchSize, poolingKernel: 3,
            positionTableSize: table.shape[1], textHiddenSize: projection.shape[0],
            rmsEpsilon: 1e-6, ropeTheta: 100)
        self.config = config
        let inter = config.intermediateSize

        patchProjection = try tensor(prefix + "patch_embedder.input_proj.weight", [hidden, config.patchPixels]).offset
        positionTable = try tensor(prefix + "patch_embedder.position_embedding_table",
                                   [2, config.positionTableSize, hidden]).offset

        var small: [Float] = []
        func vector(_ name: String, _ count: Int) throws -> Int {
            let offset = small.count
            small += bf16(try tensor(name, [count]))
            return offset
        }
        var layers: [Layer] = []
        for i in 0..<depth {
            let p = prefix + "encoder.layers.\(i)."
            layers.append(Layer(
                inputNorm: try vector(p + "input_layernorm.weight", hidden),
                postAttentionNorm: try vector(p + "post_attention_layernorm.weight", hidden),
                preFeedForwardNorm: try vector(p + "pre_feedforward_layernorm.weight", hidden),
                postFeedForwardNorm: try vector(p + "post_feedforward_layernorm.weight", hidden),
                qNorm: try vector(p + "self_attn.q_norm.weight", headDim),
                kNorm: try vector(p + "self_attn.k_norm.weight", headDim),
                q: try tensor(p + "self_attn.q_proj.linear.weight", [hidden, hidden]).offset,
                k: try tensor(p + "self_attn.k_proj.linear.weight", [hidden, hidden]).offset,
                v: try tensor(p + "self_attn.v_proj.linear.weight", [hidden, hidden]).offset,
                o: try tensor(p + "self_attn.o_proj.linear.weight", [hidden, hidden]).offset,
                gate: try tensor(p + "mlp.gate_proj.linear.weight", [inter, hidden]).offset,
                up: try tensor(p + "mlp.up_proj.linear.weight", [inter, hidden]).offset,
                down: try tensor(p + "mlp.down_proj.linear.weight", [hidden, inter]).offset))
        }
        self.layers = layers
        stdBias = bf16(try tensor(prefix + "std_bias", [hidden]))
        stdScale = bf16(try tensor(prefix + "std_scale", [hidden]))

        // The projection is MLX affine 4-bit: eight nibbles per word, low
        // first, one bf16 scale and bias per group.
        let text = config.textHiddenSize
        let groups = byName["embed_vision.embedding_projection.scales"]?.shape.last ?? 0
        guard groups > 0, hidden % groups == 0, hidden % 8 == 0 else {
            throw VisionProjectorError.badShape("embedding projection has \(groups) quantization groups")
        }
        let group = hidden / groups
        let words = try tensor("embed_vision.embedding_projection.weight", [text, hidden / 8], dtype: "u32")
        let scales = bf16(try tensor("embed_vision.embedding_projection.scales", [text, groups]))
        let biases = bf16(try tensor("embed_vision.embedding_projection.biases", [text, groups]))
        guard let projectionBuffer = device.makeBuffer(length: text * hidden * MemoryLayout<Float16>.stride,
                                                       options: .storageModeShared) else {
            throw VisionProjectorError.metal("cannot allocate the embedding projection")
        }
        let packed = (raw + words.offset).assumingMemoryBound(to: UInt32.self)
        let dst = projectionBuffer.contents().assumingMemoryBound(to: Float16.self)
        for row in 0..<text {
            for column in 0..<hidden {
                let word = packed[row * hidden / 8 + column / 8]
                let nibble = Float((word >> (UInt32(column % 8) * 4)) & 0xF)
                let g = row * groups + column / group
                dst[row * hidden + column] = Float16(nibble * scales[g] + biases[g])
            }
        }
        projectionBuffer.label = "vision.gemma.projection"
        embeddingProjection = projectionBuffer

        // Room for a zero bias as wide as the widest GEMM output.
        let zeroBias = small.count
        small += [Float](repeating: 0, count: max(2 * inter, text, hidden))
        guard let floatBuffer = small.withUnsafeBytes({ bytes in
            device.makeBuffer(bytes: bytes.baseAddress!, length: bytes.count, options: .storageModeShared)
        }) else {
            throw VisionProjectorError.metal("cannot allocate the vision float tensors")
        }
        floatBuffer.label = "vision.gemma.floats"
        floats = floatBuffer
        self.zeroBias = zeroBias
    }

    /// Float offset of a run of zeros in `floats`, for bias-free GEMMs.
    public let zeroBias: Int
}
