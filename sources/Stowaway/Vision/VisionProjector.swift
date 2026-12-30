import Foundation
import Metal

/// The hyperparameters of a Qwen3-VL merger vision tower, read from an
/// mmproj's `clip.*` metadata and checked against its tensors.
public struct VisionTowerConfig: Sendable, Equatable {
    public let hiddenSize: Int
    public let intermediateSize: Int
    public let heads: Int
    public let depth: Int
    public let patchSize: Int
    public let spatialMergeSize: Int
    /// Width of the rows the projector hands the language model.
    public let projectionDim: Int
    /// Side of the learned position-embedding grid (48 for 2304 positions).
    public let positionGridSide: Int
    public let layerNormEpsilon: Float
    public let imageMean: SIMD3<Float>
    public let imageStd: SIMD3<Float>
    public let ropeTheta: Float

    public var headDim: Int { hiddenSize / heads }
    /// Input pixels per spatial patch per frame: 3 x patch x patch.
    public var patchPixels: Int { 3 * patchSize * patchSize }
    /// One output token covers `mergeUnit` patches.
    public var mergeUnit: Int { spatialMergeSize * spatialMergeSize }
    /// Image sides are rounded to a multiple of this.
    public var sideFactor: Int { patchSize * spatialMergeSize }
}

public enum VisionProjectorError: Error, Equatable, CustomStringConvertible {
    case unsupported(String)
    case missingTensor(String)
    case badShape(String)
    case metal(String)

    public var description: String {
        switch self {
        case .unsupported(let why): "unsupported mmproj: \(why)"
        case .missingTensor(let name): "mmproj has no tensor \(name)"
        case .badShape(let why): "mmproj tensor shape: \(why)"
        case .metal(let why): "vision weights: \(why)"
        }
    }
}

/// A loaded mmproj: its config and its weights in Metal.
///
/// The large matrices stay in the file: the whole mmproj is mapped read-only
/// and wrapped in one no-copy buffer, so the weights cost clean, reclaimable
/// file pages, touched only while an image is encoded. The small tensors
/// (norms, biases) and the two that need host work -- the folded patch
/// embedding and the position table -- are copied out as float.
///
/// unchecked-invariant: every field is set in `init` and never written again;
/// the mapped buffer is read-only for its lifetime and unmapped only by its
/// deallocator when the last reference goes.
public final class VisionProjector: @unchecked Sendable {
    public struct Matrix {
        /// Offset of the [rows, columns] row-major data inside `mapped`.
        public let offset: Int
        public let rows: Int
        public let columns: Int
        public let type: GGUFFile.TensorType
    }

    public struct Block {
        public let norm1Weight: Int, norm1Bias: Int
        public let norm2Weight: Int, norm2Bias: Int
        public let qkv: Matrix, qkvBias: Int
        public let out: Matrix, outBias: Int
        public let up: Matrix, upBias: Int
        public let down: Matrix, downBias: Int
    }

    public let config: VisionTowerConfig
    public let url: URL
    /// The whole mmproj, mapped.
    public let mapped: MTLBuffer
    /// Every float tensor copied out, addressed by the float offsets below.
    public let floats: MTLBuffer
    /// Patch embedding with both temporal frames folded (an image repeats its
    /// one frame), float [hidden, 3 * patch * patch].
    public let patchWeightOffset: Int
    public let patchBias: Int
    /// Position table, float [grid * grid, hidden].
    public let positionTable: [Float]
    public let blocks: [Block]
    public let postNormWeight: Int, postNormBias: Int
    public let merger1: Matrix, merger1Bias: Int
    public let merger2: Matrix, merger2Bias: Int

    /// Validate `url` as a Qwen3-VL merger mmproj and map its weights.
    /// lint:allow-long one straight pass over the tensor directory: each
    /// tensor is looked up, shape-checked and placed; splitting it would only
    /// scatter the one table of names the tower is defined by.
    public init(url: URL, device: MTLDevice) throws {
        let file = try GGUFFile(url: url)
        let config = try Self.readConfig(file)
        self.config = config
        self.url = url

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
            // The GEMM loads four weights at a time.
            guard columns % 4 == 0 else {
                throw VisionProjectorError.badShape("\(name) has \(columns) columns, not a multiple of 4")
            }
            return Matrix(offset: file.dataOffset + t.offset, rows: rows, columns: columns, type: t.type!)
        }

        let mapped = try Self.map(url: url, fileSize: file.fileSize, device: device)
        self.mapped = mapped
        func floats(of t: GGUFFile.TensorInfo) -> [Float] {
            Self.floats(of: t, in: file, mapped: mapped)
        }

        let hidden = config.hiddenSize
        var smallFloats: [Float] = []
        func vector(_ name: String, count: Int) throws -> Int {
            let t = try info(name)
            guard t.elementCount == count else {
                throw VisionProjectorError.badShape("\(name) has \(t.elementCount) values, expected \(count)")
            }
            let offset = smallFloats.count
            smallFloats += floats(of: t)
            return offset
        }

        // Patch embedding: two [hidden, 3, p, p] frames, summed.
        let frame0 = try info("v.patch_embd.weight")
        let frame1 = try info("v.patch_embd.weight.1")
        let expected = [config.patchSize, config.patchSize, 3, hidden]
        guard frame0.dimensions == expected, frame1.dimensions == expected else {
            throw VisionProjectorError.badShape("patch embedding is \(frame0.dimensions)/\(frame1.dimensions), expected \(expected)")
        }
        let w0 = floats(of: frame0)
        let w1 = floats(of: frame1)
        patchWeightOffset = smallFloats.count
        smallFloats += zip(w0, w1).map { $0 + $1 }
        patchBias = try vector("v.patch_embd.bias", count: hidden)

        let positions = try info("v.position_embd.weight")
        let side = config.positionGridSide
        guard positions.dimensions == [hidden, side * side] else {
            throw VisionProjectorError.badShape("position table is \(positions.dimensions)")
        }
        positionTable = floats(of: positions)

        var blocks: [Block] = []
        for i in 0..<config.depth {
            let p = "v.blk.\(i)."
            blocks.append(Block(
                norm1Weight: try vector(p + "ln1.weight", count: hidden),
                norm1Bias: try vector(p + "ln1.bias", count: hidden),
                norm2Weight: try vector(p + "ln2.weight", count: hidden),
                norm2Bias: try vector(p + "ln2.bias", count: hidden),
                qkv: try matrix(p + "attn_qkv.weight", rows: 3 * hidden, columns: hidden),
                qkvBias: try vector(p + "attn_qkv.bias", count: 3 * hidden),
                out: try matrix(p + "attn_out.weight", rows: hidden, columns: hidden),
                outBias: try vector(p + "attn_out.bias", count: hidden),
                up: try matrix(p + "ffn_up.weight", rows: config.intermediateSize, columns: hidden),
                upBias: try vector(p + "ffn_up.bias", count: config.intermediateSize),
                down: try matrix(p + "ffn_down.weight", rows: hidden, columns: config.intermediateSize),
                downBias: try vector(p + "ffn_down.bias", count: hidden)))
        }
        self.blocks = blocks
        postNormWeight = try vector("v.post_ln.weight", count: hidden)
        postNormBias = try vector("v.post_ln.bias", count: hidden)
        let merged = hidden * config.mergeUnit
        merger1 = try matrix("mm.0.weight", rows: merged, columns: merged)
        merger1Bias = try vector("mm.0.bias", count: merged)
        merger2 = try matrix("mm.2.weight", rows: config.projectionDim, columns: merged)
        merger2Bias = try vector("mm.2.bias", count: config.projectionDim)

        guard let floatBuffer = smallFloats.withUnsafeBytes({ bytes in
            device.makeBuffer(bytes: bytes.baseAddress!, length: bytes.count, options: .storageModeShared)
        }) else {
            throw VisionProjectorError.metal("cannot allocate the vision float tensors")
        }
        floatBuffer.label = "vision.floats"
        self.floats = floatBuffer
    }

    /// The whole mmproj mapped read-only and wrapped in one no-copy buffer.
    static func map(url: URL, fileSize: Int, device: MTLDevice) throws -> MTLBuffer {
        let fd = open(url.path, O_RDONLY)
        guard fd >= 0 else { throw VisionProjectorError.metal("cannot open \(url.path)") }
        defer { close(fd) }
        let page = Int(getpagesize())
        let length = (fileSize + page - 1) / page * page
        guard let base = mmap(nil, length, PROT_READ, MAP_PRIVATE, fd, 0), base != MAP_FAILED else {
            throw VisionProjectorError.metal("cannot map \(url.path)")
        }
        guard let mapped = device.makeBuffer(bytesNoCopy: base, length: length,
                                             options: .storageModeShared,
                                             deallocator: { pointer, size in munmap(pointer, size) }) else {
            munmap(base, length)
            throw VisionProjectorError.metal("cannot wrap the mapped mmproj in a Metal buffer")
        }
        mapped.label = "vision.mmproj"
        return mapped
    }

    /// A tensor of a mapped mmproj, widened to float.
    static func floats(of t: GGUFFile.TensorInfo, in file: GGUFFile, mapped: MTLBuffer) -> [Float] {
        let src = UnsafeRawPointer(mapped.contents()) + file.dataOffset + t.offset
        let n = t.elementCount
        switch t.type! {
        case .f32:
            return Array(UnsafeBufferPointer(start: src.assumingMemoryBound(to: Float.self), count: n))
        case .f16:
            let p = src.assumingMemoryBound(to: Float16.self)
            return (0..<n).map { Float(p[$0]) }
        case .bf16:
            let p = src.assumingMemoryBound(to: UInt16.self)
            return (0..<n).map { Float(bitPattern: UInt32(p[$0]) << 16) }
        }
    }

    static func readConfig(_ file: GGUFFile) throws -> VisionTowerConfig {
        let m = file.metadata
        func int(_ key: String) throws -> Int {
            guard let v = m[key]?.int else { throw VisionProjectorError.unsupported("missing \(key)") }
            return v
        }
        guard m["general.architecture"]?.string == "clip" else {
            throw VisionProjectorError.unsupported("general.architecture is not clip; is this an mmproj?")
        }
        guard m["clip.has_vision_encoder"]?.bool == true else {
            throw VisionProjectorError.unsupported("the file has no vision encoder")
        }
        let projector = m["clip.projector_type"]?.string ?? "(none)"
        guard projector == "qwen3vl_merger" else {
            throw VisionProjectorError.unsupported(
                "projector type \(projector); TinyTitan runs the Qwen3-VL merger (Qwen 3.5/3.6 mmproj files)")
        }
        if let deepstack = m["clip.vision.is_deepstack_layers"]?.array,
           deepstack.contains(where: { $0.bool == true }) {
            throw VisionProjectorError.unsupported("deepstack layers are not supported")
        }
        let hidden = try int("clip.vision.embedding_length")
        let heads = try int("clip.vision.attention.head_count")
        guard heads > 0, hidden % heads == 0 else {
            throw VisionProjectorError.unsupported("hidden size \(hidden) over \(heads) heads")
        }
        let headDim = hidden / heads
        guard [64, 72, 80].contains(headDim) else {
            throw VisionProjectorError.unsupported("head dimension \(headDim)")
        }
        let patch = try int("clip.vision.patch_size")
        let merge = m["clip.vision.spatial_merge_size"]?.int ?? 2
        guard patch == 16 || patch == 14, merge == 2 else {
            throw VisionProjectorError.unsupported("patch size \(patch) with merge \(merge)")
        }
        guard let positions = file.tensors["v.position_embd.weight"],
              positions.dimensions.count == 2 else {
            throw VisionProjectorError.missingTensor("v.position_embd.weight")
        }
        let count = positions.dimensions[1]
        let side = Int(Double(count).squareRoot().rounded())
        guard side * side == count else {
            throw VisionProjectorError.unsupported("\(count) position embeddings is not a square grid")
        }
        func triple(_ key: String, _ fallback: Float) -> SIMD3<Float> {
            guard let values = m[key]?.array?.compactMap({ $0.double }), values.count == 3 else {
                return SIMD3(repeating: fallback)
            }
            return SIMD3(Float(values[0]), Float(values[1]), Float(values[2]))
        }
        return VisionTowerConfig(
            hiddenSize: hidden,
            intermediateSize: try int("clip.vision.feed_forward_length"),
            heads: heads,
            depth: try int("clip.vision.block_count"),
            patchSize: patch,
            spatialMergeSize: merge,
            projectionDim: try int("clip.vision.projection_dim"),
            positionGridSide: side,
            layerNormEpsilon: Float(m["clip.vision.attention.layer_norm_epsilon"]?.double ?? 1e-6),
            imageMean: triple("clip.vision.image_mean", 0.5),
            imageStd: triple("clip.vision.image_std", 0.5),
            ropeTheta: 10_000)
    }
}
