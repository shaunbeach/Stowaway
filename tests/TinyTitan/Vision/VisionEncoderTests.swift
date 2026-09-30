import Foundation
import Metal
import Testing
@testable import TinyTitan
import TinyTitanValidationSupport

/// The vision tower without a real mmproj: a small synthetic tower written as
/// a GGUF, run on the GPU and against a double-precision CPU transcription of
/// transformers' `Qwen3VLVisionModel`. The real 35B tower is checked against
/// transformers itself by `VisionEncoderLiveTests` + `tools/vision_reference.py`.
@Suite struct VisionEncoderTests {
    // MARK: - Synthetic tower

    struct Tower {
        let hidden = 128, heads = 2, ffn = 96, depth = 2, projection = 64
        let patch = 16, merge = 2, side = 4
        var tensors: [(name: String, dims: [Int], type: UInt32, values: [Float])] = []

        init(seed: UInt64, matrixType: UInt32) {
            var rng = SeedTree(seed).key("tower")
            func add(_ name: String, _ dims: [Int], _ scale: Float, type: UInt32 = 0, offset: Float = 0) {
                let n = dims.reduce(1, *)
                tensors.append((name, dims, type, (0..<n).map { _ in rng.uniform(-scale, scale) + offset }))
            }
            add("v.patch_embd.weight", [patch, patch, 3, hidden], 0.03)
            add("v.patch_embd.weight.1", [patch, patch, 3, hidden], 0.03)
            add("v.patch_embd.bias", [hidden], 0.1)
            add("v.position_embd.weight", [hidden, side * side], 0.5)
            for i in 0..<depth {
                let p = "v.blk.\(i)."
                add(p + "ln1.weight", [hidden], 0.2, offset: 1)
                add(p + "ln1.bias", [hidden], 0.1)
                add(p + "ln2.weight", [hidden], 0.2, offset: 1)
                add(p + "ln2.bias", [hidden], 0.1)
                add(p + "attn_qkv.weight", [hidden, 3 * hidden], 0.15, type: matrixType)
                add(p + "attn_qkv.bias", [3 * hidden], 0.1)
                add(p + "attn_out.weight", [hidden, hidden], 0.15, type: matrixType)
                add(p + "attn_out.bias", [hidden], 0.1)
                add(p + "ffn_up.weight", [hidden, ffn], 0.15, type: matrixType)
                add(p + "ffn_up.bias", [ffn], 0.1)
                add(p + "ffn_down.weight", [ffn, hidden], 0.15, type: matrixType)
                add(p + "ffn_down.bias", [hidden], 0.1)
            }
            add("v.post_ln.weight", [hidden], 0.2, offset: 1)
            add("v.post_ln.bias", [hidden], 0.1)
            add("mm.0.weight", [4 * hidden, 4 * hidden], 0.08, type: matrixType)
            add("mm.0.bias", [4 * hidden], 0.1)
            add("mm.2.weight", [4 * hidden, projection], 0.08, type: matrixType)
            add("mm.2.bias", [projection], 0.1)
        }

        /// The values a kernel actually reads: bf16/f16 matrices are rounded.
        func value(_ name: String) -> [Float] {
            let t = tensors.first { $0.name == name }!
            switch t.type {
            case 30: return t.values.map { Float(bitPattern: $0.bitPattern & 0xFFFF_0000) }
            case 1: return t.values.map { Float(Float16($0)) }
            default: return t.values
            }
        }

        func gguf(projectorType: String = "qwen3vl_merger") -> Data {
            var out = GGUFWriter()
            out.header(tensorCount: tensors.count, metadataCount: 13)
            out.kv("general.architecture", string: "clip")
            out.kv("clip.has_vision_encoder", bool: true)
            out.kv("clip.projector_type", string: projectorType)
            out.kv("clip.vision.embedding_length", u32: hidden)
            out.kv("clip.vision.feed_forward_length", u32: ffn)
            out.kv("clip.vision.block_count", u32: depth)
            out.kv("clip.vision.attention.head_count", u32: heads)
            out.kv("clip.vision.patch_size", u32: patch)
            out.kv("clip.vision.spatial_merge_size", u32: merge)
            out.kv("clip.vision.projection_dim", u32: projection)
            out.kv("clip.vision.attention.layer_norm_epsilon", f32: 1e-6)
            out.kv("clip.vision.image_mean", floats: [0.5, 0.5, 0.5])
            out.kv("clip.vision.image_std", floats: [0.5, 0.5, 0.5])
            return out.finish(tensors: tensors)
        }
    }

    struct GGUFWriter {
        var data = Data()
        mutating func u32(_ v: UInt32) { withUnsafeBytes(of: v.littleEndian) { data.append(contentsOf: $0) } }
        mutating func u64(_ v: UInt64) { withUnsafeBytes(of: v.littleEndian) { data.append(contentsOf: $0) } }
        mutating func str(_ s: String) { u64(UInt64(s.utf8.count)); data.append(contentsOf: Array(s.utf8)) }
        mutating func header(tensorCount: Int, metadataCount: Int) {
            u32(0x4655_4747); u32(3); u64(UInt64(tensorCount)); u64(UInt64(metadataCount))
        }
        mutating func kv(_ k: String, string: String) { str(k); u32(8); str(string) }
        mutating func kv(_ k: String, bool: Bool) { str(k); u32(7); data.append(bool ? 1 : 0) }
        mutating func kv(_ k: String, u32 v: Int) { str(k); u32(4); u32(UInt32(v)) }
        mutating func kv(_ k: String, f32 v: Float) { str(k); u32(6); u32(v.bitPattern) }
        mutating func kv(_ k: String, floats: [Float]) {
            str(k); u32(9); u32(6); u64(UInt64(floats.count))
            for f in floats { u32(f.bitPattern) }
        }
        mutating func finish(tensors: [(name: String, dims: [Int], type: UInt32, values: [Float])]) -> Data {
            var payload = Data()
            for t in tensors {
                while payload.count % 32 != 0 { payload.append(0) }
                str(t.name); u32(UInt32(t.dims.count))
                for d in t.dims { u64(UInt64(d)) }
                u32(t.type); u64(UInt64(payload.count))
                for v in t.values {
                    switch t.type {
                    case 30: withUnsafeBytes(of: UInt16(v.bitPattern >> 16).littleEndian) { payload.append(contentsOf: $0) }
                    case 1: withUnsafeBytes(of: Float16(v).bitPattern.littleEndian) { payload.append(contentsOf: $0) }
                    default: withUnsafeBytes(of: v.bitPattern.littleEndian) { payload.append(contentsOf: $0) }
                    }
                }
            }
            while data.count % 32 != 0 { data.append(0) }
            return data + payload
        }
    }

    private static func write(_ data: Data) throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("tinytitan-vision-\(UUID().uuidString).gguf")
        try data.write(to: url)
        return url
    }

    // MARK: - CPU reference (transformers' Qwen3VLVisionModel, float64)

    static func reference(_ t: Tower, _ image: PreprocessedImage) -> [Double] {
        let n = image.patchCount, d = t.hidden, hd = d / t.heads
        func linear(_ x: [Double], rows: Int, _ w: [Float], _ b: [Float], out: Int, inp: Int) -> [Double] {
            var y = [Double](repeating: 0, count: rows * out)
            for r in 0..<rows { for o in 0..<out {
                var s = Double(b[o])
                for i in 0..<inp { s += x[r * inp + i] * Double(w[o * inp + i]) }
                y[r * out + o] = s
            } }
            return y
        }
        func layerNorm(_ x: [Double], rows: Int, _ w: [Float], _ b: [Float]) -> [Double] {
            var y = x
            for r in 0..<rows {
                let row = x[(r * d)..<((r + 1) * d)]
                let mean = row.reduce(0, +) / Double(d)
                let variance = row.map { ($0 - mean) * ($0 - mean) }.reduce(0, +) / Double(d)
                for i in 0..<d {
                    y[r * d + i] = (x[r * d + i] - mean) / (variance + 1e-6).squareRoot() * Double(w[i]) + Double(b[i])
                }
            }
            return y
        }
        // Patch embedding: both frames see the same pixels.
        let w0 = t.value("v.patch_embd.weight"), w1 = t.value("v.patch_embd.weight.1")
        let pix = image.patches.map { Double($0) }
        var h = linear(pix, rows: n, zip(w0, w1).map { $0 + $1 }, t.value("v.patch_embd.bias"),
                       out: d, inp: 3 * t.patch * t.patch)
        // Bilinear position embedding, corners aligned.
        let table = t.value("v.position_embd.weight")
        func axis(_ count: Int, _ i: Int) -> (Int, Int, Double) {
            let x = count == 1 ? 0 : Double(i) * Double(t.side - 1) / Double(count - 1)
            let lo = Int(x.rounded(.down))
            return (lo, min(lo + 1, t.side - 1), x - Double(lo))
        }
        for (p, c) in image.coordinates.enumerated() {
            let (r0, r1, fr) = axis(image.gridHeight, Int(c.x))
            let (c0, c1, fc) = axis(image.gridWidth, Int(c.y))
            for i in 0..<d {
                func e(_ r: Int, _ cc: Int) -> Double { Double(table[(r * t.side + cc) * d + i]) }
                h[p * d + i] += e(r0, c0) * (1 - fr) * (1 - fc) + e(r0, c1) * (1 - fr) * fc
                    + e(r1, c0) * fr * (1 - fc) + e(r1, c1) * fr * fc
            }
        }
        for b in 0..<t.depth {
            let p = "v.blk.\(b)."
            let x = layerNorm(h, rows: n, t.value(p + "ln1.weight"), t.value(p + "ln1.bias"))
            var qkv = linear(x, rows: n, t.value(p + "attn_qkv.weight"), t.value(p + "attn_qkv.bias"), out: 3 * d, inp: d)
            // 2D rotary on q and k: first quarter of frequencies by row, next by column.
            for (tok, c) in image.coordinates.enumerated() {
                for part in 0..<2 { for head in 0..<t.heads {
                    let base = tok * 3 * d + part * d + head * hd
                    let old = Array(qkv[base..<(base + hd)])
                    for i in 0..<hd {
                        let j = i % (hd / 2)
                        let quarter = hd / 4
                        let coord = Double(j < quarter ? c.x : c.y)
                        let angle = coord / pow(10_000, Double(2 * (j % quarter)) / Double(hd / 2))
                        let rotated = i < hd / 2 ? -old[i + hd / 2] : old[i - hd / 2]
                        qkv[base + i] = old[i] * cos(angle) + rotated * sin(angle)
                    }
                } }
            }
            var attended = [Double](repeating: 0, count: n * d)
            for head in 0..<t.heads { for q in 0..<n {
                var scores = (0..<n).map { k -> Double in
                    var s = 0.0
                    for i in 0..<hd { s += qkv[q * 3 * d + head * hd + i] * qkv[k * 3 * d + d + head * hd + i] }
                    return s / Double(hd).squareRoot()
                }
                let m = scores.max()!
                scores = scores.map { exp($0 - m) }
                let z = scores.reduce(0, +)
                for i in 0..<hd {
                    var s = 0.0
                    for k in 0..<n { s += scores[k] / z * qkv[k * 3 * d + 2 * d + head * hd + i] }
                    attended[q * d + head * hd + i] = s
                }
            } }
            let o = linear(attended, rows: n, t.value(p + "attn_out.weight"), t.value(p + "attn_out.bias"), out: d, inp: d)
            for i in 0..<(n * d) { h[i] += o[i] }
            let x2 = layerNorm(h, rows: n, t.value(p + "ln2.weight"), t.value(p + "ln2.bias"))
            let up = linear(x2, rows: n, t.value(p + "ffn_up.weight"), t.value(p + "ffn_up.bias"), out: t.ffn, inp: d)
                .map { 0.5 * $0 * (1 + tanh(0.7978845608028654 * ($0 + 0.044715 * $0 * $0 * $0))) }
            let down = linear(up, rows: n, t.value(p + "ffn_down.weight"), t.value(p + "ffn_down.bias"), out: d, inp: t.ffn)
            for i in 0..<(n * d) { h[i] += down[i] }
        }
        let normed = layerNorm(h, rows: n, t.value("v.post_ln.weight"), t.value("v.post_ln.bias"))
        let merged = n / 4
        let m1 = linear(normed, rows: merged, t.value("mm.0.weight"), t.value("mm.0.bias"), out: 4 * d, inp: 4 * d)
            .map { 0.5 * $0 * (1 + erf($0 / 2.0.squareRoot())) }
        return linear(m1, rows: merged, t.value("mm.2.weight"), t.value("mm.2.bias"), out: t.projection, inp: 4 * d)
    }

    private static func image(_ t: Tower, gridHeight: Int, gridWidth: Int, seed: UInt64) throws -> PreprocessedImage {
        var rng = SeedTree(seed).key("pixels")
        let rgba = (0..<(gridHeight * t.patch * gridWidth * t.patch * 4)).map { _ in UInt8(rng.uniform(0, 255.99)) }
        let file = try GGUFFile(data: t.gguf())
        return VisionImagePreprocessor.patchify(rgba: rgba, width: gridWidth * t.patch,
                                                height: gridHeight * t.patch,
                                                config: try VisionProjector.readConfig(file))
    }

    // MARK: - Tests

    @Test(arguments: [(UInt32(30), "bf16"), (UInt32(1), "f16"), (UInt32(0), "f32")])
    func encoderMatchesReference(_ matrixType: UInt32, _ label: String) throws {
        let tower = Tower(seed: 0x7A11, matrixType: matrixType)
        let url = try Self.write(tower.gguf())
        defer { try? FileManager.default.removeItem(at: url) }
        let context = try MetalContext()
        let projector = try VisionProjector(url: url, device: context.device)
        let encoder = try VisionEncoder(projector: projector, context: context)
        // A non-square grid, and more patches than one attention tile (32).
        let pre = try Self.image(tower, gridHeight: 6, gridWidth: 8, seed: 0x7A12)
        let output = try encoder.encode(pre)
        let count = pre.patchCount / 4 * tower.projection
        let pointer = output.contents().assumingMemoryBound(to: Float16.self)
        let actual = (0..<count).map { Double(pointer[$0]) }
        let expected = Self.reference(tower, pre)
        let diff = zip(actual, expected).map { ($0 - $1) * ($0 - $1) }.reduce(0, +).squareRoot()
        let norm = expected.map { $0 * $0 }.reduce(0, +).squareRoot()
        #expect(diff / norm < 1e-2, "\(label): relative L2 \(diff / norm)")
    }

    @Test func projectorRefusesOtherProjectors() throws {
        let tower = Tower(seed: 1, matrixType: 30)
        let url = try Self.write(tower.gguf(projectorType: "mlp"))
        defer { try? FileManager.default.removeItem(at: url) }
        #expect(throws: VisionProjectorError.self) {
            _ = try VisionProjector(url: url, device: MTLCreateSystemDefaultDevice()!)
        }
    }

    @Test func ggufHeaderRoundTrips() throws {
        let tower = Tower(seed: 2, matrixType: 30)
        let file = try GGUFFile(data: tower.gguf())
        #expect(file.metadata["clip.projector_type"]?.string == "qwen3vl_merger")
        #expect(file.metadata["clip.vision.image_mean"]?.array?.count == 3)
        #expect(file.tensors["mm.2.weight"]?.dimensions == [512, 64])
        #expect(file.tensors["mm.2.weight"]?.type == .bf16)
        #expect(file.dataOffset % 32 == 0)
        #expect(throws: GGUFFile.ReadError.self) { _ = try GGUFFile(data: Data("GGUF".utf8)) }
        #expect(throws: GGUFFile.ReadError.notGGUF) { _ = try GGUFFile(data: Data(repeating: 0, count: 64)) }
    }

    // MARK: - Preprocessing

    /// Expected sizes are transformers' `smart_resize(h, w, 32, min, max)`,
    /// including Python's round-half-to-even (592 -> 576, 720 -> 704).
    @Test func smartResizeMatchesTransformers() throws {
        let cases: [(Int, Int, Int, Int, Int, Int)] = [
            (480, 640, 65_536, 1_048_576, 480, 640),
            (2160, 3840, 65_536, 1_048_576, 768, 1344),
            (100, 100, 1_048_576, 1_048_576, 1024, 1024),
            (48, 1000, 65_536, 1_048_576, 64, 1184),
            (3000, 500, 65_536, 1_048_576, 2496, 416),
            (592, 720, 65_536, 1_048_576, 576, 704),
            (16, 3000, 65_536, 16_777_216, 32, 3520),
        ]
        for (h, w, lo, hi, eh, ew) in cases {
            let size = try VisionImagePreprocessor.smartResize(
                height: h, width: w, factor: 32,
                limits: VisionImagePreprocessor.Limits(minPixels: lo, maxPixels: hi))
            #expect(size.height == eh && size.width == ew, "\(h)x\(w) -> \(size), expected \(eh)x\(ew)")
        }
        #expect(throws: VisionImagePreprocessor.PreprocessError.self) {
            _ = try VisionImagePreprocessor.smartResize(
                height: 1, width: 300, factor: 32,
                limits: VisionImagePreprocessor.Limits(minPixels: 1, maxPixels: 1 << 20))
        }
    }

    /// Patches come in 2x2 merge blocks, blocks row-major, and each patch is
    /// channel-major with (x - 0.5) / 0.5 normalization.
    @Test func patchifyOrdersPatchesByMergeBlock() throws {
        let tower = Tower(seed: 3, matrixType: 30)
        let config = try VisionProjector.readConfig(try GGUFFile(data: tower.gguf()))
        let width = 64, height = 32  // 4 x 2 patches: two merge blocks
        var rgba = [UInt8](repeating: 0, count: width * height * 4)
        for y in 0..<height { for x in 0..<width {
            let i = (y * width + x) * 4
            rgba[i] = UInt8(x / 16 * 60)        // red: patch column
            rgba[i + 1] = UInt8(y / 16 * 200)   // green: patch row
            rgba[i + 2] = 255
        } }
        let pre = VisionImagePreprocessor.patchify(rgba: rgba, width: width, height: height, config: config)
        #expect(pre.gridHeight == 2 && pre.gridWidth == 4)
        let order: [SIMD2<Int32>] = [SIMD2(0, 0), SIMD2(0, 1), SIMD2(1, 0), SIMD2(1, 1),
                                     SIMD2(0, 2), SIMD2(0, 3), SIMD2(1, 2), SIMD2(1, 3)]
        #expect(pre.coordinates == order)
        for (index, c) in order.enumerated() {
            let base = index * config.patchPixels
            let red = Float(pre.patches[base]), green = Float(pre.patches[base + 256])
            let blue = Float(pre.patches[base + 512])
            #expect(abs(red - (Float(c.y) * 60 / 255 - 0.5) / 0.5) < 2e-3)
            #expect(abs(green - (Float(c.x) * 200 / 255 - 0.5) / 0.5) < 2e-3)
            #expect(abs(blue - 1) < 1e-3)
        }
    }
}
