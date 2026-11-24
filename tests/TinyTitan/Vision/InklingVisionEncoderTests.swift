import Foundation
import Metal
import Testing
@testable import TinyTitan
import TinyTitanValidationSupport

/// Inkling 2's tower without a real mmproj: a small synthetic one written as a
/// GGUF, run on the GPU and against a double-precision CPU transcription of
/// transformers' `Inkling2VisionModel`. The real tower is checked by
/// `InklingVisionEncoderLiveTests` + `tools/vision_reference.py --inkling`.
@Suite struct InklingVisionEncoderTests {
    struct Tower {
        let hidden = 128, heads = 2, ffn = 96, depth = 2, projHidden = 192, projection = 64
        let patch = 4, side = 4
        var tensors: [(name: String, dims: [Int], type: UInt32, values: [Float])] = []

        init(seed: UInt64) {
            var rng = SeedTree(seed).key("inkling-tower")
            func add(_ name: String, _ dims: [Int], _ scale: Float, type: UInt32 = 0, offset: Float = 0) {
                let n = dims.reduce(1, *)
                tensors.append((name, dims, type, (0..<n).map { _ in rng.uniform(-scale, scale) + offset }))
            }
            add("v.patch_embd.weight", [patch, patch, 3, hidden], 0.1, type: 1)
            add("v.position_embd.weight", [hidden, side * side], 0.5)
            add("v.class_embd", [hidden], 0.5)
            add("v.class_position_embd.weight", [hidden], 0.5)
            add("v.pre_ln.weight", [hidden], 0.2, offset: 1)
            add("v.pre_ln.bias", [hidden], 0.1)
            for i in 0..<depth {
                let p = "v.blk.\(i)."
                for ln in ["ln1", "ln2"] {
                    add(p + ln + ".weight", [hidden], 0.2, offset: 1)
                    add(p + ln + ".bias", [hidden], 0.1)
                }
                for name in ["attn_q", "attn_k", "attn_v", "attn_out"] {
                    add(p + name + ".weight", [hidden, hidden], 0.15, type: 1)
                    add(p + name + ".bias", [hidden], 0.1)
                }
                add(p + "ffn_up.weight", [hidden, ffn], 0.15, type: 1)
                add(p + "ffn_up.bias", [ffn], 0.1)
                add(p + "ffn_down.weight", [ffn, hidden], 0.15, type: 1)
                add(p + "ffn_down.bias", [hidden], 0.1)
                add(p + "ls1.weight", [hidden], 0.3, offset: 0.5)
                add(p + "ls2.weight", [hidden], 0.3, offset: 0.5)
            }
            add("mm.1.weight", [4 * hidden, projHidden], 0.08, type: 1)
            add("mm.2.weight", [projHidden, projection], 0.08, type: 1)
        }

        func value(_ name: String) -> [Float] {
            let t = tensors.first { $0.name == name }!
            return t.type == 1 ? t.values.map { Float(Float16($0)) } : t.values
        }

        func gguf(type: String = "inkling2v", extra: [(String, [Int])] = []) -> Data {
            var w = VisionEncoderTests.GGUFWriter()
            let all = tensors + extra.map { ($0.0, $0.1, UInt32(0), [Float](repeating: 0, count: $0.1.reduce(1, *))) }
            w.header(tensorCount: all.count, metadataCount: 10)
            w.kv("general.architecture", string: "clip")
            w.kv("clip.vision.projector_type", string: type)
            w.kv("clip.vision.embedding_length", u32: hidden)
            w.kv("clip.vision.feed_forward_length", u32: ffn)
            w.kv("clip.vision.block_count", u32: depth)
            w.kv("clip.vision.attention.head_count", u32: heads)
            w.kv("clip.vision.patch_size", u32: patch)
            w.kv("clip.vision.projection_dim", u32: projection)
            w.kv("clip.vision.spatial_merge_size", u32: 2)
            w.kv("clip.vision.attention.layer_norm_epsilon", f32: 1e-5)
            return w.finish(tensors: all)
        }
    }

    private static func write(_ data: Data) throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("tinytitan-inkling-vision-\(UUID().uuidString).gguf")
        try data.write(to: url)
        return url
    }

    private static func config() throws -> InklingVisionConfig {
        try InklingVisionProjector.readConfig(GGUFFile(data: Tower(seed: 1).gguf()))
    }

    // MARK: - CPU reference

    private static func linear(_ x: [Double], rows: Int, _ w: [Float], _ b: [Float]?, out: Int, inp: Int) -> [Double] {
        var y = [Double](repeating: 0, count: rows * out)
        for r in 0..<rows { for o in 0..<out {
            var s = Double(b?[o] ?? 0)
            for i in 0..<inp { s += x[r * inp + i] * Double(w[o * inp + i]) }
            y[r * out + o] = s
        } }
        return y
    }

    private static func layerNorm(_ x: [Double], rows: Int, _ w: [Float], _ b: [Float]) -> [Double] {
        let d = w.count
        var y = x
        for r in 0..<rows {
            let row = x[(r * d)..<((r + 1) * d)]
            let mean = row.reduce(0, +) / Double(d)
            let variance = row.map { ($0 - mean) * ($0 - mean) }.reduce(0, +) / Double(d)
            for i in 0..<d {
                y[r * d + i] = (x[r * d + i] - mean) / (variance + 1e-5).squareRoot() * Double(w[i]) + Double(b[i])
            }
        }
        return y
    }

    private static func gelu(_ x: [Double]) -> [Double] {
        x.map { 0.5 * $0 * (1 + erf($0 / 2.0.squareRoot())) }
    }

    private static func embed(_ t: Tower, _ image: PreprocessedImage) -> [Double] {
        let n = image.patchCount, d = t.hidden
        var h = linear(image.patches.map(Double.init), rows: n, t.value("v.patch_embd.weight"), nil,
                       out: d, inp: 3 * t.patch * t.patch)
        let table = t.value("v.position_embd.weight")
        func taps(_ count: Int, _ i: Int) -> [(Int, Double)] {
            let x = (Double(i) + 0.5) * Double(t.side) / Double(count) - 0.5
            let floor = x.rounded(.down)
            return [0, 1].map { (min(max(Int(floor) + $0, 0), t.side - 1), 1 - abs(x - floor - Double($0))) }
        }
        for (p, c) in image.coordinates.enumerated() {
            for (r, wr) in taps(image.gridHeight, Int(c.x)) { for (cc, wc) in taps(image.gridWidth, Int(c.y)) {
                for i in 0..<d { h[p * d + i] += Double(table[(r * t.side + cc) * d + i]) * wr * wc }
            } }
        }
        let cls = zip(t.value("v.class_embd"), t.value("v.class_position_embd.weight")).map { Double($0) + Double($1) }
        return layerNorm(cls + h, rows: n + 1, t.value("v.pre_ln.weight"), t.value("v.pre_ln.bias"))
    }

    private static func attend(_ t: Tower, _ x: [Double], block p: String, coordinates: [SIMD2<Int32>]) -> [Double] {
        let d = t.hidden, hd = d / t.heads, rows = coordinates.count
        var qkv = ["attn_q", "attn_k", "attn_v"].map {
            linear(x, rows: rows, t.value(p + $0 + ".weight"), t.value(p + $0 + ".bias"), out: d, inp: d)
        }
        // Pair (2j, 2j + 1) turns by the column for the first half of the
        // pairs and by the row for the second.
        for part in 0..<2 { for (tok, c) in coordinates.enumerated() { for head in 0..<t.heads {
            for j in 0..<(hd / 2) {
                let coord = Double(j < hd / 4 ? c.y : c.x)
                let angle = coord / pow(10_000, Double(2 * (j % (hd / 4))) / Double(hd / 2))
                let base = tok * d + head * hd + 2 * j
                let (a, b) = (qkv[part][base], qkv[part][base + 1])
                qkv[part][base] = a * cos(angle) - b * sin(angle)
                qkv[part][base + 1] = b * cos(angle) + a * sin(angle)
            }
        } } }
        var out = [Double](repeating: 0, count: rows * d)
        for head in 0..<t.heads { for q in 0..<rows {
            var scores = (0..<rows).map { k -> Double in
                var s = 0.0
                for i in 0..<hd { s += qkv[0][q * d + head * hd + i] * qkv[1][k * d + head * hd + i] }
                return s / Double(hd).squareRoot()
            }
            let m = scores.max()!
            scores = scores.map { exp($0 - m) }
            let z = scores.reduce(0, +)
            for i in 0..<hd {
                var s = 0.0
                for k in 0..<rows { s += scores[k] / z * qkv[2][k * d + head * hd + i] }
                out[q * d + head * hd + i] = s
            }
        } }
        return linear(out, rows: rows, t.value(p + "attn_out.weight"), t.value(p + "attn_out.bias"), out: d, inp: d)
    }

    static func reference(_ t: Tower, _ image: PreprocessedImage) -> [Double] {
        let d = t.hidden, rows = image.patchCount + 1
        var h = embed(t, image)
        let coordinates = [SIMD2<Int32>(0, 0)] + image.coordinates.map { $0 &+ SIMD2<Int32>(1, 1) }
        func add(_ y: [Double], _ scale: String) {
            let gamma = t.value(scale)
            for i in 0..<h.count { h[i] += Double(gamma[i % d]) * y[i] }
        }
        for b in 0..<t.depth {
            let p = "v.blk.\(b)."
            let x = layerNorm(h, rows: rows, t.value(p + "ln1.weight"), t.value(p + "ln1.bias"))
            add(attend(t, x, block: p, coordinates: coordinates), p + "ls1.weight")
            let x2 = layerNorm(h, rows: rows, t.value(p + "ln2.weight"), t.value(p + "ln2.bias"))
            let up = gelu(linear(x2, rows: rows, t.value(p + "ffn_up.weight"), t.value(p + "ffn_up.bias"), out: t.ffn, inp: d))
            add(linear(up, rows: rows, t.value(p + "ffn_down.weight"), t.value(p + "ffn_down.bias"), out: d, inp: t.ffn),
                p + "ls2.weight")
        }
        let tokens = image.patchCount / 4
        let m1 = gelu(linear(Array(h[d...]), rows: tokens, t.value("mm.1.weight"), nil, out: t.projHidden, inp: 4 * d))
        return linear(m1, rows: tokens, t.value("mm.2.weight"), nil, out: t.projection, inp: t.projHidden)
    }

    // MARK: - Tests

    @Test func encoderMatchesReference() throws {
        let tower = Tower(seed: 0x1A2B)
        let url = try Self.write(tower.gguf())
        defer { try? FileManager.default.removeItem(at: url) }
        let context = try MetalContext()
        let projector = try InklingVisionProjector(url: url, device: context.device)
        let encoder = try InklingVisionEncoder(projector: projector, context: context)
        var rng = SeedTree(0x1A2C).key("pixels")
        // 45x21 pixels pad to 6 x 3 blocks: non-square, padded on both axes,
        // and more rows than one attention tile.
        let rgba = (0..<(45 * 21 * 4)).map { $0 % 4 == 3 ? UInt8(255) : UInt8(rng.uniform(0, 255.99)) }
        let plan = try InklingImagePreprocessor.plan(width: 45, height: 21, config: projector.config, maxTokens: 99)
        let pre = InklingImagePreprocessor.patchify(rgba: rgba, plan: plan, config: projector.config)
        #expect(pre.gridHeight == 6 && pre.gridWidth == 12)
        let output = try encoder.encode(pre)
        let count = pre.patchCount / 4 * tower.projection
        let pointer = output.contents().assumingMemoryBound(to: Float16.self)
        let expected = Self.reference(tower, pre)
        let diff = (0..<count).map { (Double(pointer[$0]) - expected[$0]) * (Double(pointer[$0]) - expected[$0]) }
            .reduce(0, +).squareRoot()
        let norm = expected.map { $0 * $0 }.reduce(0, +).squareRoot()
        #expect(diff / norm < 1e-2, "relative L2 \(diff / norm)")
    }

    @Test func refusesOtherProjectors() throws {
        let tower = Tower(seed: 2)
        let device = MTLCreateSystemDefaultDevice()!
        for data in [tower.gguf(type: "qwen3vl_merger"), tower.gguf(extra: [("mm.1.bias", [tower.projHidden])])] {
            let url = try Self.write(data)
            defer { try? FileManager.default.removeItem(at: url) }
            #expect(throws: VisionProjectorError.self) { _ = try InklingVisionProjector(url: url, device: device) }
        }
        let ours = try Self.write(tower.gguf())
        defer { try? FileManager.default.removeItem(at: ours) }
        #expect(InklingVisionProjector.isInkling(ours))
    }

    /// Never scaled up, padded to whole blocks, scaled down only past the cap.
    @Test func planPadsAndCaps() throws {
        let config = InklingVisionConfig(
            hiddenSize: 1024, intermediateSize: 4096, heads: 16, depth: 23, patchSize: 20, mergeSize: 2,
            projectionHidden: 4096, projectionDim: 2304, positionGridSide: 32, ropeTheta: 10_000,
            layerNormEpsilon: 1e-5, imageMean: SIMD3(repeating: 0.5), imageStd: SIMD3(repeating: 0.5))
        func plan(_ w: Int, _ h: Int, _ cap: Int = 1296) throws -> InklingImagePreprocessor.Plan {
            try InklingImagePreprocessor.plan(width: w, height: h, config: config, maxTokens: cap)
        }
        let hd = try plan(1920, 1080)
        #expect(hd == InklingImagePreprocessor.Plan(width: 1920, height: 1080, rows: 27, columns: 48))
        let tiny = try plan(1, 1)
        #expect(tiny == InklingImagePreprocessor.Plan(width: 1, height: 1, rows: 1, columns: 1))
        let odd = try plan(653, 417)
        #expect(odd.rows == 11 && odd.columns == 17 && odd.width == 653)
        for (w, h) in [(3420, 2224), (8000, 60), (60, 8000), (1921, 1081)] {
            let p = try plan(w, h)
            #expect(p.rows * p.columns <= 1296, "\(w)x\(h) -> \(p)")
            #expect(p.width <= w && p.height <= h)
        }
        let retina = try plan(3420, 2224)
        #expect(retina.rows * retina.columns > 1200)
        #expect(abs(Double(retina.width) / Double(retina.height) - 3420.0 / 2224.0) < 0.01)
        #expect(throws: VisionImagePreprocessor.PreprocessError.self) { _ = try plan(5000, 20) }
        #expect(throws: VisionImagePreprocessor.PreprocessError.self) { _ = try plan(0, 20) }
    }

    /// Padding is -1 on the 0-255 scale; transparent pixels show the
    /// processor's 8-pixel checkerboard, opaque ones are untouched.
    @Test func patchifyPadsAndComposites() throws {
        let config = try Self.config()  // 4-pixel patches, 8-pixel tokens
        let plan = try InklingImagePreprocessor.plan(width: 10, height: 8, config: config, maxTokens: 9)
        #expect(plan.rows == 1 && plan.columns == 2)
        // Opaque 100, except column 9, which is transparent.
        let rgba = (0..<80).flatMap { $0 % 10 == 9 ? [UInt8](repeating: 0, count: 4) : [100, 100, 100, 255] }
        let pre = InklingImagePreprocessor.patchify(rgba: rgba, plan: plan, config: config)
        #expect(pre.coordinates[4] == SIMD2(0, 2) && pre.coordinates[2] == SIMD2(1, 0))
        func value(_ v: Float) -> Float16 { Float16((v / 255 - 0.5) / 0.5) }
        let patch = 4 * 48  // the second token's first patch: pixel columns 8...11
        #expect(abs(pre.patches[patch] - value(100)) < 2e-3)
        #expect(abs(pre.patches[patch + 1] - value(153)) < 2e-3)  // x 9, y 0: odd square
        #expect(abs(pre.patches[patch + 2] - value(-1)) < 2e-3)
    }

    /// Text and images become the template's parts, in order, without empty
    /// text; plain text stays a string.
    @Test func contentPartsSplitOnTheMarker() throws {
        let m = GFTokenizer.inklingImageMarker
        #expect(GFTokenizer.inklingContentParts("hello") == nil)
        #expect(GFTokenizer.inklingContentParts(nil) == nil)
        func summary(_ text: String) -> [String] {
            (GFTokenizer.inklingContentParts(text) ?? []).map { part in
                part["type"] as? String == "image" ? "IMG" : (part["text"] as? String ?? "?")
            }
        }
        #expect(summary("a \(m) b") == ["a ", "IMG", " b"])
        #expect(summary(m) == ["IMG"])
        #expect(summary("\(m)\(m)x") == ["IMG", "IMG", "x"])
    }
}
