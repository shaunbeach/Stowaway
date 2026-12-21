import Foundation
import Metal
import Testing
import TinyTitanFormat

@testable import TinyTitan
@testable import TinyTitanRepackCore

/// The Metal drafter against a CPU reference written from the spec
/// (docs/studies/qwen4-dflash.md, "The forward pass"; benchmark/dflash/dflash_reference.py),
/// on a toy drafter: hidden 256, one head of 128 per KV head, a window of 16
/// so the rings wrap, random 8-bit weights. No model is loaded.
@Suite(.serialized) struct DFlashDrafterTests {
    static let D = 256, H = 2, KV = 1, hd = 128, F = 256, L = 2, B = 8, window = 16
    static let vocab = 64, rank = 64, group = 16, taps = [1, 2]

    struct Rng {
        var state: UInt64
        mutating func next() -> UInt64 { state &+= 0x9E3779B97F4A7C15; var z = state
            z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9; z = (z ^ (z >> 27)) &* 0x94D049BB133111EB; return z ^ (z >> 31) }
        mutating func unit() -> Float { Float(next() >> 40) / Float(1 << 24) }
    }

    static func manifest(files: [String: DFlashManifestV1.FileEntry]) -> DFlashManifestV1 {
        DFlashManifestV1(modelID: "toy", hiddenSize: D, numLayers: L, numHeads: H, numKVHeads: KV, headDim: hd,
                         ffnIntermediate: F, ropeTheta: 1e4, rmsEps: 1e-6, blockSize: B, convTaps: 2,
                         convGroupSize: group, selectorRank: rank, selectorTopK: 16, targetLayers: taps,
                         slidingWindow: window, causal: true, logitScale: 1, maskTokenID: vocab - 1, vocabSize: vocab,
                         target: .init(family: "qwen38flash", hiddenSize: D, vocabSize: vocab, minLayers: 3),
                         source: .init(fileName: "toy.gguf", size: 1, sha256: "00", name: nil), files: files)
    }

    /// 8-bit affine rows: codes, then per-64 bf16 scales and biases, and the
    /// floats they dequantize to (bf16-rounded as the GPU reads them).
    static func affine(rows: Int, cols: Int, magnitude: Float, rng: inout Rng)
        -> (codes: [UInt8], scales: [UInt16], biases: [UInt16], values: [Float]) {
        var codes = [UInt8](repeating: 0, count: rows * cols), scales: [UInt16] = [], biases: [UInt16] = []
        var values = [Float](repeating: 0, count: rows * cols)
        for g in 0..<(rows * cols / 64) {
            let s = Quantization.bf16Bits(magnitude / 64 * (0.5 + rng.unit()))
            let b = Quantization.bf16Bits(-128 * Quantization.bf16ToFloat(s))
            scales.append(s); biases.append(b)
            for i in 0..<64 {
                let c = UInt8(truncatingIfNeeded: rng.next() >> 56)
                codes[g * 64 + i] = c
                values[g * 64 + i] = Float(c) * Quantization.bf16ToFloat(s) + Quantization.bf16ToFloat(b)
            }
        }
        return (codes, scales, biases, values)
    }

    struct Toy {
        let dir: URL
        var mats: [String: [Float]] = [:]
        var vecs: [String: [Float]] = [:]
        let embed: [Float], head: [Float]
        let embedView: TensorView, headView: TensorView
    }

    /// lint:allow-long one fixture: every tensor written, and kept as floats.
    static func build(device: MTLDevice) throws -> Toy {
        var rng = Rng(state: 7)
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("dflash-toy-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let specs = manifest(files: [:]).expectedTensors()
        let (entries, size) = GGUFDFlashImporter.layout(specs)
        let indexSize = GTurboResidentIndexCodec.indexSize(names: entries.map(\.name))
        var file = try GTurboResidentIndexCodec.encode(entries: entries, residentSize: size - indexSize)
        file.append(Data(count: Int(size) - file.count))
        var mats: [String: [Float]] = [:], vecs: [String: [Float]] = [:]
        func put<T>(_ values: [T], at offset: UInt64) {
            values.withUnsafeBytes { raw in file.replaceSubrange(Int(offset)..<(Int(offset) + raw.count), with: raw) }
        }
        for (spec, entry) in zip(specs, entries) {
            switch spec.storage {
            case .affine8(let rows, let cols):
                let magnitude: Float = spec.name.contains("conv_proj") ? 0.05 : spec.name.hasPrefix("selector") ? 1 : 0.25
                let a = affine(rows: rows, cols: cols, magnitude: magnitude, rng: &rng)
                put(a.codes, at: entry.fileOffset); put(a.scales, at: entry.scaleOffset); put(a.biases, at: entry.biasOffset)
                mats[spec.name] = a.values
            case .fp32(let shape):
                let n = shape.reduce(1, *)
                let values: [Float] = spec.name.contains("conv_base")
                    ? (0..<n).map { i in (rng.unit() - 0.5) * 0.4 + (i % (2 * D) < D ? 0.6 : 0) }
                    : (0..<n).map { _ in 0.5 + rng.unit() }
                put(values, at: entry.fileOffset)
                vecs[spec.name] = values
            }
        }
        let sha = Sha256Verifier.hashData(file)
        let final = manifest(files: [DFlashManifestV1.weightsFileName: .init(size: UInt64(file.count), sha256: sha)])
        try final.encoded().write(to: dir.appendingPathComponent(DFlashManifestV1.fileName))
        try file.write(to: dir.appendingPathComponent(DFlashManifestV1.weightsFileName))
        // The target's embedding and head: one buffer, 8-bit rows.
        let e = affine(rows: vocab, cols: D, magnitude: 0.2, rng: &rng)
        let h = affine(rows: vocab, cols: D, magnitude: 1, rng: &rng)
        var blob = Data()
        func append<T>(_ v: [T]) -> UInt64 {
            let at = UInt64(blob.count); v.withUnsafeBytes { blob.append(contentsOf: $0) }
            blob.append(Data(count: (256 - blob.count % 256) % 256)); return at
        }
        let eo = append(e.codes), es = append(e.scales), eb = append(e.biases)
        let ho = append(h.codes), hs = append(h.scales), hb = append(h.biases)
        guard let buffer = blob.withUnsafeBytes({ device.makeBuffer(bytes: $0.baseAddress!, length: $0.count) }) else {
            throw ModelError.residentBufferWrapFailed
        }
        let shape = (UInt32(vocab), UInt32(D), UInt32(0), UInt32(0))
        let g = UInt64(vocab * D / 64 * 2)
        return Toy(dir: dir, mats: mats, vecs: vecs, embed: e.values, head: h.values,
                   embedView: TensorView(buffer: buffer, offset: eo, length: UInt64(vocab * D), scaleOffset: es,
                                         scaleLength: g, biasOffset: eb, biasLength: g, shape: shape, dtype: 0),
                   headView: TensorView(buffer: buffer, offset: ho, length: UInt64(vocab * D), scaleOffset: hs,
                                        scaleLength: g, biasOffset: hb, biasLength: g, shape: shape, dtype: 0))
    }

    // MARK: CPU reference

    static func matmul(_ x: [Float], rows: Int, _ w: [Float], n: Int, k: Int) -> [Float] {
        var y = [Float](repeating: 0, count: rows * n)
        for r in 0..<rows { for o in 0..<n {
            var s: Float = 0
            for i in 0..<k { s += x[r * k + i] * w[o * k + i] }
            y[r * n + o] = s
        } }
        return y
    }

    static func rms(_ x: [Float], width: Int, _ w: [Float]) -> [Float] {
        var y = x
        for r in 0..<(x.count / width) {
            var s: Double = 0
            for i in 0..<width { s += Double(x[r * width + i] * x[r * width + i]) }
            let scale = Float(1 / (s / Double(width) + 1e-6).squareRoot())
            for i in 0..<width { y[r * width + i] = x[r * width + i] * scale * w[i] }
        }
        return y
    }

    /// Per-head norm then NeoX rope; rows are positions `pos0 + row`.
    static func normRope(_ x: [Float], heads: Int, _ w: [Float], pos0: Int) -> [Float] {
        var y = rms(x, width: hd, w)
        let half = hd / 2
        for row in 0..<(x.count / (heads * hd)) { for h in 0..<heads { for i in 0..<half {
            let base = (row * heads + h) * hd
            let angle = Double(pos0 + row) * pow(1e4, -Double(2 * i) / Double(hd))
            let c = Float(cos(angle)), s = Float(sin(angle))
            let a = y[base + i], b = y[base + i + half]
            y[base + i] = a * c - b * s; y[base + i + half] = b * c + a * s
        } } }
        return y
    }

    static func conv(_ x: [Float], base: [Float], dyn: [Float], side: Int) -> [Float] {
        let G = D / group
        var y = [Float](repeating: 0, count: x.count)
        for t in 0..<B { for d in 0..<D { for tap in 0...min(t, 1) {
            let coef = base[(side * 2 + tap) * D + d] + dyn[t * 4 * G + side * 2 * G + tap * G + d / group]
            y[t * D + d] += coef * x[(t - tap) * D + d]
        } } }
        return y
    }

    /// lint:allow-long the reference block pass, operation for operation.
    static func draft(_ toy: Toy, taps tapRows: [[Float]], anchor p: Int, token: Int) -> (hidden: [Float], drafts: [Int]) {
        let m = toy.mats, v = toy.vecs
        let lo = max(0, p - (window - 1))
        let ctxTaps = Array(tapRows[lo..<p].joined())
        let c = rms(matmul(ctxTaps, rows: p - lo, m["fc.weight"]!, n: D, k: D * taps.count), width: D,
                    v["enc.output_norm.weight"]!)
        var residual = [Float](repeating: 0, count: B * D)
        for t in 0..<B {
            let id = t == 0 ? token : vocab - 1
            for d in 0..<D { residual[t * D + d] = toy.embed[id * D + d] }
        }
        for l in 0..<L {
            let b = "blk.\(l)."
            let ck = normRope(matmul(c, rows: p - lo, m[b + "attn_k.weight"]!, n: KV * hd, k: D), heads: KV,
                              v[b + "attn_k_norm.weight"]!, pos0: lo)
            let cv = matmul(c, rows: p - lo, m[b + "attn_v.weight"]!, n: KV * hd, k: D)
            let xa = rms(residual, width: D, v[b + "attn_norm.weight"]!)
            let dyn = matmul(xa, rows: B, m[b + "attn_conv_proj.weight"]!, n: 4 * D / group, k: D)
            let xc = conv(xa, base: v[b + "attn_conv_base"]!, dyn: dyn, side: 0)
            let q = normRope(matmul(xc, rows: B, m[b + "attn_q.weight"]!, n: H * hd, k: D), heads: H,
                             v[b + "attn_q_norm.weight"]!, pos0: p)
            let k = normRope(matmul(xc, rows: B, m[b + "attn_k.weight"]!, n: KV * hd, k: D), heads: KV,
                             v[b + "attn_k_norm.weight"]!, pos0: p)
            let vb = matmul(xc, rows: B, m[b + "attn_v.weight"]!, n: KV * hd, k: D)
            var attn = [Float](repeating: 0, count: B * H * hd)
            for i in 0..<B { for h in 0..<H {
                let kvh = h / (H / KV)
                var keys: [[Float]] = [], vals: [[Float]] = []
                let qlo = max(0, p + i - (window - 1))
                for j in qlo..<p {
                    keys.append(Array(ck[((j - lo) * KV + kvh) * hd..<((j - lo) * KV + kvh + 1) * hd]))
                    vals.append(Array(cv[((j - lo) * KV + kvh) * hd..<((j - lo) * KV + kvh + 1) * hd]))
                }
                for j in 0...i {
                    keys.append(Array(k[(j * KV + kvh) * hd..<(j * KV + kvh + 1) * hd]))
                    vals.append(Array(vb[(j * KV + kvh) * hd..<(j * KV + kvh + 1) * hd]))
                }
                let qv = q[(i * H + h) * hd..<(i * H + h + 1) * hd]
                let scores = keys.map { key in zip(qv, key).reduce(Float(0)) { $0 + $1.0 * $1.1 } / Float(hd).squareRoot() }
                let top = scores.max()!
                let e = scores.map { exp($0 - top) }, z = e.reduce(0, +)
                for d in 0..<hd { attn[(i * H + h) * hd + d] = zip(e, vals).reduce(Float(0)) { $0 + $1.0 * $1.1[d] } / z }
            } }
            let o = matmul(attn, rows: B, m[b + "attn_output.weight"]!, n: D, k: H * hd)
            let oc = conv(o, base: v[b + "attn_conv_base"]!, dyn: dyn, side: 1)
            for i in 0..<(B * D) { residual[i] += oc[i] }
            let xf = rms(residual, width: D, v[b + "ffn_norm.weight"]!)
            let dyn2 = matmul(xf, rows: B, m[b + "ffn_conv_proj.weight"]!, n: 4 * D / group, k: D)
            let xc2 = conv(xf, base: v[b + "ffn_conv_base"]!, dyn: dyn2, side: 0)
            let g = matmul(xc2, rows: B, m[b + "ffn_gate.weight"]!, n: F, k: D)
            let u = matmul(xc2, rows: B, m[b + "ffn_up.weight"]!, n: F, k: D)
            let a = zip(g, u).map { $0 / (1 + exp(-$0)) * $1 }
            let mo = matmul(a, rows: B, m[b + "ffn_down.weight"]!, n: D, k: F)
            let mc = conv(mo, base: v[b + "ffn_conv_base"]!, dyn: dyn2, side: 1)
            for i in 0..<(B * D) { residual[i] += mc[i] }
        }
        let hidden = rms(residual, width: D, v["output_norm.weight"]!)
        let rowsAfter = Array(hidden[D...])
        let logits = matmul(rowsAfter, rows: B - 1, toy.head, n: vocab, k: D)
        let hsel = matmul(rowsAfter, rows: B - 1, m["selector_hidden.weight"]!, n: rank, k: D)
        var drafts: [Int] = [], prev = token
        for e in 0..<(B - 1) {
            let row = Array(logits[e * vocab..<(e + 1) * vocab])
            let cands = (0..<vocab).sorted { row[$0] > row[$1] || (row[$0] == row[$1] && $0 < $1) }.prefix(16)
            let pred = m["selector_predecessor.weight"]![prev * rank..<(prev + 1) * rank]
            var best = -1, bestScore = -Float.infinity
            for c in cands {
                let succ = m["selector_successor.weight"]![c * rank..<(c + 1) * rank]
                var s = row[c]
                for r in 0..<rank { s += pred[pred.startIndex + r] * hsel[e * rank + r] * succ[succ.startIndex + r] }
                if s > bestScore { bestScore = s; best = c }
            }
            drafts.append(best); prev = best
        }
        return (hidden, drafts)
    }

    @Test func draftsMatchTheReferenceAcrossTheRingWrap() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        let toy = try Self.build(device: device)
        defer { try? FileManager.default.removeItem(at: toy.dir) }
        let weights = try DFlashDrafterWeights.load(directoryURL: toy.dir, device: device, integrityPolicy: .fullSha256)
        let context = try MetalContext()
        let drafter = try DFlashDrafter(weights: weights, context: context, embedding: toy.embedView, embeddingBits: 8,
                                        head: toy.headView, headBits: 8, vocab: Self.vocab)
        var rng = Rng(state: 99)
        let positions = 40
        let tapRows: [[Float]] = (0..<positions).map { _ in (0..<(Self.D * Self.taps.count)).map { _ in rng.unit() - 0.5 } }
        var agree = 0, total = 0
        // Commit one position at a time like decode, past two ring wraps;
        // the anchors before the window fills and after it wraps both run.
        for p in 1..<positions {
            let row = tapRows[p - 1].map { Float16($0) }
            row.withUnsafeBufferPointer { drafter.writeTaps(position: p - 1, $0) }
            guard let cb = context.queue.makeCommandBuffer() else { return }
            try drafter.encodeCommit(cb, range: (p - 1)..<p)
            #expect(drafter.canDraft(at: p))
            let token = Int32(p % (Self.vocab - 1))
            try drafter.encodeDraft(cb, anchor: token, position: p)
            cb.commit()
            cb.waitUntilCompleted()
            #expect(cb.error == nil)
            let draft = try drafter.readDraft(anchor: token)
            let halfTaps = tapRows.map { $0.map { Float(Float16($0)) } }
            let ref = Self.draft(toy, taps: halfTaps, anchor: p, token: Int(token))
            let gpu = drafter.finalHiddenRows().map(Float.init)
            let err = zip(gpu, ref.hidden).map { abs($0 - $1) }.max()!
            let scale = ref.hidden.map(abs).max()!
            #expect(err <= 0.02 * scale, "anchor \(p): final hidden off by \(err) of \(scale)")
            agree += zip(draft.tokens.map(Int.init), ref.drafts).filter { $0 == $1 }.count
            total += ref.drafts.count
            #expect(Int(draft.tokens[0]) == ref.drafts[0], "anchor \(p): first draft")
        }
        #expect(Double(agree) / Double(total) >= 0.95, "\(agree) of \(total) drafted tokens agree")
    }

    @Test func aChunkLongerThanTheRingKeepsItsLastWindow() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        let toy = try Self.build(device: device)
        defer { try? FileManager.default.removeItem(at: toy.dir) }
        let weights = try DFlashDrafterWeights.load(directoryURL: toy.dir, device: device, integrityPolicy: .fullSha256)
        let context = try MetalContext()
        let drafter = try DFlashDrafter(weights: weights, context: context, embedding: toy.embedView, embeddingBits: 8,
                                        head: toy.headView, headBits: 8, vocab: Self.vocab)
        // A prefill chunk of 37 rows through the tap copy, then one commit.
        let rows = 37, width = Self.D
        var rng = Rng(state: 5)
        let values = (0..<(rows * width)).map { _ in Float16(rng.unit() - 0.5) }
        guard let src = values.withUnsafeBytes({ device.makeBuffer(bytes: $0.baseAddress!, length: $0.count) }),
              let cb = context.queue.makeCommandBuffer() else { return }
        for tap in 0..<Self.taps.count {
            try drafter.encodeTapCopy(cb, tap: tap, src: src, rows: rows, start: 3)
        }
        try drafter.encodeCommit(cb, range: 3..<(3 + rows))
        cb.commit()
        cb.waitUntilCompleted()
        #expect(drafter.committed == (3 + rows - Self.window)..<(3 + rows))
        #expect(drafter.canDraft(at: 3 + rows))
        #expect(!drafter.canDraft(at: 3 + rows + 1))
        let ring = drafter.tapRing.contents().assumingMemoryBound(to: Float16.self)
        for position in (3 + rows - Self.window)..<(3 + rows) {
            let slot = position % Self.window
            for tap in 0..<Self.taps.count {
                #expect(ring[slot * Self.taps.count * width + tap * width + 5] == values[(position - 3) * width + 5])
            }
        }
    }
}
