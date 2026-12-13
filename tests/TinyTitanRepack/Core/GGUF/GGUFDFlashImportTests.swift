import Foundation
import Testing
import TinyTitanFormat

@testable import TinyTitanRepackCore

/// A toy DFlash2 drafter GGUF (`general.architecture = dflash`) through the
/// real importer: one layer at hidden 64, two taps, a 16-token vocabulary.
/// Matrix values are distinct per row and column, so a transposed or shifted
/// tensor dequantizes to the wrong numbers instead of plausible ones; `fc` is
/// Q8_0 to exercise a quantized source.
@Suite struct GGUFDFlashImportTests {
    typealias Writer = GGUFGemma4ImportTests.Writer
    static let hidden = 64, heads = 2, kvHeads = 1, headDim = 32, ffn = 64, rank = 64
    static let vocab = 16, convGroup = 16, taps = [2, 3]
    static var convRows: Int { 2 * 2 * (hidden / convGroup) }

    static func f32Meta(_ w: inout Writer, _ k: String, _ v: Float) {
        w.metadata.append((k, 6, Writer.le(v.bitPattern)))
    }
    static func boolMeta(_ w: inout Writer, _ k: String, _ v: Bool) {
        w.metadata.append((k, 7, [v ? 1 : 0]))
    }
    static func boolsMeta(_ w: inout Writer, _ k: String, _ v: [Bool]) {
        w.metadata.append((k, 9, Writer.le(UInt32(7)) + Writer.le(UInt64(v.count)) + v.map { $0 ? 1 : 0 }))
    }

    /// Value of row r, column c of a matrix tagged `tag`.
    static func value(_ tag: Int, _ r: Int, _ c: Int) -> Float {
        Float(tag) * 0.01 + Float(r) * 0.003 - Float(c) * 0.0007
    }

    static func matrix(_ tag: Int, rows: Int, columns: Int) -> [UInt8] {
        GGUFGemma4ImportTests.f32((0..<(rows * columns)).map { value(tag, $0 / columns, $0 % columns) })
    }

    /// lint:allow-long one fixture: every tensor and key the architecture has.
    static func model(ropeDims: Int? = nil, extraTensor: Bool = false, fcRows: Int = hidden) -> Writer {
        var w = Writer()
        w.string("general.architecture", "dflash")
        w.string("general.name", "toy-dflash")
        for (k, v) in [("embedding_length", hidden), ("block_count", 1), ("feed_forward_length", ffn),
                       ("attention.head_count", heads), ("attention.head_count_kv", kvHeads),
                       ("attention.key_length", headDim), ("attention.value_length", headDim),
                       ("rope.dimension_count", ropeDims ?? headDim), ("block_size", 8),
                       ("conv_kernel_size", 2), ("conv_group_size", convGroup), ("selector_rank", rank),
                       ("selector_top_k", 4), ("attention.sliding_window", 16)] {
            w.u32("dflash." + k, UInt32(v))
        }
        f32Meta(&w, "dflash.rope.freq_base", 10_000)
        f32Meta(&w, "dflash.attention.layer_norm_rms_epsilon", 1e-6)
        f32Meta(&w, "dflash.logit_scale", 1)
        boolMeta(&w, "dflash.attention.causal", true)
        boolsMeta(&w, "dflash.attention.sliding_window_pattern", [true])
        w.u32s("dflash.target_layers", taps.map(UInt32.init))
        let f32 = GGUFType.f32.rawValue
        func add(_ name: String, _ dims: [Int], _ data: [UInt8], _ type: UInt32 = f32) {
            w.tensors.append((name, dims.map(UInt64.init), type, data))
        }
        func vector(_ n: Int, _ base: Float) -> [UInt8] { GGUFGemma4ImportTests.f32((0..<n).map { base + Float($0) / 64 }) }
        let fcColumns = hidden * taps.count
        add("fc.weight", [fcColumns, fcRows],
            GGUFGemma4ImportTests.q8(blocks: fcRows * fcColumns / 32, seed: 3), GGUFType.q8_0.rawValue)
        add("enc.output_norm.weight", [hidden], vector(hidden, 1))
        add("output_norm.weight", [hidden], vector(hidden, 2))
        add("selector_hidden.weight", [hidden, rank], matrix(1, rows: rank, columns: hidden))
        add("selector_predecessor.weight", [rank, vocab], matrix(2, rows: vocab, columns: rank))
        add("selector_successor.weight", [rank, vocab], matrix(3, rows: vocab, columns: rank))
        let p = "blk.0."
        add(p + "attn_norm.weight", [hidden], vector(hidden, 3))
        add(p + "ffn_norm.weight", [hidden], vector(hidden, 4))
        add(p + "attn_conv_base", [hidden, 2, 2], vector(4 * hidden, 5))
        add(p + "ffn_conv_base", [hidden, 2, 2], vector(4 * hidden, 6))
        add(p + "attn_conv_proj.weight", [hidden, convRows], matrix(4, rows: convRows, columns: hidden))
        add(p + "ffn_conv_proj.weight", [hidden, convRows], matrix(5, rows: convRows, columns: hidden))
        add(p + "attn_q.weight", [hidden, heads * headDim], matrix(6, rows: heads * headDim, columns: hidden))
        add(p + "attn_k.weight", [hidden, kvHeads * headDim], matrix(7, rows: kvHeads * headDim, columns: hidden))
        add(p + "attn_v.weight", [hidden, kvHeads * headDim], matrix(8, rows: kvHeads * headDim, columns: hidden))
        add(p + "attn_output.weight", [heads * headDim, hidden], matrix(9, rows: hidden, columns: heads * headDim))
        add(p + "attn_q_norm.weight", [headDim], vector(headDim, 7))
        add(p + "attn_k_norm.weight", [headDim], vector(headDim, 8))
        add(p + "ffn_gate.weight", [hidden, ffn], matrix(10, rows: ffn, columns: hidden))
        add(p + "ffn_up.weight", [hidden, ffn], matrix(11, rows: ffn, columns: hidden))
        add(p + "ffn_down.weight", [ffn, hidden], matrix(12, rows: hidden, columns: ffn))
        if extraTensor { add("blk.0.mystery.weight", [hidden], vector(hidden, 9)) }
        return w
    }

    /// A scratch directory holding `model` as a GGUF, and an output path.
    static func scratch(_ writer: Writer) throws -> (gguf: String, output: String, root: URL) {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("dflash-import-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let gguf = root.appendingPathComponent("toy-dflash.gguf")
        try writer.write(to: gguf)
        return (gguf.path, root.appendingPathComponent("drafter").path, root)
    }

    static func install(_ writer: Writer = model(), maskTokenID: Int? = 15) throws
        -> (result: GGUFDFlashImporter.Result, root: URL) {
        let s = try scratch(writer)
        let result = try GGUFDFlashImporter.install(
            .init(gguf: s.gguf, output: s.output, maskTokenID: maskTokenID), log: { _ in })
        return (result, s.root)
    }

    static func entries(_ dir: String) throws -> [GTurboResidentIndexEntryV1] {
        let data = try Data(contentsOf: URL(fileURLWithPath: dir).appendingPathComponent(DFlashManifestV1.weightsFileName))
        return try data.withUnsafeBytes {
            try GTurboResidentIndexCodec.decodeRegion($0, header: GTurboResidentIndexCodec.decodeHeader($0))
        }
    }

    @Test func installsManifestWeightsAndReceipt() throws {
        let (result, root) = try Self.install()
        defer { try? FileManager.default.removeItem(at: root) }
        let dir = URL(fileURLWithPath: result.outputDir)
        let manifest = try DFlashManifestV1.decode(Data(contentsOf: dir.appendingPathComponent("manifest.json")))
        #expect(manifest.modelID == "toy-dflash")
        #expect(manifest.hiddenSize == Self.hidden && manifest.numLayers == 1 && manifest.headDim == Self.headDim)
        #expect(manifest.targetLayers == Self.taps && manifest.vocabSize == Self.vocab && manifest.maskTokenID == 15)
        #expect(manifest.target == .init(family: "qwen38flash", hiddenSize: Self.hidden, vocabSize: Self.vocab, minLayers: 4))
        #expect(manifest.causal && manifest.blockSize == 8 && manifest.slidingWindow == 16)
        #expect(manifest.source.name == "toy-dflash" && manifest.source.fileName == "toy-dflash.gguf")
        let entries = try Self.entries(result.outputDir)
        try manifest.checkEntries(entries)
        #expect(result.tensorCount == manifest.expectedTensors().count)
        let size = try FileManager.default.attributesOfItem(
            atPath: dir.appendingPathComponent(DFlashManifestV1.weightsFileName).path)[.size] as? UInt64
        #expect(size == manifest.files[DFlashManifestV1.weightsFileName]?.size)
        #expect(size.map { $0 % GTurboFormatV1.alignmentBytes == 0 } == true)
        #expect(FileManager.default.fileExists(atPath: dir.appendingPathComponent("verified-install.json").path))
        #expect(!FileManager.default.fileExists(atPath: result.outputDir + ".dflash-staging"))
    }

    @Test func vectorsAreExactAndMatricesWithinHalfAStep() throws {
        let (result, root) = try Self.install()
        defer { try? FileManager.default.removeItem(at: root) }
        let data = try Data(contentsOf: URL(fileURLWithPath: result.outputDir)
            .appendingPathComponent(DFlashManifestV1.weightsFileName))
        let byName = Dictionary(uniqueKeysWithValues: try Self.entries(result.outputDir).map { ($0.name, $0) })
        func floats(_ offset: UInt64, _ count: Int) -> [Float] {
            data.withUnsafeBytes { raw in (0..<count).map { raw.load(fromByteOffset: Int(offset) + 4 * $0, as: Float.self) } }
        }
        func bf16(_ offset: UInt64, _ index: Int) -> Float {
            data.withUnsafeBytes { Float(bitPattern: UInt32($0.load(fromByteOffset: Int(offset) + 2 * index, as: UInt16.self)) << 16) }
        }
        let norm = try #require(byName["blk.0.attn_norm.weight"])
        #expect(floats(norm.fileOffset, Self.hidden) == (0..<Self.hidden).map { 3 + Float($0) / 64 })
        let base = try #require(byName["blk.0.ffn_conv_base"])
        #expect(base.shape == [2, 2, UInt32(Self.hidden), 0])
        #expect(floats(base.fileOffset, 4 * Self.hidden) == (0..<(4 * Self.hidden)).map { 6 + Float($0) / 64 })
        // attn_output is hidden x (heads * headDim): row r, column c.
        let out = try #require(byName["blk.0.attn_output.weight"])
        let columns = Self.heads * Self.headDim
        for (r, c) in [(0, 0), (5, 17), (63, 63), (40, 2)] {
            let g = (r * columns + c) / 64
            let scale = bf16(out.scaleOffset, g), bias = bf16(out.biasOffset, g)
            let code = Float(data[Int(out.fileOffset) + r * columns + c])
            #expect(abs(code * scale + bias - Self.value(9, r, c)) <= scale / 2 + 1e-6)
        }
    }

    @Test func verifyInstallRehashesADrafter() throws {
        let (result, root) = try Self.install()
        defer { try? FileManager.default.removeItem(at: root) }
        let verified = try VerifiedInstallTool.run(options: .init(inputGTurbo: result.outputDir))
        #expect(verified.fileCount == 2)
        #expect(verified.unexpectedEntries.isEmpty)
        let weights = URL(fileURLWithPath: result.outputDir).appendingPathComponent(DFlashManifestV1.weightsFileName)
        let handle = try FileHandle(forWritingTo: weights)
        try handle.seek(toOffset: 20_000)
        try handle.write(contentsOf: Data([0xAB]))
        try handle.close()
        #expect(throws: (any Error).self) { try VerifiedInstallTool.run(options: .init(inputGTurbo: result.outputDir)) }
    }

    @Test func refusesWhatTheRuntimeWouldMisread() throws {
        #expect(throws: (any Error).self) { try Self.install(Self.model(extraTensor: true)) }
        #expect(throws: (any Error).self) { try Self.install(Self.model(ropeDims: 16)) }
        #expect(throws: (any Error).self) { try Self.install(Self.model(fcRows: 32)) }
        // A non-Qwen4 vocabulary has no default mask token.
        #expect(throws: (any Error).self) { try Self.install(maskTokenID: nil) }
    }

    @Test func refusesAnExistingOutputUnlessOverwriting() throws {
        let (result, root) = try Self.install()
        defer { try? FileManager.default.removeItem(at: root) }
        let gguf = root.appendingPathComponent("toy-dflash.gguf").path
        #expect(throws: (any Error).self) {
            try GGUFDFlashImporter.install(.init(gguf: gguf, output: result.outputDir, maskTokenID: 15), log: { _ in })
        }
        _ = try GGUFDFlashImporter.install(.init(gguf: gguf, output: result.outputDir, maskTokenID: 15, overwrite: true),
                                           log: { _ in })
    }

    @Test func maskTokenComesFromConfigWhenGiven() throws {
        let s = try Self.scratch(Self.model())
        defer { try? FileManager.default.removeItem(at: s.root) }
        let config = s.root.appendingPathComponent("repo")
        try FileManager.default.createDirectory(at: config, withIntermediateDirectories: true)
        try Data(#"{"dflash_config": {"mask_token_id": 9}}"#.utf8).write(to: config.appendingPathComponent("config.json"))
        let result = try GGUFDFlashImporter.install(.init(gguf: s.gguf, output: s.output, configDir: config.path),
                                                    log: { _ in })
        let manifest = try DFlashManifestV1.decode(Data(contentsOf: URL(fileURLWithPath: result.outputDir)
            .appendingPathComponent("manifest.json")))
        #expect(manifest.maskTokenID == 9)
        #expect(throws: (any Error).self) {
            try GGUFDFlashImporter.install(.init(gguf: s.gguf, output: s.output + "2", maskTokenID: 3,
                                                 configDir: config.path), log: { _ in })
        }
    }

    @Test func indexEncoderRoundTrips() throws {
        let manifest = try DFlashManifestV1.decode(
            DFlashManifestV1(modelID: "m", hiddenSize: 64, numLayers: 1, numHeads: 2, numKVHeads: 1, headDim: 32,
                             ffnIntermediate: 64, ropeTheta: 1e4, rmsEps: 1e-6, blockSize: 8, convTaps: 2,
                             convGroupSize: 16, selectorRank: 64, selectorTopK: 4, targetLayers: [2, 3],
                             slidingWindow: 16, causal: true, logitScale: 1, maskTokenID: 1, vocabSize: 16,
                             target: .init(family: "qwen38flash", hiddenSize: 64, vocabSize: 16, minLayers: 4),
                             source: .init(fileName: "x", size: 1, sha256: "0", name: nil),
                             files: [DFlashManifestV1.weightsFileName: .init(size: 1, sha256: "0")]).encoded())
        let (entries, size) = GGUFDFlashImporter.layout(manifest.expectedTensors())
        let indexSize = GTurboResidentIndexCodec.indexSize(names: entries.map(\.name))
        var file = try GTurboResidentIndexCodec.encode(entries: entries, residentSize: size - indexSize)
        file.append(Data(count: Int(size) - file.count))
        let decoded = try file.withUnsafeBytes {
            try GTurboResidentIndexCodec.decodeRegion($0, header: GTurboResidentIndexCodec.decodeHeader($0))
        }
        #expect(decoded == entries)
        try manifest.checkEntries(decoded)
    }

    @Test func manifestValidationCatchesInconsistency() throws {
        func make(vocab: Int = 16, targetVocab: Int = 16, minLayers: Int = 4, taps: [Int] = [2, 3]) -> DFlashManifestV1 {
            DFlashManifestV1(modelID: "m", hiddenSize: 64, numLayers: 1, numHeads: 2, numKVHeads: 1, headDim: 32,
                             ffnIntermediate: 64, ropeTheta: 1e4, rmsEps: 1e-6, blockSize: 8, convTaps: 2,
                             convGroupSize: 16, selectorRank: 64, selectorTopK: 4, targetLayers: taps,
                             slidingWindow: 16, causal: true, logitScale: 1, maskTokenID: 1, vocabSize: vocab,
                             target: .init(family: "qwen38flash", hiddenSize: 64, vocabSize: targetVocab, minLayers: minLayers),
                             source: .init(fileName: "x", size: 1, sha256: "0", name: nil),
                             files: [DFlashManifestV1.weightsFileName: .init(size: 1, sha256: "0")])
        }
        try make().validate()
        #expect(throws: (any Error).self) { try make(targetVocab: 32).validate() }
        #expect(throws: (any Error).self) { try make(minLayers: 3).validate() }
        #expect(throws: (any Error).self) { try make(taps: [3, 2]).validate() }
        #expect(!DFlashManifestV1.isDFlashManifest(Data(#"{"magic": "GTURBO"}"#.utf8)))
        #expect(DFlashManifestV1.isDFlashManifest(try make().encoded()))
    }
}
