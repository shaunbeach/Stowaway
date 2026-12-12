import Foundation
import TinyTitanFormat

/// Installs RadixArk's DFlash2 drafter GGUF (`general.architecture = dflash`)
/// as its own model directory: `manifest.json` (`DFlashManifestV1`),
/// `drafter_weights.bin` (the resident index format every install uses) and
/// the `verified-install.json` receipt.
///
/// Every matrix is requantized to 8-bit group-64 affine, as the GGUF import
/// does for the non-expert matrices of every target, so the drafter runs on
/// the runtime's existing 8-bit kernels; the norms and conv bases stay fp32,
/// bit for bit. No other tensor is accepted: a GGUF with a tensor this map
/// does not place is a different drafter and is refused.
///
/// The GGUF carries no mask token id; it comes from the drafter's
/// `config.json` (`dflash_config.mask_token_id`, given with `--config-dir`),
/// an explicit `--mask-token-id`, or, for the 248,320-row Qwen4 vocabulary
/// only, RadixArk's published 248077.
public enum GGUFDFlashImporter {
    /// `RadixArk/Qwen4-35B-A3B-Dflash2` `config.json`, `dflash_config.mask_token_id`.
    static let qwen4MaskTokenID = 248_077
    static let qwen4VocabSize = 248_320
    /// Qwen4 installs run as this runtime family.
    static let qwen4TargetFamily = "qwen38flash"
    /// Payloads start on this boundary (the 8-bit kernels load two bytes at a
    /// time; 256 keeps every payload cache-line aligned as well).
    static let payloadAlignment: UInt64 = 256

    public struct Options: Sendable {
        public let gguf: String
        public let output: String
        public let modelID: String?
        public let maskTokenID: Int?
        public let configDir: String?
        public let overwrite: Bool

        public init(gguf: String, output: String, modelID: String? = nil, maskTokenID: Int? = nil,
                    configDir: String? = nil, overwrite: Bool = false) {
            self.gguf = gguf
            self.output = output
            self.modelID = modelID
            self.maskTokenID = maskTokenID
            self.configDir = configDir
            self.overwrite = overwrite
        }
    }

    public struct Result: Sendable {
        public let outputDir: String
        public let modelID: String
        public let tensorCount: Int
        public let weightsBytes: UInt64
    }

    /// Whether the file at `path` is a DFlash drafter GGUF (reads the header only).
    public static func isDFlashGGUF(_ path: String) -> Bool {
        (try? GGUFModelReader.read(modelAt: URL(fileURLWithPath: path)))?.architecture == "dflash"
    }

    public static func install(_ options: Options, log: (String) -> Void = { print($0) }) throws -> Result {
        let ggufURL = URL(fileURLWithPath: options.gguf)
        let model = try GGUFModelReader.read(modelAt: ggufURL)
        let output = URL(fileURLWithPath: options.output).standardizedFileURL.path
        let fileManager = FileManager.default
        if fileManager.fileExists(atPath: output) {
            guard options.overwrite else {
                throw GGUFImportError.refused("\(output) already exists; pass --overwrite to replace it")
            }
        }
        let modelID = options.modelID ?? defaultModelID(ggufURL)
        let source = try sourceRecord(model: model, url: ggufURL)
        let maskTokenID = try resolveMaskToken(options: options, vocabSize: try vocabSize(model))
        let skeleton = try manifest(model: model, modelID: modelID, maskTokenID: maskTokenID, source: source,
                                    files: [DFlashManifestV1.weightsFileName: .init(size: 0, sha256: "")])
        let specs = skeleton.expectedTensors()
        try checkTensors(model: model, specs: specs)

        let staging = output + ".dflash-staging"
        try? fileManager.removeItem(atPath: staging)
        try fileManager.createDirectory(atPath: staging, withIntermediateDirectories: true)
        let weightsPath = (staging as NSString).appendingPathComponent(DFlashManifestV1.weightsFileName)
        let weightsBytes = try writeWeights(model: model, specs: specs, path: weightsPath, log: log)
        let weightsSha = try Sha256Stream.hashFile(path: weightsPath)

        let final = try manifest(model: model, modelID: modelID, maskTokenID: maskTokenID, source: source,
                                 files: [DFlashManifestV1.weightsFileName: .init(size: weightsBytes, sha256: weightsSha)])
        try final.validate()
        let manifestData = try final.encoded()
        let manifestPath = (staging as NSString).appendingPathComponent(DFlashManifestV1.fileName)
        try manifestData.write(to: URL(fileURLWithPath: manifestPath), options: .atomic)
        let manifestSha = try Sha256Stream.hashFile(path: manifestPath)
        let receipt = try VerifiedInstallReceiptWriter.encode(
            outputDir: output, manifestSha256: manifestSha, manifestSize: UInt64(manifestData.count),
            sourceRepoID: source.name, sourceRevision: source.sha256,
            toolVersion: "TinyTitanRepack (dflash import)",
            files: [RepackAudit.OutputFile(relativePath: DFlashManifestV1.weightsFileName,
                                           size: weightsBytes, sha256: weightsSha)])
        try receipt.write(to: URL(fileURLWithPath: (staging as NSString)
            .appendingPathComponent(VerifiedInstallReceiptWriter.fileName)), options: .atomic)

        if fileManager.fileExists(atPath: output) { try fileManager.removeItem(atPath: output) }
        try fileManager.moveItem(atPath: staging, toPath: output)
        return Result(outputDir: output, modelID: modelID, tensorCount: specs.count, weightsBytes: weightsBytes)
    }

    // MARK: - Metadata

    static func defaultModelID(_ url: URL) -> String {
        url.deletingPathExtension().lastPathComponent.lowercased()
    }

    static func sourceRecord(model: GGUFModel, url: URL) throws -> DFlashManifestV1.Source {
        let size = try FileManager.default.attributesOfItem(atPath: url.path)[.size] as? UInt64 ?? 0
        return DFlashManifestV1.Source(fileName: url.lastPathComponent, size: size,
                                       sha256: try Sha256Stream.hashFile(path: url.path),
                                       name: model.metadata["general.name"]?.string)
    }

    static func vocabSize(_ model: GGUFModel) throws -> Int {
        guard let tensor = model.tensor(named: "selector_predecessor.weight")?.tensor,
              tensor.dimensions.count == 2 else {
            throw GGUFImportError.metadata("selector_predecessor.weight is missing or not a matrix")
        }
        return Int(tensor.dimensions[1])
    }

    static func resolveMaskToken(options: Options, vocabSize: Int) throws -> Int {
        if let configDir = options.configDir {
            let path = (configDir as NSString).appendingPathComponent("config.json")
            let data = try Data(contentsOf: URL(fileURLWithPath: path))
            guard let object = try JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let dflash = object["dflash_config"] as? [String: Any],
                  let id = dflash["mask_token_id"] as? Int else {
                throw GGUFImportError.metadata("\(path) has no dflash_config.mask_token_id")
            }
            if let given = options.maskTokenID, given != id {
                throw GGUFImportError.mismatch("--mask-token-id \(given) but config.json says \(id)")
            }
            return id
        }
        if let given = options.maskTokenID { return given }
        guard vocabSize == qwen4VocabSize else {
            throw GGUFImportError.metadata(
                "the GGUF has no mask token id and its vocabulary (\(vocabSize)) is not Qwen4's; "
                    + "give --config-dir <drafter repo> or --mask-token-id")
        }
        return qwen4MaskTokenID
    }

    /// The manifest from the GGUF header, every key checked for presence and
    /// the ones the runtime does not implement (partial rope, a non-sliding
    /// layer) refused.
    static func manifest(model: GGUFModel, modelID: String, maskTokenID: Int,
                         source: DFlashManifestV1.Source,
                         files: [String: DFlashManifestV1.FileEntry]) throws -> DFlashManifestV1 {
        guard model.architecture == "dflash" else {
            throw GGUFImportError.unsupportedArchitecture(model.architecture ?? "(none)")
        }
        func int(_ key: String) throws -> Int {
            guard let value = model.architectureValue(key)?.integer, value > 0 else {
                throw GGUFImportError.metadata("missing dflash.\(key)")
            }
            return Int(value)
        }
        func double(_ key: String, default fallback: Double? = nil) throws -> Double {
            if let value = model.architectureValue(key)?.double { return value }
            if let fallback { return fallback }
            throw GGUFImportError.metadata("missing dflash.\(key)")
        }
        let headDim = try int("attention.key_length")
        guard try int("attention.value_length") == headDim else {
            throw GGUFImportError.refused("value_length differs from key_length")
        }
        if let rope = model.architectureValue("rope.dimension_count")?.integer, Int(rope) != headDim {
            throw GGUFImportError.refused("rope over \(rope) of \(headDim) dimensions; only full rope is implemented")
        }
        if let sections = model.architectureValue("rope.dimension_sections")?.array?.compactMap(\.integer),
           !sections.isEmpty, sections.dropFirst().contains(where: { $0 != 0 }) || Int(sections[0]) * 2 != headDim {
            throw GGUFImportError.refused("rope sections \(sections) are not one plain section")
        }
        if let pattern = model.architectureValue("attention.sliding_window_pattern")?.array?.compactMap(\.boolean),
           pattern.contains(false) {
            throw GGUFImportError.refused("a layer without the sliding window; every layer is sliding here")
        }
        guard let taps = model.architectureValue("target_layers")?.array?.compactMap(\.integer), !taps.isEmpty else {
            throw GGUFImportError.metadata("missing dflash.target_layers")
        }
        let hidden = try int("embedding_length")
        let vocab = try vocabSize(model)
        let targetLayers = taps.map { Int($0) }
        return DFlashManifestV1(
            modelID: modelID, hiddenSize: hidden, numLayers: try int("block_count"),
            numHeads: try int("attention.head_count"), numKVHeads: try int("attention.head_count_kv"),
            headDim: headDim, ffnIntermediate: try int("feed_forward_length"),
            ropeTheta: try double("rope.freq_base"),
            rmsEps: try double("attention.layer_norm_rms_epsilon"),
            blockSize: try int("block_size"), convTaps: try int("conv_kernel_size"),
            convGroupSize: try int("conv_group_size"), selectorRank: try int("selector_rank"),
            selectorTopK: try int("selector_top_k"), targetLayers: targetLayers,
            slidingWindow: try int("attention.sliding_window"),
            causal: model.architectureValue("attention.causal")?.boolean ?? true,
            logitScale: try double("logit_scale", default: 1.0),
            maskTokenID: maskTokenID, vocabSize: vocab,
            target: .init(family: qwen4TargetFamily, hiddenSize: hidden, vocabSize: vocab,
                          minLayers: (targetLayers.max() ?? 0) + 1),
            source: source, files: files)
    }

    // MARK: - Tensors

    /// GGUF dimensions are innermost first: a `rows x columns` matrix is
    /// stored `[columns, rows]`, and an fp32 `[a, b, c]` as `[c, b, a]`.
    static func ggufDimensions(_ spec: DFlashManifestV1.TensorSpec) -> [UInt64] {
        switch spec.storage {
        case .affine8(let rows, let columns): return [UInt64(columns), UInt64(rows)]
        case .fp32(let shape): return shape.reversed().map(UInt64.init)
        }
    }

    static func checkTensors(model: GGUFModel, specs: [DFlashManifestV1.TensorSpec]) throws {
        let expected = Set(specs.map(\.name))
        if let unknown = model.tensors.keys.sorted().first(where: { !expected.contains($0) }) {
            throw GGUFImportError.unknownTensor(unknown)
        }
        for spec in specs {
            guard let tensor = model.tensor(named: spec.name)?.tensor else {
                throw GGUFImportError.metadata("missing tensor \(spec.name)")
            }
            guard tensor.dimensions == ggufDimensions(spec) else {
                throw GGUFImportError.refused("\(spec.name) is \(tensor.dimensions), expected \(ggufDimensions(spec))")
            }
            if case .fp32 = spec.storage, tensor.type != .f32, tensor.type != .f16 {
                throw GGUFImportError.refused("\(spec.name) is \(tensor.type.name); norms and conv bases must be F32 or F16")
            }
        }
    }

    static func aligned(_ value: UInt64) -> UInt64 {
        (value + payloadAlignment - 1) / payloadAlignment * payloadAlignment
    }

    /// The index entries with their payload offsets, and the file's size.
    static func layout(_ specs: [DFlashManifestV1.TensorSpec]) -> (entries: [GTurboResidentIndexEntryV1], size: UInt64) {
        let indexSize = GTurboResidentIndexCodec.indexSize(names: specs.map(\.name))
        var cursor = indexSize
        func take(_ bytes: UInt64) -> UInt64 {
            let offset = aligned(cursor)
            cursor = offset + bytes
            return offset
        }
        var entries: [GTurboResidentIndexEntryV1] = []
        for spec in specs {
            switch spec.storage {
            case .affine8(let rows, let columns):
                let codes = UInt64(rows * columns)
                let groupBytes = UInt64(rows * columns / DFlashManifestV1.groupSize * 2)
                let codeOffset = take(codes), scaleOffset = take(groupBytes), biasOffset = take(groupBytes)
                entries.append(GTurboResidentIndexEntryV1(
                    name: spec.name, dtype: GTurboFormatV1.DType.u32.rawValue, fileOffset: codeOffset,
                    sizeBytes: codes, shape: [UInt32(rows), UInt32(columns), 0, 0],
                    scaleOffset: scaleOffset, scaleSize: groupBytes, biasOffset: biasOffset, biasSize: groupBytes))
            case .fp32(let shape):
                let bytes = UInt64(shape.reduce(1, *) * 4)
                var padded = shape.map(UInt32.init)
                while padded.count < 4 { padded.append(0) }
                entries.append(GTurboResidentIndexEntryV1(
                    name: spec.name, dtype: GTurboFormatV1.DType.fp32.rawValue, fileOffset: take(bytes),
                    sizeBytes: bytes, shape: padded, scaleOffset: 0, scaleSize: 0, biasOffset: 0, biasSize: 0))
            }
        }
        // The runtime maps the payload as one no-copy Metal buffer, which
        // wants whole pages: end the file on the format's 16 KiB boundary.
        let page = GTurboFormatV1.alignmentBytes
        return (entries, (cursor + page - 1) / page * page)
    }

    static func writeWeights(model: GGUFModel, specs: [DFlashManifestV1.TensorSpec], path: String,
                             log: (String) -> Void) throws -> UInt64 {
        let (entries, size) = layout(specs)
        let indexSize = GTurboResidentIndexCodec.indexSize(names: specs.map(\.name))
        let index = try GTurboResidentIndexCodec.encode(entries: entries, residentSize: size - indexSize)
        guard FileManager.default.createFile(atPath: path, contents: nil) else {
            throw GGUFImportError.refused("cannot create \(path)")
        }
        let handle = try FileHandle(forWritingTo: URL(fileURLWithPath: path))
        defer { try? handle.close() }
        try handle.truncate(atOffset: size)
        try handle.seek(toOffset: 0)
        try handle.write(contentsOf: index)
        let reader = try GGUFTensorReader(model: model)
        func put(_ data: Data, at offset: UInt64) throws {
            try handle.seek(toOffset: offset)
            try handle.write(contentsOf: data)
        }
        for (spec, entry) in zip(specs, entries) {
            try autoreleasepool {
                switch spec.storage {
                case .fp32(let shape):
                    let rows = shape.count > 1 ? shape.dropLast().reduce(1, *) : 1
                    let values = try reader.decode(spec.name, rows: 0..<rows)
                    try put(values.withUnsafeBytes { Data($0) }, at: entry.fileOffset)
                case .affine8(let rows, let columns):
                    // In row chunks: the selector codebooks are 248,320 rows.
                    let chunk = max(1, (1 << 22) / columns)
                    var scales: [UInt16] = [], biases: [UInt16] = []
                    scales.reserveCapacity(rows * columns / DFlashManifestV1.groupSize)
                    biases.reserveCapacity(rows * columns / DFlashManifestV1.groupSize)
                    var start = 0
                    while start < rows {
                        let end = min(rows, start + chunk)
                        try autoreleasepool {
                            let values = try reader.decode(spec.name, rows: start..<end)
                            let q = values.withUnsafeBufferPointer {
                                GGUFAffineQuantizer.quantize8($0, rows: end - start, columns: columns)
                            }
                            try put(Data(q.codes), at: entry.fileOffset + UInt64(start * columns))
                            scales += q.scales
                            biases += q.biases
                        }
                        start = end
                    }
                    try put(scales.withUnsafeBytes { Data($0) }, at: entry.scaleOffset)
                    try put(biases.withUnsafeBytes { Data($0) }, at: entry.biasOffset)
                }
            }
        }
        try handle.synchronize()
        log("[dflash] wrote \(DFlashManifestV1.weightsFileName): \(specs.count) tensors, \(size) bytes")
        return size
    }
}
