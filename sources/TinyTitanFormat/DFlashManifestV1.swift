import Foundation

/// The manifest of an installed DFlash2 drafter (`TinyTitanRepack --input-gguf`
/// on RadixArk's `general.architecture = dflash` GGUF).
///
/// A drafter is not a model Stowaway serves: it has no tokenizer, no experts
/// and no head of its own (it borrows its target's embedding and LM head), and
/// the runtime never runs it through the MoE forward pass. So it has its own
/// small manifest rather than a `GTurboManifestV1` with every MoE field
/// zeroed; its `magic` keeps every reader of target manifests from mistaking
/// it for one. The installer and the runtime share this type, and both check
/// the weights against `expectedTensors`, so a shape the runtime would misread
/// is refused at install time too.
///
/// `docs/studies/qwen4-dflash.md` ("What the drafter is") derives every field.
package struct DFlashManifestV1: Codable, Equatable, Sendable {
    package static let magic = "GTURBO-DFLASH"
    package static let fileName = "manifest.json"
    package static let weightsFileName = "drafter_weights.bin"
    package static let family = "qwen4_dflash2"
    /// Group size of every 8-bit affine matrix in the weights file.
    package static let groupSize = 64

    package struct FileEntry: Codable, Equatable, Sendable {
        package let size: UInt64
        package let sha256: String

        package init(size: UInt64, sha256: String) {
            self.size = size
            self.sha256 = sha256
        }
    }

    /// The GGUF the install was made from.
    package struct Source: Codable, Equatable, Sendable {
        package let fileName: String
        package let size: UInt64
        package let sha256: String
        /// `general.name` or similar, for the record; nil when absent.
        package let name: String?

        package init(fileName: String, size: UInt64, sha256: String, name: String?) {
            self.fileName = fileName
            self.size = size
            self.sha256 = sha256
            self.name = name
        }
    }

    /// What a target must be for this drafter's taps and vocabulary to mean
    /// anything: the drafter reads the target's hidden states at
    /// `targetLayers` and draws its candidates from the target's head.
    package struct Target: Codable, Equatable, Sendable {
        /// The runtime family the target's manifest declares (Qwen4 installs
        /// run as `qwen38flash`).
        package let family: String
        package let hiddenSize: Int
        package let vocabSize: Int
        /// The target must have more decoder layers than the deepest tap.
        package let minLayers: Int

        package init(family: String, hiddenSize: Int, vocabSize: Int, minLayers: Int) {
            self.family = family
            self.hiddenSize = hiddenSize
            self.vocabSize = vocabSize
            self.minLayers = minLayers
        }
    }

    package let magic: String
    package let formatVersion: Int
    package let family: String
    package let modelID: String
    package let hiddenSize: Int
    package let numLayers: Int
    package let numHeads: Int
    package let numKVHeads: Int
    package let headDim: Int
    package let ffnIntermediate: Int
    package let ropeTheta: Double
    package let rmsEps: Double
    /// Anchor plus `blockSize - 1` mask tokens per draft pass.
    package let blockSize: Int
    package let convTaps: Int
    package let convGroupSize: Int
    package let selectorRank: Int
    package let selectorTopK: Int
    /// 1-based target layer indices of the taps (the GGUF's
    /// `dflash.target_layers`): tap `L` is the attention input of target
    /// layer `L` (0-based), i.e. the output of layer `L - 1`.
    package let targetLayers: [Int]
    package let slidingWindow: Int
    package let causal: Bool
    package let logitScale: Double
    package let maskTokenID: Int
    package let vocabSize: Int
    package let target: Target
    package let source: Source
    package let files: [String: FileEntry]

    package init(modelID: String, hiddenSize: Int, numLayers: Int, numHeads: Int, numKVHeads: Int,
                 headDim: Int, ffnIntermediate: Int, ropeTheta: Double, rmsEps: Double,
                 blockSize: Int, convTaps: Int, convGroupSize: Int, selectorRank: Int,
                 selectorTopK: Int, targetLayers: [Int], slidingWindow: Int, causal: Bool,
                 logitScale: Double, maskTokenID: Int, vocabSize: Int, target: Target,
                 source: Source, files: [String: FileEntry]) {
        self.magic = Self.magic
        self.formatVersion = 1
        self.family = Self.family
        self.modelID = modelID
        self.hiddenSize = hiddenSize
        self.numLayers = numLayers
        self.numHeads = numHeads
        self.numKVHeads = numKVHeads
        self.headDim = headDim
        self.ffnIntermediate = ffnIntermediate
        self.ropeTheta = ropeTheta
        self.rmsEps = rmsEps
        self.blockSize = blockSize
        self.convTaps = convTaps
        self.convGroupSize = convGroupSize
        self.selectorRank = selectorRank
        self.selectorTopK = selectorTopK
        self.targetLayers = targetLayers
        self.slidingWindow = slidingWindow
        self.causal = causal
        self.logitScale = logitScale
        self.maskTokenID = maskTokenID
        self.vocabSize = vocabSize
        self.target = target
        self.source = source
        self.files = files
    }

    /// Conv groups per side: `hiddenSize / convGroupSize`.
    package var convGroups: Int { hiddenSize / convGroupSize }

    /// The internal consistency every reader relies on. Throws on the first
    /// violation, naming it.
    package func validate() throws {
        func fail(_ field: String, _ reason: String) -> TinyTitanFormatError {
            .invalid(field: "dflash.\(field)", reason: reason)
        }
        guard magic == Self.magic else { throw fail("magic", "is \(magic), not \(Self.magic)") }
        guard formatVersion == 1 else { throw fail("formatVersion", "\(formatVersion) is not 1") }
        guard family == Self.family else { throw fail("family", "\(family) is not \(Self.family)") }
        guard !modelID.isEmpty else { throw fail("modelID", "is empty") }
        for (name, value) in [("hiddenSize", hiddenSize), ("numLayers", numLayers), ("numHeads", numHeads),
                              ("numKVHeads", numKVHeads), ("headDim", headDim),
                              ("ffnIntermediate", ffnIntermediate), ("blockSize", blockSize),
                              ("convTaps", convTaps), ("convGroupSize", convGroupSize),
                              ("selectorRank", selectorRank), ("selectorTopK", selectorTopK),
                              ("slidingWindow", slidingWindow), ("vocabSize", vocabSize)]
        where value <= 0 {
            throw fail(name, "must be positive, is \(value)")
        }
        guard numHeads % numKVHeads == 0 else { throw fail("numKVHeads", "does not divide numHeads") }
        guard headDim % 2 == 0 else { throw fail("headDim", "must be even for rotary pairs") }
        guard hiddenSize % convGroupSize == 0 else { throw fail("convGroupSize", "does not divide hiddenSize") }
        for (name, value) in [("hiddenSize", hiddenSize), ("ffnIntermediate", ffnIntermediate),
                              ("numHeads*headDim", numHeads * headDim), ("selectorRank", selectorRank)]
        where value % Self.groupSize != 0 {
            throw fail(name, "\(value) is not a multiple of the \(Self.groupSize)-value quant group")
        }
        guard blockSize >= 2 else { throw fail("blockSize", "needs an anchor and at least one mask") }
        guard selectorTopK <= vocabSize else { throw fail("selectorTopK", "exceeds the vocabulary") }
        guard !targetLayers.isEmpty, targetLayers == targetLayers.sorted(), Set(targetLayers).count == targetLayers.count,
              targetLayers.allSatisfy({ $0 >= 1 }) else {
            throw fail("targetLayers", "must be distinct, ascending and 1-based: \(targetLayers)")
        }
        guard (0..<vocabSize).contains(maskTokenID) else { throw fail("maskTokenID", "outside the vocabulary") }
        guard target.hiddenSize == hiddenSize else {
            throw fail("target.hiddenSize", "\(target.hiddenSize) is not the drafter's \(hiddenSize)")
        }
        guard target.vocabSize == vocabSize else {
            throw fail("target.vocabSize", "\(target.vocabSize) is not the drafter's \(vocabSize)")
        }
        guard target.minLayers > targetLayers.last! else {
            throw fail("target.minLayers", "must exceed the deepest tap \(targetLayers.last!)")
        }
        guard files.keys.contains(Self.weightsFileName) else {
            throw fail("files", "does not list \(Self.weightsFileName)")
        }
    }

    /// One tensor of the weights file as the runtime reads it.
    package struct TensorSpec: Equatable, Sendable {
        package enum Storage: Equatable, Sendable {
            /// 8-bit affine, group 64: `rows x columns` bytes, bf16 scales and
            /// biases per group (`GTurboFormatV1.DType.u32` in the index).
            case affine8(rows: Int, columns: Int)
            /// fp32 values in `shape` order.
            case fp32(shape: [Int])
        }

        package let name: String
        package let storage: Storage

        package init(name: String, storage: Storage) {
            self.name = name
            self.storage = storage
        }
    }

    /// Every tensor the drafter needs, by the GGUF's names. The installer
    /// writes exactly these and the runtime accepts exactly these.
    package func expectedTensors() -> [TensorSpec] {
        let D = hiddenSize, G = convGroups, F = ffnIntermediate
        let q = numHeads * headDim, kv = numKVHeads * headDim
        var specs: [TensorSpec] = [
            TensorSpec(name: "fc.weight", storage: .affine8(rows: D, columns: D * targetLayers.count)),
            TensorSpec(name: "enc.output_norm.weight", storage: .fp32(shape: [D])),
            TensorSpec(name: "output_norm.weight", storage: .fp32(shape: [D])),
            TensorSpec(name: "selector_hidden.weight", storage: .affine8(rows: selectorRank, columns: D)),
            TensorSpec(name: "selector_predecessor.weight", storage: .affine8(rows: vocabSize, columns: selectorRank)),
            TensorSpec(name: "selector_successor.weight", storage: .affine8(rows: vocabSize, columns: selectorRank)),
        ]
        for layer in 0..<numLayers {
            let p = "blk.\(layer)."
            specs += [
                TensorSpec(name: p + "attn_norm.weight", storage: .fp32(shape: [D])),
                TensorSpec(name: p + "ffn_norm.weight", storage: .fp32(shape: [D])),
                TensorSpec(name: p + "attn_conv_base", storage: .fp32(shape: [2, convTaps, D])),
                TensorSpec(name: p + "ffn_conv_base", storage: .fp32(shape: [2, convTaps, D])),
                TensorSpec(name: p + "attn_conv_proj.weight", storage: .affine8(rows: 2 * convTaps * G, columns: D)),
                TensorSpec(name: p + "ffn_conv_proj.weight", storage: .affine8(rows: 2 * convTaps * G, columns: D)),
                TensorSpec(name: p + "attn_q.weight", storage: .affine8(rows: q, columns: D)),
                TensorSpec(name: p + "attn_k.weight", storage: .affine8(rows: kv, columns: D)),
                TensorSpec(name: p + "attn_v.weight", storage: .affine8(rows: kv, columns: D)),
                TensorSpec(name: p + "attn_output.weight", storage: .affine8(rows: D, columns: q)),
                TensorSpec(name: p + "attn_q_norm.weight", storage: .fp32(shape: [headDim])),
                TensorSpec(name: p + "attn_k_norm.weight", storage: .fp32(shape: [headDim])),
                TensorSpec(name: p + "ffn_gate.weight", storage: .affine8(rows: F, columns: D)),
                TensorSpec(name: p + "ffn_up.weight", storage: .affine8(rows: F, columns: D)),
                TensorSpec(name: p + "ffn_down.weight", storage: .affine8(rows: D, columns: F)),
            ]
        }
        return specs
    }

    /// Checks decoded index entries against `expectedTensors`: the same set
    /// of names, and each entry's dtype, logical shape and payload sizes.
    package func checkEntries(_ entries: [GTurboResidentIndexEntryV1]) throws {
        let byName = Dictionary(entries.map { ($0.name, $0) }, uniquingKeysWith: { first, _ in first })
        let specs = expectedTensors()
        let expectedNames = Set(specs.map(\.name))
        let extra = Set(byName.keys).subtracting(expectedNames).sorted()
        guard extra.isEmpty else {
            throw TinyTitanFormatError.invalid(field: "dflash.weights", reason: "unexpected tensors \(extra.prefix(5))")
        }
        for spec in specs {
            guard let entry = byName[spec.name] else {
                throw TinyTitanFormatError.invalid(field: "dflash.weights", reason: "missing \(spec.name)")
            }
            let field = "dflash.weights[\(spec.name)]"
            switch spec.storage {
            case .affine8(let rows, let columns):
                let groups = UInt64(rows * columns / Self.groupSize)
                guard entry.dtype == GTurboFormatV1.DType.u32.rawValue,
                      entry.shape == [UInt32(rows), UInt32(columns), 0, 0],
                      entry.sizeBytes == UInt64(rows * columns),
                      entry.scaleSize == groups * 2, entry.biasSize == groups * 2 else {
                    throw TinyTitanFormatError.invalid(
                        field: field,
                        reason: "is not \(rows) x \(columns) 8-bit affine (dtype \(entry.dtype), shape \(entry.shape), "
                            + "\(entry.sizeBytes) bytes, scales \(entry.scaleSize), biases \(entry.biasSize))")
                }
            case .fp32(let shape):
                var padded = shape.map(UInt32.init)
                while padded.count < 4 { padded.append(0) }
                guard entry.dtype == GTurboFormatV1.DType.fp32.rawValue, entry.shape == padded,
                      entry.sizeBytes == UInt64(shape.reduce(1, *) * 4),
                      entry.scaleSize == 0, entry.biasSize == 0 else {
                    throw TinyTitanFormatError.invalid(
                        field: field, reason: "is not fp32 \(shape) (dtype \(entry.dtype), shape \(entry.shape))")
                }
            }
        }
    }

    package static func decode(_ data: Data) throws -> DFlashManifestV1 {
        let manifest: DFlashManifestV1
        do {
            manifest = try JSONDecoder().decode(DFlashManifestV1.self, from: data)
        } catch {
            throw TinyTitanFormatError.invalid(field: "dflash.manifest", reason: "\(error)")
        }
        try manifest.validate()
        return manifest
    }

    package func encoded() throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        return try encoder.encode(self)
    }

    /// Whether `data` is a DFlash manifest, judged by its `magic` alone, so a
    /// directory scanner can tell a drafter from a broken target install.
    package static func isDFlashManifest(_ data: Data) -> Bool {
        struct Peek: Decodable { let magic: String? }
        return (try? JSONDecoder().decode(Peek.self, from: data))?.magic == Self.magic
    }
}
