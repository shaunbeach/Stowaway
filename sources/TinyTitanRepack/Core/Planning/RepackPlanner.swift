import Foundation
import TinyTitanFormat

/// On-disk page alignment unit for `.gturbo` files. Fixed at 16 KB regardless
/// of host page size — the format is the contract, not the kernel.
enum Layout {
    static let pageBytes: UInt64 = 16_384
}

// MARK: - Plan data types

struct ResidentEntry: Sendable {
    let name: String
    /// dtype byte for IndexEntry: 0 = U32, 1 = BF16, 2 = FP16, 3 = FP32.
    let dtype: UInt8
    /// Logical shape after dequant (max rank 4; trailing zeros).
    let logicalShape4: [UInt32]
    /// File offset where the (packed) weight bytes start.
    let fileOffset: UInt64
    /// Size in bytes of the weight bytes.
    let sizeBytes: UInt64
    /// Offset where BF16 scales start (0 if none).
    let scaleOffset: UInt64
    let scaleSize: UInt64
    /// Offset where BF16 biases start (0 if none).
    let biasOffset: UInt64
    let biasSize: UInt64
    /// Quantization spec (nil for unquantized scalars/norms).
    let quantSpec: QuantSpec?

    /// Source tensors that supply this entry's bytes.
    let sourceWeight: SourceTensor
    let sourceScales: SourceTensor?
    let sourceBiases: SourceTensor?
}

struct ResidentFilePlan: Sendable {
    let path: String
    let entries: [ResidentEntry]
    let stringTable: [UInt8]
    let stringTableOffsets: [UInt32]   // per-entry offsets into the table
    let indexSize: UInt64              // header + entries + table + padding
    let residentSize: UInt64           // tensor payload region
    var totalSize: UInt64 { indexSize + residentSize }
}

struct PerExpertTensorSlice: Sendable {
    let role: String                   // "gate" | "up" | "down"
    let component: String              // "weights" | "scales" | "biases"
    let dtype: UInt8                   // 0=U32, 1=BF16
    let logicalShape: [UInt64]         // per-expert logical shape
    let offsetInExpertBlob: UInt64     // within each expert blob
    let sizeInExpertBlob: UInt64
    /// For each expert e (0..<expertsPerLayer): source byte offset & size.
    let sourceOffsetPerExpert: UInt64  // stride per expert in source
    let sourceTensor: SourceTensor
    let bitsForWeights: Int?           // 4 for routed expert weight; nil for scales/biases
}

struct LayerFilePlan: Sendable {
    let layerIndex: Int
    let path: String
    let expertsPerLayer: Int
    let expertStride: UInt64
    let subTensors: [PerExpertTensorSlice]  // 9 entries: gate/up/down × {weights, scales, biases}
    var fileSize: UInt64 { UInt64(expertsPerLayer) * expertStride }

    func physicalRank(for logicalExpert: Int) -> Int {
        logicalExpert
    }

    init(layerIndex: Int,
                path: String,
                expertsPerLayer: Int,
                expertStride: UInt64,
                subTensors: [PerExpertTensorSlice]) {
        self.layerIndex = layerIndex
        self.path = path
        self.expertsPerLayer = expertsPerLayer
        self.expertStride = expertStride
        self.subTensors = subTensors
    }
}

/// A source file copied into the install verbatim, outside the tensor
/// payload. Qwen3.8-Flash-Next's n-gram table is 102 GB of fp16 rows that the
/// runtime gathers per token straight off storage: it is already
/// row-addressable, so restructuring it would only cost a rewrite of the
/// largest file in the install.
struct PassthroughFile: Sendable, Equatable {
    let sourceName: String
    let destinationName: String
    let size: UInt64
    /// A missing optional file leaves the model runnable in a reduced mode
    /// rather than failing the install.
    let required: Bool
}

struct RepackPlan: Sendable {
    let arch: ArchInfo
    let baseMode: String                  // "affine"
    let baseGroupSize: Int                // 64
    let bitsOverrideCount: Int
    let resident: ResidentFilePlan
    let layers: [LayerFilePlan]
    let matchedModelID: String?
    let excludedMultimodalTensorNames: [String]
    let passthroughFiles: [PassthroughFile]
    /// Routed-expert tensor stems stored in a scheme other than affine
    /// ("…mlp.switch_mlp.gate_proj" -> "nvfp4"), for the manifest.
    var expertSchemes: [String: String] = [:]
    /// Their nominal widths (`gguf_q3_k` -> 3), for the manifest slot.
    var expertSchemeBits: [String: Int] = [:]
}

extension RepackPlanner {
    /// The largest single non-tensor file the repacker will carry, and therefore
    /// the smallest per-file cap a receipt verifier may use.
    ///
    /// `VerifiedInstallTool.payloadMaxBytes` is that cap and used to be pinned at
    /// 128 GiB while this table admitted 256 GiB for `ngram_table.bin`: an install
    /// the repacker had just written by design was one `--verify-install`
    /// refused, with "manifest size … exceeds the per-file cap" naming that file.
    /// Both read this constant now, so they cannot drift apart again.
    static let maximumPassthroughFileBytes: UInt64 = 256 * 1024 * 1024 * 1024

    /// Non-tensor files this family needs copied into the install. Sizes are
    /// resolved from the remote before planning, because they are standalone
    /// files rather than entries in the safetensors index.
    static func passthroughRequirements(
        family: RepackModelFamily
    ) -> [(name: String, required: Bool, capBytes: UInt64)] {
        switch family {
        case .qwen36, .qwen36MTP, .qwen38flashMTP, .flint, .maxwell, .inkling2Loop, .gemma4:
            // The draft needs no sidecar files of its own: it has no n-gram
            // block, and its embedding and head are the target's.
            return []
        case .lfm2moe:
            return []
        case .qwen35Dense:
            // A dense Qwen 3.5 has no hashed n-gram block and no PLE
            // constants; its tokenizer travels with the payload like every
            // other family's.
            return []
        case .qwen38flash:
            return [
                // The PLE hash constants: multipliers, per-head offsets and
                // prime vocabulary sizes. Without them the n-gram ids cannot
                // be computed at all, so this one is required.
                ("ple_constants.json", true, 1 * 1024 * 1024),
                // The table itself. Optional by design: the upstream runtime
                // skips the PLE block and stays coherent without it, so a
                // 102 GB download should not be forced on someone who wants
                // the backbone first.
                ("ngram_table.bin", false, maximumPassthroughFileBytes),
            ]
        }
    }
}

// MARK: - Planner

enum RepackPlanner {

    /// Classify a tensor name. Routed-expert tensors split off the LM bucket.
    enum Bucket: Equatable {
        case lmResident
        case routedExpert(role: String, layer: Int)   // role = "gate"|"up"|"down"
        case excludedMultimodal
        /// Belongs to a sidecar installed separately, not to this model's
        /// payload. Qwen3.8-Flash-Next ships its MTP draft inside the target's
        /// index; the draft carries its own 512-expert set and is installed as
        /// its own directory, exactly like the Ornith MTP sidecar.
        case excludedSidecar
        case unknown
    }

    static func classify(_ name: String, numLayers: Int,
                         family: RepackModelFamily) -> Bucket {
        if family == .qwen36MTP {
            if name.hasPrefix("layers.") {
                if let role = routedExpertRole(in: name),
                   let layer = layerIndex(in: name),
                   layer >= 0 && layer < numLayers {
                    return .routedExpert(role: role, layer: layer)
                }
                return .lmResident
            }
            if name == "norm.weight" || name.hasPrefix("fc.")
                || name.hasPrefix("pre_fc_norm_") {
                return .lmResident
            }
            return .unknown
        }
        if family == .qwen38flashMTP {
            // Mirror image of the target's rule: this install is only the
            // `mtp.*` namespace, and everything else belongs to the model it
            // drafts for. The prefix is stripped so the sidecar reads as the
            // one-layer model it is.
            guard name.hasPrefix("mtp.") else { return .excludedSidecar }
            let stripped = String(name.dropFirst("mtp.".count))
            if let role = routedExpertRole(in: stripped),
               let layer = layerIndex(in: stripped),
               layer >= 0 && layer < numLayers {
                return .routedExpert(role: role, layer: layer)
            }
            return .lmResident
        }
        if family == .qwen38flash {
            // The MTP draft rides in the target's index but is a separate
            // install; skip it here rather than folding a second model's
            // experts into this payload.
            if name.hasPrefix("mtp.") { return .excludedSidecar }
            if isMultimodalTensorName(name) { return .excludedMultimodal }
            // `lm_head.*` sits at the top level in this family, not under the
            // language-model prefix the way qwen36 spells it.
            if name.hasPrefix("lm_head.") { return .lmResident }
            if name.hasPrefix("model.language_model.") {
                if let role = routedExpertRole(in: name),
                   let layer = layerIndex(in: name),
                   layer >= 0 && layer < numLayers {
                    return .routedExpert(role: role, layer: layer)
                }
                return .lmResident
            }
            return .unknown
        }
        if family == .flint || family == .maxwell || family == .inkling2Loop {
            if isMultimodalTensorName(name) { return .excludedMultimodal }
            if name.hasPrefix("model.layers.") {
                if let role = routedExpertRole(in: name),
                   let layer = layerIndex(in: name),
                   layer >= 0 && layer < numLayers {
                    return .routedExpert(role: role, layer: layer)
                }
                return .lmResident
            }
            if name.hasPrefix("model.") || name.hasPrefix("lm_head.") {
                return .lmResident
            }
            return .unknown
        }
        if name.hasPrefix("language_model.") {
            // Routed expert?
            if let role = routedExpertRole(in: name),
               let layer = layerIndex(in: name),
               layer >= 0 && layer < numLayers {
                return .routedExpert(role: role, layer: layer)
            }
            return .lmResident
        }
        if isMultimodalTensorName(name) {
            return .excludedMultimodal
        }
        return .unknown
    }

    private static func routedExpertRole(in name: String) -> String? {
        guard name.contains(".mlp.switch_mlp.") else { return nil }
        if name.contains(".gate_proj.") { return "gate" }
        if name.contains(".up_proj.")   { return "up" }
        if name.contains(".down_proj.") { return "down" }
        return nil
    }

    private static func layerIndex(in name: String) -> Int? {
        // matches "...layers.<N>...."
        let marker = name.hasPrefix("layers.") ? "layers." : ".layers."
        guard let r = name.range(of: marker) else { return nil }
        let tail = name[r.upperBound...]
        guard let dot = tail.firstIndex(of: ".") else { return nil }
        return Int(tail[tail.startIndex..<dot])
    }

    /// Build the plan from parsed shard headers + source metadata.
    /// - throws: classification + companion + override count failures.
    static func plan(meta: IndexLoader.SourceMetadata,
                            arch: ArchInfo,
                            shardHeaders: [Safetensors.Header],
                            outputDir: String,
                            passthroughFiles: [PassthroughFile] = []) throws -> RepackPlan {

        // Companion tensors may live in different shards, so resolve them
        // through one global registry.
        var registry: [String: SourceTensor] = [:]
        registry.reserveCapacity(meta.weightMap.count)
        for h in shardHeaders {
            for t in h.tensors { registry[t.name] = t }
        }

        // Source allowlisting owns exact fingerprint validation. Preserve the
        // declared override count for the output manifest audit.
        let bitsOverrideCount = meta.bitsOverrides.count

        var lmResidentBases: [String] = []
        var excludedMultimodalNames: [String] = []
        var routedByLayerAndRole: [Int: [String: String]] = [:]
        for (name, _) in registry {
            // Companion tensors (.scales/.biases) are dropped together with
            // their primary tensor below; listing them separately would make
            // `excludedMultimodalTensorNames` mention tensors that are never
            // planned on their own.
            if name.hasSuffix(".scales") || name.hasSuffix(".biases") { continue }
            if isMultimodalTensorName(name) {
                excludedMultimodalNames.append(name)
            }
            let b = classify(name, numLayers: arch.numLayers, family: arch.family)
            switch b {
            case .lmResident:                   lmResidentBases.append(name)
            case .routedExpert(let role, let layer):
                var byRole = routedByLayerAndRole[layer] ?? [:]
                if byRole[role] != nil {
                    throw RepackError.configurationInvalid(detail:
                        "two routed-expert tensors for layer \(layer) role \(role)")
                }
                byRole[role] = name
                routedByLayerAndRole[layer] = byRole
            case .excludedMultimodal:           continue
            case .excludedSidecar:              continue
            case .unknown:                      throw RepackError.unknownTensorPrefix(name: name)
            }
        }

        // Sort deterministically. The LM order follows a fixed template.
        lmResidentBases.sort(by: lmResidentOrdering(family: arch.family))
        excludedMultimodalNames.sort()

        let residentPath = (outputDir as NSString).appendingPathComponent("model_weights.bin")
        let resident = try planResidentFile(path: residentPath,
                                            baseNames: lmResidentBases,
                                            family: arch.family,
                                            registry: registry, meta: meta)

        let layersDir = (outputDir as NSString).appendingPathComponent("packed_experts")
        var layerPlans: [LayerFilePlan] = []
        layerPlans.reserveCapacity(arch.numLayers)
        for layer in 0..<arch.numLayers {
            let bundle = routedByLayerAndRole[layer] ?? [:]
            // Synthetic snapshots may legitimately have no routed experts.
            guard let gName = bundle["gate"], let uName = bundle["up"], let dName = bundle["down"] else {
                if bundle.isEmpty {
                    layerPlans.append(LayerFilePlan(layerIndex: layer,
                                                    path: (layersDir as NSString).appendingPathComponent("layer_\(String(format: "%02d", layer)).bin"),
                                                    expertsPerLayer: 0,
                                                    expertStride: 0,
                                                    subTensors: []))
                    continue
                }
                throw RepackError.configurationInvalid(detail:
                    "layer \(layer) routed-expert bundle incomplete: \(bundle)")
            }
            let path = (layersDir as NSString)
                .appendingPathComponent("layer_\(String(format: "%02d", layer)).bin")
            let lp = try planLayerFile(path: path, layer: layer,
                                       gateName: gName, upName: uName, downName: dName,
                                       registry: registry, meta: meta, arch: arch)
            layerPlans.append(lp)
        }

        let matched = SourceFingerprint.modelID(forIndexSha256: meta.indexSha256Hex)

        var expertSchemes: [String: String] = [:]
        var expertSchemeBits: [String: Int] = [:]
        for byRole in routedByLayerAndRole.values {
            for name in byRole.values {
                let spec = IndexLoader.quantSpec(forTensor: name, meta: meta)
                guard spec.mode != "affine" else { continue }
                let stem = name.hasSuffix(".weight") ? String(name.dropLast(".weight".count)) : name
                expertSchemes[stem] = spec.mode
                expertSchemeBits[stem] = spec.bits
            }
        }
        // A GGUF import keeps each layer's formats, so layers can differ in
        // size (Q3_K_M widens half the down projections); each keeps its own
        // stride and the layout records it (`GTurboLayerV1.expertStride`).

        return RepackPlan(arch: arch,
                          baseMode: meta.baseMode,
                          baseGroupSize: meta.baseGroupSize,
                          bitsOverrideCount: bitsOverrideCount,
                          resident: resident,
                          layers: layerPlans,
                          matchedModelID: matched,
                          excludedMultimodalTensorNames: excludedMultimodalNames,
                          passthroughFiles: passthroughFiles,
                          expertSchemes: expertSchemes,
                          expertSchemeBits: expertSchemeBits)
    }

    private static func isMultimodalTensorName(_ name: String) -> Bool {
        name.hasPrefix("vision_tower.") ||
            name.hasPrefix("embed_vision.") ||
            name.hasPrefix("audio_tower.")
    }

    // MARK: - Resident planning

    private static func planResidentFile(path: String,
                                         baseNames: [String],
                                         family: RepackModelFamily,
                                         registry: [String: SourceTensor],
                                         meta: IndexLoader.SourceMetadata) throws
                                        -> ResidentFilePlan {
        let entryCount = baseNames.count

        var stringTable: [UInt8] = []
        var offsets: [UInt32] = []
        offsets.reserveCapacity(entryCount)
        let destinationNames = baseNames.map { residentDestinationName($0, family: family) }
        for n in destinationNames {
            offsets.append(UInt32(stringTable.count))
            stringTable.append(contentsOf: n.utf8)
        }

        // Index size includes the fixed header, fixed-width entries, and the
        // string table, padded to a 16 KB page boundary.
        let rawIdx = UInt64(GTurboBinary.indexHeaderBytes
            + entryCount * GTurboBinary.indexEntryBytes
            + stringTable.count)
        let indexSize = roundUpToPage(rawIdx)

        var fileCursor = indexSize
        var entries: [ResidentEntry] = []
        entries.reserveCapacity(entryCount)
        // Every tensor and companion starts on a 4-byte boundary: the affine
        // kernels read weights as UInt32 and refuse an offset that is not.
        // Gemma 4's `layer_scalar` is one bf16 (2 bytes), and packed back to
        // back it left every later tensor 2 bytes off -- which the 4-bit path
        // tolerated and the 8-bit GEMV traps on. A no-op for every family
        // whose tensors are all multiples of four bytes.
        func align4(_ v: UInt64) -> UInt64 { (v + 3) / 4 * 4 }

        for (sourceName, name) in zip(baseNames, destinationNames) {
            fileCursor = align4(fileCursor)
            guard let weight = registry[sourceName] else {
                throw RepackError.missingTensor(name: sourceName)
            }
            let dtype = ietnyDtype(weight.dtype)
            let isQuantizedPacked = (weight.dtype == .u32) && sourceName.hasSuffix(".weight")

            if isQuantizedPacked {
                let base = String(sourceName.dropLast(".weight".count))
                guard let scales = registry[base + ".scales"] else {
                    throw RepackError.missingScalesCompanion(name: name)
                }
                guard let biases = registry[base + ".biases"] else {
                    throw RepackError.missingBiasesCompanion(name: name)
                }
                if scales.dtype != .bf16 || biases.dtype != .bf16 {
                    throw RepackError.dtypeMismatch(name: name,
                        detail: "expected BF16 scales/biases, got \(scales.dtype)/\(biases.dtype)")
                }
                let spec = IndexLoader.quantSpec(forTensor: sourceName, meta: meta)
                let logical = try logicalShape(forPackedSource: weight.shape,
                                               scalesShape: scales.shape)

                let wOff = fileCursor
                let wSize = weight.sizeBytes
                let sOff = align4(wOff + wSize)
                let sSize = scales.sizeBytes
                let bOff = align4(sOff + sSize)
                let bSize = biases.sizeBytes
                fileCursor = bOff + bSize

                entries.append(ResidentEntry(
                    name: name, dtype: 0,
                    logicalShape4: try padTo4(logical),
                    fileOffset: wOff, sizeBytes: wSize,
                    scaleOffset: sOff, scaleSize: sSize,
                    biasOffset: bOff, biasSize: bSize,
                    quantSpec: spec,
                    sourceWeight: weight, sourceScales: scales, sourceBiases: biases))
            } else {
                // Unquantized (BF16 norm / scalar) — no companions.
                let off = fileCursor
                let size = weight.sizeBytes
                fileCursor = off + size

                entries.append(ResidentEntry(
                    name: name, dtype: dtype,
                    logicalShape4: try padTo4(weight.shape),
                    fileOffset: off, sizeBytes: size,
                    scaleOffset: 0, scaleSize: 0,
                    biasOffset: 0, biasSize: 0,
                    quantSpec: nil,
                    sourceWeight: weight, sourceScales: nil, sourceBiases: nil))
            }
        }

        let residentSize = fileCursor - indexSize

        return ResidentFilePlan(path: path,
                                entries: entries,
                                stringTable: stringTable,
                                stringTableOffsets: offsets,
                                indexSize: indexSize,
                                residentSize: residentSize)
    }

    // MARK: - Layer planning

    private static func planLayerFile(path: String, layer: Int,
                                      gateName: String, upName: String, downName: String,
                                      registry: [String: SourceTensor],
                                      meta: IndexLoader.SourceMetadata,
                                      arch: ArchInfo) throws -> LayerFilePlan {
        let expertCount = arch.numExperts
        guard expertCount > 0 else {
            throw RepackError.configurationInvalid(
                detail: "layer \(layer) has routed experts but numExperts is zero")
        }
        let roles: [(role: String, name: String)] = [
            ("gate", gateName), ("up", upName), ("down", downName)
        ]
        var subs: [PerExpertTensorSlice] = []
        subs.reserveCapacity(9)
        var blobCursor: UInt64 = 0

        for (role, name) in roles {
            guard let w = registry[name] else { throw RepackError.missingTensor(name: name) }
            if w.dtype != .u32 || w.shape.count != 3 || Int(w.shape[0]) != expertCount {
                throw RepackError.shapeMismatch(name: name,
                    detail: "expected U32 rank-3 with leading \(expertCount), got \(w.dtype) \(w.shape)")
            }
            let base = name.hasSuffix(".weight") ? String(name.dropLast(".weight".count)) : name
            let spec = IndexLoader.quantSpec(forTensor: name, meta: meta)
            if let format = GGUFExpertBlockFormat(scheme: spec.mode) {
                subs += try ggufExpertSlices(role: role, name: name, tensor: w,
                                             scales: registry[base + ".scales"], format: format,
                                             expertCount: expertCount, arch: arch,
                                             blobCursor: &blobCursor)
                continue
            }
            guard let s = registry[base + ".scales"] else { throw RepackError.missingScalesCompanion(name: name) }
            guard let b = registry[base + ".biases"] else { throw RepackError.missingBiasesCompanion(name: name) }
            if s.dtype != .bf16 || b.dtype != .bf16 {
                throw RepackError.dtypeMismatch(name: name,
                    detail: "expected BF16 scales/biases, got \(s.dtype)/\(b.dtype)")
            }

            let perExpertWeightSize = w.sizeBytes / UInt64(expertCount)
            let perExpertScaleSize  = s.sizeBytes / UInt64(expertCount)
            let perExpertBiasSize   = b.sizeBytes / UInt64(expertCount)
            if perExpertWeightSize * UInt64(expertCount) != w.sizeBytes ||
               perExpertScaleSize  * UInt64(expertCount) != s.sizeBytes ||
               perExpertBiasSize   * UInt64(expertCount) != b.sizeBytes {
                throw RepackError.shapeMismatch(name: name,
                    detail: "source bytes not evenly divisible by \(expertCount) experts")
            }

            let perExpertSourceShape = Array(w.shape.dropFirst())
            let scalesLogical = Array(s.shape.dropFirst())
            let biasesLogical = Array(b.shape.dropFirst())
            let logicalPerExpert: [UInt64]
            if spec.mode == "nvfp4" {
                logicalPerExpert = try nvfp4LogicalShape(
                    name: name, packed: perExpertSourceShape,
                    scaleBytes: perExpertScaleSize, matrixScaleBytes: perExpertBiasSize)
            } else {
                logicalPerExpert = try logicalShape(forPackedSource: perExpertSourceShape,
                                                    scalesShape: scalesLogical)
            }

            let wSlice = PerExpertTensorSlice(
                role: role, component: "weights", dtype: 0,
                logicalShape: logicalPerExpert,
                offsetInExpertBlob: blobCursor, sizeInExpertBlob: perExpertWeightSize,
                sourceOffsetPerExpert: perExpertWeightSize, sourceTensor: w,
                bitsForWeights: spec.bits)
            blobCursor += perExpertWeightSize
            let sSlice = PerExpertTensorSlice(
                role: role, component: "scales", dtype: 1,
                logicalShape: scalesLogical,
                offsetInExpertBlob: blobCursor, sizeInExpertBlob: perExpertScaleSize,
                sourceOffsetPerExpert: perExpertScaleSize, sourceTensor: s,
                bitsForWeights: nil)
            blobCursor += perExpertScaleSize
            let bSlice = PerExpertTensorSlice(
                role: role, component: "biases", dtype: 1,
                logicalShape: biasesLogical,
                offsetInExpertBlob: blobCursor, sizeInExpertBlob: perExpertBiasSize,
                sourceOffsetPerExpert: perExpertBiasSize, sourceTensor: b,
                bitsForWeights: nil)
            blobCursor += perExpertBiasSize

            subs.append(wSlice); subs.append(sSlice); subs.append(bSlice)
        }

        let expertStride = roundUpToPage(blobCursor)
        return LayerFilePlan(layerIndex: layer, path: path,
                             expertsPerLayer: expertCount,
                             expertStride: expertStride,
                             subTensors: subs)
    }

    /// One routed matrix kept in a GGUF's blocks: a single weight slice (the
    /// scales are inside the blocks) at a 16-byte-aligned offset, with the
    /// logical [rows, columns] the architecture implies.
    /// GGUF's NVFP4 adds the matrix's fp32 scale (`.scales`, 16 bytes an
    /// expert) as a second slice.
    private static func ggufExpertSlices(role: String, name: String, tensor: SourceTensor,
                                         scales: SourceTensor?, format: GGUFExpertBlockFormat,
                                         expertCount: Int, arch: ArchInfo,
                                         blobCursor: inout UInt64) throws -> [PerExpertTensorSlice] {
        var slices = [try ggufExpertSlice(role: role, name: name, tensor: tensor, format: format,
                                          expertCount: expertCount, arch: arch, blobCursor: &blobCursor)]
        guard format.hasMatrixScale || scales != nil else { return slices }
        guard let scales, scales.dtype == .u32, scales.sizeBytes == UInt64(expertCount * 16) else {
            throw RepackError.missingScalesCompanion(name: name)
        }
        blobCursor = (blobCursor + 15) / 16 * 16
        slices.append(PerExpertTensorSlice(
            role: role, component: "scales", dtype: 0, logicalShape: [4],
            offsetInExpertBlob: blobCursor, sizeInExpertBlob: 16,
            sourceOffsetPerExpert: 16, sourceTensor: scales, bitsForWeights: nil))
        blobCursor += 16
        return slices
    }

    private static func ggufExpertSlice(role: String, name: String, tensor: SourceTensor,
                                        format: GGUFExpertBlockFormat, expertCount: Int,
                                        arch: ArchInfo, blobCursor: inout UInt64) throws -> PerExpertTensorSlice {
        let (rows, columns) = role == "down"
            ? (arch.hiddenSize, arch.moeIntermediateSize)
            : (arch.moeIntermediateSize, arch.hiddenSize)
        guard let rowBytes = format.rowBytes(columns: columns),
              tensor.sizeBytes == UInt64(expertCount * rows * rowBytes) else {
            throw RepackError.shapeMismatch(name: name,
                detail: "\(format.scheme) expert matrix of \(rows)x\(columns) needs "
                    + "\(expertCount) x \(rows) rows of \(format.rowBytes(columns: columns) ?? 0) bytes, got \(tensor.sizeBytes)")
        }
        blobCursor = (blobCursor + 15) / 16 * 16
        let perExpert = UInt64(rows * rowBytes)
        let slice = PerExpertTensorSlice(
            role: role, component: "weights", dtype: 0,
            logicalShape: [UInt64(rows), UInt64(columns)],
            offsetInExpertBlob: blobCursor, sizeInExpertBlob: perExpert,
            sourceOffsetPerExpert: perExpert, sourceTensor: tensor,
            bitsForWeights: nil)
        blobCursor += perExpert
        return slice
    }

    // MARK: - Helpers

    private static func ietnyDtype(_ d: SourceTensor.Dtype) -> UInt8 {
        switch d { case .u32: 0; case .bf16: 1; case .fp16: 2; case .fp32: 3 }
    }

    private static func roundUpToPage(_ v: UInt64) -> UInt64 {
        let p = Layout.pageBytes
        return ((v + p - 1) / p) * p
    }

    private static func padTo4(_ s: [UInt64]) throws -> [UInt32] {
        var out: [UInt32] = []
        out.reserveCapacity(4)
        for v in s.prefix(4) {
            guard v <= UInt64(UInt32.max) else {
                throw RepackError.shapeMismatch(
                    name: "shape",
                    detail: "dimension \(v) does not fit a UInt32 index")
            }
            out.append(UInt32(v))
        }
        while out.count < 4 { out.append(0) }
        return out
    }

    /// Logical shape of an MLX packed quantized tensor. The scale grid is
    /// authoritative because six-bit values do not have an integral U32
    /// packing factor.
    /// Logical [rows, columns] of one NVFP4 expert matrix, checking its
    /// companions' byte counts. The converter carries the E4M3 block scales
    /// (one byte per 16 columns) and the fp32 matrix scale (padded to 16 bytes,
    /// which keeps every region of the expert blob 16-byte aligned for the
    /// wide kernels) in BF16-typed containers, because the safetensors reader
    /// here has no 8-bit type; only their sizes matter.
    private static func nvfp4LogicalShape(name: String, packed: [UInt64],
                                          scaleBytes: UInt64,
                                          matrixScaleBytes: UInt64) throws -> [UInt64] {
        guard packed.count == 2 else {
            throw RepackError.shapeMismatch(name: name,
                detail: "NVFP4 expert matrix must be rank 2 per expert, got \(packed)")
        }
        let rows = packed[0], columns = packed[1] * 8
        guard columns % 64 == 0, scaleBytes == rows * columns / 16, matrixScaleBytes == 16 else {
            throw RepackError.shapeMismatch(name: name,
                detail: "NVFP4 \(rows)x\(columns): \(scaleBytes) block-scale bytes (want "
                    + "\(rows * columns / 16)) and \(matrixScaleBytes) matrix-scale bytes (want 16)")
        }
        return [rows, columns]
    }

    private static func logicalShape(forPackedSource source: [UInt64],
                                     scalesShape: [UInt64]) throws -> [UInt64] {
        guard !source.isEmpty else { return source }
        guard let lastScale = scalesShape.last else {
            throw RepackError.shapeMismatch(
                name: "scales",
                detail: "packed tensor has an empty scales shape")
        }
        let (scaled, overflow) = lastScale.multipliedReportingOverflow(by: 64)
        guard !overflow else {
            throw RepackError.shapeMismatch(
                name: "scales",
                detail: "scales dimension \(lastScale) overflows when scaled by 64")
        }
        var out = source
        out[out.count - 1] = scaled
        return out
    }

    /// Stable order for the resident LM tensor list. Embedding first, then
    /// per-layer groups in layer index order, then the final norm (and, for
    /// families with an untied head, `lm_head` last).
    private static func lmResidentOrdering(family: RepackModelFamily)
        -> (String, String) -> Bool {
        // Compute a sort key per name; we order by (group rank, layer, slot rank, name).
        func key(_ n: String) -> (Int, Int, Int, String) {
            if n == "language_model.model.embed_tokens.weight" { return (0, 0, 0, n) }
            if n == "language_model.model.norm.weight"          { return (3, 0, 0, n) }
            if n == "language_model.lm_head.weight"             { return (4, 0, 0, n) }
            if let li = layerIndex(in: n) {
                let slot = qwenSlotRank(in: n)
                return (1, li, slot, n)
            }
            return (2, 0, 0, n)
        }
        return { a, b in
            let ka = key(a), kb = key(b)
            if ka.0 != kb.0 { return ka.0 < kb.0 }
            if ka.1 != kb.1 { return ka.1 < kb.1 }
            if ka.2 != kb.2 { return ka.2 < kb.2 }
            return ka.3 < kb.3
        }
    }

    /// Within-layer slot order for the Qwen 3.6 family: full-attention
    /// projections/norms, then the gated-DeltaNet linear-attention bundle,
    /// then router, shared-expert gate and MLP, then the two layer norms.
    private static func qwenSlotRank(in n: String) -> Int {
        if n.contains(".self_attn.q_proj.weight")   { return 0 }
        if n.contains(".self_attn.k_proj.weight")   { return 1 }
        if n.contains(".self_attn.v_proj.weight")   { return 2 }
        if n.contains(".self_attn.o_proj.weight")   { return 3 }
        if n.contains(".self_attn.q_norm.weight")   { return 4 }
        if n.contains(".self_attn.k_norm.weight")   { return 5 }
        if n.contains(".linear_attn.in_proj_qkv.weight") { return 6 }
        if n.contains(".linear_attn.in_proj_z.weight")   { return 7 }
        if n.contains(".linear_attn.in_proj_a.weight")   { return 8 }
        if n.contains(".linear_attn.in_proj_b.weight")   { return 9 }
        if n.contains(".linear_attn.conv1d.weight")      { return 10 }
        if n.hasSuffix(".linear_attn.A_log")             { return 11 }
        if n.hasSuffix(".linear_attn.dt_bias")           { return 12 }
        if n.contains(".linear_attn.norm.weight")        { return 13 }
        if n.contains(".linear_attn.out_proj.weight")    { return 14 }
        if n.contains(".mlp.gate.weight")                { return 15 }
        if n.contains(".mlp.shared_expert_gate.weight")  { return 16 }
        if n.contains(".mlp.shared_expert.gate_proj.weight") { return 17 }
        if n.contains(".mlp.shared_expert.up_proj.weight")   { return 18 }
        if n.contains(".mlp.shared_expert.down_proj.weight") { return 19 }
        if n.hasSuffix(".input_layernorm.weight")        { return 20 }
        if n.hasSuffix(".post_attention_layernorm.weight") { return 21 }
        return 100
    }

    /// Normalize the sidecar's single decoder layer to the target tensor-name
    /// contract. MTP-only adapter tensors retain their upstream names.
    private static func residentDestinationName(_ source: String,
                                                family: RepackModelFamily) -> String {
        if family == .qwen38flashMTP {
            // Strip `mtp.` and put the decoder layer under the target's own
            // prefix, so the draft's layer body reuses the family schema
            // verbatim. The fusion projections and their norms stay at the
            // root: they exist only in the draft.
            let stripped = source.hasPrefix("mtp.")
                ? String(source.dropFirst("mtp.".count)) : source
            if stripped.hasPrefix("layers.") {
                return "model.language_model." + stripped
            }
            if stripped.hasPrefix("hyper_connection_mixer.") {
                return "model.language_model." + stripped
            }
            return stripped
        }
        guard family == .qwen36MTP else { return source }
        if source.hasPrefix("layers.") {
            return "language_model.model." + source
        }
        if source == "norm.weight" {
            return "language_model.model.norm.weight"
        }
        return source
    }
}
