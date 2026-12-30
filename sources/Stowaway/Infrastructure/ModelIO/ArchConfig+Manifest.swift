import Foundation

/// Resolving a model's architecture: the family's preset, or the manifest's own
/// declaration when the family has no preset.
///
/// `ArchConfig.knownArchitectures` holds one preset per family, which works
/// while a family has a single geometry. The dense Qwen 3.5 family does not:
/// the 2B and 4B are hidden 2048 with a 6144-wide FFN and the 9B is 12288, all
/// under one `ModelFamily` case. Rather than split the enum or carry three
/// presets, the architecture comes from the manifest, which already declares
/// every field the presets spell -- geometry, the full-attention layer mask,
/// the Gated-DeltaNet widths, and the layer conventions.
///
/// The conventions are *required*, not defaulted. The presets state them per
/// family and the kernels depend on them structurally: reading a gated
/// attention output as ungated, or a NeoX sub-dimension RoPE as the interleaved
/// one, yields fluent nonsense rather than a shape error, so a manifest that
/// omits one is refused by name instead of being run under an assumption.
public enum ArchResolutionError: Error, CustomStringConvertible {
    case unsupportedFamily(String)
    case manifestOmitsField(family: String, field: String)
    case unsupportedGeometry(family: String, detail: String)

    public var description: String {
        switch self {
        case .unsupportedFamily(let family):
            return "model declares family \(family), which this runtime does not implement"
        case .manifestOmitsField(let family, let field):
            return "the \(family) manifest does not declare \(field); this family's "
                + "architecture is read from the manifest, and that field cannot be "
                + "assumed without risking a silently wrong model"
        case .unsupportedGeometry(let family, let detail):
            return "this \(family) geometry is outside what the kernels run: needs \(detail)"
        }
    }
}

extension ArchConfig {

    /// The architecture to load a model at: its family's preset when there is
    /// one, otherwise the manifest's own declaration.
    public static func resolved(forFamily family: ModelFamily,
                                directoryURL: URL) throws -> ArchConfig {
        if family == .qwen36 {
            let manifest = try ManifestReader.read(directoryURL: directoryURL)
            if manifest.arch.numExperts == 128 {
                return .qwen36_19B_A3B
            }
            return knownArchitectures[.qwen36] ?? .qwen36_35B_A3B
        }
        if family == .qwen38flash {
            let manifest = try ManifestReader.read(directoryURL: directoryURL)
            // Any size of the Qwen4-Exp architecture (Qwen3.8-Flash-Next, its
            // pruned variants, a Qwen4 at another width): the repacker writes
            // the whole geometry into the manifest, and every tensor is then
            // checked against it at load, so a manifest that disagrees with its
            // own payload is refused there. Presets remain for a manifest from
            // before those fields were written.
            if manifest.arch.hcCount != nil {
                return try qwen4Exp(manifest: manifest.arch)
            }
            if manifest.arch.numExperts == 256 {
                return .qwen38_65B_A6B
            }
            return knownArchitectures[.qwen38flash] ?? .qwen38FlashNext
        }
        if family == .lfm2moe {
            let manifest = try ManifestReader.read(directoryURL: directoryURL)
            if manifest.arch.numExperts == 32 || manifest.arch.numLayers == 24 {
                return .lfm2_8B_A1B
            }
            return knownArchitectures[.lfm2moe] ?? .lfm2_24B_A2B
        }
        if let preset = knownArchitectures[family] { return preset }
        // Only the dense family is known to be readable this way. Anything else
        // keeps the previous behaviour: refused by name.
        guard family == .qwen35Dense else {
            throw ArchResolutionError.unsupportedFamily(family.rawValue)
        }
        // `read`, not `load`: this is precisely the case `load` cannot serve --
        // there is no GPU config to validate the manifest against yet.
        let manifest = try ManifestReader.read(directoryURL: directoryURL)
        return try from(manifest: manifest.arch, family: family)
    }

    /// A Qwen4-Exp (`qwen38flash`) geometry, read from the manifest: the
    /// fields the presets hardcode for Qwen3.8-Flash-Next 125B-A6B, so another
    /// size of the same architecture loads without a preset of its own. What
    /// the family fixes rather than the checkpoint -- the sigmoid-gated
    /// DeltaNet output, no mHC Sinkhorn passes -- is stated here, and the
    /// result is refused when a kernel cannot run it.
    static func qwen4Exp(manifest arch: ManifestArch) throws -> ArchConfig {
        let family = ModelFamily.qwen38flash
        func required<T>(_ value: T?, _ field: String) throws -> T {
            guard let value else {
                throw ArchResolutionError.manifestOmitsField(family: family.rawValue, field: field)
            }
            return value
        }
        let config = ArchConfig(
            hiddenSize: arch.hiddenSize,
            intermediateSize: arch.ffnIntermediate,
            moeIntermediateSize: arch.moeIntermediateSize,
            numHeads: arch.numHeads,
            numKVHeads: arch.numKVHeads,
            numFullKVHeads: arch.numFullKVHeads,
            headDim: arch.headDim,
            fullHeadDim: arch.fullHeadDim,
            vocabSize: arch.vocabSize,
            slidingWindow: arch.slidingWindow,
            finalLogitSoftcap: arch.finalLogitSoftcap,
            ropeTheta: arch.ropeTheta,
            fullRopeTheta: arch.fullRopeTheta,
            partialRotaryFactor: arch.partialRotaryFactor,
            numLayers: arch.numLayers,
            numExperts: arch.numExperts,
            topKExperts: arch.topKExperts,
            tieWordEmbeddings: arch.tieWordEmbeddings,
            attentionKEqV: arch.attentionKEqV,
            fullAttentionLayerMask: arch.fullAttentionLayerMask.map { UInt8($0) },
            hiddenActivation: arch.hiddenActivation,
            family: family,
            attnOutputGate: try required(arch.attnOutputGate, "attnOutputGate"),
            attentionScale: try required(arch.attentionScale, "attentionScale"),
            embeddingScaledBySqrtHidden: try required(arch.embeddingScaledBySqrtHidden,
                                                      "embeddingScaledBySqrtHidden"),
            routerScaled: try required(arch.routerScaled, "routerScaled"),
            ffnSandwichNorms: try required(arch.ffnSandwichNorms, "ffnSandwichNorms"),
            sharedExpertGated: try required(arch.sharedExpertGated, "sharedExpertGated"),
            ropeNeoxSubdim: try required(arch.ropeNeoxSubdim, "ropeNeoxSubdim"),
            linearAttention: LinearAttentionConfig(
                numKHeads: try required(arch.linearNumKHeads, "linearNumKHeads"),
                numVHeads: try required(arch.linearNumVHeads, "linearNumVHeads"),
                keyHeadDim: try required(arch.linearKeyHeadDim, "linearKeyHeadDim"),
                valueHeadDim: try required(arch.linearValueHeadDim, "linearValueHeadDim"),
                convKernelSize: try required(arch.linearConvKernelSize, "linearConvKernelSize"),
                outputGate: .sigmoid),
            hyperConnections: HyperConnectionConfig(
                count: try required(arch.hcCount, "hcCount"),
                lowRank: try required(arch.hcLowRank, "hcLowRank")),
            sparseIndexer: SparseIndexerConfig(
                numHeads: try required(arch.indexerNumHeads, "indexerNumHeads"),
                numKVHeads: try required(arch.indexerNumKVHeads, "indexerNumKVHeads"),
                headDim: try required(arch.indexerHeadDim, "indexerHeadDim"),
                budget: try required(arch.indexerBudget, "indexerBudget"),
                compressRatio: try required(arch.indexerCompressRatio, "indexerCompressRatio")),
            ple: PLEConfig(
                layerIndices: try required(arch.pleLayerIndices, "pleLayerIndices"),
                embedDim: try required(arch.pleEmbedDim, "pleEmbedDim"),
                convKernelSize: try required(arch.pleConvKernelSize, "pleConvKernelSize"),
                ngramSize: try required(arch.pleNgramSize, "pleNgramSize"),
                vocabSizeBase: try required(arch.pleVocabSizeBase, "pleVocabSizeBase"),
                headsPerNgram: try required(arch.pleHeadsPerNgram, "pleHeadsPerNgram"),
                vocabDivisor: try required(arch.pleVocabDivisor, "pleVocabDivisor"),
                // Unused at run time: the hash constants come from the
                // install's ple_constants.json, never re-derived from a seed.
                seed: 1234),
            routerNormTopK: try required(arch.routerNormTopK, "routerNormTopK"),
            quantGroupSize: try required(arch.quantGroupSize, "quantGroupSize"))
        try validateQwen4ExpSupport(config)
        return config
    }

    /// Refuses a Qwen4-Exp geometry a kernel on the path cannot run, by name,
    /// instead of loading it and computing nonsense. The bounds are the
    /// kernels' own: the router's 512-expert scratch, the streamed top-k, the
    /// group-of-64 GEMVs, a hyper-connection stream count the read/inject
    /// paths handle, one PLE layer's convolution width.
    static func validateQwen4ExpSupport(_ c: ArchConfig) throws {
        var problems: [String] = []
        func want(_ ok: Bool, _ what: String) { if !ok { problems.append(what) } }
        want(c.hiddenSize > 0 && c.hiddenSize % 64 == 0, "hidden size a multiple of 64")
        want(c.moeIntermediateSize % 64 == 0 && c.intermediateSize % 64 == 0, "FFN widths multiples of 64")
        want((1...512).contains(c.numExperts), "1-512 routed experts")
        want((1...16).contains(c.topKExperts) && c.topKExperts <= c.numExperts, "top-k 1-16")
        want(c.numKVHeads > 0 && c.numHeads % c.numKVHeads == 0, "query heads a multiple of KV heads")
        want(c.linearAttention.numKHeads > 0
             && c.linearAttention.numVHeads % c.linearAttention.numKHeads == 0,
             "DeltaNet value heads a multiple of key heads")
        want((1...8).contains(c.hyperConnections.count), "1-8 hyper-connection streams")
        want(c.hyperConnections.lowRank > 0, "a positive hyper-connection rank")
        want(c.sparseIndexer.numHeads > 0 && c.sparseIndexer.compressRatio > 0
             && c.sparseIndexer.budget % c.sparseIndexer.compressRatio == 0,
             "an indexer budget that is whole compressed blocks")
        want(c.ple.layerIndices.allSatisfy { (0..<c.numLayers).contains($0) }, "PLE layers inside the stack")
        want(c.ple.headsPerNgram > 0 && c.ple.ngramSize >= 2, "a PLE n-gram of at least 2 tokens")
        want(c.fullAttentionLayerMask.count == c.numLayers, "one layer kind per layer")
        guard problems.isEmpty else {
            throw ArchResolutionError.unsupportedGeometry(
                family: c.family.rawValue, detail: problems.joined(separator: ", "))
        }
    }

    /// The architecture a manifest declares.
    static func from(manifest arch: ManifestArch, family: ModelFamily) throws -> ArchConfig {
        func required<T>(_ value: T?, _ field: String) throws -> T {
            guard let value else {
                throw ArchResolutionError.manifestOmitsField(family: family.rawValue,
                                                            field: field)
            }
            return value
        }
        // The Gated-DeltaNet geometry, on the same terms: the CPU engine reads
        // it from the snapshot config and the GPU path must read it from the
        // manifest rather than from a preset that describes another model.
        let linear = LinearAttentionConfig(
            numKHeads: try required(arch.linearNumKHeads, "linearNumKHeads"),
            numVHeads: try required(arch.linearNumVHeads, "linearNumVHeads"),
            keyHeadDim: try required(arch.linearKeyHeadDim, "linearKeyHeadDim"),
            valueHeadDim: try required(arch.linearValueHeadDim, "linearValueHeadDim"),
            convKernelSize: try required(arch.linearConvKernelSize, "linearConvKernelSize"),
            // Qwen 3.5 and 3.6 are the same lineage; Qwen3.8 is the family that
            // states `sigmoid`. Declared here rather than defaulted from the
            // other one, which is the point the config type makes.
            outputGate: .silu)
        return ArchConfig(
            hiddenSize: arch.hiddenSize,
            intermediateSize: arch.ffnIntermediate,
            moeIntermediateSize: arch.moeIntermediateSize,
            numHeads: arch.numHeads,
            numKVHeads: arch.numKVHeads,
            numFullKVHeads: arch.numFullKVHeads,
            headDim: arch.headDim,
            fullHeadDim: arch.fullHeadDim,
            vocabSize: arch.vocabSize,
            slidingWindow: arch.slidingWindow,
            finalLogitSoftcap: arch.finalLogitSoftcap,
            ropeTheta: arch.ropeTheta,
            fullRopeTheta: arch.fullRopeTheta,
            partialRotaryFactor: arch.partialRotaryFactor,
            numLayers: arch.numLayers,
            numExperts: arch.numExperts,
            topKExperts: arch.topKExperts,
            tieWordEmbeddings: arch.tieWordEmbeddings,
            attentionKEqV: arch.attentionKEqV,
            fullAttentionLayerMask: arch.fullAttentionLayerMask.map { UInt8($0) },
            hiddenActivation: arch.hiddenActivation,
            family: family,
            attnOutputGate: try required(arch.attnOutputGate, "attnOutputGate"),
            attentionScale: try required(arch.attentionScale, "attentionScale"),
            embeddingScaledBySqrtHidden: try required(arch.embeddingScaledBySqrtHidden,
                                                      "embeddingScaledBySqrtHidden"),
            routerScaled: try required(arch.routerScaled, "routerScaled"),
            ffnSandwichNorms: try required(arch.ffnSandwichNorms, "ffnSandwichNorms"),
            sharedExpertGated: try required(arch.sharedExpertGated, "sharedExpertGated"),
            ropeNeoxSubdim: try required(arch.ropeNeoxSubdim, "ropeNeoxSubdim"),
            linearAttention: linear,
            routerNormTopK: arch.routerNormTopK ?? false,
            quantGroupSize: arch.quantGroupSize ?? 64,
            denseIntermediateSize: arch.denseIntermediateSize)
    }
}
