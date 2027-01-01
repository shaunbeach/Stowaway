//
//  Model+Loading.swift
//  Stowaway
//
//  Opening a `.gturbo` install: the hashing/verification pipeline that turns a
//  directory into a typed `Model`, split out of `Model.swift` so the model's
//  shape and the code that loads it are separate reads.
//

import Foundation
import Metal
import Darwin
import StowawayFormat

extension Model {

    /// Open a `.gturbo/` directory and return a typed handle. Eagerly verifies
    /// SHA-256 of `model_weights.bin` and `packed_experts/layout.json`; layer
    /// files are verified lazily on first `routedExpert(...)` touch.
    /// lint:allow-long a sequential load pipeline -- open, hash, verify the
    /// receipt, decode the layout, map the resident buffer -- whose stages
    /// share a descriptor, sizes and timing stats. Extracting any of them
    /// needs six or seven parameters, trading one readable sequence for
    /// several functions with unwieldy signatures.
    public static func load(directoryURL: URL,
                            device: MTLDevice,
                            expecting: ArchConfig = .qwen36_35B_A3B,
                            streamingMode: ExpertStreamingMode = .pread(slotCount: 32),
                            expertCachePolicy: ExpertCachePolicy = PreadExpertStreamer.cachePolicyDefault,
                            integrityPolicy: ModelIntegrityPolicy? = nil,
                            slotLayoutOverride: String? = nil,
                            loadStats: UnsafeMutablePointer<ModelLoadStats>? = nil) throws -> Model {
        var stats = ModelLoadStats()
        defer {
            loadStats?.pointee = stats
        }
        let resolvedIntegrityPolicy = integrityPolicy ?? .fullSha256

        // -- create the directory handle and open manifest
        let modelDirectory = try GTurboModelDirectory(rootURL: directoryURL)
        let manifestFD: Int32
        do {
            manifestFD = try modelDirectory.openFile("manifest.json")
        } catch ModelError.missingFile {
            throw ModelError.partialInstall(path: directoryURL.path)
        }
        defer { close(manifestFD) }

        // -- read manifest data and compute hash from the in-memory buffer
        let manifestData = try modelDirectory.readMetadata(
            fileDescriptor: manifestFD,
            relativePath: "manifest.json",
            maxBytes: ManifestReader.defaultMaxBytes)
        let manifestSize = UInt64(manifestData.count)
        let manifestShaStart = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        let manifestSha = Sha256Verifier.hashData(manifestData)
        stats.manifestSha256Nanos = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - manifestShaStart

        // -- optional trusted-receipt validation
        let receipt: VerifiedInstallReceipt?
        var trustedReceiptUsable = false
        if resolvedIntegrityPolicy == .sizeCheckTrustedReceipt {
            let receiptStart = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            do {
                let receiptFD = try modelDirectory.openFile(
                    VerifiedInstallReceiptReader.fileName)
                defer { close(receiptFD) }
                let receiptData = try modelDirectory.readMetadata(
                    fileDescriptor: receiptFD,
                    relativePath: VerifiedInstallReceiptReader.fileName,
                    maxBytes: VerifiedInstallReceiptReader.defaultMaxBytes)
                let loadedReceipt = try JSONDecoder().decode(
                    VerifiedInstallReceipt.self, from: receiptData)
                try VerifiedInstallReceiptReader.validateManifestBinding(
                    loadedReceipt,
                    directoryURL: directoryURL,
                    manifestSha256: manifestSha)
                stats.receiptValidationNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - receiptStart
                receipt = loadedReceipt
                trustedReceiptUsable = true
            } catch {
                // The trusted-receipt policy is strict: a missing or invalid
                // receipt is a hard error, because silently falling back to a
                // full re-hash would mask tampering or a moved directory and
                // defeat the policy's purpose.
                if let receiptError = error as? ModelError,
                   case .trustedReceiptInvalid = receiptError {
                    throw receiptError
                }
                throw ModelError.trustedReceiptInvalid(
                    detail: "\(VerifiedInstallReceiptReader.fileName): \(error)")
            }
        } else {
            receipt = nil
        }

        let manifest = try ManifestReader.decode(
            data: manifestData, expecting: expecting)
        if let receipt {
            let receiptStart = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            try VerifiedInstallReceiptReader.validate(receipt,
                                                      directoryURL: directoryURL,
                                                      manifest: manifest,
                                                      manifestSha256: manifestSha,
                                                      manifestSize: manifestSize)
            stats.receiptValidationNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - receiptStart
        }

        // -- verify the small, always-touched files before mapping model data
        let weightsURL = directoryURL.appendingPathComponent("model_weights.bin")
        guard let weightsEntry = manifest.files["model_weights.bin"] else {
            throw ModelError.missingFile(name: "model_weights.bin")
        }
        guard let layoutEntry = manifest.files["packed_experts/layout.json"] else {
            throw ModelError.missingFile(name: "packed_experts/layout.json")
        }

        let weightsFD = try modelDirectory.openFile("model_weights.bin")
        defer { close(weightsFD) }
        let layoutFD = try modelDirectory.openFile("packed_experts/layout.json")
        defer { close(layoutFD) }

        // Read layout.json and validate size via modelDirectory
        let layoutData = try modelDirectory.readMetadata(
            fileDescriptor: layoutFD,
            relativePath: "packed_experts/layout.json",
            maxBytes: PackedExpertsLayoutReader.defaultMaxBytes)
        guard UInt64(layoutData.count) == layoutEntry.size else {
            throw ModelError.tensorSizeMismatch(
                name: "packed_experts/layout.json",
                expected: layoutEntry.size,
                actual: UInt64(layoutData.count))
        }

        // Validate weights file size via modelDirectory
        let weightsSize = try modelDirectory.fileSize(
            fileDescriptor: weightsFD, relativePath: "model_weights.bin")
        guard weightsSize == weightsEntry.size else {
            throw ModelError.tensorSizeMismatch(
                name: "model_weights.bin",
                expected: weightsEntry.size,
                actual: weightsSize)
        }

        // SHA-256: weights via FD, layout via in-memory data. Under a usable
        // trusted-receipt policy the installer already pinned these hashes at
        // install time, so re-hashing the full weights file is skipped; the
        // mapped resident ranges are warmed with F_RDADVISE below (after
        // OffRAMEmbedding planning so the skipped embedding hole is never
        // faulted into the page cache). A receipt that failed to validate
        // falls back to the full hash here.
        let warmMappedRangesWithRDAdvice = resolvedIntegrityPolicy != .fullSha256 && trustedReceiptUsable
        if !warmMappedRangesWithRDAdvice {
            let eagerShaStart = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            try Sha256Verifier.verifyFile(fileDescriptor: weightsFD,
                                          named: "model_weights.bin",
                                          expectedHex: weightsEntry.sha256)
            guard Sha256Verifier.hashData(layoutData).lowercased()
                    == layoutEntry.sha256.lowercased() else {
                throw ModelError.checksumMismatch(file: "packed_experts/layout.json")
            }
            stats.eagerSha256Nanos = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - eagerShaStart
        }

        // -- decode layout from StowawayFormat wire codec
        let layout = try PackedExpertsLayoutReader.decode(data: layoutData,
                                                          manifest: manifest)
        if trustedReceiptUsable {
            let receiptStart = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            try validateTrustedReceiptLayerLayout(modelDirectory: modelDirectory,
                                                  manifest: manifest,
                                                  layout: layout)
            stats.receiptValidationNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - receiptStart
        }

        // -- load resident index using the FD passed from openFile()
        let residentIndex = try ResidentIndexReader.load(
            fileDescriptor: weightsFD, displayPath: "model_weights.bin")
        try validateRuntimeSchema(residentIndex: residentIndex,
                                  layout: layout,
                                  manifest: manifest,
                                  config: expecting)

        // The resident index must account for the complete weights file.
        let fileSize = weightsSize
        let (expectedSize, overflow) = residentIndex.header.indexSize
            .addingReportingOverflow(residentIndex.header.residentSize)
        if overflow || fileSize != expectedSize {
            throw ModelError.indexCorrupt(detail: """
                model_weights.bin size \(fileSize) != indexSize \
                \(residentIndex.header.indexSize) + residentSize \
                \(residentIndex.header.residentSize) = \(expectedSize)
                """)
        }

        // -- map the resident tensors, reusing the opened FD
        let residentWeights = try ResidentWeights(
            fileURL: weightsURL,
            header: residentIndex.header,
            offRAMEmbedding: OffRAMEmbedding.plan(config: expecting, index: residentIndex),
            device: device,
            fileDescriptor: weightsFD)
        if warmMappedRangesWithRDAdvice {
            for range in residentWeights.mappedFileRanges {
                _ = RDAdvice.call(fd: weightsFD,
                                  offset: range.lowerBound,
                                  byteCount: range.upperBound - range.lowerBound)
            }
        }

        // A checkpoint may keep the small per-head tensors the GDN kernels read
        // as bf16 in fp32 instead (the dense Qwen 3.5 installs do, following
        // their source checkpoints); promote those once here.
        let promotedBF16 = try Model.buildBF16ReadableViews(
            device: device,
            schema: TensorSchema.schema(for: expecting.family),
            config: expecting,
            residentIndex: residentIndex,
            residentWeights: residentWeights)

        return try Model(
            device: device,
            config: expecting,
            streamingMode: streamingMode,
            expertCachePolicy: expertCachePolicy,
            integrityPolicy: resolvedIntegrityPolicy,
            slotLayoutOverride: slotLayoutOverride,
            residentWeights: residentWeights,
            residentIndex: residentIndex,
            packedExpertsLayout: layout,
            manifest: manifest,
            directoryURL: directoryURL,
            modelDirectory: modelDirectory,
            promotedBF16: promotedBF16)
    }

    private static func validateTrustedReceiptLayerLayout(
        modelDirectory: GTurboModelDirectory,
        manifest: Manifest,
        layout: PackedExpertsLayout
    ) throws {
        // A dense install packs no experts: its layout names one file per layer
        // with an empty expert list, and the repacker wrote none of them, so
        // there is no per-layer payload for the receipt to attest. That is a
        // property of the install rather than a missing file -- anything that
        // does pack experts still goes through the loop below, and a zero-expert
        // layout that names experts was already refused when the layout decoded.
        guard layout.expertsPerLayer > 0, layout.expertStride > 0 else { return }
        // A dense-FFN layer inside a routed model packs nothing either.
        for layer in layout.layers where !layer.experts.isEmpty {
            let relativePath = "packed_experts/\(layer.file)"
            guard let manifestEntry = manifest.files[relativePath] else {
                throw ModelError.trustedReceiptInvalid(
                    detail: "manifest missing \(relativePath)")
            }
            let actualSize: UInt64
            do {
                let fd = try modelDirectory.openFile(relativePath)
                defer { close(fd) }
                actualSize = try modelDirectory.fileSize(
                    fileDescriptor: fd, relativePath: relativePath)
            }
            guard actualSize == manifestEntry.size else {
                throw ModelError.trustedReceiptInvalid(
                    detail: "\(relativePath) size \(actualSize) != \(manifestEntry.size)")
            }
        }
    }

    /// Width of the fixed threadgroup tiles the MoE and GDN kernels stage
    /// activations into: `kMoEXMaxD` in `moe.metal` and
    /// `kGDNActivationMaxD` in `gdn.metal`. A hidden size above this writes
    /// past the tile, so `validateRuntimeSchema` refuses it rather than letting
    /// the kernel do it.
    ///
    /// The bound is per kernel family because a model dispatches one or the
    /// other: the MoE tiles are 2816 wide and the dense Qwen 3.5 9B (4096) never
    /// reaches them, while its Gated-DeltaNet layers do reach the staging tile,
    /// which is sized for 4096.
    static let maximumThreadgroupTileWidth = 2816
    static let maximumDenseThreadgroupTileWidth = 4096

    /// Refuses model geometry the compiled kernels cannot serve.
    ///
    /// Split out of `validateRuntimeSchema` to keep it inside the project's
    /// function-length gate. Both checks are about the *shape* of the model
    /// rather than its tensors, and both exist because the failure they prevent
    /// is silent: the kernels index threadgroup memory and pick attention
    /// geometry from these values, so a shape they were not compiled for does not
    /// fail, it produces wrong numbers.
    static func validateExecutableGeometry(_ config: ArchConfig) throws {
        // A sliding-window layer (mask 0) is a valid `ArchConfig` value and the
        // CPU engine implements it, but the GPU path does not: the gated
        // attention branch runs every non-linear layer as *full* attention with
        // `fullHeadDim`, `numFullKVHeads` and `fullRopeTheta`, and prefill's neox
        // branch uses `fullRopeTheta` unconditionally too. A mask-0 layer would
        // attend to the whole context with the wrong row geometry, silently. No
        // shipped preset declares one (they use 1 and 2), so this refuses rather
        // than guessing — implementing windowed handling in that branch is the
        // alternative, and this guard is what says which one is missing.
        //
        // The ungated branch (Gemma 4) does window: decode runs `encodeSWA` and
        // prefill passes `cfg.slidingWindow` for mask-0 layers, with the
        // sliding geometry (`headDim`, `numKVHeads`, `ropeTheta`).
        guard !config.attnOutputGate || !config.fullAttentionLayerMask.contains(0) else {
            throw ModelError.unsupportedArchitecture(
                detail: "a sliding-window layer (fullAttentionLayerMask == 0) is not "
                    + "implemented on the GPU path: the gated attention branch runs "
                    + "every non-linear layer as full attention")
        }
        // A model with no routed experts never dispatches the MoE kernels, so
        // only the Gated-DeltaNet tile bounds it -- and that tile is wider.
        let tileWidth = config.numExperts == 0
            ? Self.maximumDenseThreadgroupTileWidth
            : Self.maximumThreadgroupTileWidth
        guard config.hiddenSize <= tileWidth else {
            throw ModelError.unsupportedArchitecture(
                detail: "hiddenSize \(config.hiddenSize) exceeds the "
                    + "\(tileWidth)-element threadgroup tiles the "
                    + (config.numExperts == 0 ? "Gated-DeltaNet" : "MoE and Gated-DeltaNet")
                    + " kernels are compiled with")
        }
        // The attention kernels size their scratch from two compile-time
        // ceilings: `Attention.maxQHeads` (the host-side split-KV reduction
        // buffer) and `kAttnMaxHeadDim` in `attention.metal`, which declares
        // `q_smem` and the per-thread row from it. Nothing bounded the config
        // against either. A manifest with more query heads than the ceiling
        // reaches `Attention.encode`'s own precondition and **traps** -- an abort
        // on install-derived data -- and a head dimension above the kernel's
        // constant overruns threadgroup memory, silently. Refused at load, for
        // the same reason as the hidden-size bound above.
        guard config.numHeads <= Attention.maxQHeads else {
            throw ModelError.unsupportedArchitecture(
                detail: "numHeads \(config.numHeads) exceeds the \(Attention.maxQHeads)-head "
                    + "split-KV scratch the attention kernels are built with")
        }
        guard config.fullHeadDim <= Attention.maxHeadDim,
              config.headDim <= Attention.maxHeadDim else {
            throw ModelError.unsupportedArchitecture(
                detail: "head dimension \(max(config.fullHeadDim, config.headDim)) exceeds "
                    + "the \(Attention.maxHeadDim)-element attention threadgroup tile")
        }

    }

    static func validateRuntimeSchema(residentIndex: ResidentIndex,
                                      layout: PackedExpertsLayout,
                                      manifest: Manifest,
                                      config: ArchConfig) throws {
        guard let quant = manifest.quant else {
            throw ModelError.indexCorrupt(
                detail: "manifest.quant is required by the executable runtime schema")
        }
        // The MoE and GDN kernels stage activations into fixed threadgroup tiles
        // of 2816 elements (`kMoEXMaxD` in moe.metal, `xt[2816]` in gdn.metal),
        // and their staging loops are bounded by the configured hidden size. A
        // model wider than that writes past the tile into whatever shares the
        // threadgroup's memory -- undefined behaviour rather than a caught
        // error, and reachable only by a config that has never shipped (every
        // preset here is 2048, 2560 or 2816). This is the guard for the next
        // family, and it is what lets the tile stay a compile-time constant.
        try Self.validateExecutableGeometry(config)

        let checks = RuntimeSchemaChecks(residentIndex: residentIndex, quant: quant)

        if try validateFamilyRootTensors(checks: checks, layout: layout,
                                         manifest: manifest, config: config, quant: quant) {
            return
        }
        // Resolved through the family's schema: this norm is not always
        // `model.norm`, and not always `hiddenSize` wide. A hyper-connection
        // family collapses its streams through a mixer whose norm spans the
        // full residual.
        let finalNormWidth = (config.hyperConnections.enabled && config.family != .maxwell)
            ? config.hiddenSize * config.hyperConnections.count
            : config.hiddenSize
        try checks.requireBF16(
            TensorSchema.schema(for: config.family).finalNorm,
            count: finalNormWidth)

        try validateLayerSchema(checks: checks, layout: layout, config: config,
                                quant: quant, overrides: manifest.quantOverrides,
                                schemes: manifest.quantOverrideSchemes ?? [:])

    }

    private static func validateFamilyRootTensors(
        checks: RuntimeSchemaChecks,
        layout: PackedExpertsLayout,
        manifest: Manifest,
        config: ArchConfig,
        quant: ManifestQuant
    ) throws -> Bool {
        switch config.family {
        case .lfm2moe:  // its own layer stack, validated in full, not by the walk below
            try Self.validateLFM2Schema(checks: checks, layout: layout, config: config,
                                        quant: quant, overrides: manifest.quantOverrides)
            return true
        case .gemma4:
            // Tied head: the embedding is the only vocabulary matrix.
            try checks.requireAffine("language_model.model.embed_tokens.weight",
                                     rows: config.vocabSize,
                                     columns: config.hiddenSize,
                                     slot: quant.embedding)
        case .qwen35Dense:
            try Self.validateDenseSchema(checks: checks, config: config,
                                         quant: quant, overrides: manifest.quantOverrides)
        case .qwen38flash:
            // Embedding and head are 8-bit in this checkpoint while the body
            // is 4-bit, so both are validated against the embedding slot the
            // manifest declares rather than an assumed width.
            try checks.requireAffine("model.language_model.embed_tokens.weight",
                                     rows: config.vocabSize,
                                     columns: config.hiddenSize,
                                     slot: quant.embedding)
            // `lm_head` sits at the archive root in this family, not under the
            // language-model prefix.
            try checks.requireAffine("lm_head.weight",
                                     rows: config.vocabSize,
                                     columns: config.hiddenSize,
                                     slot: quant.embedding)
            // The hyper-connection residual is the family's defining feature
            // and the one thing whose absence would let a mis-repacked payload
            // load and then compute a plain-residual model. Check the
            // model-level mixer and one layer's worth of both sublayer gates.
            let hcDim = config.hiddenSize * config.hyperConnections.count
            try checks.requireBF16(
                "model.language_model.hyper_connection_mixer.hc_norm",
                count: hcDim)
            for layer in 0..<config.numLayers {
                try checks.requireBF16(
                    "model.language_model.layers.\(layer)."
                        + "attn_hyper_connection.hc_norm", count: hcDim)
                try checks.requireBF16(
                    "model.language_model.layers.\(layer)."
                        + "mlp_hyper_connection.hc_norm", count: hcDim)
            }
            // The PLE block exists on exactly the configured layers, and its
            // constants and table are passthrough files rather than tensors --
            // their presence is the manifest's business, checked below.
            for layer in config.ple.layerIndices {
                try checks.requireBF16(
                    "model.language_model.layers.\(layer).ple.conv1d",
                    count: hcDim * config.ple.convKernelSize)
            }
            guard manifest.files[Qwen38FlashTensors.pleConstantsFile] != nil else {
                throw ModelError.missingFile(
                    name: Qwen38FlashTensors.pleConstantsFile)
            }
        case .qwen38flashMTP:
            try Self.validateQwen38DraftSchema(checks: checks, quant: quant,
                                               config: config)
        case .qwen36:
            try checks.requireAffine(
                                     "language_model.model.embed_tokens.weight",
                                     rows: config.vocabSize,
                                     columns: config.hiddenSize,
                                     slot: quant.embedding)
            // The untied lm_head is quantized with the embedding slot layout
            // (padded to the same vocab rows) unless the manifest gives it a
            // width of its own -- the same rule `Model.lmHeadWeightBits`
            // applies at run time, so what is validated is what is executed.
            // Assuming the embedding's width refused an install that keeps
            // the embedding at 8 bits and the head at 4 (a 4-bit head saves
            // 254 MB read per decoded token on this vocabulary).
            try checks.requireAffine("language_model.lm_head.weight",
                                     rows: config.vocabSize,
                                     columns: config.hiddenSize,
                                     slot: quant.slot(forTensorNamed: "language_model.lm_head",
                                                      overrides: manifest.quantOverrides,
                                                      fallback: quant.embedding))
        case .qwen36MTP:
            // The MTP sidecar shares the target's embedding and lm_head; it
            // carries only the 2D->D projection and its two input norms.
            try checks.requireAffine("fc.weight",
                                     rows: config.hiddenSize,
                                     columns: 2 * config.hiddenSize,
                                     slot: quant.attention)
            try checks.requireBF16("pre_fc_norm_embedding.weight", count: config.hiddenSize)
            try checks.requireBF16("pre_fc_norm_hidden.weight", count: config.hiddenSize)
        case .flint:
            try checks.requireAffine("model.embed_tokens.weight",
                                     rows: config.vocabSize,
                                     columns: config.hiddenSize,
                                     slot: quant.embedding)
            try checks.requireAffine("lm_head.weight",
                                     rows: config.vocabSize,
                                     columns: config.hiddenSize,
                                     slot: quant.slot(forTensorNamed: "lm_head",
                                                      overrides: manifest.quantOverrides,
                                                      fallback: quant.embedding))
        case .inkling2:
            try Self.validateInkling2Schema(checks: checks, layout: layout, config: config,
                                            quant: quant, overrides: manifest.quantOverrides,
                                            schemes: manifest.quantOverrideSchemes ?? [:])
            return true
        case .maxwell:
            try Self.validateMaxwellSchema(checks: checks, manifest: manifest, config: config, quant: quant)
        }
        return false
    }

    private static func validateMaxwellSchema(
        checks: RuntimeSchemaChecks,
        manifest: Manifest,
        config: ArchConfig,
        quant: ManifestQuant
    ) throws {
        try checks.requireAffine("model.embed_tokens.weight",
                                 rows: config.vocabSize,
                                 columns: config.hiddenSize,
                                 slot: quant.embedding)
        try checks.requireAffine("lm_head.weight",
                                 rows: config.vocabSize,
                                 columns: config.hiddenSize,
                                 slot: quant.slot(forTensorNamed: "lm_head",
                                                  overrides: manifest.quantOverrides,
                                                  fallback: quant.embedding))
        let hcDim = config.hiddenSize * config.hyperConnections.count
        try checks.requireBF16("model.hc_head.hc_head_fn", count: config.hyperConnections.count * hcDim)
        try checks.requireFP32("model.hc_head.hc_head_base", count: config.hyperConnections.count)
        try checks.requireFP32("model.hc_head.hc_head_scale", count: 1)
        for layer in 0..<config.numLayers {
            try checks.requireBF16("model.layers.\(layer).self_attn_hyper_connection.mapping_proj.weight",
                                   count: 24 * hcDim)
            try checks.requireFP32("model.layers.\(layer).self_attn_hyper_connection.alpha", count: 24)
            try checks.requireFP32("model.layers.\(layer).self_attn_hyper_connection.bias", count: 24)
            try checks.requireBF16("model.layers.\(layer).mlp_hyper_connection.mapping_proj.weight",
                                   count: 24 * hcDim)
            try checks.requireFP32("model.layers.\(layer).mlp_hyper_connection.alpha", count: 24)
            try checks.requireFP32("model.layers.\(layer).mlp_hyper_connection.bias", count: 24)
        }
    }

    /// LFM2 MoE: tied embedding, final norm, then per layer the two norms,
    /// the mixer (short convolution on mask 3, GQA attention on mask 1), and
    /// the FFN (dense SwiGLU below `numDenseLayers`, router + selection bias
    /// above, whose experts the routed-layout walk checks).
    private static func validateLFM2Schema(checks: RuntimeSchemaChecks,
                                           layout: PackedExpertsLayout,
                                           config: ArchConfig,
                                           quant: ManifestQuant,
                                           overrides: [String: Int]) throws {
        let schema = TensorSchema.schema(for: config.family)
        let D = config.hiddenSize
        func slot(_ name: String, _ fallback: ManifestQuantSlot) -> ManifestQuantSlot {
            quant.slot(forTensorNamed: name, overrides: overrides, fallback: fallback)
        }
        try checks.requireAffine(schema.embedding, rows: config.vocabSize, columns: D,
                                 slot: slot(schema.embedding, quant.embedding))
        try checks.requireBF16(schema.finalNorm, count: D)
        try validateRoleUniformity(overrides: overrides, family: config.family,
                                   attentionBits: quant.attention.weightBits)
        let qDim = config.numHeads * config.fullHeadDim
        let kvDim = config.numFullKVHeads * config.fullHeadDim
        for L in 0..<config.numLayers {
            try checks.requireBF16(schema.inputNorm(L), count: D)
            try checks.requireBF16(schema.postAttnNorm(L), count: D)
            if config.layerIsShortConv(L) {
                try checks.requireAffine(schema.shortConvInProj(L), rows: 3 * D, columns: D,
                                         slot: slot(schema.shortConvInProj(L), quant.attention))
                try checks.requireAffine(schema.shortConvOutProj(L), rows: D, columns: D,
                                         slot: slot(schema.shortConvOutProj(L), quant.attention))
                try checks.requireBF16(schema.shortConvKernel(L),
                                       count: D * config.shortConvKernelSize)
            } else if config.layerIsFull(L) {
                try checks.requireBF16(schema.qNorm(L), count: config.fullHeadDim)
                try checks.requireBF16(schema.kNorm(L), count: config.fullHeadDim)
                try checks.requireAffine(schema.qProj(L), rows: qDim, columns: D,
                                         slot: slot(schema.qProj(L), quant.attention))
                try checks.requireAffine(schema.kProj(L), rows: kvDim, columns: D,
                                         slot: slot(schema.kProj(L), quant.attention))
                try checks.requireAffine(schema.vProj(L), rows: kvDim, columns: D,
                                         slot: slot(schema.vProj(L), quant.attention))
                try checks.requireAffine(schema.oProj(L), rows: D, columns: qDim,
                                         slot: slot(schema.oProj(L), quant.attention))
            } else {
                throw ModelError.unsupportedArchitecture(
                    detail: "lfm2moe layer \(L) has mask \(config.fullAttentionLayerMask[L]); "
                        + "only short convolution (3) and full attention (1) exist")
            }
            if config.layerHasDenseFFN(L) {
                let F = config.intermediateSize
                try checks.requireAffine(schema.sharedExpertGate(L), rows: F, columns: D,
                                         slot: slot(schema.sharedExpertGate(L), quant.sharedExpert))
                try checks.requireAffine(schema.sharedExpertUp(L), rows: F, columns: D,
                                         slot: slot(schema.sharedExpertUp(L), quant.sharedExpert))
                try checks.requireAffine(schema.sharedExpertDown(L), rows: D, columns: F,
                                         slot: slot(schema.sharedExpertDown(L), quant.sharedExpert))
            } else {
                // bf16 by default: an 8-bit router flips LFM2's expert choices.
                try checks.requireAffineOrBF16(schema.router(L), rows: config.numExperts,
                                               columns: D, slot: quant.router)
                try checks.requireFP32(schema.routerExpertBias(L), count: config.numExperts)
            }
        }
        try validateRoutedExpertLayout(checks: checks, layout: layout,
                                       config: config, quant: quant)
    }

    private static func validateInkling2Schema(
        checks: RuntimeSchemaChecks,
        layout: PackedExpertsLayout,
        config: ArchConfig,
        quant: ManifestQuant,
        overrides: [String: Int],
        schemes: [String: String] = [:]
    ) throws {
        let schema = TensorSchema.schema(for: config.family)
        let D = config.hiddenSize
        func slot(_ name: String, _ fallback: ManifestQuantSlot) -> ManifestQuantSlot {
            quant.slot(forTensorNamed: name, overrides: overrides, fallback: fallback)
        }
        try checks.requireAffine(schema.embedding, rows: config.vocabSize, columns: D,
                                 slot: slot(schema.embedding, quant.embedding))
        try checks.requireAffine(schema.lmHead, rows: config.vocabSize, columns: D,
                                 slot: slot(schema.lmHead, quant.embedding))
        try checks.requireBF16("model.embed_norm.weight", count: D)
        try checks.requireBF16(schema.finalNorm, count: D)
        try checks.requireBF16(Inkling2Tensors.attnResOutputQuery, count: D)
        try validateRoleUniformity(overrides: overrides, family: config.family,
                                   attentionBits: quant.attention.weightBits)
        let qDim = config.numHeads * config.headDim
        let kvDim = config.numKVHeads * config.headDim
        for L in 0..<config.numLayers {
            try checks.requireBF16(schema.inputNorm(L), count: D)
            if config.layerIsFull(L) {
                try checks.requireBF16("model.layers.\(L).k_input_norm.weight", count: D)
                try checks.requireBF16("model.layers.\(L).v_input_norm.weight", count: D)
            }
            try checks.requireBF16(schema.postAttnNorm(L), count: D)
            try checks.requireAffine(schema.qProj(L), rows: qDim, columns: D,
                                     slot: slot(schema.qProj(L), quant.attention))
            try checks.requireAffine(schema.kProj(L), rows: kvDim, columns: D,
                                     slot: slot(schema.kProj(L), quant.attention))
            try checks.requireAffine(schema.vProj(L), rows: kvDim, columns: D,
                                     slot: slot(schema.vProj(L), quant.attention))
            try checks.requireAffine(schema.oProj(L), rows: D, columns: qDim,
                                     slot: slot(schema.oProj(L), quant.attention))
            try checks.requireAffine(Inkling2Tensors.gateAttn(L), rows: qDim, columns: D,
                                     slot: slot(Inkling2Tensors.gateAttn(L), quant.attention))
            try checks.requireAffineOrBF16(schema.router(L), rows: config.numExperts,
                                           columns: D, slot: quant.router)
            try checks.requireFP32(schema.routerExpertBias(L), count: config.numExperts)
        }
        try validateRoutedExpertLayout(checks: checks, layout: layout,
                                       config: config, quant: quant,
                                       nvfp4Layers: try nvfp4ExpertLayers(schemes: schemes, config: config),
                                       ggufLayers: try ggufExpertLayers(schemes: schemes, config: config))
    }

    /// One kernel per role is built, so a role has to be uniform — and an
    /// override the runtime cannot honour is refused by name.
    ///
    /// The runner asks a role for its width once and builds a single GEMV for
    /// it (`Model.qoProjectionWeightBits`, `kvProjectionWeightBits`,
    /// `ffnWeightBits`, `gdnProjectionWeightBits`). A manifest that declared
    /// `k_proj` at 4 bits on one layer and 8 on the next would have half its
    /// layers read at the wrong width -- the silent-wrongness failure this
    /// whole path exists to avoid -- so the install is refused by name instead.
    ///
    /// The GDN `a`/`b` pair is the one projection the per-tensor path does not
    /// reach. Its neighbours (`in_proj_qkv`, `in_proj_z`, `out_proj`, and every
    /// attention projection) resolve the tensor's own slot; `gdnA`/`gdnB`
    /// validate against the attention slot because the kernel that reads them
    /// takes a *bf16-or-slot* flag rather than a width. So an override is
    /// honoured exactly when it names a width that kernel can read — the
    /// attention slot's own width, or bf16 — and any other width is refused by
    /// name here, because the failure it used to produce ("in_proj_a.weight
    /// size N does not match expected M") reads like corruption rather than a
    /// limit.
    ///
    /// **Naming the slot's width is honoured, not refused.** A manifest that
    /// carries an explicit `in_proj_a` at the slot's 4 bits describes the width
    /// the kernel already uses; refusing it broke a `qwen38flash` install
    /// (issue #16) on load, before any weight was read.
    static func validateRoleUniformity(overrides: [String: Int],
                                       family: ModelFamily,
                                       attentionBits: Int) throws {
        guard !overrides.isEmpty else { return }
        for (stem, bits) in overrides.sorted(by: { $0.key < $1.key })
        where stem.hasSuffix(".linear_attn.in_proj_a")
            || stem.hasSuffix(".linear_attn.in_proj_b") {
            guard bits == 16 || bits == attentionBits else {
                throw ModelError.unsupportedArchitecture(
                    detail: "\(family.rawValue) declares \(stem) at \(bits) bits; the GDN "
                        + "a/b kernel reads that pair at the attention slot's width "
                        + "(\(attentionBits)) or as bf16, so that override is not honoured")
            }
        }
        // The runtime's roles, not one suffix per tensor: q/o share a
        // dispatcher, as do k/v, the three FFN projections and the three GDN
        // ones.
        let roles: [(name: String, suffixes: [String])] = [
            ("qo", [".self_attn.q_proj", ".self_attn.o_proj"]),
            ("kv", [".self_attn.k_proj", ".self_attn.v_proj"]),
            ("ffn", [".mlp.gate_proj", ".mlp.up_proj", ".mlp.down_proj"]),
            ("gdn", [".linear_attn.in_proj_qkv", ".linear_attn.in_proj_z",
                     ".linear_attn.out_proj"]),
            // The three families whose weights read the attention slot until a
            // manifest overrides them. Each is one kernel instance for the
            // whole model, so a manifest that promoted one layer's gate and not
            // the next would read half of them at the wrong width.
            ("hyperGate", [".attn_hyper_connection.block_inject_weight",
                           ".mlp_hyper_connection.block_inject_weight"]),
            ("pleKey", [".ple.key_proj"]),
            ("qsaIndexer", [".self_attn.indexer.index_q_proj",
                            ".self_attn.indexer.index_k_proj"]),
            ("head", [".lm_head"]),
        ]
        for role in roles {
            var seen: (bits: Int, stem: String)?
            for (stem, bits) in overrides.sorted(by: { $0.key < $1.key })
            where role.suffixes.contains(where: { stem.hasSuffix($0) }) {
                if let seen, seen.bits != bits {
                    throw ModelError.unsupportedArchitecture(
                        detail: "\(family.rawValue) declares \(stem) at \(bits) bits and "
                            + "\(seen.stem) at \(seen.bits); the runtime builds one kernel "
                            + "for the \(role.name) role, so it has to be uniform")
                }
                seen = (bits, stem)
            }
        }
    }

    /// The dense Qwen 3.5 family's own tensors.
    ///
    /// No router and no shared expert, an MLP that *is* the FFN, and per-tensor
    /// widths that differ from the slots: `mlp.*` is 4-bit against an 8-bit
    /// `sharedExpert` slot, and the full-attention `k_proj`/`v_proj` are 8-bit
    /// against a 4-bit `attention` slot. Every check resolves the tensor's own
    /// slot, which is why this family has a branch of its own rather than
    /// reusing the qwen36 one.
    private static func validateDenseSchema(
        checks: RuntimeSchemaChecks,
        config: ArchConfig,
        quant: ManifestQuant,
        overrides: [String: Int]
    ) throws {
        let dense = TensorSchema.schema(for: .qwen35Dense)
        try checks.requireAffine(
            dense.embedding, rows: config.vocabSize, columns: config.hiddenSize,
            slot: quant.slot(forTensorNamed: dense.embedding,
                             overrides: overrides, fallback: quant.embedding))
        if !config.tieWordEmbeddings {
            // The 9B. The 2B and 4B tie the embedding and ship no head tensor
            // at all, so requiring one there would refuse a correct install.
            try checks.requireAffine(
                dense.lmHead, rows: config.vocabSize, columns: config.hiddenSize,
                slot: quant.slot(forTensorNamed: dense.lmHead,
                                 overrides: overrides, fallback: quant.embedding))
        }
    }

    /// Per-layer tensor schema: shapes, dtypes and quant layouts for every
    /// transformer layer, plus the packed-expert layout cross-check.
    private static func validateLayerSchema(
        checks: RuntimeSchemaChecks,
        layout: PackedExpertsLayout,
        config: ArchConfig,
        quant: ManifestQuant,
        overrides: [String: Int],
        schemes: [String: String] = [:]
    ) throws {
        // Qwen 3.6 schema, verified against the installed checkpoints:
        // every layer carries the layer norms, the router and the gated
        // shared expert; full-attention layers carry the gate-packed
        // [query; gate] q_proj, and gated-DeltaNet layers carry the
        // linear_attn bundle. The Qwen checkpoints keep no auxiliary
        // sandwich/scale tensors.
        try validateFamilyQuantSupport(config: config, quant: quant,
                                       overrides: overrides)
        try validateRoleUniformity(overrides: overrides, family: config.family,
                                   attentionBits: quant.attention.weightBits)
        if config.ffnSandwichNorms {
            try validateSandwichLayerTensors(checks: checks, config: config, quant: quant)
        } else {
            try validateLayerTensors(checks: checks, config: config, quant: quant,
                                     overrides: overrides)
        }
        // A dense install packs no experts at all (`expertsPerLayer: 0` and an
        // empty layout), so the routed cross-check has nothing to cross-check
        // and would divide by zero experts.
        if config.numExperts > 0 {
            try validateRoutedExpertLayout(checks: checks, layout: layout,
                                           config: config, quant: quant,
                                           ggufLayers: try ggufExpertLayers(schemes: schemes,
                                                                            config: config))
        }
    }

    /// Refuse a width no kernel on the path can execute.
    ///
    /// `HyperConnection`, `PLEBlock` and `QSAIndexer` read weights whose width
    /// is the attention slot's unless the manifest overrides the tensor. They
    /// took a `DequantInt4GEMV` unconditionally until `SlotGEMV` gave them both
    /// paths, and an 8-bit install then read half the bytes of every gate as
    /// nibbles -- no error, no noise, just a model that answered " Paris" and
    /// degenerated.
    ///
    /// They now dispatch on the resolved width, so 4 and 8 are both executable
    /// and only a width neither GEMV implements is refused. The check is on
    /// every one of them rather than on the slot, because a per-tensor override
    /// is exactly how those ~10 MB are promoted without taking the whole
    /// attention block -- 61% of the active parameters -- to 8 bits.
    static func validateFamilyQuantSupport(
        config: ArchConfig,
        quant: ManifestQuant,
        overrides: [String: Int] = [:]
    ) throws {
        guard config.hyperConnections.enabled && config.family != .maxwell else { return }
        /// One suffix per kernel that reads through `SlotGEMV`. The
        /// hyper-connection one carries no leading dot: its stems are
        /// `attn_hyper_connection.…` and `mlp_hyper_connection.…`.
        let families: [(name: String, suffix: String)] = [
            ("hyper-connection", "hyper_connection.block_inject_weight"),
            ("PLE", ".ple.key_proj"),
            ("QSA-indexer", ".self_attn.indexer.index_q_proj"),
        ]
        for family in families {
            let declared = overrides.first { $0.key.hasSuffix(family.suffix) }?.value
                ?? quant.attention.weightBits
            guard [4, 8].contains(declared) else {
                throw ModelError.unsupportedArchitecture(
                    detail: "\(config.family) runs its \(family.name) projections "
                        + "through SlotGEMV, which implements 4- and 8-bit; this "
                        + "install declares \(declared)-bit.")
            }
        }
    }

    /// lint:allow-long per-layer norms, router, shared expert, attention and GDN tensors.
    private static func validateLayerTensors(
        checks: RuntimeSchemaChecks,
        config: ArchConfig,
        quant: ManifestQuant,
        overrides: [String: Int]
    ) throws {
        // Names resolve through the family's schema; only shapes are spelled
        // here. A family whose per-sublayer norm is the hyper-connection's
        // spans the whole residual rather than one stream.
        let schema = TensorSchema.schema(for: config.family)
        // A dense model has no router and no shared expert: its `mlp.*` FFN is
        // what the schema's shared-expert roles name, and the routed half of
        // the layer does not exist.
        let denseFFN = config.numExperts == 0
        let blockNormWidth = (config.hyperConnections.enabled && config.family != .maxwell)
            ? config.hiddenSize * config.hyperConnections.count
            : config.hiddenSize
        for layer in 0..<config.numLayers {
            try checks.requireBF16(schema.inputNorm(layer), count: blockNormWidth)
            try checks.requireBF16(schema.postAttnNorm(layer), count: blockNormWidth)
            if !denseFFN && !config.layerHasDenseFFN(layer) {
                try checks.requireAffineOrBF16(schema.router(layer),
                                         rows: config.numExperts, columns: config.hiddenSize,
                                         slot: quant.router)
                // The shared-expert scalar gate is quantized at the ROUTER's bit
                // width (8-bit on the target checkpoint, 4-bit on the MTP
                // sidecar), independent of the sharedExpert slot.
                if config.sharedExpertGated {
                    try checks.requireAffineOrBF16(schema.sharedExpertScalarGate(layer),
                                             rows: 1, columns: config.hiddenSize,
                                             slot: quant.router)
                }
                if config.routerSigmoidBias {
                    try checks.requireBF16OrFP32(schema.routerExpertBias(layer), count: config.numExperts)
                }
            }
            if config.family == .flint {
                try checks.requireBF16OrFP32(schema.softmaxOffset(layer), count: config.numHeads)
            }
            // Each projection resolves its own width: a dense install declares
            // `mlp.*` per tensor (4-bit) while the sharedExpert slot says 8, and
            // reading the slot there is a silently wrong model, not an error.
            func ffnSlot(_ name: String) -> ManifestQuantSlot {
                quant.slot(forTensorNamed: name, overrides: overrides,
                           fallback: quant.sharedExpert)
            }
            if config.layerRunsSharedStage(layer) {
                let interSize = config.layerIntermediateSize(layer)
                try checks.requireAffine(schema.sharedExpertGate(layer),
                                         rows: interSize, columns: config.hiddenSize,
                                         slot: ffnSlot(schema.sharedExpertGate(layer)))
                try checks.requireAffine(schema.sharedExpertUp(layer),
                                         rows: interSize, columns: config.hiddenSize,
                                         slot: ffnSlot(schema.sharedExpertUp(layer)))
                try checks.requireAffine(schema.sharedExpertDown(layer),
                                         rows: config.hiddenSize, columns: interSize,
                                         slot: ffnSlot(schema.sharedExpertDown(layer)))
            }

            // Each projection resolves its own width: a dense install keeps
            // k/v at 8 bits while the attention slot says 4, and validating
            // against the slot would refuse a correct install (or, worse, pass
            // one whose bytes are later read at the wrong width).
            func roleSlot(_ name: String, _ fallback: ManifestQuantSlot) -> ManifestQuantSlot {
                quant.slot(forTensorNamed: name, overrides: overrides, fallback: fallback)
            }
            if config.layerIsFull(layer) {
                // Gate-packed [query ; gate] q_proj: 2 * heads * headDim rows when attnOutputGate is true.
                let qMultiplier = config.attnOutputGate ? 2 : 1
                let queryDimension = try checks.checkedIntMultiply(
                    qMultiplier * config.numHeads, config.fullHeadDim,
                    field: "layer \(layer) query")
                let kvDimension = try checks.checkedIntMultiply(
                    config.numFullKVHeads, config.fullHeadDim,
                    field: "layer \(layer) key/value")
                try checks.requireBF16(schema.qNorm(layer),
                                       count: config.fullHeadDim)
                try checks.requireBF16(schema.kNorm(layer),
                                       count: config.fullHeadDim)
                try checks.requireAffine(schema.qProj(layer),
                                         rows: queryDimension, columns: config.hiddenSize,
                                         slot: roleSlot(schema.qProj(layer), quant.attention))
                try checks.requireAffine(schema.kProj(layer),
                                         rows: kvDimension, columns: config.hiddenSize,
                                         slot: roleSlot(schema.kProj(layer), quant.attention))
                try checks.requireAffine(schema.vProj(layer),
                                         rows: kvDimension, columns: config.hiddenSize,
                                         slot: roleSlot(schema.vProj(layer), quant.attention))
                try checks.requireAffine(schema.oProj(layer),
                                         rows: config.hiddenSize,
                                         columns: config.numHeads * config.fullHeadDim,
                                         slot: roleSlot(schema.oProj(layer), quant.attention))
            } else if config.layerIsLinear(layer) {
                let la = config.linearAttention
                try checks.requireAffine(schema.gdnQKV(layer),
                                         rows: la.qkvDim, columns: config.hiddenSize,
                                         slot: roleSlot(schema.gdnQKV(layer), quant.attention))
                try checks.requireAffine(schema.gdnZ(layer),
                                         rows: la.valueDim, columns: config.hiddenSize,
                                         slot: roleSlot(schema.gdnZ(layer), quant.attention))
                try checks.requireAffineOrBF16(schema.gdnA(layer),
                                         rows: la.numVHeads, columns: config.hiddenSize,
                                         slot: quant.attention)
                try checks.requireAffineOrBF16(schema.gdnB(layer),
                                         rows: la.numVHeads, columns: config.hiddenSize,
                                         slot: quant.attention)
                try checks.requireAffine(schema.gdnOut(layer),
                                         rows: config.hiddenSize, columns: la.valueDim,
                                         slot: roleSlot(schema.gdnOut(layer), quant.attention))
                try checks.requireBF16(schema.gdnConv(layer),
                                       count: la.qkvDim * la.convKernelSize)
                try checks.requireBF16OrFP32(schema.gdnALog(layer), count: la.numVHeads)
                try checks.requireBF16OrFP32(schema.gdnDtBias(layer), count: la.numVHeads)
                try checks.requireBF16OrFP32(schema.gdnNorm(layer),
                                       count: la.valueHeadDim)
            } else {
                let qMultiplier = config.attnOutputGate ? 2 : 1
                let queryDimension = try checks.checkedIntMultiply(
                    qMultiplier * config.numHeads, config.headDim,
                    field: "layer \(layer) query")
                let kvDimension = try checks.checkedIntMultiply(
                    config.numKVHeads, config.headDim,
                    field: "layer \(layer) key/value")
                try checks.requireBF16(schema.qNorm(layer),
                                       count: config.headDim)
                try checks.requireBF16(schema.kNorm(layer),
                                       count: config.headDim)
                try checks.requireAffine(schema.qProj(layer),
                                         rows: queryDimension, columns: config.hiddenSize,
                                         slot: roleSlot(schema.qProj(layer), quant.attention))
                try checks.requireAffine(schema.kProj(layer),
                                         rows: kvDimension, columns: config.hiddenSize,
                                         slot: roleSlot(schema.kProj(layer), quant.attention))
                try checks.requireAffine(schema.vProj(layer),
                                         rows: kvDimension, columns: config.hiddenSize,
                                         slot: roleSlot(schema.vProj(layer), quant.attention))
                try checks.requireAffine(schema.oProj(layer),
                                         rows: config.hiddenSize,
                                         columns: config.numHeads * config.headDim,
                                         slot: roleSlot(schema.oProj(layer), quant.attention))
            }
        }

    }

    /// A sandwich-norm (Gemma 4) layer: attention on every layer -- sliding
    /// or full, never gated, K = V on full layers -- then the dense MLP and the
    /// routed experts side by side, each with its own pre- and post-norm.
    private static func validateSandwichLayerTensors(
        checks: RuntimeSchemaChecks,
        config: ArchConfig,
        quant: ManifestQuant
    ) throws {
        let schema = TensorSchema.schema(for: config.family)
        guard let sandwich = schema.sandwich else {
            throw ModelError.unsupportedArchitecture(
                detail: "\(config.family.rawValue) declares sandwich norms but its schema has none")
        }
        for layer in 0..<config.numLayers {
            let isFull = config.layerIsFull(layer)
            let headDimension = isFull ? config.fullHeadDim : config.headDim
            let kvHeads = isFull ? config.numFullKVHeads : config.numKVHeads
            let queryDimension = try checks.checkedIntMultiply(
                config.numHeads, headDimension, field: "layer \(layer) query")
            let kvDimension = try checks.checkedIntMultiply(
                kvHeads, headDimension, field: "layer \(layer) key/value")
            for name in [schema.inputNorm(layer), schema.postAttnNorm(layer),
                         sandwich.preFFN(layer), sandwich.preFFN2(layer),
                         sandwich.postFFN1(layer), sandwich.postFFN2(layer),
                         sandwich.postFFN(layer), sandwich.routerScale(layer)] {
                try checks.requireBF16(name, count: config.hiddenSize)
            }
            try checks.requireBF16(schema.qNorm(layer), count: headDimension)
            try checks.requireBF16(schema.kNorm(layer), count: headDimension)
            try checks.requireBF16(sandwich.routerPerExpertScale(layer), count: config.numExperts)
            try checks.requireBF16(sandwich.layerScalar(layer), count: 1)
            try checks.requireAffine(schema.qProj(layer), rows: queryDimension,
                                     columns: config.hiddenSize, slot: quant.attention)
            try checks.requireAffine(schema.kProj(layer), rows: kvDimension,
                                     columns: config.hiddenSize, slot: quant.attention)
            if !(isFull && config.attentionKEqV) {
                try checks.requireAffine(schema.vProj(layer), rows: kvDimension,
                                         columns: config.hiddenSize, slot: quant.attention)
            }
            try checks.requireAffine(schema.oProj(layer), rows: config.hiddenSize,
                                     columns: queryDimension, slot: quant.attention)
            try checks.requireAffine(schema.sharedExpertGate(layer), rows: config.intermediateSize,
                                     columns: config.hiddenSize, slot: quant.sharedExpert)
            try checks.requireAffine(schema.sharedExpertUp(layer), rows: config.intermediateSize,
                                     columns: config.hiddenSize, slot: quant.sharedExpert)
            try checks.requireAffine(schema.sharedExpertDown(layer), rows: config.hiddenSize,
                                     columns: config.intermediateSize, slot: quant.sharedExpert)
            try checks.requireAffine(schema.router(layer), rows: config.numExperts,
                                     columns: config.hiddenSize, slot: quant.router)
        }
    }

    /// The layers whose routed experts the manifest declares NVFP4. A layer
    /// must declare all three matrices alike, or the install is refused.
    static func nvfp4ExpertLayers(schemes: [String: String], config: ArchConfig) throws -> Set<Int> {
        var layers = Set<Int>()
        for layer in 0..<config.numLayers {
            let declared = ["gate_proj", "up_proj", "down_proj"].map { role in
                schemes.contains { $0.key.hasSuffix(".layers.\(layer).mlp.switch_mlp.\(role)") && $0.value == "nvfp4" }
            }
            if declared.allSatisfy({ $0 }) {
                layers.insert(layer)
            } else if declared.contains(true) {
                throw ModelError.indexCorrupt(
                    detail: "routed layer \(layer) declares NVFP4 for only some of gate, up and down")
            }
        }
        return layers
    }

    /// The layers whose routed experts the manifest declares in GGUF blocks
    /// (`gguf_q3_k`, ...), with their formats. Gate and up must share one (the
    /// phase-1 kernel reads both), and a layer must declare all three or none.
    static func ggufExpertLayers(schemes: [String: String],
                                 config: ArchConfig) throws -> [Int: GGUFExpertFormats] {
        let ggufSchemes = schemes.filter { $0.value.hasPrefix("gguf_") }
        guard !ggufSchemes.isEmpty else { return [:] }
        var layers: [Int: GGUFExpertFormats] = [:]
        for layer in 0..<config.numLayers {
            let declared = try ["gate_proj", "up_proj", "down_proj"].map { role -> GGUFExpertBlockFormat? in
                guard let scheme = ggufSchemes.first(where: {
                    $0.key.hasSuffix(".layers.\(layer).mlp.switch_mlp.\(role)")
                })?.value else { return nil }
                guard let format = GGUFExpertBlockFormat(scheme: scheme) else {
                    throw ModelError.unsupportedArchitecture(
                        detail: "routed layer \(layer) \(role) is \(scheme), which no kernel here reads")
                }
                return format
            }
            if let gate = declared[0], let up = declared[1], let down = declared[2] {
                guard gate == up else {
                    throw ModelError.unsupportedArchitecture(
                        detail: "routed layer \(layer): gate is \(gate.scheme) and up \(up.scheme); "
                            + "the kernels need them alike")
                }
                layers[layer] = GGUFExpertFormats(gateUp: gate, down: down)
            } else if declared.contains(where: { $0 != nil }) {
                throw ModelError.indexCorrupt(
                    detail: "routed layer \(layer) declares GGUF blocks for only some of gate, up and down")
            }
        }
        return layers
    }

    /// Routed-expert tensor shapes cross-checked against the packed layout.
    /// Layers in `nvfp4Layers` hold the checkpoint's NVFP4 instead of affine:
    /// E2M1 codes (U32 words, 16-byte aligned for the wide kernels), the E4M3
    /// block scales (one byte per 16 columns) and the 16-byte fp32 matrix
    /// scale, the latter two in BF16-typed containers.
    private static func validateRoutedExpertLayout(
        checks: RuntimeSchemaChecks,
        layout: PackedExpertsLayout,
        config: ArchConfig,
        quant: ManifestQuant,
        nvfp4Layers: Set<Int> = [],
        ggufLayers: [Int: GGUFExpertFormats] = [:]
    ) throws {
        let routedShapes: [(String, Int, Int)] = [
            ("gate", config.moeIntermediateSize, config.hiddenSize),
            ("up", config.moeIntermediateSize, config.hiddenSize),
            ("down", config.hiddenSize, config.moeIntermediateSize),
        ]
        for layer in layout.layers {
            // The leading dense-FFN layers (LFM2) must pack nothing; every
            // other layer must pack the full set.
            if layer.layer < config.numDenseLayers {
                guard layer.experts.isEmpty else {
                    throw ModelError.indexCorrupt(
                        detail: "dense layer \(layer.layer) packs routed experts")
                }
                continue
            }
            guard let reference = layer.experts.first else {
                throw ModelError.indexCorrupt(
                    detail: "routed layer \(layer.layer) has no experts")
            }
            for (role, rows, columns) in routedShapes {
                let expectedRoles: [(String, String, [UInt32], Int?, UInt64, UInt64)]
                if let formats = ggufLayers[layer.layer] {
                    // The GGUF's blocks, rows back to back; scales live inside
                    // the blocks, so the role has no companions. Offsets are
                    // 16-byte aligned like every expert region.
                    let format = role == "down" ? formats.down : formats.gateUp
                    guard let rowBytes = format.rowBytes(columns: columns) else {
                        throw ModelError.indexCorrupt(
                            detail: "routed layer \(layer.layer) \(role): \(columns) columns "
                                + "are not whole \(format.scheme) blocks")
                    }
                    expectedRoles = [(role, "U32", [UInt32(rows), UInt32(columns)], nil,
                                      UInt64(rows * rowBytes), 16)]
                        // GGUF's NVFP4 keeps the matrix's fp32 scale beside
                        // the blocks (16 bytes, read at `*_s_off`).
                        + (format.hasMatrixScale || reference.subTensors["\(role)_scales"] != nil
                           ? [("\(role)_scales", "U32", [4], nil, 16, 16)] : [])
                    for extra in ["\(role)_biases"] where reference.subTensors[extra] != nil {
                        throw ModelError.indexCorrupt(
                            detail: "routed layer \(layer.layer) \(extra): GGUF experts carry no companions")
                    }
                } else if nvfp4Layers.contains(layer.layer) {
                    guard columns % 64 == 0 else {
                        throw ModelError.indexCorrupt(
                            detail: "routed layer \(layer.layer) \(role): NVFP4 needs columns in 64s")
                    }
                    let r = UInt32(rows), c = UInt32(columns)
                    expectedRoles = [
                        (role, "U32", [r, c], 4, UInt64(rows * columns / 2), 16),
                        ("\(role)_scales", "BF16", [r, c / 32], nil, UInt64(rows * columns / 16), 2),
                        ("\(role)_biases", "BF16", [8], nil, 16, 16),
                    ]
                } else {
                let sizes = try checks.affineSizes(
                    rows: rows, columns: columns,
                    slot: quant.routedExpert,
                    field: "routed layer \(layer.layer) \(role)")
                expectedRoles = [
                    (role, "U32", [sizes.shape.0, sizes.shape.1],
                     quant.routedExpert.weightBits, sizes.weight,
                     UInt64(MemoryLayout<UInt32>.alignment)),
                    ("\(role)_scales", "BF16",
                     [sizes.shape.0, UInt32(columns / quant.routedExpert.groupSize)],
                     nil, sizes.aux, UInt64(MemoryLayout<UInt16>.alignment)),
                    ("\(role)_biases", "BF16",
                     [sizes.shape.0, UInt32(columns / quant.routedExpert.groupSize)],
                     nil, sizes.aux, UInt64(MemoryLayout<UInt16>.alignment)),
                ]
                }
                for (name, dtype, shape, bits, size, alignment) in expectedRoles {
                    guard let expected = reference.subTensors[name] else {
                        throw ModelError.indexCorrupt(
                            detail: "routed layer \(layer.layer) is missing role \(name)")
                    }
                    let (end, overflow) = expected.offset.addingReportingOverflow(expected.size)
                    guard expected.dtype == dtype,
                          expected.shape == shape,
                          expected.bits == bits,
                          expected.size == size,
                          expected.offset % alignment == 0,
                          !overflow,
                          end <= reference.size,
                          end <= UInt64(UInt32.max) + 1 else {
                        throw ModelError.indexCorrupt(
                            detail: "routed layer \(layer.layer) role \(name) does not match the required schema")
                    }
                    for expert in layer.experts.dropFirst()
                        where expert.subTensors[name] != expected {
                        throw ModelError.indexCorrupt(
                            detail: "routed layer \(layer.layer) role \(name) metadata differs across experts")
                    }
                }
            }
        }
    }

}
