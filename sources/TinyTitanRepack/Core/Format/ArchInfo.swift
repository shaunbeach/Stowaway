import Foundation

/// Model family discriminator, mirrored into `manifest.json -> arch.family`.
/// Raw values match the runtime's `ModelFamily`.
enum RepackModelFamily: String, Sendable, Equatable {
    case qwen36 = "qwen36"
    case qwen36MTP = "qwen36_mtp"
    case qwen38flash = "qwen38flash"
    case qwen38flashMTP = "qwen38flash_mtp"
    /// Qwen 3.5's dense text models (2B, 4B, 9B). A whole model, not a draft
    /// head, and the only family here whose weights carry no routed experts.
    case qwen35Dense = "qwen3_5_dense"
    /// LiquidAI's LFM2 MoE (LFM2.5-24B-A2B): double-gated short-convolution
    /// blocks with full attention every fourth layer, two dense FFN layers,
    /// then 64 sigmoid-routed experts top-4 with a selection bias.
    case lfm2moe = "lfm2moe"
    /// RecursiveSI Flint 40B-A2.5B (`flint`).
    case flint = "flint"
    /// Maxwell-V1-Flash (`maxwell`).
    case maxwell = "maxwell"
    /// ThinkingMachines Inkling 2 Mini (`inkling2_loop`).
    case inkling2Loop = "inkling2_loop"
    /// Google Gemma 4 26B-A4B (`gemma4`): sliding and full attention (K = V
    /// on full layers), a dense MLP beside 128 routed experts, sandwich norms.
    case gemma4 = "gemma4"
    /// A draft sidecar is loaded beside a target and prompted through the
    /// target's tokenizer, so a local import of one carries no tokenizer of
    /// its own.
    var isDraftHead: Bool {
        switch self {
        case .qwen36MTP, .qwen38flashMTP: return true
        default: return false
        }
    }
}

/// Architecture facts mirrored into `manifest.json -> arch`. Cross-checked by
/// the runtime loader at startup.
///
/// `fullAttentionLayerMask` values: 0 = sliding-window attention,
/// 1 = full attention, 2 = gated-DeltaNet linear attention.
struct ArchInfo: Sendable, Equatable {
    let hiddenSize: Int
    let intermediateSize: Int          // shared expert FFN
    let denseIntermediateSize: Int?    // dense layer FFN
    let moeIntermediateSize: Int       // per-expert FFN
    let numHeads: Int
    let numKVHeads: Int
    let numFullKVHeads: Int
    let headDim: Int
    let fullHeadDim: Int
    let vocabSize: Int
    let slidingWindow: Int
    let finalLogitSoftcap: Double
    let ropeTheta: Double
    let fullRopeTheta: Double
    let partialRotaryFactor: Double
    let numLayers: Int
    let numExperts: Int
    let topKExperts: Int
    let tieWordEmbeddings: Bool
    let attentionKEqV: Bool
    /// 1 if `full_attention`, 0 if `sliding_attention`, 2 if `linear_attention`.
    let fullAttentionLayerMask: [UInt8]
    let hiddenActivation: String

    // Family-dependent extensions. Defaults describe the compatible
    // Qwen3.5-MoE text architecture used by Qwen 3.6 and Ornith 1.5.
    let family: RepackModelFamily
    let attnOutputGate: Bool
    let attentionScale: Double
    let embeddingScaledBySqrtHidden: Bool
    let routerScaled: Bool
    let ffnSandwichNorms: Bool
    let sharedExpertGated: Bool
    let ropeNeoxSubdim: Bool
    let linearNumKHeads: Int
    let linearNumVHeads: Int
    let linearKeyHeadDim: Int
    let linearValueHeadDim: Int
    let linearConvKernelSize: Int

    // Qwen3.8-Flash-Next extensions. Zeroed for architectures that do not
    // have them, which keeps the qwen36 contract and its cross-check exact.
    let hcCount: Int
    let hcLowRank: Int
    let indexerNumHeads: Int
    let indexerNumKVHeads: Int
    let indexerHeadDim: Int
    let indexerBudget: Int
    let indexerCompressRatio: Int
    /// 0-based layer indices carrying the PLE block (config is 1-based).
    let pleLayerIndices: [Int]
    let pleEmbedDim: Int
    let pleConvKernelSize: Int
    let pleNgramSize: Int
    let pleVocabSizeBase: Int
    let pleHeadsPerNgram: Int
    let pleVocabDivisor: Int
    /// Router renormalizes the top-k probabilities (`norm_topk_prob`).
    let routerNormTopK: Bool
    /// Affine quantization group size of the source checkpoint.
    let quantGroupSize: Int

    init(hiddenSize: Int, intermediateSize: Int, moeIntermediateSize: Int,
         numHeads: Int, numKVHeads: Int, numFullKVHeads: Int,
         headDim: Int, fullHeadDim: Int, vocabSize: Int, slidingWindow: Int,
         finalLogitSoftcap: Double, ropeTheta: Double, fullRopeTheta: Double,
         partialRotaryFactor: Double, numLayers: Int, numExperts: Int,
         topKExperts: Int, tieWordEmbeddings: Bool, attentionKEqV: Bool,
         fullAttentionLayerMask: [UInt8], hiddenActivation: String,
         family: RepackModelFamily, attnOutputGate: Bool,
         attentionScale: Double, embeddingScaledBySqrtHidden: Bool,
         routerScaled: Bool, ffnSandwichNorms: Bool, sharedExpertGated: Bool,
         ropeNeoxSubdim: Bool, linearNumKHeads: Int, linearNumVHeads: Int,
         linearKeyHeadDim: Int, linearValueHeadDim: Int,
         linearConvKernelSize: Int,
         hcCount: Int = 0, hcLowRank: Int = 0,
         indexerNumHeads: Int = 0, indexerNumKVHeads: Int = 0,
         indexerHeadDim: Int = 0, indexerBudget: Int = 0,
         indexerCompressRatio: Int = 0,
         pleLayerIndices: [Int] = [], pleEmbedDim: Int = 0,
         pleConvKernelSize: Int = 0, pleNgramSize: Int = 0,
         pleVocabSizeBase: Int = 0, pleHeadsPerNgram: Int = 0,
         pleVocabDivisor: Int = 0,
         routerNormTopK: Bool = false, quantGroupSize: Int = 64,
         denseIntermediateSize: Int? = nil) {
        self.hiddenSize = hiddenSize
        self.intermediateSize = intermediateSize
        self.denseIntermediateSize = denseIntermediateSize
        self.moeIntermediateSize = moeIntermediateSize
        self.numHeads = numHeads
        self.numKVHeads = numKVHeads
        self.numFullKVHeads = numFullKVHeads
        self.headDim = headDim
        self.fullHeadDim = fullHeadDim
        self.vocabSize = vocabSize
        self.slidingWindow = slidingWindow
        self.finalLogitSoftcap = finalLogitSoftcap
        self.ropeTheta = ropeTheta
        self.fullRopeTheta = fullRopeTheta
        self.partialRotaryFactor = partialRotaryFactor
        self.numLayers = numLayers
        self.numExperts = numExperts
        self.topKExperts = topKExperts
        self.tieWordEmbeddings = tieWordEmbeddings
        self.attentionKEqV = attentionKEqV
        self.fullAttentionLayerMask = fullAttentionLayerMask
        self.hiddenActivation = hiddenActivation
        self.family = family
        self.attnOutputGate = attnOutputGate
        self.attentionScale = attentionScale
        self.embeddingScaledBySqrtHidden = embeddingScaledBySqrtHidden
        self.routerScaled = routerScaled
        self.ffnSandwichNorms = ffnSandwichNorms
        self.sharedExpertGated = sharedExpertGated
        self.ropeNeoxSubdim = ropeNeoxSubdim
        self.linearNumKHeads = linearNumKHeads
        self.linearNumVHeads = linearNumVHeads
        self.linearKeyHeadDim = linearKeyHeadDim
        self.linearValueHeadDim = linearValueHeadDim
        self.linearConvKernelSize = linearConvKernelSize
        self.hcCount = hcCount
        self.hcLowRank = hcLowRank
        self.indexerNumHeads = indexerNumHeads
        self.indexerNumKVHeads = indexerNumKVHeads
        self.indexerHeadDim = indexerHeadDim
        self.indexerBudget = indexerBudget
        self.indexerCompressRatio = indexerCompressRatio
        self.pleLayerIndices = pleLayerIndices
        self.pleEmbedDim = pleEmbedDim
        self.pleConvKernelSize = pleConvKernelSize
        self.pleNgramSize = pleNgramSize
        self.pleVocabSizeBase = pleVocabSizeBase
        self.pleHeadsPerNgram = pleHeadsPerNgram
        self.pleVocabDivisor = pleVocabDivisor
        self.routerNormTopK = routerNormTopK
        self.quantGroupSize = quantGroupSize
    }

    static func load(configPath: String) throws -> ArchInfo {
        let data = try Data(contentsOf: URL(fileURLWithPath: configPath))
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw RepackError.configJsonInvalid(path: configPath, detail: "not a JSON object")
        }
        // A vision-language or MoE checkpoint nests the text model under
        // `text_config`. A dense Qwen 3.5 snapshot is already flat -- the
        // converter writes the text config at the root, because that is the
        // shape the CPU engine reads -- so the root *is* the text config
        // there. Accepting both keeps one reader for one architecture instead
        // of a second config shape nobody else can parse.
        let tc = (root["text_config"] as? [String: Any]) ?? root
        if (root["model_type"] as? String) == "qwen3_5_mtp" {
            return try loadQwen36MTP(configPath: configPath, tc: tc)
        }
        if (root["model_type"] as? String) == "qwen3_5_moe" {
            return try loadQwen35MoE(configPath: configPath, tc: tc)
        }
        if (root["model_type"] as? String) == "qwen3_5_dense" {
            return try loadQwen35Dense(configPath: configPath, tc: tc)
        }
        // Qwen4 (`Qwen4MoeForConditionalGeneration`, `model_type: qwen4_moe`)
        // is Flash-Next's architecture under its release name: llama.cpp maps
        // both to one `qwen4exp` graph, and the config fields are the same.
        if let type = root["model_type"] as? String, Self.qwen4ExpModelTypes.contains(type) {
            return try loadQwen4Exp(configPath: configPath, tc: tc, root: root)
        }
        if (root["model_type"] as? String) == "lfm2_moe" {
            return try loadLFM2MoE(configPath: configPath, tc: tc)
        }
        if (root["model_type"] as? String) == "flint" {
            return try loadFlint(configPath: configPath, tc: tc)
        }
        if (root["model_type"] as? String) == "maxwell_moe" || (root["model_type"] as? String) == "maxwell" {
            return try loadMaxwell(configPath: configPath, tc: tc)
        }
        if (root["model_type"] as? String) == "inkling2_loop" || (root["model_type"] as? String) == "inkling2" {
            return try loadInkling2Loop(configPath: configPath, tc: tc)
        }
        if (root["model_type"] as? String) == "gemma4" {
            return try loadGemma4(configPath: configPath, tc: tc)
        }
        throw RepackError.configJsonInvalid(
            path: configPath,
            detail: "unsupported model_type (expected qwen3_5_moe, "
                + "qwen3_5_mtp, qwen3_5_dense, qwen4_exp, qwen4_moe, lfm2_moe, flint, maxwell_moe, inkling2_loop or gemma4)")
    }

    /// The root `model_type`s read as the Qwen4-Exp architecture: Flash-Next's
    /// `qwen4_exp` and the released Qwen4's `qwen4_moe` / `qwen4`.
    static let qwen4ExpModelTypes: Set<String> = ["qwen4_exp", "qwen4_moe", "qwen4"]

    // MARK: - Gemma 4 (`model_type == "gemma4"`)

    /// Gemma 4 26B-A4B, the one Gemma 4 geometry the runtime implements
    /// (`ArchConfig.gemma4_26B_A4B`). The fields the runtime cannot read from
    /// tensor shapes -- the K = V full layers, the proportional partial rope,
    /// the sandwich-norm block with a dense MLP beside the experts -- are
    /// pinned, so another Gemma 4 (the dense or per-layer-input variants) is
    /// refused here by name rather than installed and run wrong.
    private static func loadGemma4(configPath: String, tc: [String: Any]) throws -> ArchInfo {
        func i(_ k: String) throws -> Int {
            guard let n = (tc[k] as? Int) ?? (tc[k] as? NSNumber)?.intValue else {
                throw RepackError.configJsonInvalid(path: configPath, detail: "missing \(k)")
            }
            return n
        }
        func d(_ value: Any?) -> Double? { (value as? NSNumber)?.doubleValue }
        guard let layerTypes = tc["layer_types"] as? [String] else {
            throw RepackError.configJsonInvalid(path: configPath, detail: "missing layer_types")
        }
        var mask: [UInt8] = []
        for t in layerTypes {
            switch t {
            case "sliding_attention": mask.append(0)
            case "full_attention":    mask.append(1)
            default:
                throw RepackError.configJsonInvalid(path: configPath, detail: "unknown layer_type \(t)")
            }
        }
        let rope = tc["rope_parameters"] as? [String: Any]
        let fullRope = rope?["full_attention"] as? [String: Any]
        let slidingRope = rope?["sliding_attention"] as? [String: Any]

        var problems: [String] = []
        func want(_ ok: Bool, _ what: String) { if !ok { problems.append(what) } }
        let layers = try i("num_hidden_layers")
        want(layers == 30, "num_hidden_layers \(layers) != 30")
        want(mask.count == layers, "layer_types has \(mask.count) entries for \(layers) layers")
        want(mask == (0..<30).map { $0 % 6 == 5 ? 1 : 0 }, "layer_types is not five sliding then one full")
        want(try i("hidden_size") == 2816, "hidden_size != 2816")
        want(try i("intermediate_size") == 2112, "intermediate_size != 2112")
        want(try i("moe_intermediate_size") == 704, "moe_intermediate_size != 704")
        want(try i("num_experts") == 128, "num_experts != 128")
        want(try i("top_k_experts") == 8, "top_k_experts != 8")
        want(try i("num_attention_heads") == 16, "num_attention_heads != 16")
        want(try i("num_key_value_heads") == 8, "num_key_value_heads != 8")
        want(try i("num_global_key_value_heads") == 2, "num_global_key_value_heads != 2")
        want(try i("head_dim") == 256, "head_dim != 256")
        want(try i("global_head_dim") == 512, "global_head_dim != 512")
        want(try i("sliding_window") == 1024, "sliding_window != 1024")
        want((tc["attention_k_eq_v"] as? Bool) == true, "attention_k_eq_v is not true")
        want((tc["enable_moe_block"] as? Bool) == true, "enable_moe_block is not true")
        want((tc["num_kv_shared_layers"] as? Int ?? 0) == 0, "num_kv_shared_layers != 0")
        want((tc["hidden_size_per_layer_input"] as? Int ?? 0) == 0, "hidden_size_per_layer_input != 0")
        want((tc["use_double_wide_mlp"] as? Bool ?? false) == false, "use_double_wide_mlp is true")
        want((tc["hidden_activation"] as? String) == "gelu_pytorch_tanh", "hidden_activation != gelu_pytorch_tanh")
        want(d(tc["final_logit_softcapping"]) == 30, "final_logit_softcapping != 30")
        want(d(fullRope?["rope_theta"]) == 1_000_000, "full_attention rope_theta != 1e6")
        want(d(fullRope?["partial_rotary_factor"]) == 0.25, "full_attention partial_rotary_factor != 0.25")
        want((fullRope?["rope_type"] as? String) == "proportional", "full_attention rope_type != proportional")
        want(d(slidingRope?["rope_theta"]) == 10_000, "sliding_attention rope_theta != 10000")
        if !problems.isEmpty {
            throw RepackError.configurationInvalid(
                detail: "gemma4 config is not Gemma 4 26B-A4B, the one Gemma 4 the runtime implements: "
                    + problems.joined(separator: ", "))
        }

        return ArchInfo(
            hiddenSize: 2816,
            intermediateSize: 2112,
            moeIntermediateSize: 704,
            numHeads: 16,
            numKVHeads: 8,
            numFullKVHeads: 2,
            headDim: 256,
            fullHeadDim: 512,
            vocabSize: try i("vocab_size"),
            slidingWindow: 1024,
            finalLogitSoftcap: 30.0,
            ropeTheta: 10_000.0,
            fullRopeTheta: 1_000_000.0,
            partialRotaryFactor: 0.25,
            numLayers: 30,
            numExperts: 128,
            topKExperts: 8,
            tieWordEmbeddings: (tc["tie_word_embeddings"] as? Bool) ?? true,
            attentionKEqV: true,
            fullAttentionLayerMask: mask,
            hiddenActivation: "gelu_pytorch_tanh",
            family: .gemma4,
            attnOutputGate: false,
            attentionScale: 1.0,
            embeddingScaledBySqrtHidden: true,
            routerScaled: true,
            ffnSandwichNorms: true,
            sharedExpertGated: false,
            ropeNeoxSubdim: false,
            linearNumKHeads: 0,
            linearNumVHeads: 0,
            linearKeyHeadDim: 0,
            linearValueHeadDim: 0,
            linearConvKernelSize: 0
        )
    }

    // MARK: - Inkling 2 Loop (`model_type == "inkling2_loop"`)

    private static func loadInkling2Loop(configPath: String, tc: [String: Any]) throws -> ArchInfo {
        func i(_ k: String) throws -> Int {
            guard let n = (tc[k] as? Int) ?? (tc[k] as? NSNumber)?.intValue else {
                throw RepackError.configJsonInvalid(path: configPath, detail: "missing \(k)")
            }
            return n
        }
        let hidden = try i("hidden_size")
        let intermediate = try i("intermediate_size")
        let heads = try i("num_attention_heads")
        let kvHeads = try i("num_key_value_heads")
        let headDim = try i("head_dim")
        let vocab = try i("vocab_size")
        let layers = try i("num_hidden_layers")
        let numExperts = (tc["n_routed_experts"] as? Int) ?? 128
        let topK = (tc["num_experts_per_tok"] as? Int) ?? 8
        let sliding = (tc["sliding_window_size"] as? Int) ?? 1024
        let softcap = (tc["final_logit_softcapping"] as? NSNumber)?.doubleValue ?? 30.0

        let localLayers = Set(tc["local_layer_ids"] as? [Int] ?? [])
        var mask = [UInt8](repeating: 1, count: layers)
        for l in 0..<layers {
            if localLayers.contains(l) {
                mask[l] = 0
            }
        }

        return ArchInfo(
            hiddenSize: hidden,
            intermediateSize: 0,
            moeIntermediateSize: intermediate,
            numHeads: heads,
            numKVHeads: kvHeads,
            numFullKVHeads: kvHeads,
            headDim: headDim,
            fullHeadDim: headDim,
            vocabSize: vocab,
            slidingWindow: sliding,
            finalLogitSoftcap: softcap,
            ropeTheta: 10000.0,
            fullRopeTheta: 10000.0,
            partialRotaryFactor: 1.0,
            numLayers: layers,
            numExperts: numExperts,
            topKExperts: topK,
            tieWordEmbeddings: false,
            attentionKEqV: false,
            fullAttentionLayerMask: mask,
            hiddenActivation: "silu",
            family: .inkling2Loop,
            attnOutputGate: false,
            attentionScale: 1.0 / sqrt(Double(headDim)),
            embeddingScaledBySqrtHidden: false,
            routerScaled: false,
            ffnSandwichNorms: false,
            sharedExpertGated: false,
            ropeNeoxSubdim: false,
            linearNumKHeads: 0,
            linearNumVHeads: 0,
            linearKeyHeadDim: 0,
            linearValueHeadDim: 0,
            linearConvKernelSize: 0
        )
    }

    // MARK: - Maxwell (`model_type == "maxwell_moe"`)

    private static func loadMaxwell(configPath: String, tc: [String: Any]) throws -> ArchInfo {
        func i(_ k: String) throws -> Int {
            guard let n = (tc[k] as? Int) ?? (tc[k] as? NSNumber)?.intValue else {
                throw RepackError.configJsonInvalid(path: configPath, detail: "missing \(k)")
            }
            return n
        }
        var problems: [String] = []
        if try i("num_hidden_layers") != 45 { problems.append("num_hidden_layers != 45") }
        if (tc["mlp_only_layers"] as? [Int]) != [0, 1, 2] { problems.append("mlp_only_layers != [0, 1, 2]") }
        if (tc["router_score_function"] as? String) != "sigmoid" { problems.append("router_score_function != sigmoid") }
        if try i("num_experts") != 256 { problems.append("num_experts != 256") }
        if try i("num_experts_per_tok") != 12 { problems.append("num_experts_per_tok != 12") }
        if (tc["enable_hyper_connections"] as? Bool) != true { problems.append("enable_hyper_connections != true") }
        if (tc["num_residual_streams"] as? Int) != 4 { problems.append("num_residual_streams != 4") }

        if !problems.isEmpty {
            throw RepackError.configurationInvalid(
                detail: "maxwell config diverges from supported specification: " + problems.joined(separator: ", ")
            )
        }

        let hidden = try i("hidden_size")
        let heads = try i("num_attention_heads")
        let headDim = (tc["attention_head_size"] as? Int) ?? (tc["head_dim"] as? Int) ?? 128
        let ropeTheta = (tc["rope_theta"] as? NSNumber)?.doubleValue ?? 20000000.0

        let mask = [UInt8](repeating: 1, count: 45)

        return ArchInfo(
            hiddenSize: hidden,
            intermediateSize: try i("shared_expert_intermediate_size"),
            moeIntermediateSize: try i("moe_intermediate_size"),
            numHeads: heads,
            numKVHeads: try i("num_key_value_heads"),
            numFullKVHeads: try i("num_key_value_heads"),
            headDim: headDim,
            fullHeadDim: headDim,
            vocabSize: try i("vocab_size"),
            slidingWindow: 0,
            finalLogitSoftcap: 0.0,
            ropeTheta: ropeTheta,
            fullRopeTheta: ropeTheta,
            partialRotaryFactor: 1.0,
            numLayers: 45,
            numExperts: 256,
            topKExperts: 12,
            tieWordEmbeddings: (tc["tie_word_embeddings"] as? Bool) ?? false,
            attentionKEqV: false,
            fullAttentionLayerMask: mask,
            hiddenActivation: "silu",
            family: .maxwell,
            attnOutputGate: false,
            attentionScale: 0.08838834764831845,
            embeddingScaledBySqrtHidden: false,
            routerScaled: false,
            ffnSandwichNorms: false,
            sharedExpertGated: false,
            ropeNeoxSubdim: true,
            linearNumKHeads: 0,
            linearNumVHeads: 0,
            linearKeyHeadDim: 0,
            linearValueHeadDim: 0,
            linearConvKernelSize: 0,
            hcCount: 4,
            hcLowRank: 0,
            indexerNumHeads: 0,
            indexerNumKVHeads: 0,
            indexerHeadDim: 0,
            indexerBudget: 0,
            indexerCompressRatio: 0,
            pleLayerIndices: [],
            pleEmbedDim: 0,
            pleConvKernelSize: 0,
            pleNgramSize: 0,
            pleVocabSizeBase: 0,
            pleHeadsPerNgram: 0,
            pleVocabDivisor: 0,
            routerNormTopK: true,
            quantGroupSize: 64,
            denseIntermediateSize: try i("intermediate_size")
        )
    }

    // MARK: - Flint (`model_type == "flint"`)

    private static func loadFlint(configPath: String, tc: [String: Any]) throws -> ArchInfo {
        func i(_ k: String) throws -> Int {
            guard let n = (tc[k] as? Int) ?? (tc[k] as? NSNumber)?.intValue else {
                throw RepackError.configJsonInvalid(path: configPath, detail: "missing \(k)")
            }
            return n
        }
        guard let layerTypes = tc["layer_types"] as? [String] else {
            throw RepackError.configJsonInvalid(path: configPath, detail: "missing layer_types")
        }
        var mask: [UInt8] = []
        mask.reserveCapacity(layerTypes.count)
        for t in layerTypes {
            switch t {
            case "sliding_attention": mask.append(0)
            case "full_attention":    mask.append(1)
            default:
                throw RepackError.configJsonInvalid(path: configPath, detail: "unknown layer_type \(t)")
            }
        }

        var problems: [String] = []
        if try i("num_hidden_layers") != 49 { problems.append("num_hidden_layers != 49") }
        if (tc["mlp_only_layers"] as? [Int]) != [0, 1] { problems.append("mlp_only_layers != [0, 1]") }
        if (tc["sliding_window"] as? Int) != 513 { problems.append("sliding_window != 513") }
        if (tc["router_score_function"] as? String) != "sigmoid" { problems.append("router_score_function != sigmoid") }
        if try i("num_experts") != 256 { problems.append("num_experts != 256") }
        if try i("num_experts_per_tok") != 6 { problems.append("num_experts_per_tok != 6") }

        let expectedNoRope = [0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 48]
        if let noRope = tc["no_rope_layer_indices"] as? [Int], noRope != expectedNoRope {
            problems.append("no_rope_layer_indices mismatch")
        }

        if !problems.isEmpty {
            throw RepackError.configurationInvalid(
                detail: "flint config diverges from supported specification: " + problems.joined(separator: ", ")
            )
        }

        let hidden = try i("hidden_size")
        let heads = try i("num_attention_heads")
        let headDim = try i("head_dim")
        let ropeTheta = (tc["rope_theta"] as? NSNumber)?.doubleValue ?? 10000.0

        return ArchInfo(
            hiddenSize: hidden,
            intermediateSize: try i("shared_expert_intermediate_size"),
            moeIntermediateSize: try i("moe_intermediate_size"),
            numHeads: heads,
            numKVHeads: try i("num_key_value_heads"),
            numFullKVHeads: try i("num_key_value_heads"),
            headDim: headDim,
            fullHeadDim: headDim,
            vocabSize: try i("vocab_size"),
            slidingWindow: 513,
            finalLogitSoftcap: 0.0,
            ropeTheta: ropeTheta,
            fullRopeTheta: ropeTheta,
            partialRotaryFactor: 0.0,
            numLayers: 49,
            numExperts: 256,
            topKExperts: 6,
            tieWordEmbeddings: (tc["tie_word_embeddings"] as? Bool) ?? false,
            attentionKEqV: false,
            fullAttentionLayerMask: mask,
            hiddenActivation: "silu",
            family: .flint,
            attnOutputGate: false,
            attentionScale: 1.0 / Double(headDim).squareRoot(),
            embeddingScaledBySqrtHidden: false,
            routerScaled: false,
            ffnSandwichNorms: false,
            sharedExpertGated: false,
            ropeNeoxSubdim: false,
            linearNumKHeads: 0,
            linearNumVHeads: 0,
            linearKeyHeadDim: 0,
            linearValueHeadDim: 0,
            linearConvKernelSize: 0,
            routerNormTopK: true,
            quantGroupSize: 64,
            denseIntermediateSize: try i("intermediate_size")
        )
    }

    // MARK: - LFM2 MoE (`model_type == "lfm2_moe"`)

    /// LiquidAI LFM2 MoE. Layer mask: 3 = short convolution, 1 = full
    /// attention. The conventions the runtime cannot read from tensor shapes
    /// -- dense-layer count, the routing rule, the conv kernel and its lack of
    /// a bias -- are pinned against the one geometry the runtime implements,
    /// so a checkpoint that differs is refused here rather than run wrong.
    private static func loadLFM2MoE(configPath: String,
                                    tc: [String: Any]) throws -> ArchInfo {
        func i(_ k: String) throws -> Int {
            guard let n = (tc[k] as? Int) ?? (tc[k] as? NSNumber)?.intValue else {
                throw RepackError.configJsonInvalid(path: configPath, detail: "missing \(k)")
            }
            return n
        }
        func b(_ k: String) throws -> Bool {
            guard let v = tc[k] as? Bool else {
                throw RepackError.configJsonInvalid(path: configPath, detail: "missing \(k)")
            }
            return v
        }
        guard let layerTypes = tc["layer_types"] as? [String] else {
            throw RepackError.configJsonInvalid(path: configPath, detail: "missing layer_types")
        }
        var mask: [UInt8] = []
        mask.reserveCapacity(layerTypes.count)
        for t in layerTypes {
            switch t {
            case "conv":           mask.append(3)
            case "full_attention": mask.append(1)
            default:
                throw RepackError.configJsonInvalid(
                    path: configPath, detail: "unknown layer_types entry \"\(t)\"")
            }
        }
        let rope = (tc["rope_parameters"] as? [String: Any]) ?? [:]
        guard let theta = (rope["rope_theta"] as? Double)
            ?? (rope["rope_theta"] as? NSNumber)?.doubleValue
            ?? (tc["rope_theta"] as? NSNumber)?.doubleValue else {
            throw RepackError.configJsonInvalid(
                path: configPath, detail: "missing rope_parameters.rope_theta")
        }
        let hidden = try i("hidden_size")
        let heads = try i("num_attention_heads")
        let headDim = hidden / heads
        let routedScale = (tc["routed_scaling_factor"] as? NSNumber)?.doubleValue ?? 1.0

        var problems: [String] = []
        if try i("num_dense_layers") != 2 { problems.append("num_dense_layers != 2") }
        if try i("conv_L_cache") != 3 { problems.append("conv_L_cache != 3") }
        if try b("conv_bias") { problems.append("conv_bias is true") }
        if !(try b("use_expert_bias")) { problems.append("use_expert_bias is false") }
        if !(try b("norm_topk_prob")) { problems.append("norm_topk_prob is false") }
        if routedScale != 1.0 { problems.append("routed_scaling_factor != 1.0") }
        if (rope["rope_type"] as? String).map({ $0 != "default" }) ?? false {
            problems.append("rope_type is not default")
        }
        if !problems.isEmpty {
            throw RepackError.configurationInvalid(detail:
                "lfm2_moe differs from the implemented LFM2.5-24B-A2B: "
                + problems.joined(separator: ", "))
        }

        return ArchInfo(
            hiddenSize: hidden,
            intermediateSize: try i("intermediate_size"),
            moeIntermediateSize: try i("moe_intermediate_size"),
            numHeads: heads,
            numKVHeads: try i("num_key_value_heads"),
            numFullKVHeads: try i("num_key_value_heads"),
            headDim: headDim,
            fullHeadDim: headDim,
            vocabSize: try i("vocab_size"),
            slidingWindow: 0,
            finalLogitSoftcap: 0.0,
            ropeTheta: theta,
            fullRopeTheta: theta,
            partialRotaryFactor: 1.0,
            numLayers: try i("num_hidden_layers"),
            numExperts: try i("num_experts"),
            topKExperts: try i("num_experts_per_tok"),
            tieWordEmbeddings: (tc["tie_word_embeddings"] as? Bool) ?? true,
            attentionKEqV: false,
            fullAttentionLayerMask: mask,
            hiddenActivation: "silu",
            family: .lfm2moe,
            attnOutputGate: false,
            attentionScale: 1.0 / Double(headDim).squareRoot(),
            embeddingScaledBySqrtHidden: false,
            routerScaled: false,
            ffnSandwichNorms: false,
            sharedExpertGated: false,
            ropeNeoxSubdim: true,
            linearNumKHeads: 0,
            linearNumVHeads: 0,
            linearKeyHeadDim: 0,
            linearValueHeadDim: 0,
            linearConvKernelSize: try i("conv_L_cache"),
            routerNormTopK: true)
    }

    // MARK: - Qwen3.5-MoE text (`model_type == "qwen3_5_moe"`)

    private static func loadQwen35MoE(configPath: String,
                                     tc: [String: Any]) throws -> ArchInfo {
        func i(_ k: String) throws -> Int {
            guard let n = (tc[k] as? Int) ?? (tc[k] as? NSNumber)?.intValue else {
                throw RepackError.configJsonInvalid(path: configPath, detail: "missing \(k)")
            }
            return n
        }
        guard let layerTypes = tc["layer_types"] as? [String] else {
            throw RepackError.configJsonInvalid(path: configPath, detail: "missing layer_types")
        }
        var mask: [UInt8] = []
        mask.reserveCapacity(layerTypes.count)
        for t in layerTypes {
            switch t {
            case "linear_attention": mask.append(2)
            case "full_attention":   mask.append(1)
            default:
                throw RepackError.configJsonInvalid(
                    path: configPath, detail: "unknown layer_types entry \"\(t)\"")
            }
        }
        let rope = (tc["rope_parameters"] as? [String: Any]) ?? [:]
        guard let theta = (rope["rope_theta"] as? Double)
            ?? (rope["rope_theta"] as? NSNumber)?.doubleValue else {
            throw RepackError.configJsonInvalid(
                path: configPath, detail: "missing rope_parameters.rope_theta")
        }
        guard let prf = (rope["partial_rotary_factor"] as? Double)
            ?? (rope["partial_rotary_factor"] as? NSNumber)?.doubleValue else {
            throw RepackError.configJsonInvalid(
                path: configPath, detail: "missing rope_parameters.partial_rotary_factor")
        }
        let tie = (tc["tie_word_embeddings"] as? Bool) ?? false
        let gate = (tc["attn_output_gate"] as? Bool) ?? false
        let act = (tc["hidden_act"] as? String) ?? "silu"
        let headDim = try i("head_dim")

        let arch = ArchInfo(
            hiddenSize: try i("hidden_size"),
            intermediateSize: try i("shared_expert_intermediate_size"),
            moeIntermediateSize: try i("moe_intermediate_size"),
            numHeads: try i("num_attention_heads"),
            numKVHeads: try i("num_key_value_heads"),
            numFullKVHeads: try i("num_key_value_heads"),
            headDim: headDim,
            fullHeadDim: headDim,
            vocabSize: try i("vocab_size"),
            slidingWindow: 0,
            finalLogitSoftcap: 0.0,
            ropeTheta: theta,
            fullRopeTheta: theta,
            partialRotaryFactor: prf,
            numLayers: try i("num_hidden_layers"),
            numExperts: try i("num_experts"),
            topKExperts: try i("num_experts_per_tok"),
            tieWordEmbeddings: tie,
            attentionKEqV: false,
            fullAttentionLayerMask: mask,
            hiddenActivation: act,
            family: .qwen36,
            attnOutputGate: gate,
            attentionScale: 1.0 / Double(headDim).squareRoot(),
            embeddingScaledBySqrtHidden: false,
            routerScaled: false,
            ffnSandwichNorms: false,
            sharedExpertGated: true,
            ropeNeoxSubdim: true,
            linearNumKHeads: try i("linear_num_key_heads"),
            linearNumVHeads: try i("linear_num_value_heads"),
            linearKeyHeadDim: try i("linear_key_head_dim"),
            linearValueHeadDim: try i("linear_value_head_dim"),
            linearConvKernelSize: try i("linear_conv_kernel_dim"))
        try crossCheckProductionQwen35MoE(arch, configPath: configPath)
        return arch
    }

    /// Qwen 3.5 dense (`model_type == "qwen3_5_dense"`): the 2B, 4B and 9B the
    /// CPU engine serves.
    ///
    /// Dense is the MoE text architecture minus the experts, so the shared
    /// fields are read by the MoE loader and only the six that differ are
    /// overridden. Writing a second sixty-field initializer would mean two
    /// places to keep the DeltaNet and attention contract correct, and the
    /// first time they drifted the GPU models would be the ones that broke.
    ///
    /// What differs:
    ///   - `mlp.{gate,up,down}_proj` in every layer, so the FFN width is
    ///     `intermediate_size` and there is no per-expert or shared width
    ///   - no router and no routed experts at all, so `numExperts` and
    ///     `topKExperts` are 0 and the planner writes no `packed_experts`
    ///   - its own family value, so a dense payload can never be handed to the
    ///     GPU loader
    private static func loadQwen35Dense(configPath: String,
                                        tc: [String: Any]) throws -> ArchInfo {
        // The MoE loader is a reader for the shared DeltaNet/attention
        // contract, and it demands three keys a dense config does not carry.
        // Supplying them here rather than branching inside it keeps that
        // function's production cross-check exact for the models it is really
        // about; the values are overwritten below and never leave this call.
        var shared = tc
        for key in ["shared_expert_intermediate_size", "moe_intermediate_size",
                    "num_experts", "num_experts_per_tok"] where shared[key] == nil {
            shared[key] = 0
        }
        let base = try loadQwen35MoE(configPath: configPath, tc: shared)
        func i(_ k: String) throws -> Int {
            guard let n = (tc[k] as? Int) ?? (tc[k] as? NSNumber)?.intValue else {
                throw RepackError.configJsonInvalid(path: configPath, detail: "missing \(k)")
            }
            return n
        }
        // The MoE loader reads `shared_expert_intermediate_size`, which a dense
        // config does not have. Its `intermediate_size` is the whole FFN.
        let intermediate = try i("intermediate_size")
        // Every layer is dense: there is no sliding-window variant in this
        // family, so the mask the MoE loader derived from `layer_types` (2 for
        // DeltaNet, 1 for full attention) is already exactly right.
        return ArchInfo(
            hiddenSize: base.hiddenSize,
            intermediateSize: intermediate,
            moeIntermediateSize: 0,
            numHeads: base.numHeads,
            numKVHeads: base.numKVHeads,
            numFullKVHeads: base.numFullKVHeads,
            headDim: base.headDim,
            fullHeadDim: base.fullHeadDim,
            vocabSize: base.vocabSize,
            slidingWindow: base.slidingWindow,
            finalLogitSoftcap: base.finalLogitSoftcap,
            ropeTheta: base.ropeTheta,
            fullRopeTheta: base.fullRopeTheta,
            partialRotaryFactor: base.partialRotaryFactor,
            numLayers: base.numLayers,
            numExperts: 0,
            topKExperts: 0,
            tieWordEmbeddings: base.tieWordEmbeddings,
            attentionKEqV: base.attentionKEqV,
            fullAttentionLayerMask: base.fullAttentionLayerMask,
            hiddenActivation: base.hiddenActivation,
            family: .qwen35Dense,
            attnOutputGate: base.attnOutputGate,
            attentionScale: base.attentionScale,
            embeddingScaledBySqrtHidden: base.embeddingScaledBySqrtHidden,
            routerScaled: base.routerScaled,
            ffnSandwichNorms: base.ffnSandwichNorms,
            // There is no shared expert to gate.
            sharedExpertGated: false,
            ropeNeoxSubdim: base.ropeNeoxSubdim,
            linearNumKHeads: base.linearNumKHeads,
            linearNumVHeads: base.linearNumVHeads,
            linearKeyHeadDim: base.linearKeyHeadDim,
            linearValueHeadDim: base.linearValueHeadDim,
            linearConvKernelSize: base.linearConvKernelSize,
            routerNormTopK: base.routerNormTopK,
            quantGroupSize: base.quantGroupSize)
    }

    /// Qwen3.6 MTP is a single full-attention decoder layer. It intentionally
    /// carries neither an embedding table nor an LM head: both are shared from
    /// the verified target model at runtime. Treating it as a distinct family
    /// keeps a draft sidecar from ever being accepted as a standalone target.
    private static func loadQwen36MTP(configPath: String,
                                      tc: [String: Any]) throws -> ArchInfo {
        var base = try loadQwen35MoE(configPath: configPath, tc: tc)
        guard let count = (tc["mtp_num_hidden_layers"] as? Int)
            ?? (tc["mtp_num_hidden_layers"] as? NSNumber)?.intValue,
              count == 1 else {
            throw RepackError.configJsonInvalid(
                path: configPath,
                detail: "Qwen3.6 MTP requires mtp_num_hidden_layers == 1")
        }
        guard (tc["mtp_use_dedicated_embeddings"] as? Bool) == false else {
            throw RepackError.configJsonInvalid(
                path: configPath,
                detail: "Qwen3.6 MTP must reuse the target embedding and head")
        }
        // MTP contract (mirrors the runtime's `qwen36MTP` arch config):
        // `numExperts` and `ropeNeoxSubdim` are deliberately kept from the
        // target baseline. The draft layer shares the target's router shape
        // (numExperts 256 drives the sidecar's per-expert layout), and the
        // MTP layer applies the same rotary embedding variant as the target,
        // so ropeNeoxSubdim stays true. The linear-attention parameters are
        // zeroed because the MTP layer is pure full-attention and carries no
        // DeltaNet bundle. numLayers collapses to 1 and the MTP arch reports
        // no embedding/head of its own (tieWordEmbeddings false).
        base = ArchInfo(
            hiddenSize: base.hiddenSize,
            intermediateSize: base.intermediateSize,
            moeIntermediateSize: base.moeIntermediateSize,
            numHeads: base.numHeads,
            numKVHeads: base.numKVHeads,
            numFullKVHeads: base.numFullKVHeads,
            headDim: base.headDim,
            fullHeadDim: base.fullHeadDim,
            vocabSize: base.vocabSize,
            slidingWindow: 65_536,
            finalLogitSoftcap: base.finalLogitSoftcap,
            ropeTheta: base.ropeTheta,
            fullRopeTheta: base.fullRopeTheta,
            partialRotaryFactor: base.partialRotaryFactor,
            numLayers: 1,
            numExperts: base.numExperts,
            topKExperts: base.topKExperts,
            tieWordEmbeddings: false,
            attentionKEqV: false,
            fullAttentionLayerMask: [1],
            hiddenActivation: base.hiddenActivation,
            family: .qwen36MTP,
            attnOutputGate: base.attnOutputGate,
            attentionScale: base.attentionScale,
            embeddingScaledBySqrtHidden: false,
            routerScaled: false,
            ffnSandwichNorms: false,
            sharedExpertGated: true,
            ropeNeoxSubdim: true,
            linearNumKHeads: 0,
            linearNumVHeads: 0,
            linearKeyHeadDim: 0,
            linearValueHeadDim: 0,
            linearConvKernelSize: 0)
        return base
    }

    // MARK: - Qwen3.8-Flash-Next text (`model_type == "qwen4_exp"`)

    /// The multimodal `Qwen4ExpForConditionalGeneration` checkpoint, read as
    /// text-only: the vision tower is never repacked, and with equal text
    /// positions the interleaved mrope collapses exactly onto the existing
    /// NeoX-subdim rotary. Every field below is read from the config; nothing
    /// is inferred. See docs/studies/qwen38-flash-next-port.md.
    private static func loadQwen4Exp(configPath: String,
                                     tc: [String: Any],
                                     root: [String: Any]) throws -> ArchInfo {
        func i(_ k: String) throws -> Int {
            guard let n = (tc[k] as? Int) ?? (tc[k] as? NSNumber)?.intValue else {
                throw RepackError.configJsonInvalid(
                    path: configPath, detail: "missing \(k)")
            }
            return n
        }
        func iOpt(_ k: String, _ fallback: Int) -> Int {
            (tc[k] as? Int) ?? (tc[k] as? NSNumber)?.intValue ?? fallback
        }
        guard let layerTypes = tc["layer_types"] as? [String] else {
            throw RepackError.configJsonInvalid(
                path: configPath, detail: "missing layer_types")
        }
        var mask: [UInt8] = []
        mask.reserveCapacity(layerTypes.count)
        for t in layerTypes {
            switch t {
            case "linear_attention": mask.append(2)
            case "full_attention":   mask.append(1)
            default:
                throw RepackError.configJsonInvalid(
                    path: configPath, detail: "unknown layer_types entry \"\(t)\"")
            }
        }
        let rope = (tc["rope_parameters"] as? [String: Any]) ?? [:]
        guard let theta = (rope["rope_theta"] as? Double)
            ?? (rope["rope_theta"] as? NSNumber)?.doubleValue else {
            throw RepackError.configJsonInvalid(
                path: configPath, detail: "missing rope_parameters.rope_theta")
        }
        guard let prf = (rope["partial_rotary_factor"] as? Double)
            ?? (rope["partial_rotary_factor"] as? NSNumber)?.doubleValue
            ?? (tc["partial_rotary_factor"] as? Double) else {
            throw RepackError.configJsonInvalid(
                path: configPath, detail: "missing partial_rotary_factor")
        }
        // `ple_layer_ids` is 1-based in the config; the runtime indexes layers
        // from 0. Converting here keeps the off-by-one in one place.
        let pleIDs = ((tc["ple_layer_ids"] as? [Int]) ?? []).map { $0 - 1 }
        for id in pleIDs where id < 0 || id >= mask.count {
            throw RepackError.configJsonInvalid(
                path: configPath,
                detail: "ple_layer_ids entry out of range after 1-based "
                    + "conversion: \(id + 1)")
        }
        // The quantized checkpoint declares its own affine group size; TinyTitan
        // must repack at whatever the source used, never at a default.
        let quant = (root["quantization"] as? [String: Any])
            ?? (root["quantization_config"] as? [String: Any]) ?? [:]
        let group = (quant["group_size"] as? Int)
            ?? (quant["group_size"] as? NSNumber)?.intValue ?? 64
        let headDim = try i("head_dim")

        let arch = ArchInfo(
            hiddenSize: try i("hidden_size"),
            intermediateSize: try i("shared_expert_intermediate_size"),
            moeIntermediateSize: try i("moe_intermediate_size"),
            numHeads: try i("num_attention_heads"),
            numKVHeads: try i("num_key_value_heads"),
            numFullKVHeads: try i("num_key_value_heads"),
            headDim: headDim,
            fullHeadDim: headDim,
            vocabSize: try i("vocab_size"),
            slidingWindow: 0,
            finalLogitSoftcap: 0.0,
            ropeTheta: theta,
            fullRopeTheta: theta,
            partialRotaryFactor: prf,
            numLayers: try i("num_hidden_layers"),
            numExperts: try i("num_experts"),
            topKExperts: try i("num_experts_per_tok"),
            tieWordEmbeddings: (tc["tie_word_embeddings"] as? Bool) ?? false,
            attentionKEqV: false,
            fullAttentionLayerMask: mask,
            hiddenActivation: (tc["hidden_act"] as? String) ?? "silu",
            family: .qwen38flash,
            // `output_gate_type: sigmoid` is this family's spelling of the
            // attention output gate qwen36 declares as `attn_output_gate`.
            attnOutputGate: (tc["output_gate_type"] as? String) == "sigmoid",
            attentionScale: 1.0 / Double(headDim).squareRoot(),
            embeddingScaledBySqrtHidden: false,
            routerScaled: false,
            ffnSandwichNorms: false,
            sharedExpertGated: true,
            ropeNeoxSubdim: true,
            linearNumKHeads: try i("linear_num_key_heads"),
            linearNumVHeads: try i("linear_num_value_heads"),
            linearKeyHeadDim: try i("linear_key_head_dim"),
            linearValueHeadDim: try i("linear_value_head_dim"),
            linearConvKernelSize: try i("linear_conv_kernel_dim"),
            hcCount: try i("hc_count"),
            hcLowRank: try i("hc_lowrank"),
            indexerNumHeads: try i("indexer_n_heads"),
            indexerNumKVHeads: try i("indexer_kv_heads"),
            indexerHeadDim: try i("indexer_head_dim"),
            indexerBudget: try i("indexer_budget"),
            indexerCompressRatio: try i("indexer_compress_ratio"),
            pleLayerIndices: pleIDs,
            pleEmbedDim: iOpt("ple_embed_dim", try i("hidden_size")),
            pleConvKernelSize: try i("ple_conv_kernel_size"),
            pleNgramSize: try i("ngram_size"),
            pleVocabSizeBase: try i("ngram_vocab_size_base"),
            pleHeadsPerNgram: try i("heads_per_ngram"),
            pleVocabDivisor: iOpt("make_ngram_vocab_size_divisible_by", 128),
            routerNormTopK: (tc["norm_topk_prob"] as? Bool) ?? true,
            quantGroupSize: group)
        try crossCheckQwen38FlashNext(arch, configPath: configPath)
        return arch
    }

    /// The Qwen3.8-Flash-Next MTP draft, derived from the target's own config.
    ///
    /// The draft is a single full-attention layer with its own 512-expert set,
    /// its own hyper-connection gates and its own indexer, plus the two fusion
    /// projections that combine the target's wide residual with the next
    /// token's embedding. It has no linear-attention layers and no n-gram
    /// block, and it reports no embedding or head of its own -- both are the
    /// target's, shared rather than copied.
    static func qwen38FlashNextMTP(from base: ArchInfo,
                                   configPath: String) throws -> ArchInfo {
        guard base.family == .qwen38flash else {
            throw RepackError.configJsonInvalid(
                path: configPath,
                detail: "MTP draft requires a Qwen3.8-Flash-Next target")
        }
        var arch = base
        arch = ArchInfo(
            hiddenSize: base.hiddenSize,
            intermediateSize: base.intermediateSize,
            moeIntermediateSize: base.moeIntermediateSize,
            numHeads: base.numHeads,
            numKVHeads: base.numKVHeads,
            numFullKVHeads: base.numFullKVHeads,
            headDim: base.headDim,
            fullHeadDim: base.fullHeadDim,
            vocabSize: base.vocabSize,
            slidingWindow: base.slidingWindow,
            finalLogitSoftcap: base.finalLogitSoftcap,
            ropeTheta: base.ropeTheta,
            fullRopeTheta: base.fullRopeTheta,
            partialRotaryFactor: base.partialRotaryFactor,
            numLayers: 1,
            numExperts: base.numExperts,
            topKExperts: base.topKExperts,
            tieWordEmbeddings: false,
            attentionKEqV: false,
            fullAttentionLayerMask: [1],
            hiddenActivation: base.hiddenActivation,
            family: .qwen38flashMTP,
            attnOutputGate: base.attnOutputGate,
            attentionScale: base.attentionScale,
            embeddingScaledBySqrtHidden: false,
            routerScaled: false,
            ffnSandwichNorms: false,
            sharedExpertGated: true,
            ropeNeoxSubdim: true,
            // No DeltaNet bundle and no n-gram block in the draft.
            linearNumKHeads: 0,
            linearNumVHeads: 0,
            linearKeyHeadDim: 0,
            linearValueHeadDim: 0,
            linearConvKernelSize: 0,
            hcCount: base.hcCount,
            hcLowRank: base.hcLowRank,
            indexerNumHeads: base.indexerNumHeads,
            indexerNumKVHeads: base.indexerNumKVHeads,
            indexerHeadDim: base.indexerHeadDim,
            indexerBudget: base.indexerBudget,
            indexerCompressRatio: base.indexerCompressRatio,
            pleLayerIndices: [],
            pleEmbedDim: base.pleEmbedDim,
            pleConvKernelSize: base.pleConvKernelSize,
            pleNgramSize: base.pleNgramSize,
            pleVocabSizeBase: base.pleVocabSizeBase,
            pleHeadsPerNgram: base.pleHeadsPerNgram,
            pleVocabDivisor: base.pleVocabDivisor,
            routerNormTopK: base.routerNormTopK,
            quantGroupSize: base.quantGroupSize)
        return arch
    }

    /// Qwen3.8-Flash-Next 125B-A6B contract (mirrors the runtime's
    /// `ArchConfig.qwen38FlashNext`). A config claiming the production shape
    /// must agree on the load-bearing geometry; anything else is a different
    /// model wearing the same `model_type`.
    private static func crossCheckQwen38FlashNext(_ a: ArchInfo,
                                                  configPath: String) throws {
        guard a.hiddenSize == 2560, a.numLayers == 48 else { return }
        var problems: [String] = []
        func want(_ ok: Bool, _ what: String) { if !ok { problems.append(what) } }
        want(a.numExperts == 512 || a.numExperts == 256, "num_experts 256 or 512")
        want(a.topKExperts == 10, "num_experts_per_tok 10")
        want(a.moeIntermediateSize == 640, "moe_intermediate_size 640")
        want(a.vocabSize == 248_320, "vocab_size 248320")
        want(a.numHeads == 24 && a.numKVHeads == 2, "24 Q / 2 KV heads")
        want(a.headDim == 256, "head_dim 256")
        want(a.linearNumKHeads == 16 && a.linearNumVHeads == 48,
             "GDN 16 K / 48 V heads")
        want(a.hcCount == 4 && a.hcLowRank == 320,
             "hyper-connections 4 x 320")
        want(a.indexerBudget == 2048 && a.indexerCompressRatio == 4,
             "indexer budget 2048 / compress 4")
        want(a.fullAttentionLayerMask.filter { $0 == 1 }.count == 12,
             "12 full-attention layers")
        want(a.pleLayerIndices == [1], "ple_layer_ids [2] (1-based)")
        guard problems.isEmpty else {
            throw RepackError.configJsonInvalid(
                path: configPath,
                detail: "qwen4_exp config does not match the supported "
                    + "Qwen3.8-Flash-Next contract: expected "
                    + problems.joined(separator: ", "))
        }
    }

    /// Production Qwen3.5-MoE 35B-A3B contract (mirrors the runtime's
    /// `ArchConfig.qwen36_35B_A3B`; the repack target has no dependency on the
    /// runtime module). A config that matches the production shape
    /// (hidden 2048, 40 layers) must agree on every field; toy/synthetic
    /// configs are exempt.
    private static func crossCheckProductionQwen35MoE(_ a: ArchInfo,
                                                      configPath: String) throws {
        guard a.hiddenSize == 2048, a.numLayers == 40 else { return }
        guard a.numExperts == 256 || a.numExperts == 128 else {
            throw RepackError.configJsonInvalid(
                path: configPath,
                detail: "qwen3_5_moe config does not match the supported "
                    + "19B-A3B or 35B-A3B architecture contract: num_experts is \(a.numExperts), expected 128 or 256")
        }
        var expectedMask = [UInt8](repeating: 2, count: 40)
        for i in stride(from: 3, to: 40, by: 4) { expectedMask[i] = 1 }
        let expected = ArchInfo(
            hiddenSize: 2048,
            intermediateSize: 512,
            moeIntermediateSize: 512,
            numHeads: 16,
            numKVHeads: 2,
            numFullKVHeads: 2,
            headDim: 256,
            fullHeadDim: 256,
            vocabSize: 248_320,
            slidingWindow: 0,
            finalLogitSoftcap: 0.0,
            ropeTheta: 10_000_000.0,
            fullRopeTheta: 10_000_000.0,
            partialRotaryFactor: 0.25,
            numLayers: 40,
            numExperts: a.numExperts,
            topKExperts: 8,
            tieWordEmbeddings: false,
            attentionKEqV: false,
            fullAttentionLayerMask: expectedMask,
            hiddenActivation: "silu",
            family: .qwen36,
            attnOutputGate: true,
            attentionScale: 0.0625,
            embeddingScaledBySqrtHidden: false,
            routerScaled: false,
            ffnSandwichNorms: false,
            sharedExpertGated: true,
            ropeNeoxSubdim: true,
            linearNumKHeads: 16,
            linearNumVHeads: 32,
            linearKeyHeadDim: 128,
            linearValueHeadDim: 128,
            linearConvKernelSize: 4)
        guard a == expected else {
            throw RepackError.configJsonInvalid(
                path: configPath,
                detail: "qwen3_5_moe config does not match the supported "
                    + "architecture contract")
        }
    }
}
