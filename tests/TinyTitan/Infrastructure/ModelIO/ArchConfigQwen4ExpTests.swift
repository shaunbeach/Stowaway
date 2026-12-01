import Foundation
import Testing

@testable import TinyTitan
@testable import TinyTitanRepackCore

/// The Qwen4-Exp (`qwen38flash`) geometry read from a manifest instead of a
/// preset, so another size of the architecture (a Qwen4 at Qwen 3.6's width)
/// needs no preset of its own.
@Suite("Qwen4-Exp geometry from the manifest")
struct ArchConfigQwen4ExpTests {
    /// The installed Qwen3.8-Flash-Next 125B-A6B manifest's `arch`, verbatim.
    static var flashNext: [String: Any] { [
        "attentionKEqV": false, "attentionScale": 0.0625, "attnOutputGate": true,
        "embeddingScaledBySqrtHidden": false, "family": "qwen38flash", "ffnIntermediate": 640,
        "ffnSandwichNorms": false, "finalLogitSoftcap": 0,
        "fullAttentionLayerMask": (0..<48).map { $0 % 4 == 3 ? 1 : 2 },
        "fullHeadDim": 256, "fullRopeTheta": 10_000_000, "hcCount": 4, "hcLowRank": 320, "headDim": 256,
        "hiddenActivation": "silu", "hiddenSize": 2560, "indexerBudget": 2048, "indexerCompressRatio": 4,
        "indexerHeadDim": 128, "indexerNumHeads": 4, "indexerNumKVHeads": 1, "linearConvKernelSize": 4,
        "linearKeyHeadDim": 128, "linearNumKHeads": 16, "linearNumVHeads": 48, "linearValueHeadDim": 128,
        "moeIntermediateSize": 640, "numExperts": 512, "numFullKVHeads": 2, "numHeads": 24, "numKVHeads": 2,
        "numLayers": 48, "partialRotaryFactor": 0.25, "pleConvKernelSize": 4, "pleEmbedDim": 2560,
        "pleHeadsPerNgram": 8, "pleLayerIndices": [1], "pleNgramSize": 3, "pleVocabDivisor": 128,
        "pleVocabSizeBase": 20_000_000, "quantGroupSize": 64, "ropeNeoxSubdim": true, "ropeTheta": 10_000_000,
        "routerNormTopK": true, "routerScaled": false, "sharedExpertGated": true, "slidingWindow": 0,
        "tieWordEmbeddings": false, "topKExperts": 10, "vocabSize": 248_320,
    ] }

    /// The leaked Qwen4-35B-A3B where the leak states a value (hidden 2048,
    /// 40 layers, 16/2 heads of 256, 256 experts top-8 at 512, the indexer and
    /// the PLE block); Qwen 3.6's DeltaNet heads and guesses elsewhere. A
    /// shape to exercise the code, not a claim about the model.
    static var leaked35B: [String: Any] {
        var arch = flashNext
        for (key, value) in [("hiddenSize", 2048), ("numLayers", 40), ("numHeads", 16), ("numExperts", 256),
                             ("topKExperts", 8), ("moeIntermediateSize", 512), ("ffnIntermediate", 512),
                             ("linearNumVHeads", 32), ("hcLowRank", 256), ("pleEmbedDim", 2048),
                             ("pleVocabSizeBase", 9_000_000)] as [(String, Any)] {
            arch[key] = value
        }
        arch["fullAttentionLayerMask"] = (0..<40).map { $0 % 4 == 3 ? 1 : 2 }
        return arch
    }

    static func manifest(_ arch: [String: Any]) throws -> ManifestArch {
        try JSONDecoder().decode(ManifestArch.self, from: JSONSerialization.data(withJSONObject: arch))
    }

    @Test func theFlashNextManifestReadsAsItsPreset() throws {
        #expect(try ArchConfig.qwen4Exp(manifest: Self.manifest(Self.flashNext)) == .qwen38FlashNext)
    }

    @Test func aQwen4AtQwen36WidthReadsItsOwnGeometry() throws {
        let c = try ArchConfig.qwen4Exp(manifest: Self.manifest(Self.leaked35B))
        #expect(c.family == .qwen38flash)
        #expect(c.hiddenSize == 2048 && c.numLayers == 40 && c.numHeads == 16 && c.numKVHeads == 2)
        #expect(c.numExperts == 256 && c.topKExperts == 8 && c.moeIntermediateSize == 512)
        #expect(c.linearAttention.numVHeads == 32 && c.linearAttention.outputGate == .sigmoid)
        #expect(c.hyperConnections.count == 4 && c.hyperConnections.lowRank == 256)
        #expect(c.sparseIndexer.budget == 2048 && c.sparseIndexer.compressRatio == 4)
        #expect(c.ple.embedDim == 2048 && c.ple.layerIndices == [1] && c.ple.headsPerNgram == 8)
        #expect(c.fullAttentionLayerMask.filter { $0 == 1 }.count == 10)
        #expect(c != .qwen38FlashNext && c != .qwen38_65B_A6B)
    }

    @Test func aManifestMissingAFieldIsRefusedByName() throws {
        var arch = Self.leaked35B
        arch.removeValue(forKey: "indexerBudget")
        #expect {
            _ = try ArchConfig.qwen4Exp(manifest: Self.manifest(arch))
        } throws: { error in
            "\(error)".contains("indexerBudget")
        }
    }

    /// A `qwen4_exp` checkpoint config: Flash-Next's (every value read from
    /// the pinned checkpoint) with `overrides` applied to the text config.
    static func checkpointConfig(_ overrides: [String: Any] = [:], layers: Int = 48) -> [String: Any] {
        var text: [String: Any] = [
            "hidden_size": 2560, "num_hidden_layers": layers, "num_attention_heads": 24,
            "num_key_value_heads": 2, "head_dim": 256, "vocab_size": 248_320,
            "num_experts": 512, "num_experts_per_tok": 10, "moe_intermediate_size": 640,
            "shared_expert_intermediate_size": 640, "linear_num_key_heads": 16,
            "linear_num_value_heads": 48, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4, "hc_count": 4, "hc_lowrank": 320, "indexer_n_heads": 4,
            "indexer_kv_heads": 1, "indexer_head_dim": 128, "indexer_budget": 2048,
            "indexer_compress_ratio": 4, "ple_layer_ids": [2], "ple_embed_dim": 2560,
            "ple_conv_kernel_size": 4, "ngram_size": 3, "ngram_vocab_size_base": 20_000_000,
            "heads_per_ngram": 8, "make_ngram_vocab_size_divisible_by": 128, "hidden_act": "silu",
            "output_gate_type": "sigmoid", "tie_word_embeddings": false, "norm_topk_prob": true,
            "layer_types": (0..<layers).map { ($0 + 1) % 4 == 0 ? "full_attention" : "linear_attention" },
            "rope_parameters": ["rope_theta": 10_000_000.0, "partial_rotary_factor": 0.25],
        ]
        for (k, v) in overrides { text[k] = v }
        return ["model_type": "qwen4_exp", "text_config": text,
                "quantization": ["group_size": 64, "bits": 4, "mode": "affine"]]
    }

    /// Repacker config reader -> manifest `arch` -> runtime reader.
    static func throughTheRepacker(_ root: [String: Any]) throws -> ArchConfig {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("qwen4exp-\(UUID().uuidString).json")
        try JSONSerialization.data(withJSONObject: root).write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }
        let info = try ArchInfo.load(configPath: url.path)
        let arch = try JSONSerialization.data(withJSONObject: GTurboJSON.archObject(arch: info))
        return try ArchConfig.qwen4Exp(manifest: JSONDecoder().decode(ManifestArch.self, from: arch))
    }

    @Test func theRepackerAndRuntimeAgreeOnFlashNext() throws {
        #expect(try Self.throughTheRepacker(Self.checkpointConfig()) == .qwen38FlashNext)
    }

    /// The leaked Qwen4-35B-A3B's stated values through the whole chain: the
    /// repacker reads them and the runtime gets the same geometry back.
    @Test func theRepackerAndRuntimeAgreeOnAQwen36WidthModel() throws {
        let c = try Self.throughTheRepacker(Self.checkpointConfig([
            "hidden_size": 2048, "num_attention_heads": 16, "num_experts": 256, "num_experts_per_tok": 8,
            "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
            "linear_num_value_heads": 32, "hc_lowrank": 256, "ple_embed_dim": 2048,
            "ngram_vocab_size_base": 9_000_000,
        ], layers: 40))
        #expect(c.hiddenSize == 2048 && c.numLayers == 40 && c.numHeads == 16)
        #expect(c.numExperts == 256 && c.topKExperts == 8 && c.moeIntermediateSize == 512)
        #expect(c.intermediateSize == 512 && c.linearAttention.numVHeads == 32)
        #expect(c.hyperConnections.lowRank == 256 && c.ple.embedDim == 2048 && c.ple.layerIndices == [1])
        #expect(c.fullAttentionLayerMask.filter { $0 == 1 }.count == 10)
        #expect(c.attentionScale == 0.0625 && c.ropeTheta == 10_000_000 && c.partialRotaryFactor == 0.25)
    }

    @Test func aGeometryNoKernelRunsIsRefused() throws {
        for (key, value) in [("numExperts", 1024), ("topKExperts", 32), ("hiddenSize", 2050),
                             ("hcCount", 16), ("indexerBudget", 2050)] as [(String, Int)] {
            var arch = Self.leaked35B
            arch[key] = value
            #expect(throws: ArchResolutionError.self, "\(key)") {
                _ = try ArchConfig.qwen4Exp(manifest: Self.manifest(arch))
            }
        }
    }
}
