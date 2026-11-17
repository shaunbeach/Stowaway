import Foundation
import Testing
@testable import TinyTitanRepackCore

/// `ArchInfo` for `model_type: lfm2_moe`, from LiquidAI/LFM2.5-24B-A2B's
/// config.json (every value below is the checkpoint's).
@Suite("LFM2 MoE ArchInfo")
struct LFM2ArchInfoTests {
    private static func configJSON(overrides: [String: Any] = [:]) throws -> Data {
        let layerTypes = (0..<40).map { ($0 - 2) % 4 == 0 && $0 >= 2 ? "full_attention" : "conv" }
        var root: [String: Any] = [
            "model_type": "lfm2_moe", "hidden_size": 2048, "intermediate_size": 11_776,
            "moe_intermediate_size": 1536, "num_hidden_layers": 40,
            "num_attention_heads": 32, "num_key_value_heads": 8, "vocab_size": 128_000,
            "num_experts": 64, "num_experts_per_tok": 4, "num_dense_layers": 2,
            "conv_L_cache": 3, "conv_bias": false, "use_expert_bias": true,
            "norm_topk_prob": true, "routed_scaling_factor": 1.0, "norm_eps": 1e-5,
            "tie_word_embeddings": true, "layer_types": layerTypes,
            "rope_parameters": ["rope_theta": 10_000_000.0, "rope_type": "default"],
            "quantization": ["group_size": 64, "bits": 4, "mode": "affine"],
        ]
        for (k, v) in overrides { root[k] = v }
        return try JSONSerialization.data(withJSONObject: root)
    }

    private static func load(_ data: Data) throws -> ArchInfo {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("lfm2-\(UUID().uuidString).json")
        try data.write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }
        return try ArchInfo.load(configPath: url.path)
    }

    @Test func readsTheCheckpointGeometry() throws {
        let a = try Self.load(Self.configJSON())
        #expect(a.family == .lfm2moe)
        #expect(a.hiddenSize == 2048 && a.numLayers == 40 && a.vocabSize == 128_000)
        #expect(a.numHeads == 32 && a.numKVHeads == 8 && a.headDim == 64)
        #expect(a.numExperts == 64 && a.topKExperts == 4)
        #expect(a.intermediateSize == 11_776 && a.moeIntermediateSize == 1536)
        #expect(a.tieWordEmbeddings && !a.attnOutputGate && !a.sharedExpertGated)
        #expect(a.partialRotaryFactor == 1.0 && a.ropeTheta == 10_000_000.0)
        #expect(a.linearConvKernelSize == 3)
        // Attention on layers 2, 6, ..., 38; short convolutions elsewhere.
        #expect(a.fullAttentionLayerMask.enumerated().allSatisfy { i, v in
            v == ((i >= 2 && (i - 2) % 4 == 0) ? 1 : 3)
        })
    }

    @Test func readsThe8BCheckpointGeometry() throws {
        let layerTypes: [String] = [
            "conv", "conv", "full_attention", "conv", "conv", "conv", "full_attention",
            "conv", "conv", "conv", "full_attention", "conv", "conv", "conv", "full_attention",
            "conv", "conv", "conv", "full_attention", "conv", "conv", "full_attention",
            "conv", "conv"
        ]
        let root: [String: Any] = [
            "model_type": "lfm2_moe", "hidden_size": 2048, "intermediate_size": 7168,
            "moe_intermediate_size": 1792, "num_hidden_layers": 24,
            "num_attention_heads": 32, "num_key_value_heads": 8, "vocab_size": 128_000,
            "num_experts": 32, "num_experts_per_tok": 4, "num_dense_layers": 2,
            "conv_L_cache": 3, "conv_bias": false, "use_expert_bias": true,
            "norm_topk_prob": true, "routed_scaling_factor": 1.0, "norm_eps": 1e-5,
            "tie_word_embeddings": true, "layer_types": layerTypes,
            "rope_parameters": ["rope_theta": 5_000_000.0, "rope_type": "default"],
            "quantization": ["group_size": 64, "bits": 4, "mode": "affine"],
        ]
        let data = try JSONSerialization.data(withJSONObject: root)
        let a = try Self.load(data)
        #expect(a.family == .lfm2moe)
        #expect(a.hiddenSize == 2048 && a.numLayers == 24 && a.vocabSize == 128_000)
        #expect(a.numHeads == 32 && a.numKVHeads == 8 && a.headDim == 64)
        #expect(a.numExperts == 32 && a.topKExperts == 4)
        #expect(a.intermediateSize == 7168 && a.moeIntermediateSize == 1792)
        #expect(a.partialRotaryFactor == 1.0 && a.ropeTheta == 5_000_000.0)
        let expectedMask: [UInt8] = [
            3, 3, 1, 3, 3, 3, 1, 3, 3, 3, 1, 3, 3, 3, 1, 3, 3, 3, 1, 3, 3, 1, 3, 3
        ]
        #expect(a.fullAttentionLayerMask == expectedMask)
    }

    @Test func refusesAConventionTheRuntimeDoesNotImplement() throws {
        for override: [String: Any] in [["num_dense_layers": 3], ["conv_L_cache": 4],
                                         ["conv_bias": true], ["use_expert_bias": false],
                                         ["routed_scaling_factor": 2.5]] {
            #expect(throws: RepackError.self) { try Self.load(try Self.configJSON(overrides: override)) }
        }
    }
}
