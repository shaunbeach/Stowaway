import Foundation
import Testing
@testable import TinyTitanRepackCore

/// `ArchInfo` for `model_type: maxwell_moe`, from maxwell-model/Maxwell-V1-Flash's
/// config.json (every value below is the checkpoint's).
@Suite("Maxwell MoE ArchInfo")
struct MaxwellArchInfoTests {
    private static func configJSON(overrides: [String: Any] = [:]) throws -> Data {
        var root: [String: Any] = [
            "model_type": "maxwell_moe",
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 1024,
            "num_hidden_layers": 45,
            "num_attention_heads": 32,
            "num_key_value_heads": 4,
            "attention_head_size": 128,
            "vocab_size": 200704,
            "num_experts": 256,
            "num_experts_per_tok": 12,
            "mlp_only_layers": [0, 1, 2],
            "enable_hyper_connections": true,
            "num_residual_streams": 4,
            "mhc_sinkhorn_iterations": 20,
            "mhc_init_gating_factor": 0.01,
            "router_score_function": "sigmoid",
            "rope_theta": 20000000.0,
            "tie_word_embeddings": false,
            "quantization": ["group_size": 64, "bits": 4, "mode": "affine"],
        ]
        for (k, v) in overrides { root[k] = v }
        return try JSONSerialization.data(withJSONObject: root)
    }

    private static func load(_ data: Data) throws -> ArchInfo {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("maxwell-\(UUID().uuidString).json")
        try data.write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }
        return try ArchInfo.load(configPath: url.path)
    }

    @Test func readsTheCheckpointGeometry() throws {
        let a = try Self.load(Self.configJSON())
        #expect(a.family == .maxwell)
        #expect(a.hiddenSize == 2048 && a.numLayers == 45 && a.vocabSize == 200704)
        #expect(a.numHeads == 32 && a.numKVHeads == 4 && a.headDim == 128)
        #expect(a.numExperts == 256 && a.topKExperts == 12)
        #expect(a.intermediateSize == 1024 && a.moeIntermediateSize == 512 && a.denseIntermediateSize == 6144)
        #expect(!a.tieWordEmbeddings && !a.attnOutputGate && !a.sharedExpertGated)
        #expect(a.partialRotaryFactor == 1.0 && a.ropeTheta == 20000000.0)
        #expect(a.hcCount == 4)
        #expect(a.fullAttentionLayerMask.count == 45)
        #expect(a.fullAttentionLayerMask.allSatisfy { $0 == 1 })
    }
}
