import Foundation
import Testing
@testable import TinyTitanRepackCore

/// `config.json` quantization overrides in mode "nvfp4": routed experts kept
/// in their checkpoint's NVFP4 (tools/prepare_inkling2.py --experts nvfp4).
@Suite struct IndexLoaderNVFP4Tests {
    private func snapshot(_ quantization: [String: Any]) throws -> String {
        let dir = (NSTemporaryDirectory() as NSString)
            .appendingPathComponent("nvfp4-index-\(UUID().uuidString)")
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        let index: [String: Any] = ["weight_map": ["model.embed_tokens.weight": "model.safetensors"]]
        try JSONSerialization.data(withJSONObject: index)
            .write(to: URL(fileURLWithPath: (dir as NSString).appendingPathComponent("model.safetensors.index.json")))
        try JSONSerialization.data(withJSONObject: ["quantization": quantization])
            .write(to: URL(fileURLWithPath: (dir as NSString).appendingPathComponent("config.json")))
        return dir
    }

    @Test func nvfp4ExpertOverridesAreCarried() throws {
        let stem = "model.layers.3.mlp.switch_mlp.gate_proj"
        let dir = try snapshot(["bits": 4, "group_size": 64, "mode": "affine",
                                stem: ["bits": 4, "group_size": 16, "mode": "nvfp4"],
                                "model.layers.3.self_attn.wq_du": ["bits": 8, "group_size": 64]])
        defer { try? FileManager.default.removeItem(atPath: dir) }
        let meta = try IndexLoader.load(snapshotDir: dir)
        #expect(IndexLoader.quantSpec(forTensor: stem + ".weight", meta: meta) == QuantSpec(bits: 4, mode: "nvfp4"))
        #expect(IndexLoader.quantSpec(forTensor: "model.layers.3.self_attn.wq_du", meta: meta) == QuantSpec(bits: 8))
        #expect(IndexLoader.quantSpec(forTensor: "model.layers.4.mlp.switch_mlp.gate_proj", meta: meta)
                == QuantSpec(bits: 4))
    }

    @Test func otherNonAffineOverridesAreRefused() throws {
        for entry: [String: Any] in [["bits": 4, "group_size": 64, "mode": "nvfp4"],
                                     ["bits": 8, "group_size": 16, "mode": "nvfp4"],
                                     ["bits": 4, "group_size": 32, "mode": "mxfp4"]] {
            let dir = try snapshot(["bits": 4, "group_size": 64, "mode": "affine",
                                    "model.layers.0.mlp.switch_mlp.up_proj": entry])
            defer { try? FileManager.default.removeItem(atPath: dir) }
            #expect(throws: (any Error).self) { _ = try IndexLoader.load(snapshotDir: dir) }
        }
    }
}
