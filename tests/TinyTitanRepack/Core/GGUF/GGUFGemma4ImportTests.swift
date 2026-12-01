import Foundation
import Testing
import TinyTitanFormat

@testable import TinyTitanRepackCore

/// A toy Gemma 4 GGUF (two layers: one sliding, one full with K = V) run
/// through the real converter. The tensor names and conventions are the ones
/// read from Unsloth's Gemma 4 26B-A4B files and checked against Google's
/// checkpoint; the sizes are shrunk so the file is a few hundred kilobytes.
@Suite struct GGUFGemma4ImportTests {
    static let hidden = 64, dense = 64, ffn = 32, experts = 4, vocab = 16, headDim = 16

    /// A GGUF v3 file with real data, built from the specification.
    struct Writer {
        var metadata: [(String, UInt32, [UInt8])] = []
        var tensors: [(name: String, dims: [UInt64], type: UInt32, data: [UInt8])] = []

        static func le<T: FixedWidthInteger>(_ v: T) -> [UInt8] { withUnsafeBytes(of: v.littleEndian) { Array($0) } }
        static func str(_ s: String) -> [UInt8] { le(UInt64(s.utf8.count)) + Array(s.utf8) }
        mutating func u32(_ k: String, _ v: UInt32) { metadata.append((k, 4, Self.le(v))) }
        mutating func string(_ k: String, _ v: String) { metadata.append((k, 8, Self.str(v))) }
        mutating func u32s(_ k: String, _ v: [UInt32]) {
            metadata.append((k, 9, Self.le(UInt32(4)) + Self.le(UInt64(v.count)) + v.flatMap { Self.le($0) }))
        }

        func write(to url: URL) throws {
            var out = Data("GGUF".utf8)
            out += Self.le(UInt32(3)) + Self.le(UInt64(tensors.count)) + Self.le(UInt64(metadata.count))
            for (k, t, b) in metadata { out += Self.str(k) + Self.le(t) + b }
            var offset: UInt64 = 0
            for t in tensors {
                out += Self.str(t.name) + Self.le(UInt32(t.dims.count))
                for d in t.dims { out += Self.le(d) }
                out += Self.le(t.type) + Self.le(offset)
                offset += UInt64((t.data.count + 31) / 32 * 32)
            }
            out += Data(count: (32 - out.count % 32) % 32)
            for t in tensors { out += t.data + [UInt8](repeating: 0, count: (32 - t.data.count % 32) % 32) }
            try out.write(to: url)
        }
    }

    /// `values` as F32.
    static func f32(_ values: [Float]) -> [UInt8] { values.flatMap { Writer.le($0.bitPattern) } }

    /// `count` Q8_0 blocks (a 0.25 scale, then 32 int8s), each byte tagged by
    /// `seed` and its index so a slice of the wrong rows cannot match.
    static func q8(blocks count: Int, seed: Int) -> [UInt8] {
        var out: [UInt8] = []
        for b in 0..<count {
            out += Writer.le(Float16(0.25).bitPattern)
            out += (0..<32).map { UInt8(truncatingIfNeeded: seed &* 31 &+ b &* 7 &+ $0) & 0x7F }
        }
        return out
    }

    static func model(kvHeads: [UInt32] = [2, 1]) -> Writer {
        var w = Writer()
        w.string("general.architecture", "gemma4")
        for (k, v) in [("embedding_length", hidden), ("block_count", 2), ("expert_count", experts),
                       ("expert_used_count", 2), ("expert_feed_forward_length", ffn),
                       ("feed_forward_length", dense), ("attention.head_count", 4),
                       ("attention.key_length", headDim), ("attention.key_length_swa", headDim),
                       ("attention.sliding_window", 8)] {
            w.u32("gemma4." + k, UInt32(v))
        }
        w.u32s("gemma4.attention.head_count_kv", kvHeads)
        let tF32 = GGUFType.f32.rawValue, tQ8 = GGUFType.q8_0.rawValue
        func vector(_ n: Int, _ base: Float) -> [UInt8] { Self.f32((0..<n).map { base + Float($0) / 64 }) }
        w.tensors.append(("token_embd.weight", [UInt64(hidden), UInt64(vocab)], tQ8, Self.q8(blocks: vocab * 2, seed: 1)))
        w.tensors.append(("output_norm.weight", [UInt64(hidden)], tF32, vector(hidden, 1)))
        w.tensors.append(("rope_freqs.weight", [8], tF32, vector(8, 1)))
        for layer in 0..<2 {
            let p = "blk.\(layer)."
            for (i, norm) in ["attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm",
                              "post_ffw_norm_1", "pre_ffw_norm_2", "post_ffw_norm_2"].enumerated() {
                w.tensors.append((p + norm + ".weight", [UInt64(hidden)], tF32, vector(hidden, Float(i))))
            }
            w.tensors.append((p + "attn_q_norm.weight", [UInt64(headDim)], tF32, vector(headDim, 2)))
            w.tensors.append((p + "attn_k_norm.weight", [UInt64(headDim)], tF32, vector(headDim, 3)))
            let projections = layer == 0 ? ["attn_q", "attn_k", "attn_v", "attn_output"] : ["attn_q", "attn_k", "attn_output"]
            for (i, name) in (projections + ["ffn_gate", "ffn_up", "ffn_down"]).enumerated() {
                w.tensors.append((p + name + ".weight", [64, 64], tQ8, Self.q8(blocks: 128, seed: 10 + i)))
            }
            w.tensors.append((p + "layer_output_scale.weight", [1], tF32, Self.f32([0.5 + Float(layer)])))
            w.tensors.append((p + "ffn_gate_inp.weight", [UInt64(hidden), UInt64(experts)], tF32,
                              vector(hidden * experts, 0)))
            w.tensors.append((p + "ffn_gate_inp.scale", [UInt64(hidden)], tF32, vector(hidden, 30)))
            w.tensors.append((p + "ffn_down_exps.scale", [UInt64(experts)], tF32, Self.f32([0.75, 1, 1.25, 1.5])))
            // Each expert: `ffn` gate rows then `ffn` up rows of `hidden` values.
            w.tensors.append((p + "ffn_gate_up_exps.weight", [UInt64(hidden), UInt64(2 * ffn), UInt64(experts)], tQ8,
                              Self.q8(blocks: experts * 2 * ffn * (hidden / 32), seed: 40 + layer)))
            w.tensors.append((p + "ffn_down_exps.weight", [UInt64(ffn), UInt64(hidden), UInt64(experts)], tQ8,
                              Self.q8(blocks: experts * hidden * (ffn / 32), seed: 50 + layer)))
        }
        return w
    }

    static var config: [String: Any] { [
        "model_type": "gemma4",
        "text_config": [
            "hidden_size": hidden, "num_hidden_layers": 2, "num_experts": experts, "top_k_experts": 2,
            "moe_intermediate_size": ffn, "intermediate_size": dense, "num_attention_heads": 4,
            "global_head_dim": headDim, "head_dim": headDim, "sliding_window": 8, "vocab_size": vocab,
            "num_key_value_heads": 2, "num_global_key_value_heads": 1,
            "layer_types": ["sliding_attention", "full_attention"],
        ] as [String: Any],
    ] }

    /// Converts `writer`'s file and returns the staged directory.
    static func convert(_ writer: Writer, in directory: URL) throws -> (URL, GGUFSnapshotConverter.Result) {
        let gguf = directory.appendingPathComponent("toy.gguf")
        try writer.write(to: gguf)
        let configDir = directory.appendingPathComponent("config")
        try FileManager.default.createDirectory(at: configDir, withIntermediateDirectories: true)
        try JSONSerialization.data(withJSONObject: config).write(to: configDir.appendingPathComponent("config.json"))
        let staging = directory.appendingPathComponent("staging")
        let result = try GGUFSnapshotConverter.convert(gguf: gguf.path, configDir: configDir.path,
                                                       stagingDir: staging.path, log: { _ in })
        return (staging, result)
    }

    /// Every staged tensor's bytes, by name.
    static func stagedTensors(_ staging: URL) throws -> [String: (dtype: String, shape: [Int], data: Data)] {
        var out: [String: (String, [Int], Data)] = [:]
        for file in try FileManager.default.contentsOfDirectory(atPath: staging.path) where file.hasSuffix(".safetensors") {
            let data = try Data(contentsOf: staging.appendingPathComponent(file))
            let length = Int(data.prefix(8).withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) })
            let header = try JSONSerialization.jsonObject(with: data.subdata(in: 8..<(8 + length))) as! [String: Any]
            for (name, value) in header where name != "__metadata__" {
                let entry = value as! [String: Any]
                let range = entry["data_offsets"] as! [Int]
                out[name] = (entry["dtype"] as! String, entry["shape"] as! [Int],
                             data.subdata(in: (8 + length + range[0])..<(8 + length + range[1])))
            }
        }
        return out
    }

    static func temporaryDirectory() throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("gemma4-gguf-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    @Test func installsUnderTheRuntimeNamesWithTheGateUpSplitAndTheRouterScales() throws {
        let directory = try Self.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let writer = Self.model()
        let (staging, result) = try Self.convert(writer, in: directory)
        let staged = try Self.stagedTensors(staging)
        let p = "language_model.model."
        #expect(result.skippedTensors == ["rope_freqs.weight"])

        // Matrices requantized to 8-bit affine; norms, scales and the scalar bf16.
        for name in ["embed_tokens", "layers.0.self_attn.v_proj", "layers.1.self_attn.q_proj",
                     "layers.0.mlp.down_proj", "layers.1.router.proj"] {
            #expect(staged[p + name + ".weight"]?.dtype == "U32", "\(name)")
            #expect(staged[p + name + ".scales"]?.dtype == "BF16", "\(name)")
        }
        #expect(staged[p + "layers.1.self_attn.v_proj.weight"] == nil, "a full layer has no V (K = V)")
        #expect(staged[p + "lm_head.weight"] == nil && staged["language_model.lm_head.weight"] == nil)
        for name in ["norm.weight", "layers.0.input_layernorm.weight", "layers.1.pre_feedforward_layernorm_2.weight",
                     "layers.0.post_feedforward_layernorm_1.weight", "layers.1.router.scale",
                     "layers.0.self_attn.k_norm.weight"] {
            #expect(staged[p + name]?.dtype == "BF16", "\(name)")
        }
        #expect(staged[p + "layers.1.layer_scalar"]?.shape == [1])
        #expect(staged[p + "layers.1.layer_scalar"]?.data == Data([0xC0, 0x3F]))  // bf16 1.5

        // `ffn_down_exps.scale` is the router's per-expert scale, stored as bf16
        // under the router -- not a matrix scale beside the experts.
        let perExpert = try #require(staged[p + "layers.0.router.per_expert_scale"])
        #expect(perExpert.dtype == "BF16" && perExpert.shape == [Self.experts])
        #expect(perExpert.data == Data([0x40, 0x3F, 0x80, 0x3F, 0xA0, 0x3F, 0xC0, 0x3F]))  // 0.75 1 1.25 1.5
        #expect(!staged.keys.contains { $0.contains("switch_mlp") && $0.hasSuffix(".scales") })

        // Gate and up are rows 0..<F and F..<2F of each expert, byte for byte.
        let rowBytes = Self.hidden / 32 * 34
        for layer in 0..<2 {
            let fused = Data(writer.tensors.first { $0.name == "blk.\(layer).ffn_gate_up_exps.weight" }!.data)
            var gate = Data(), up = Data()
            for e in 0..<Self.experts {
                let start = e * 2 * Self.ffn * rowBytes
                gate += fused.subdata(in: start..<(start + Self.ffn * rowBytes))
                up += fused.subdata(in: (start + Self.ffn * rowBytes)..<(start + 2 * Self.ffn * rowBytes))
            }
            let base = p + "layers.\(layer).mlp.switch_mlp."
            #expect(staged[base + "gate_proj.weight"]?.data == gate)
            #expect(staged[base + "up_proj.weight"]?.data == up)
            #expect(staged[base + "down_proj.weight"]?.data
                    == Data(writer.tensors.first { $0.name == "blk.\(layer).ffn_down_exps.weight" }!.data))
        }

        // The quantization table declares each expert matrix in its GGUF format.
        let config = try JSONSerialization.jsonObject(
            with: Data(contentsOf: staging.appendingPathComponent("config.json"))) as! [String: Any]
        let table = config["quantization"] as! [String: Any]
        let gate = table[p + "layers.0.mlp.switch_mlp.gate_proj"] as? [String: Any]
        #expect(gate?["mode"] as? String == "gguf_q8_0")
        #expect((table[p + "layers.1.router.proj"] as? [String: Any])?["bits"] as? Int == 8)
    }

    /// The staged snapshot through the planner: every resident tensor and
    /// companion starts on a 4-byte boundary. Gemma's `layer_scalar` is one
    /// bf16 (2 bytes); packed back to back it left the next layer's
    /// projections 2 bytes off, and the 8-bit GEMV traps on that offset.
    @Test func plansEveryResidentTensorOnAFourByteBoundary() throws {
        let directory = try Self.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let (staging, _) = try Self.convert(Self.model(), in: directory)
        let metadata = try IndexLoader.load(snapshotDir: staging.path)
        let headers = try metadata.shardFilenames.map { shard -> Safetensors.Header in
            let path = staging.appendingPathComponent(shard).path
            let data = try Data(contentsOf: URL(fileURLWithPath: path))
            let length = Int(data.prefix(8).withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) })
            return try Safetensors.parseHeaderBytes(path: path, fileSize: UInt64(data.count),
                                                    headerBytes: data.subdata(in: 8..<(8 + length)))
        }
        let arch = ArchInfo(
            hiddenSize: Self.hidden, intermediateSize: Self.dense, moeIntermediateSize: Self.ffn,
            numHeads: 4, numKVHeads: 2, numFullKVHeads: 1, headDim: Self.headDim, fullHeadDim: Self.headDim,
            vocabSize: Self.vocab, slidingWindow: 8, finalLogitSoftcap: 30, ropeTheta: 10_000,
            fullRopeTheta: 1_000_000, partialRotaryFactor: 0.25, numLayers: 2, numExperts: Self.experts,
            topKExperts: 2, tieWordEmbeddings: true, attentionKEqV: true, fullAttentionLayerMask: [0, 1],
            hiddenActivation: "gelu_pytorch_tanh", family: .gemma4, attnOutputGate: false,
            attentionScale: 1, embeddingScaledBySqrtHidden: true, routerScaled: true,
            ffnSandwichNorms: true, sharedExpertGated: false, ropeNeoxSubdim: false,
            linearNumKHeads: 0, linearNumVHeads: 0, linearKeyHeadDim: 0, linearValueHeadDim: 0,
            linearConvKernelSize: 0)
        let plan = try RepackPlanner.plan(meta: metadata, arch: arch, shardHeaders: headers,
                                          outputDir: directory.appendingPathComponent("out").path)
        let scalar = try #require(plan.resident.entries.first { $0.name.hasSuffix("layers.0.layer_scalar") })
        #expect(scalar.sizeBytes == 2)
        for entry in plan.resident.entries {
            #expect(entry.fileOffset % 4 == 0, "\(entry.name) at \(entry.fileOffset)")
            #expect(entry.scaleOffset % 4 == 0 && entry.biasOffset % 4 == 0, "\(entry.name)")
        }
        // Both layers' experts are planned from their GGUF blocks.
        for layer in plan.layers {
            #expect(Set(layer.subTensors.map(\.role)) == ["gate", "up", "down"])
            #expect(layer.subTensors.allSatisfy { $0.component == "weights" })
        }
        #expect(plan.expertSchemes.values.allSatisfy { $0 == "gguf_q8_0" } && plan.expertSchemes.count == 6)
    }

    /// The per-layer KV head counts must follow the config's layer types:
    /// a GGUF of another Gemma 4 is refused before anything is written.
    @Test func refusesAGGUFWhoseKVHeadsDisagreeWithTheConfig() throws {
        let directory = try Self.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        #expect(throws: GGUFImportError.self) {
            _ = try Self.convert(Self.model(kvHeads: [2, 2]), in: directory)
        }
        #expect(!FileManager.default.fileExists(atPath: directory.appendingPathComponent("staging").path))
    }
}

/// `ArchInfo` for `model_type: gemma4`, from google/gemma-4-26B-A4B-it's
/// config.json (every value below is the checkpoint's).
@Suite("Gemma 4 ArchInfo")
struct Gemma4ArchInfoTests {
    static func config(_ overrides: [String: Any] = [:]) -> [String: Any] {
        var text: [String: Any] = [
            "attention_k_eq_v": true, "enable_moe_block": true, "final_logit_softcapping": 30.0,
            "global_head_dim": 512, "head_dim": 256, "hidden_activation": "gelu_pytorch_tanh",
            "hidden_size": 2816, "hidden_size_per_layer_input": 0, "intermediate_size": 2112,
            "layer_types": (0..<30).map { $0 % 6 == 5 ? "full_attention" : "sliding_attention" },
            "max_position_embeddings": 262144, "moe_intermediate_size": 704,
            "num_attention_heads": 16, "num_experts": 128, "num_global_key_value_heads": 2,
            "num_hidden_layers": 30, "num_key_value_heads": 8, "num_kv_shared_layers": 0,
            "rope_parameters": [
                "full_attention": ["partial_rotary_factor": 0.25, "rope_theta": 1_000_000.0,
                                   "rope_type": "proportional"],
                "sliding_attention": ["rope_theta": 10_000.0, "rope_type": "default"],
            ] as [String: Any],
            "sliding_window": 1024, "tie_word_embeddings": true, "top_k_experts": 8,
            "use_double_wide_mlp": false, "vocab_size": 262144,
        ]
        for (k, v) in overrides { text[k] = v }
        return ["model_type": "gemma4", "text_config": text, "tie_word_embeddings": true]
    }

    static func load(_ root: [String: Any]) throws -> ArchInfo {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("gemma4-\(UUID().uuidString).json")
        try JSONSerialization.data(withJSONObject: root).write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }
        return try ArchInfo.load(configPath: url.path)
    }

    @Test func readsTheCheckpointGeometry() throws {
        let a = try Self.load(Self.config())
        #expect(a.family == .gemma4 && a.family.rawValue == "gemma4")
        #expect(a.hiddenSize == 2816 && a.numLayers == 30 && a.vocabSize == 262144)
        #expect(a.numHeads == 16 && a.numKVHeads == 8 && a.numFullKVHeads == 2)
        #expect(a.headDim == 256 && a.fullHeadDim == 512 && a.slidingWindow == 1024)
        #expect(a.intermediateSize == 2112 && a.moeIntermediateSize == 704)
        #expect(a.numExperts == 128 && a.topKExperts == 8)
        #expect(a.attentionKEqV && a.tieWordEmbeddings && a.ffnSandwichNorms && a.routerScaled)
        #expect(a.embeddingScaledBySqrtHidden && a.attentionScale == 1.0 && a.finalLogitSoftcap == 30)
        #expect(a.ropeTheta == 10_000 && a.fullRopeTheta == 1_000_000 && a.partialRotaryFactor == 0.25)
        #expect(a.fullAttentionLayerMask == (0..<30).map { $0 % 6 == 5 ? 1 : 0 })
        #expect(a.hiddenActivation == "gelu_pytorch_tanh")
    }

    /// Another Gemma 4 (here the dense 31B's width, or per-layer inputs) is
    /// refused by name rather than installed against the 26B-A4B kernels.
    @Test func refusesAnotherGemma4Geometry() throws {
        for overrides: [String: Any] in [["hidden_size": 5376], ["enable_moe_block": false],
                                          ["hidden_size_per_layer_input": 256], ["attention_k_eq_v": false]] {
            #expect(throws: RepackError.self) { _ = try Self.load(Self.config(overrides)) }
        }
    }
}
