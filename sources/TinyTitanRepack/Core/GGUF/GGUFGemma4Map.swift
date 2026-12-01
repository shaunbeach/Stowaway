import Foundation
import TinyTitanFormat

/// Tensor names and conventions for llama.cpp's `gemma4` GGUFs (Unsloth's
/// Gemma 4 26B-A4B files), each checked against `google/gemma-4-26B-A4B-it`
/// by range-reading both (2026-11-30, a sliding layer and a full one): every
/// norm, the router and its two scales and the layer scalar are bit-identical
/// (llama.cpp folds no +1 into Gemma 4's norms and no constant into the
/// router scale); the Q8_0 matrices match at Q8_0 noise with no row
/// reordering (no rope permutation). Differences from the install's names:
/// - `ffn_gate_up_exps` holds each expert's gate rows then its up rows, in
///   Google's `experts.gate_up_proj` order;
/// - `ffn_down_exps.scale` is `router.per_expert_scale`. llama.cpp applies it
///   to the down projection's output; Stowaway applies it to the routing
///   weight, which is the same product, so it installs as the router tensor
///   rather than as a matrix scale the expert kernels would apply again;
/// - full-attention layers carry no `attn_v` (K = V), and the head is tied to
///   the embedding (no `output.weight`), as in the Hugging Face checkpoint;
/// - `rope_freqs` is llama.cpp's form of the proportional partial rope the
///   runtime computes itself, so it is left out.
enum GGUFGemma4Map {
    static let prefix = "language_model.model."

    static func plan(model: GGUFModel, numLayers: Int) throws -> (tensors: [GGUFImportTensor], skipped: [String]) {
        var tensors: [GGUFImportTensor] = []
        var skipped: [String] = []
        var layers = Set<Int>()
        for name in model.tensors.keys.sorted() {
            let tensor = model.tensors[name]!.tensor
            if name.hasPrefix("blk.") {
                let parts = name.split(separator: ".", maxSplits: 2)
                guard parts.count == 3, let layer = Int(parts[1]), layer < numLayers else {
                    throw GGUFImportError.unknownTensor(name)
                }
                layers.insert(layer)
                if let mapped = try layerTensor(String(parts[2]), layer: layer, tensor: tensor) {
                    tensors.append(mapped)
                }
            } else if name == "rope_freqs.weight" {
                skipped.append(name)
            } else {
                tensors.append(try globalTensor(tensor))
            }
        }
        guard layers == Set(0..<numLayers) else {
            throw GGUFImportError.mismatch("the GGUF has blocks \(layers.sorted()), config has \(numLayers) layers")
        }
        for layer in layers.sorted() {
            tensors += try experts(layer: layer, model: model)
        }
        return (tensors, skipped)
    }

    private static func dims(_ tensor: GGUFTensor) -> (rows: Int, columns: Int) {
        let columns = Int(tensor.dimensions[0])
        let rows = tensor.dimensions.dropFirst().reduce(1) { $0 * Int($1) }
        return (rows, columns)
    }

    private static func globalTensor(_ tensor: GGUFTensor) throws -> GGUFImportTensor {
        let (rows, columns) = dims(tensor)
        func make(_ name: String, _ kind: GGUFImportTensor.Kind) -> GGUFImportTensor {
            GGUFImportTensor(name: prefix + name, source: tensor.name, kind: kind, transforms: [], layer: nil)
        }
        switch tensor.name {
        case "token_embd.weight": return make("embed_tokens.weight", .affine8(rows: rows, columns: columns))
        case "output_norm.weight": return make("norm.weight", .bf16(shape: [columns]))
        default: throw GGUFImportError.unknownTensor(tensor.name)
        }
    }

    /// Every per-layer tensor except the routed experts, by GGUF suffix.
    static let layerNames: [String: String] = [
        "attn_norm.weight": "input_layernorm.weight",
        "attn_q.weight": "self_attn.q_proj.weight",
        "attn_k.weight": "self_attn.k_proj.weight",
        "attn_v.weight": "self_attn.v_proj.weight",
        "attn_output.weight": "self_attn.o_proj.weight",
        "attn_q_norm.weight": "self_attn.q_norm.weight",
        "attn_k_norm.weight": "self_attn.k_norm.weight",
        "post_attention_norm.weight": "post_attention_layernorm.weight",
        "ffn_norm.weight": "pre_feedforward_layernorm.weight",
        "ffn_gate.weight": "mlp.gate_proj.weight",
        "ffn_up.weight": "mlp.up_proj.weight",
        "ffn_down.weight": "mlp.down_proj.weight",
        "post_ffw_norm.weight": "post_feedforward_layernorm.weight",
        "post_ffw_norm_1.weight": "post_feedforward_layernorm_1.weight",
        "pre_ffw_norm_2.weight": "pre_feedforward_layernorm_2.weight",
        "post_ffw_norm_2.weight": "post_feedforward_layernorm_2.weight",
        "layer_output_scale.weight": "layer_scalar",
        "ffn_gate_inp.weight": "router.proj.weight",
        "ffn_gate_inp.scale": "router.scale",
        "ffn_down_exps.scale": "router.per_expert_scale",
    ]

    private static func layerTensor(_ suffix: String, layer: Int,
                                    tensor: GGUFTensor) throws -> GGUFImportTensor? {
        if suffix == "ffn_gate_up_exps.weight" || suffix == "ffn_down_exps.weight" {
            return nil  // planned per layer (`experts`)
        }
        guard let target = layerNames[suffix] else { throw GGUFImportError.unknownTensor(tensor.name) }
        let (rows, columns) = dims(tensor)
        // Matrices are requantized to 8-bit affine; vectors and the scalar are
        // stored as bf16, which holds them exactly (they are Google's bf16).
        let kind: GGUFImportTensor.Kind = rows > 1
            ? .affine8(rows: rows, columns: columns)
            : .bf16(shape: [columns])
        return GGUFImportTensor(name: prefix + "layers.\(layer)." + target, source: tensor.name,
                                kind: kind, transforms: [], layer: layer)
    }

    /// A layer's routed experts, kept in their GGUF blocks: gate and up are
    /// rows `0..<F` and `F..<2F` of each expert's fused matrix.
    private static func experts(layer: Int, model: GGUFModel) throws -> [GGUFImportTensor] {
        let gateUpName = "blk.\(layer).ffn_gate_up_exps.weight"
        let downName = "blk.\(layer).ffn_down_exps.weight"
        guard let gateUp = model.tensor(named: gateUpName)?.tensor,
              let down = model.tensor(named: downName)?.tensor,
              gateUp.dimensions.count == 3, down.dimensions.count == 3 else {
            throw GGUFImportError.mismatch("layer \(layer) has no gate_up/down expert tensors")
        }
        guard model.tensor(named: "blk.\(layer).ffn_gate_up_exps.scale") == nil else {
            throw GGUFImportError.mismatch("layer \(layer): a gate/up matrix scale is not part of Gemma 4")
        }
        let hidden = Int(gateUp.dimensions[0]), fused = Int(gateUp.dimensions[1])
        let count = Int(gateUp.dimensions[2]), ffn = fused / 2
        guard fused % 2 == 0, Int(down.dimensions[0]) == ffn, Int(down.dimensions[1]) == hidden,
              Int(down.dimensions[2]) == count else {
            throw GGUFImportError.mismatch("layer \(layer) expert shapes \(gateUp.dimensions) / \(down.dimensions)")
        }
        func format(_ t: GGUFTensor) throws -> GGUFExpertBlockFormat {
            // NVFP4 needs its matrix scale in the expert kernels, and Gemma's
            // only `.scale` is the router's; no Gemma 4 GGUF ships NVFP4.
            guard let f = GGUFExpertBlockFormat(ggmlTypeName: t.type.name), f != .nvfp4 else {
                throw GGUFImportError.unsupportedExpertType(tensor: t.name, type: t.type.name)
            }
            return f
        }
        let fGU = try format(gateUp), fD = try format(down)
        for (f, columns, rows, name) in [(fGU, hidden, ffn, gateUpName), (fD, ffn, hidden, downName)] {
            guard let rowBytes = f.rowBytes(columns: columns), (rows * rowBytes) % 4 == 0 else {
                throw GGUFImportError.mismatch("\(name): \(columns)-value rows are not whole \(f.kernelSuffix) blocks")
            }
        }
        let base = prefix + "layers.\(layer).mlp.switch_mlp."
        func make(_ role: String, _ source: String, _ kind: GGUFImportTensor.Kind) -> GGUFImportTensor {
            GGUFImportTensor(name: base + "\(role)_proj.weight", source: source, kind: kind, transforms: [], layer: layer)
        }
        return [
            make("gate", gateUpName, .experts(format: fGU, rows: ffn, columns: hidden, experts: count,
                                              fusedRows: fused, rowOffset: 0)),
            make("up", gateUpName, .experts(format: fGU, rows: ffn, columns: hidden, experts: count,
                                            fusedRows: fused, rowOffset: ffn)),
            make("down", downName, .experts(format: fD, rows: hidden, columns: ffn, experts: count)),
        ]
    }

    /// The GGUF's own metadata against the original config, so a GGUF of
    /// another Gemma 4 (or another model) is refused before anything is written.
    static func crossCheck(model: GGUFModel, text: [String: Any], numLayers: Int) throws {
        let pairs: [(String, String)] = [
            ("embedding_length", "hidden_size"), ("block_count", "num_hidden_layers"),
            ("expert_count", "num_experts"), ("expert_used_count", "top_k_experts"),
            ("expert_feed_forward_length", "moe_intermediate_size"),
            ("feed_forward_length", "intermediate_size"),
            ("attention.head_count", "num_attention_heads"),
            ("attention.key_length", "global_head_dim"), ("attention.key_length_swa", "head_dim"),
            ("attention.sliding_window", "sliding_window"),
        ]
        for (key, configKey) in pairs {
            guard let value = model.architectureValue(key)?.integer else {
                throw GGUFImportError.metadata("missing \(key)")
            }
            guard let expected = text[configKey] as? Int, Int(value) == expected else {
                throw GGUFImportError.mismatch("\(key) is \(value), config \(configKey) is \(text[configKey] ?? "absent")")
            }
        }
        // Per-layer KV heads: the sliding layers' count, or the full layers'.
        guard let kvHeads = model.architectureValue("attention.head_count_kv")?.array?.compactMap(\.integer),
              let layerTypes = text["layer_types"] as? [String], kvHeads.count == numLayers,
              layerTypes.count == numLayers,
              let sliding = text["num_key_value_heads"] as? Int,
              let full = text["num_global_key_value_heads"] as? Int else {
            throw GGUFImportError.metadata("attention.head_count_kv is not one count per layer")
        }
        for layer in 0..<numLayers {
            let expected = layerTypes[layer] == "full_attention" ? full : sliding
            guard Int(kvHeads[layer]) == expected else {
                throw GGUFImportError.mismatch("layer \(layer) has \(kvHeads[layer]) KV heads, config says \(expected)")
            }
        }
        if let vocab = text["vocab_size"] as? Int,
           let embed = model.tensor(named: "token_embd.weight")?.tensor,
           embed.dimensions.count == 2, Int(embed.dimensions[1]) != vocab {
            throw GGUFImportError.mismatch("token_embd has \(embed.dimensions[1]) rows, vocab_size is \(vocab)")
        }
    }
}
