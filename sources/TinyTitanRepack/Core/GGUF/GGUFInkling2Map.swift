import Foundation
import TinyTitanFormat

/// Tensor names and conventions for llama.cpp's `inkling2_loop` GGUFs
/// (Unsloth's Inkling 2 Mini files), each checked against the NVFP4 install
/// by range-reading the GGUF (2026-11-28): vectors, clips, convolutions and
/// controllers match exactly; matrices at Q8_0 noise; the NVFP4 experts are
/// bit-identical to the vendor's. Differences from the install's names:
/// - `attn_rel_bias` is `rel_logits_proj.proj` transposed;
/// - the dynamic-convolution layers' (those with `attn_k_conv_proj`) K/V
///   kernels are `static_w` transposed with the taps reversed;
/// - layer L's `attn_res_query` is `attn_res.attn_queries.(L-1)`;
/// - loop layer 6+j's `loop_msg_query` rows are
///   `[cross_pass_queries[2j], kv_queries[2j], kv_queries[2j+1], cross_pass_queries[2j+1]]`;
/// - `ffn_gate_up_exps` holds each expert's gate rows then its up rows, and
///   an NVFP4 matrix's fp32 scale is the separate `.scale` (F32 [experts]).
enum GGUFInkling2Map {
    static let prefix = "model."

    static func plan(model: GGUFModel, numLayers: Int) throws -> (tensors: [GGUFImportTensor], skipped: [String]) {
        var tensors: [GGUFImportTensor] = []
        var layers = Set<Int>()
        for name in model.tensors.keys.sorted() {
            let tensor = model.tensors[name]!.tensor
            if name.hasPrefix("blk.") {
                let parts = name.split(separator: ".", maxSplits: 2)
                guard parts.count == 3, let layer = Int(parts[1]), layer < numLayers else {
                    throw GGUFImportError.unknownTensor(name)
                }
                layers.insert(layer)
                if let mapped = try layerTensor(String(parts[2]), layer: layer, tensor: tensor, model: model) {
                    tensors.append(mapped)
                }
            } else {
                tensors.append(try globalTensor(tensor))
            }
        }
        for layer in layers.sorted() {
            tensors += try experts(layer: layer, model: model)
        }
        if let gathered = try crossPassQueries(model: model) { tensors += gathered }
        return (tensors, [])
    }

    private static func dims(_ tensor: GGUFTensor) -> (rows: Int, columns: Int) {
        let columns = Int(tensor.dimensions[0])
        let rows = tensor.dimensions.dropFirst().reduce(1) { $0 * Int($1) }
        return (rows, columns)
    }

    private static func vector(_ tensor: GGUFTensor) -> [Int] {
        let (rows, columns) = dims(tensor)
        return rows == 1 ? [columns] : [rows, columns]
    }

    private static func globalTensor(_ tensor: GGUFTensor) throws -> GGUFImportTensor {
        let (rows, columns) = dims(tensor)
        func make(_ name: String, _ kind: GGUFImportTensor.Kind) -> GGUFImportTensor {
            GGUFImportTensor(name: name, source: tensor.name, kind: kind, transforms: [], layer: nil)
        }
        switch tensor.name {
        case "token_embd.weight": return make(prefix + "embed_tokens.weight", .affine8(rows: rows, columns: columns))
        case "output.weight": return make("lm_head.weight", .affine8(rows: rows, columns: columns))
        case "token_embd_norm.weight": return make(prefix + "embed_norm.weight", .bf16(shape: [columns]))
        case "output_norm.weight": return make(prefix + "norm.weight", .bf16(shape: [columns]))
        case "output_res_query.weight": return make(prefix + "attn_res.output_query", .bf16(shape: [columns]))
        default: throw GGUFImportError.unknownTensor(tensor.name)
        }
    }

    /// lint:allow-long one table: every per-layer non-expert tensor.
    private static func layerTensor(_ suffix: String, layer: Int, tensor: GGUFTensor,
                                    model: GGUFModel) throws -> GGUFImportTensor? {
        let (rows, columns) = dims(tensor)
        let base = prefix + "layers.\(layer)."
        func make(_ name: String, _ kind: GGUFImportTensor.Kind,
                  _ transforms: [GGUFImportTensor.Transform] = []) -> GGUFImportTensor {
            GGUFImportTensor(name: name, source: tensor.name, kind: kind, transforms: transforms, layer: layer)
        }
        let affine = GGUFImportTensor.Kind.affine8(rows: rows, columns: columns)
        let dynamicConv = model.tensor(named: "blk.\(layer).attn_k_conv_proj.weight") != nil
        switch suffix {
        case "attn_norm.weight": return make(base + "input_layernorm.weight", .bf16(shape: [columns]))
        case "ffn_norm.weight": return make(base + "post_attention_layernorm.weight", .bf16(shape: [columns]))
        case "attn_q.weight": return make(base + "self_attn.wq_du.weight", affine)
        case "attn_k.weight": return make(base + "self_attn.wk_dv.weight", affine)
        case "attn_v.weight": return make(base + "self_attn.wv_dv.weight", affine)
        case "attn_output.weight": return make(base + "self_attn.wo_ud.weight", affine)
        case "attn_gate.weight": return make(base + "self_attn.gate_attn.weight", affine)
        case "attn_rel.weight": return make(base + "self_attn.wr_du.weight", affine)
        case "attn_sink_proj.weight": return make(base + "self_attn.attn_sink_proj.weight", .bf16(shape: [rows, columns]))
        case "attn_q_clip.weight": return make(base + "self_attn.q_l2_clip.scale", .fp32(shape: [rows, columns]))
        case "attn_rel_clip.weight": return make(base + "self_attn.rel_l2_clip.scale", .fp32(shape: [rows, columns]))
        case "attn_rel_bias.weight":
            return make(base + "self_attn.rel_logits_proj.proj", .bf16(shape: [columns, rows]), [.transpose])
        case "attn_post_conv.weight": return make(base + "attn_sconv.weight", .bf16(shape: [rows, 1, columns]))
        case "ffn_post_conv.weight": return make(base + "mlp_sconv.weight", .bf16(shape: [rows, 1, columns]))
        case "attn_k_conv.weight", "attn_v_conv.weight":
            let kv = suffix.hasPrefix("attn_k") ? "k" : "v"
            return dynamicConv
                ? make(base + "self_attn.\(kv)_sconv.static_w", .bf16(shape: [columns, rows]), [.transposeReversedTaps])
                : make(base + "self_attn.\(kv)_sconv.weight", .bf16(shape: [rows, 1, columns]))
        case "attn_k_conv_proj.weight": return make(base + "self_attn.k_sconv.weight_proj", .bf16(shape: [rows, columns]))
        case "attn_v_conv_proj.weight": return make(base + "self_attn.v_sconv.weight_proj", .bf16(shape: [rows, columns]))
        case "attn_q_inp_norm.weight": return make(base + "q_input_norm.weight", .bf16(shape: [columns]))
        case "attn_k_inp_norm.weight": return make(base + "k_input_norm.weight", .bf16(shape: [columns]))
        case "attn_v_inp_norm.weight": return make(base + "v_input_norm.weight", .bf16(shape: [columns]))
        case "ffn_gate_inp.weight": return make(base + "mlp.gate.weight", .bf16(shape: [rows, columns]))
        case "exp_probs_b.bias": return make(base + "mlp.expert_bias", .fp32(shape: [columns]))
        case "ffn_res_query.weight":
            return make(prefix + "attn_res.mlp_queries.\(layer)", .bf16(shape: vector(tensor)))
        case "attn_res_query.weight":
            guard layer > 0 else { throw GGUFImportError.unknownTensor(tensor.name) }
            return make(prefix + "attn_res.attn_queries.\(layer - 1)", .bf16(shape: vector(tensor)))
        case "loop_msg_query.weight":
            return nil  // gathered into the cross-pass tables (`crossPassQueries`)
        case let name where name.hasSuffix("_exps.weight") || name.hasSuffix("_exps.scale"):
            return nil  // experts are planned per layer (`experts`)
        default:
            // Loop controllers: loop_<q|k|v|ffn>_ctrl_<down|forget|gain>.weight.
            let parts = suffix.split(separator: "_")
            if suffix.hasPrefix("loop_"), parts.count == 4, parts[2] == "ctrl" {
                let module = ["q": "attn", "k": "k", "v": "v", "ffn": "mlp"][String(parts[1])]
                let kind = parts[3].split(separator: ".").first.map(String.init)
                if let module, let kind {
                    return make(base + "controllers.\(module).\(kind)_weight", .bf16(shape: [rows, columns]))
                }
            }
            throw GGUFImportError.unknownTensor(tensor.name)
        }
    }

    /// A layer's routed experts. A layer that is NVFP4 throughout is rewritten
    /// into the vendor layout, so it runs on the tuned NVFP4 kernels exactly as
    /// the NVFP4 install does; any other layer keeps its GGUF blocks, an NVFP4
    /// matrix there with its scale as a companion.
    private static func experts(layer: Int, model: GGUFModel) throws -> [GGUFImportTensor] {
        let gateUpName = "blk.\(layer).ffn_gate_up_exps.weight"
        let downName = "blk.\(layer).ffn_down_exps.weight"
        guard let gateUp = model.tensor(named: gateUpName)?.tensor,
              let down = model.tensor(named: downName)?.tensor,
              gateUp.dimensions.count == 3, down.dimensions.count == 3 else {
            throw GGUFImportError.mismatch("layer \(layer) has no gate_up/down expert tensors")
        }
        let hidden = Int(gateUp.dimensions[0]), fused = Int(gateUp.dimensions[1])
        let count = Int(gateUp.dimensions[2]), ffn = fused / 2
        guard fused % 2 == 0, Int(down.dimensions[0]) == ffn, Int(down.dimensions[1]) == hidden,
              Int(down.dimensions[2]) == count else {
            throw GGUFImportError.mismatch("layer \(layer) expert shapes \(gateUp.dimensions) / \(down.dimensions)")
        }
        func format(_ t: GGUFTensor) throws -> GGUFExpertBlockFormat {
            guard let f = GGUFExpertBlockFormat(ggmlTypeName: t.type.name) else {
                throw GGUFImportError.unsupportedExpertType(tensor: t.name, type: t.type.name)
            }
            return f
        }
        let fGU = try format(gateUp), fD = try format(down)
        for (f, columns, name) in [(fGU, hidden, gateUpName), (fD, ffn, downName)] {
            guard let rowBytes = f.rowBytes(columns: columns), (ffn * rowBytes) % 4 == 0,
                  (hidden * rowBytes) % 4 == 0 else {
                throw GGUFImportError.mismatch("\(name): \(columns)-value rows are not whole \(f.kernelSuffix) blocks")
            }
        }
        let base = prefix + "layers.\(layer).mlp.switch_mlp."
        let guScale = "blk.\(layer).ffn_gate_up_exps.scale", dScale = "blk.\(layer).ffn_down_exps.scale"
        func make(_ role: String, _ source: String, _ kind: GGUFImportTensor.Kind) -> GGUFImportTensor {
            GGUFImportTensor(name: base + "\(role)_proj.weight", source: source, kind: kind, transforms: [], layer: layer)
        }
        if fGU == .nvfp4 && fD == .nvfp4 {
            return [
                make("gate", gateUpName, .vendorNVFP4(rows: ffn, columns: hidden, experts: count, fusedRows: fused,
                                                      rowOffset: 0, scaleSource: guScale)),
                make("up", gateUpName, .vendorNVFP4(rows: ffn, columns: hidden, experts: count, fusedRows: fused,
                                                    rowOffset: ffn, scaleSource: guScale)),
                make("down", downName, .vendorNVFP4(rows: hidden, columns: ffn, experts: count, fusedRows: hidden,
                                                    rowOffset: 0, scaleSource: dScale)),
            ]
        }
        var out = [
            make("gate", gateUpName, .experts(format: fGU, rows: ffn, columns: hidden, experts: count,
                                              fusedRows: fused, rowOffset: 0)),
            make("up", gateUpName, .experts(format: fGU, rows: ffn, columns: hidden, experts: count,
                                            fusedRows: fused, rowOffset: ffn)),
            make("down", downName, .experts(format: fD, rows: hidden, columns: ffn, experts: count)),
        ]
        func scales(_ role: String, _ source: String) -> GGUFImportTensor {
            GGUFImportTensor(name: base + "\(role)_proj.scales", source: source,
                             kind: .matrixScales(experts: count), transforms: [], layer: layer)
        }
        // A `.scale` multiplies the matrix's output whatever its format: a
        // file that requantized NVFP4 (UD-Q3_K_XL's IQ gate/up) keeps it.
        if model.tensor(named: guScale) != nil { out += [scales("gate", guScale), scales("up", guScale)] }
        else if fGU == .nvfp4 { throw GGUFImportError.mismatch("layer \(layer): NVFP4 gate/up without its .scale") }
        if model.tensor(named: dScale) != nil { out.append(scales("down", dScale)) }
        else if fD == .nvfp4 { throw GGUFImportError.mismatch("layer \(layer): NVFP4 down without its .scale") }
        return out
    }

    /// The two cross-pass query tables, gathered from the loop layers'
    /// `loop_msg_query` (four rows each).
    private static func crossPassQueries(model: GGUFModel) throws -> [GGUFImportTensor]? {
        let loopLayers = model.tensors.keys.compactMap { name -> Int? in
            guard name.hasSuffix(".loop_msg_query.weight") else { return nil }
            return Int(name.split(separator: ".")[1])
        }.sorted()
        guard let first = loopLayers.first else { return nil }
        let columns = Int(model.tensor(named: "blk.\(first).loop_msg_query.weight")!.tensor.dimensions[0])
        var queries: [GGUFGatherRow] = [], kv: [GGUFGatherRow] = []
        for layer in loopLayers {
            let source = "blk.\(layer).loop_msg_query.weight"
            queries += [GGUFGatherRow(source: source, row: 0), GGUFGatherRow(source: source, row: 3)]
            kv += [GGUFGatherRow(source: source, row: 1), GGUFGatherRow(source: source, row: 2)]
        }
        return [
            GGUFImportTensor(name: "model.middle_cycle_cross_pass_queries", source: "blk.\(first).loop_msg_query.weight",
                             kind: .gathered(rows: queries, columns: columns), transforms: [], layer: nil),
            GGUFImportTensor(name: "model.middle_cycle_cross_pass_kv_queries", source: "blk.\(first).loop_msg_query.weight",
                             kind: .gathered(rows: kv, columns: columns), transforms: [], layer: nil),
        ]
    }

    static func crossCheck(model: GGUFModel, text: [String: Any], numLayers: Int) throws {
        let pairs: [(String, String)] = [
            ("embedding_length", "hidden_size"), ("expert_count", "n_routed_experts"),
            ("expert_used_count", "num_experts_per_tok"), ("expert_feed_forward_length", "intermediate_size"),
            ("block_count", "num_hidden_layers"), ("vocab_size", "vocab_size"),
        ]
        for (key, configKey) in pairs {
            guard let value = model.architectureValue(key)?.integer else {
                throw GGUFImportError.metadata("missing \(key)")
            }
            guard let expected = text[configKey] as? Int, Int(value) == expected else {
                throw GGUFImportError.mismatch("\(key) is \(value), config \(configKey) is \(text[configKey] ?? "absent")")
            }
        }
    }
}
