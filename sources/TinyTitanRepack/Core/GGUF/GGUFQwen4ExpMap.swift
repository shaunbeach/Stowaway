import Foundation
import TinyTitanFormat

/// Tensor names and conventions for llama.cpp's `qwen4exp` GGUFs (Unsloth's
/// Qwen4 35B-A3B files), written against llama.cpp's converter
/// (`conversion/qwen4exp.py` and the Qwen 3.5 base it inherits) at the commit
/// that added Qwen4 (59b716523f1b). What differs from the install's names:
///
/// - norms are stored as the runtime reads them: llama.cpp folds the +1 into
///   the zero-centred gammas (hyper-connection, q/k, indexer and PLE norms),
///   as the MLX repack the Flash-Next installs come from does; the gated
///   DeltaNet norm has no offset in either;
/// - four pairs of matrices that read the same input are fused, `[a; b]` by
///   rows: `attn_qkv_gate` (qkv, then z), `ssm_beta_alpha` (beta, then
///   alpha) and `hc_{attn,ffn}_down_inject` (the 256 low-rank rows, then the
///   four inject rows). Each half installs under its own name. A GGUF that
///   keeps them apart (`attn_qkv`, `attn_gate`, ...) is read as well;
/// - the DeltaNet value heads are tiled, as in `qwen35moe`;
/// - the indexer's fused `index_qk_proj` is already split into `indexer.q_proj`
///   and `indexer.k_proj`, the two names the runtime reads;
/// - `ssm_a` is `-exp(A_log)`;
/// - the model-level mixer is `output_hc_{norm,down,up}`; there is no
///   `output_norm`;
/// - `per_layer_token_embd` is the n-gram table. It is not a tensor of the
///   install: its blocks are copied to `ngram_table.bin` as they are, and the
///   hash constants in the file's metadata become `ple_constants.json`;
/// - the MTP block is the last `blk`, past the config's layer count.
///
/// Widths follow Flash-Next's 8-bit build (`tools/prepare_qwen38.py`): every
/// resident matrix 8-bit, except the router, the shared-expert gate, the
/// hyper-connection inject rows, the DeltaNet a/b projections, the PLE key
/// projection and the indexer projections, kept bf16; routed experts keep the
/// GGUF's blocks.
enum GGUFQwen4ExpMap {
    static let prefix = "model.language_model."
    static let tableTensor = "per_layer_token_embd.weight"

    /// The GGML types an n-gram table is copied in as it is, and the
    /// `table_dtype` the runtime's row gather reads each by: Unsloth ships
    /// IQ4_NL in its quants and Q8_0 / Q5_1 under `engram/`, ISTA-DASLab Q8_0
    /// (and BF16) under `ngram/`.
    static let tableDTypes = ["IQ4_NL": "iq4_nl", "Q8_0": "q8_0", "Q5_1": "q5_1"]

    /// The hyper-connection stream count and low rank, from the metadata.
    struct HyperConnections: Equatable {
        let count: Int
        let lowRank: Int
    }

    static func hyperConnections(_ model: GGUFModel) throws -> HyperConnections {
        guard let count = model.architectureValue("hyper_connection.count")?.integer, count > 0,
              let lowRank = model.architectureValue("hyper_connection.low_rank")?.integer, lowRank > 0 else {
            throw GGUFImportError.metadata("missing hyper_connection.count / low_rank")
        }
        return HyperConnections(count: Int(count), lowRank: Int(lowRank))
    }

    /// The architecture's own metadata against the original config, on top of
    /// the Qwen 3.5 checks the trunk shares.
    static func crossCheck(model: GGUFModel, text: [String: Any], numLayers: Int) throws {
        try GGUFSnapshotConverter.crossCheck(model: model, text: text, numLayers: numLayers)
        let pairs: [(String, String)] = [
            ("hyper_connection.count", "hc_count"), ("hyper_connection.low_rank", "hc_lowrank"),
            ("attention.indexer.head_count", "indexer_n_heads"),
            ("attention.indexer.key_length", "indexer_head_dim"),
            ("attention.indexer.top_k", "indexer_budget"),
            ("ple.ngram_size", "ngram_size"), ("ple.heads_per_ngram", "heads_per_ngram"),
            ("ple.conv_kernel", "ple_conv_kernel_size"),
        ]
        for (key, configKey) in pairs {
            guard let value = model.architectureValue(key)?.integer else {
                throw GGUFImportError.metadata("missing \(key)")
            }
            guard let expected = text[configKey] as? Int, Int(value) == expected else {
                throw GGUFImportError.mismatch("\(key) is \(value), config \(configKey) is \(text[configKey] ?? "absent")")
            }
        }
        // ple_layer_ids is 1-based in the config, 0-based in the file.
        let layers = integers(model.architectureValue("ple.layers"))
        let configLayers = (text["ple_layer_ids"] as? [Int])?.map { $0 - 1 }
        guard let layers, layers.map(Int.init) == configLayers else {
            throw GGUFImportError.mismatch("ple.layers \(layers ?? []), config ple_layer_ids \(text["ple_layer_ids"] ?? "absent")")
        }
    }

    static func integers(_ value: GGUFValue?) -> [Int64]? {
        guard case .array(let items)? = value else { return nil }
        let out = items.compactMap(\.integer)
        return out.count == items.count ? out : nil
    }

    /// `ple_constants.json` from the file's metadata (the values llama.cpp
    /// hashes with), checked against the table it addresses.
    static func pleConstants(_ model: GGUFModel) throws -> [String: Any] {
        func array(_ key: String) throws -> [Int64] {
            guard let values = integers(model.architectureValue(key)), !values.isEmpty else {
                throw GGUFImportError.metadata("missing \(key)")
            }
            return values
        }
        func int(_ key: String) throws -> Int {
            guard let v = model.architectureValue(key)?.integer else { throw GGUFImportError.metadata("missing \(key)") }
            return Int(v)
        }
        let multipliers = try array("ple.layer_multipliers")
        let offsets = try array("ple.head_offsets")
        let sizes = try array("ple.head_vocab_sizes")
        let ngramSize = try int("ple.ngram_size")
        let headsPerNgram = try int("ple.heads_per_ngram")
        let heads = (ngramSize - 1) * headsPerNgram
        guard multipliers.count == ngramSize, offsets.count == heads, sizes.count == heads else {
            throw GGUFImportError.metadata(
                "PLE constants: \(multipliers.count) multipliers, \(offsets.count) offsets, \(sizes.count) sizes "
                    + "for n-gram size \(ngramSize) x \(headsPerNgram) heads")
        }
        var running: Int64 = 0
        for (offset, size) in zip(offsets, sizes) {
            guard offset == running, size > 0 else {
                throw GGUFImportError.metadata("PLE head offsets are not the running sum of the head vocabularies")
            }
            running += size
        }
        guard let table = model.tensor(named: tableTensor)?.tensor, table.dimensions.count == 2 else {
            throw GGUFImportError.metadata("no \(tableTensor)")
        }
        guard let tableDType = tableDTypes[table.type.name] else {
            throw GGUFImportError.mismatch(
                "\(tableTensor) is \(table.type.name); the runtime gathers rows from an IQ4_NL, Q8_0 or Q5_1 table")
        }
        let rowDim = Int(table.dimensions[0])
        guard UInt64(running) <= table.dimensions[1] else {
            throw GGUFImportError.mismatch("the PLE heads address \(running) rows, \(tableTensor) has \(table.dimensions[1])")
        }
        return [
            "layer_multipliers": multipliers, "ngram_heads_offsets": offsets,
            "ngram_heads_vocab_sizes": sizes, "eos_token_id": try int("ple.eos_token_id"),
            "ngram_size": ngramSize, "heads_per_ngram": headsPerNgram, "ple_n_heads": heads,
            "ple_head_dim": rowDim, "table_file": "ngram_table.bin", "table_dtype": tableDType,
        ]
    }

    /// Every tensor of the import but the table, in the order it is written;
    /// the MTP block's tensors are returned in `skipped`.
    static func plan(model: GGUFModel, numLayers: Int)
        throws -> (tensors: [GGUFImportTensor], skipped: [String]) {
        let geometry = try GGUFQwen35MoEMap.geometry(model)
        let hc = try hyperConnections(model)
        var tensors: [GGUFImportTensor] = []
        var skipped: [String] = []
        var layers = Set<Int>()
        for name in model.tensors.keys.sorted() {
            let tensor = model.tensors[name]!.tensor
            if name.hasPrefix("blk.") {
                let parts = name.split(separator: ".", maxSplits: 2)
                guard parts.count == 3, let layer = Int(parts[1]) else { throw GGUFImportError.unknownTensor(name) }
                if layer >= numLayers {
                    skipped.append(name)
                    continue
                }
                layers.insert(layer)
                tensors += try layerTensors(String(parts[2]), layer: layer, tensor: tensor, geometry: geometry, hc: hc)
            } else if name == tableTensor {
                continue
            } else {
                tensors.append(try globalTensor(tensor))
            }
        }
        guard layers == Set(0..<numLayers) else {
            throw GGUFImportError.mismatch("the GGUF has blocks \(layers.sorted()), config has \(numLayers) layers")
        }
        let names = Set(tensors.map(\.name))
        guard names.count == tensors.count else {
            throw GGUFImportError.mismatch("two GGUF tensors install under one name (fused and split forms both present?)")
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
            GGUFImportTensor(name: name, source: tensor.name, kind: kind, transforms: [], layer: nil)
        }
        let mixer = prefix + "hyper_connection_mixer."
        switch tensor.name {
        case "token_embd.weight": return make(prefix + "embed_tokens.weight", .affine8(rows: rows, columns: columns))
        case "output.weight": return make("lm_head.weight", .affine8(rows: rows, columns: columns))
        case "output_hc_norm.weight": return make(mixer + "hc_norm", .bf16(shape: [rows * columns]))
        case "output_hc_down.weight":
            return make(mixer + "input_mix_weight_down.weight", .affine8(rows: rows, columns: columns))
        case "output_hc_up.weight":
            return make(mixer + "input_mix_weight_up.weight", .affine8(rows: rows, columns: columns))
        default: throw GGUFImportError.unknownTensor(tensor.name)
        }
    }

    /// lint:allow-long one table: every per-layer tensor of the architecture.
    private static func layerTensors(_ suffix: String, layer: Int, tensor: GGUFTensor,
                                     geometry g: GGUFLinearAttentionGeometry,
                                     hc: HyperConnections) throws -> [GGUFImportTensor] {
        let (rows, columns) = dims(tensor)
        let base = prefix + "layers.\(layer)."
        func affine(_ name: String, _ transforms: [GGUFImportTensor.Transform] = [],
                    rows range: Range<Int>? = nil) -> GGUFImportTensor {
            GGUFImportTensor(name: base + name, source: tensor.name,
                             kind: .affine8(rows: range?.count ?? rows, columns: columns),
                             transforms: transforms, layer: layer, sourceRows: range)
        }
        func bf16(_ name: String, _ shape: [Int], _ transforms: [GGUFImportTensor.Transform] = [],
                  rows range: Range<Int>? = nil) -> GGUFImportTensor {
            GGUFImportTensor(name: base + name, source: tensor.name, kind: .bf16(shape: shape),
                             transforms: transforms, layer: layer, sourceRows: range)
        }
        func expect(_ want: Int) throws {
            guard rows == want else {
                throw GGUFImportError.mismatch("\(tensor.name) has \(rows) rows, expected \(want)")
            }
        }
        let qkRows = 2 * g.keyHeads * g.keyHeadDim
        let qkvRows = qkRows + g.valueHeads * g.valueHeadDim
        let zRows = g.valueHeads * g.valueHeadDim
        let qkv: [GGUFImportTensor.Transform] = [.untileRows(headDim: g.valueHeadDim, skipRows: qkRows)]
        let z: [GGUFImportTensor.Transform] = [.untileRows(headDim: g.valueHeadDim, skipRows: 0)]
        let perHead: [GGUFImportTensor.Transform] = [.untileRows(headDim: 1, skipRows: 0)]
        func hyperConnection(_ module: String, _ part: String) throws -> [GGUFImportTensor] {
            let stem = "\(module)_hyper_connection."
            switch part {
            case "norm.weight": return [bf16(stem + "hc_norm", [rows * columns])]
            case "up.weight": return [affine(stem + "input_mix_weight_up.weight")]
            case "down.weight": return [affine(stem + "input_mix_weight_down.weight")]
            case "inject.weight": return [bf16(stem + "block_inject_weight.weight", [rows, columns])]
            case "down_inject.weight":
                try expect(hc.lowRank + hc.count)
                return [affine(stem + "input_mix_weight_down.weight", rows: 0..<hc.lowRank),
                        bf16(stem + "block_inject_weight.weight", [hc.count, columns],
                             rows: hc.lowRank..<(hc.lowRank + hc.count))]
            default: throw GGUFImportError.unknownTensor(tensor.name)
            }
        }
        if suffix.hasPrefix("hc_attn_") { return try hyperConnection("attn", String(suffix.dropFirst("hc_attn_".count))) }
        if suffix.hasPrefix("hc_ffn_") { return try hyperConnection("mlp", String(suffix.dropFirst("hc_ffn_".count))) }
        switch suffix {
        case "attn_q.weight": return [affine("self_attn.q_proj.weight")]
        case "attn_k.weight": return [affine("self_attn.k_proj.weight")]
        case "attn_v.weight": return [affine("self_attn.v_proj.weight")]
        case "attn_output.weight": return [affine("self_attn.o_proj.weight")]
        case "attn_q_norm.weight": return [bf16("self_attn.q_norm", [columns])]
        case "attn_k_norm.weight": return [bf16("self_attn.k_norm", [columns])]
        case "indexer.q_proj.weight": return [bf16("self_attn.indexer.index_q_proj.weight", [rows, columns])]
        case "indexer.k_proj.weight": return [bf16("self_attn.indexer.index_k_proj.weight", [rows, columns])]
        case "indexer.q_norm.weight": return [bf16("self_attn.indexer.q_layernorm", [columns])]
        case "indexer.k_norm.weight": return [bf16("self_attn.indexer.k_layernorm", [columns])]
        case "attn_qkv_gate.weight":
            try expect(qkvRows + zRows)
            return [affine("linear_attn.in_proj_qkv.weight", qkv, rows: 0..<qkvRows),
                    affine("linear_attn.in_proj_z.weight", z, rows: qkvRows..<(qkvRows + zRows))]
        case "attn_qkv.weight": return [affine("linear_attn.in_proj_qkv.weight", qkv)]
        case "attn_gate.weight": return [affine("linear_attn.in_proj_z.weight", z)]
        case "ssm_beta_alpha.weight":
            try expect(2 * g.valueHeads)
            return [bf16("linear_attn.in_proj_b.weight", [g.valueHeads, columns], perHead, rows: 0..<g.valueHeads),
                    bf16("linear_attn.in_proj_a.weight", [g.valueHeads, columns], perHead,
                         rows: g.valueHeads..<(2 * g.valueHeads))]
        case "ssm_beta.weight": return [bf16("linear_attn.in_proj_b.weight", [rows, columns], perHead)]
        case "ssm_alpha.weight": return [bf16("linear_attn.in_proj_a.weight", [rows, columns], perHead)]
        case "ssm_out.weight": return [affine("linear_attn.out_proj.weight", [.untileColumns(headDim: g.valueHeadDim)])]
        case "ssm_a": return [bf16("linear_attn.A_log", [columns], [.untileColumns(headDim: 1), .logOfNegated])]
        case "ssm_dt.bias": return [bf16("linear_attn.dt_bias", [columns], [.untileColumns(headDim: 1)])]
        case "ssm_conv1d.weight": return [bf16("linear_attn.conv1d.weight", [rows, columns, 1], qkv)]
        case "ssm_norm.weight": return [bf16("linear_attn.norm.weight", [columns])]
        case "ffn_gate_inp.weight": return [bf16("mlp.gate.weight", [rows, columns])]
        case "ffn_gate_inp_shexp.weight": return [bf16("mlp.shared_expert_gate.weight", [1, columns])]
        case "ffn_gate_shexp.weight": return [affine("mlp.shared_expert.gate_proj.weight")]
        case "ffn_up_shexp.weight": return [affine("mlp.shared_expert.up_proj.weight")]
        case "ffn_down_shexp.weight": return [affine("mlp.shared_expert.down_proj.weight")]
        case "ffn_gate_exps.weight": return [try experts(tensor, layer: layer, role: "gate")]
        case "ffn_up_exps.weight": return [try experts(tensor, layer: layer, role: "up")]
        case "ffn_down_exps.weight": return [try experts(tensor, layer: layer, role: "down")]
        case "ffn_gate_up_exps.weight":
            return [try experts(tensor, layer: layer, role: "gate", fusedHalf: 0),
                    try experts(tensor, layer: layer, role: "up", fusedHalf: 1)]
        case "ple_key.weight": return [bf16("ple.key_proj.weight", [rows, columns])]
        case "ple_value.weight": return [affine("ple.value_proj.weight")]
        case "ple_norm_key.weight": return [bf16("ple.norm_key", [rows * columns])]
        case "ple_norm_query.weight": return [bf16("ple.norm_query", [rows * columns])]
        case "ple_norm_conv.weight": return [bf16("ple.norm_conv", [rows * columns])]
        // [taps] x channels in the file (ne {kernel, 1, hc_dim}): channels rows of taps.
        case "ple_conv1d.weight": return [bf16("ple.conv1d", [rows, columns])]
        default: throw GGUFImportError.unknownTensor(tensor.name)
        }
    }

    /// A routed-expert matrix in its GGUF blocks; `fusedHalf` picks gate (0)
    /// or up (1) out of a fused `ffn_gate_up_exps`.
    private static func experts(_ tensor: GGUFTensor, layer: Int, role: String,
                                fusedHalf: Int? = nil) throws -> GGUFImportTensor {
        guard let format = GGUFExpertBlockFormat(ggmlTypeName: tensor.type.name) else {
            throw GGUFImportError.unsupportedExpertType(tensor: tensor.name, type: tensor.type.name)
        }
        guard tensor.dimensions.count == 3 else { throw GGUFImportError.unknownTensor(tensor.name) }
        let columns = Int(tensor.dimensions[0])
        let fused = Int(tensor.dimensions[1])
        guard let rowBytes = format.rowBytes(columns: columns), rowBytes % 4 == 0 else {
            throw GGUFImportError.mismatch("\(tensor.name): \(columns)-value rows are not whole 4-byte \(format.kernelSuffix) rows")
        }
        let rows = fusedHalf == nil ? fused : fused / 2
        if fusedHalf != nil, fused % 2 != 0 {
            throw GGUFImportError.mismatch("\(tensor.name): \(fused) fused rows do not split into gate and up")
        }
        return GGUFImportTensor(
            name: prefix + "layers.\(layer).mlp.switch_mlp.\(role)_proj.weight", source: tensor.name,
            kind: .experts(format: format, rows: rows, columns: columns, experts: Int(tensor.dimensions[2]),
                           fusedRows: fusedHalf == nil ? nil : fused, rowOffset: (fusedHalf ?? 0) * rows),
            transforms: [], layer: layer)
    }
}
