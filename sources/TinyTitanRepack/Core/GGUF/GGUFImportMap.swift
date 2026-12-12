import Foundation
import TinyTitanFormat

/// One tensor of the snapshot a GGUF import writes, and where it comes from.
struct GGUFImportTensor {
    enum Kind: Equatable {
        /// Requantized to 8-bit group-64 affine (`.weight` + `.scales` + `.biases`).
        case affine8(rows: Int, columns: Int)
        /// Stored as bf16 in `shape`.
        case bf16(shape: [Int])
        /// The GGUF's blocks copied as they are, one row of blocks after another,
        /// `experts` matrices of `rows` x `columns`. A fused source (Inkling's
        /// `ffn_gate_up_exps`, gate rows then up rows) holds `fusedRows` rows
        /// an expert; this matrix is rows `rowOffset...` of each.
        case experts(format: GGUFExpertBlockFormat, rows: Int, columns: Int, experts: Int,
                     fusedRows: Int? = nil, rowOffset: Int = 0)
        /// GGUF NVFP4 blocks rewritten losslessly into the vendor NVFP4 layout
        /// the tuned NVFP4 kernels read (`.weight` codes, `.scales` E4M3
        /// block scales, `.biases` the fp32 matrix scale from `scaleSource`).
        case vendorNVFP4(rows: Int, columns: Int, experts: Int, fusedRows: Int, rowOffset: Int,
                         scaleSource: String)
        /// A GGUF NVFP4 matrix's fp32 scale per expert (`.scale`, F32 [E]) as
        /// the 16-byte companion the GGUF NVFP4 kernels read.
        case matrixScales(experts: Int)
        /// Stored as fp32 in `shape`.
        case fp32(shape: [Int])
        /// Rows gathered from several GGUF tensors into one bf16 matrix
        /// (Inkling's cross-pass queries, stored per loop layer in the GGUF).
        case gathered(rows: [GGUFGatherRow], columns: Int)
    }

    enum Transform: Equatable {
        /// Undo llama.cpp's value-head tiling on rows `skipRows...` (heads of
        /// `headDim` rows): GGUF head `i * Hk + k` is Hugging Face head `k * r + i`.
        case untileRows(headDim: Int, skipRows: Int)
        /// The same on columns (`ssm_out`).
        case untileColumns(headDim: Int)
        /// `ssm_a` is stored as `-exp(A_log)`; the runtime reads `A_log`.
        case logOfNegated
        /// [rows][columns] stored, [columns][rows] read.
        case transpose
        /// [channels][taps] stored, [taps][channels] read with the taps reversed
        /// (Inkling's dynamic-convolution `static_w`).
        case transposeReversedTaps
    }

    /// Output name, with `.weight` where the snapshot convention has one.
    let name: String
    let source: String
    let kind: Kind
    let transforms: [Transform]
    /// The decoder layer, or nil for the embedding, head and final norm.
    let layer: Int?
    /// Rows of the source this tensor is, when llama.cpp fused it with another
    /// (Qwen4's `attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`); nil
    /// for all of it. The transforms then see only these rows.
    var sourceRows: Range<Int>? = nil
}

/// One row of a gathered tensor: row `row` of GGUF tensor `source`.
struct GGUFGatherRow: Equatable {
    let source: String
    let row: Int
}

/// The geometry llama.cpp's `qwen35moe` converter writes into the file's
/// metadata, which the value-head untiling needs.
struct GGUFLinearAttentionGeometry: Equatable {
    let keyHeads: Int
    let valueHeads: Int
    let keyHeadDim: Int
    let valueHeadDim: Int

    var tiling: Int { valueHeads / keyHeads }
}

enum GGUFImportError: Error, CustomStringConvertible {
    case unsupportedArchitecture(String)
    case metadata(String)
    case unknownTensor(String)
    case unsupportedExpertType(tensor: String, type: String)
    case mismatch(String)
    /// A GGUF the importer reads but will not install (a DFlash drafter of a
    /// shape the runtime does not run, an output already present).
    case refused(String)

    var description: String {
        switch self {
        case .unsupportedArchitecture(let arch):
            return "GGUF architecture \(arch) is not one this importer maps "
                + "(supported: qwen35moe, i.e. Qwen 3.5/3.6 35B-A3B and Ornith; inkling2_loop, "
                + "Inkling 2 Mini; gemma4, Gemma 4 26B-A4B; qwen4exp, Qwen4 35B-A3B; dflash, its DFlash2 drafter)"
        case .metadata(let detail): return "GGUF metadata: \(detail)"
        case .unknownTensor(let name): return "GGUF tensor \(name) has no place in the install"
        case .unsupportedExpertType(let tensor, let type):
            return "\(tensor) is \(type); routed experts are read in the K-quants (Q3_K-Q6_K), "
                + "Q8_0, Q4_0/Q4_1/Q5_0/Q5_1, Q2_0, IQ2_XXS/XS/S, IQ3_XXS/S and IQ4_NL/XS"
        case .mismatch(let detail): return "GGUF and config.json disagree: \(detail)"
        case .refused(let detail): return "GGUF import refused: \(detail)"
        }
    }
}

/// Tensor names and storage conventions for llama.cpp's `qwen35moe` GGUFs,
/// each checked against a Stowaway install of the same model (C1, 2026-11-28):
/// norms are stored as the runtime reads them (llama.cpp and MLX both fold the
/// +1 in); `ssm_a` is `-exp(A_log)`; the value heads of `attn_qkv`,
/// `attn_gate`, `ssm_alpha`, `ssm_beta`, `ssm_a`, `ssm_dt` and `ssm_conv1d`
/// rows and of `ssm_out`'s columns are tiled rather than grouped; `attn_q` is
/// the gate-packed `[query; gate]` projection as in Hugging Face.
enum GGUFQwen35MoEMap {
    static let prefix = "language_model.model."

    static func geometry(_ model: GGUFModel) throws -> GGUFLinearAttentionGeometry {
        func value(_ key: String) throws -> Int {
            guard let v = model.architectureValue(key)?.integer, v > 0 else {
                throw GGUFImportError.metadata("missing \(model.architecture ?? "?").\(key)")
            }
            return Int(v)
        }
        let valueHeads = try value("ssm.time_step_rank")
        let inner = try value("ssm.inner_size")
        let keyHeads = try value("ssm.group_count")
        guard inner % valueHeads == 0, valueHeads % keyHeads == 0 else {
            throw GGUFImportError.metadata(
                "ssm.inner_size \(inner), time_step_rank \(valueHeads), group_count \(keyHeads) are inconsistent")
        }
        return GGUFLinearAttentionGeometry(keyHeads: keyHeads, valueHeads: valueHeads,
                                           keyHeadDim: try value("ssm.state_size"),
                                           valueHeadDim: inner / valueHeads)
    }

    /// Every tensor of the import, in the order it is written. Tensors of
    /// layers at or past `numLayers` (the MTP layer llama.cpp appends) are
    /// returned in `skipped`.
    static func plan(model: GGUFModel, numLayers: Int)
        throws -> (tensors: [GGUFImportTensor], skipped: [String]) {
        guard model.architecture == "qwen35moe" else {
            throw GGUFImportError.unsupportedArchitecture(model.architecture ?? "(none)")
        }
        let geometry = try geometry(model)
        var tensors: [GGUFImportTensor] = []
        var skipped: [String] = []
        for name in model.tensors.keys.sorted(by: tensorOrder) {
            let tensor = model.tensors[name]!.tensor
            if name.hasPrefix("blk.") {
                let parts = name.split(separator: ".", maxSplits: 2)
                guard parts.count == 3, let layer = Int(parts[1]) else {
                    throw GGUFImportError.unknownTensor(name)
                }
                if layer >= numLayers {
                    skipped.append(name)
                    continue
                }
                tensors.append(try layerTensor(String(parts[2]), layer: layer, tensor: tensor,
                                               geometry: geometry))
            } else {
                tensors.append(try globalTensor(tensor))
            }
        }
        return (tensors, skipped)
    }

    /// Global tensors first, then layer by layer; within a layer, by name.
    private static func tensorOrder(_ a: String, _ b: String) -> Bool {
        func key(_ s: String) -> (Int, String) {
            guard s.hasPrefix("blk.") else { return (-1, s) }
            let parts = s.split(separator: ".", maxSplits: 2)
            return (parts.count > 1 ? Int(parts[1]) ?? Int.max : Int.max, s)
        }
        return key(a) < key(b)
    }

    private static func rowsAndColumns(_ tensor: GGUFTensor) -> (Int, Int) {
        let columns = Int(tensor.dimensions[0])
        let rows = tensor.dimensions.count > 1 ? Int(tensor.dimensions[1]) : 1
        return (rows, columns)
    }

    private static func globalTensor(_ tensor: GGUFTensor) throws -> GGUFImportTensor {
        let (rows, columns) = rowsAndColumns(tensor)
        switch tensor.name {
        case "token_embd.weight":
            return GGUFImportTensor(name: prefix + "embed_tokens.weight", source: tensor.name,
                                    kind: .affine8(rows: rows, columns: columns), transforms: [], layer: nil)
        case "output.weight":
            return GGUFImportTensor(name: "language_model.lm_head.weight", source: tensor.name,
                                    kind: .affine8(rows: rows, columns: columns), transforms: [], layer: nil)
        case "output_norm.weight":
            return GGUFImportTensor(name: prefix + "norm.weight", source: tensor.name,
                                    kind: .bf16(shape: [columns]), transforms: [], layer: nil)
        default:
            throw GGUFImportError.unknownTensor(tensor.name)
        }
    }

    /// lint:allow-long one table: every per-layer tensor of the architecture.
    private static func layerTensor(_ suffix: String, layer: Int, tensor: GGUFTensor,
                                    geometry g: GGUFLinearAttentionGeometry) throws -> GGUFImportTensor {
        let (rows, columns) = rowsAndColumns(tensor)
        let base = prefix + "layers.\(layer)."
        func affine(_ name: String, _ transforms: [GGUFImportTensor.Transform] = []) -> GGUFImportTensor {
            GGUFImportTensor(name: base + name, source: tensor.name,
                             kind: .affine8(rows: rows, columns: columns), transforms: transforms, layer: layer)
        }
        func bf16(_ name: String, _ shape: [Int], _ transforms: [GGUFImportTensor.Transform] = []) -> GGUFImportTensor {
            GGUFImportTensor(name: base + name, source: tensor.name,
                             kind: .bf16(shape: shape), transforms: transforms, layer: layer)
        }
        func experts(_ role: String) throws -> GGUFImportTensor {
            guard let format = GGUFExpertBlockFormat(ggmlTypeName: tensor.type.name) else {
                throw GGUFImportError.unsupportedExpertType(tensor: tensor.name, type: tensor.type.name)
            }
            guard tensor.dimensions.count == 3 else { throw GGUFImportError.unknownTensor(tensor.name) }
            guard let rowBytes = format.rowBytes(columns: columns), rowBytes % 4 == 0 else {
                throw GGUFImportError.mismatch("\(tensor.name): \(columns)-value rows are not whole 4-byte \(format.kernelSuffix) rows")
            }
            return GGUFImportTensor(
                name: base + "mlp.switch_mlp.\(role)_proj.weight", source: tensor.name,
                kind: .experts(format: format, rows: rows, columns: columns,
                               experts: Int(tensor.dimensions[2])),
                transforms: [], layer: layer)
        }
        let qkRows = 2 * g.keyHeads * g.keyHeadDim
        switch suffix {
        case "attn_norm.weight": return bf16("input_layernorm.weight", [columns])
        case "post_attention_norm.weight": return bf16("post_attention_layernorm.weight", [columns])
        case "attn_q.weight": return affine("self_attn.q_proj.weight")
        case "attn_k.weight": return affine("self_attn.k_proj.weight")
        case "attn_v.weight": return affine("self_attn.v_proj.weight")
        case "attn_output.weight": return affine("self_attn.o_proj.weight")
        case "attn_q_norm.weight": return bf16("self_attn.q_norm.weight", [columns])
        case "attn_k_norm.weight": return bf16("self_attn.k_norm.weight", [columns])
        case "attn_qkv.weight":
            return affine("linear_attn.in_proj_qkv.weight", [.untileRows(headDim: g.valueHeadDim, skipRows: qkRows)])
        case "attn_gate.weight":
            return affine("linear_attn.in_proj_z.weight", [.untileRows(headDim: g.valueHeadDim, skipRows: 0)])
        case "ssm_alpha.weight":
            return affine("linear_attn.in_proj_a.weight", [.untileRows(headDim: 1, skipRows: 0)])
        case "ssm_beta.weight":
            return affine("linear_attn.in_proj_b.weight", [.untileRows(headDim: 1, skipRows: 0)])
        case "ssm_out.weight":
            return affine("linear_attn.out_proj.weight", [.untileColumns(headDim: g.valueHeadDim)])
        case "ssm_a":
            // A vector: one "row" per head once read as [heads, 1].
            return bf16("linear_attn.A_log", [columns], [.untileColumns(headDim: 1), .logOfNegated])
        case "ssm_dt.bias":
            return bf16("linear_attn.dt_bias", [columns], [.untileColumns(headDim: 1)])
        case "ssm_conv1d.weight":
            return bf16("linear_attn.conv1d.weight", [rows, columns, 1],
                        [.untileRows(headDim: g.valueHeadDim, skipRows: qkRows)])
        case "ssm_norm.weight": return bf16("linear_attn.norm.weight", [columns])
        case "ffn_gate_inp.weight": return bf16("mlp.gate.weight", [rows, columns])
        case "ffn_gate_inp_shexp.weight": return bf16("mlp.shared_expert_gate.weight", [1, columns])
        case "ffn_gate_shexp.weight": return affine("mlp.shared_expert.gate_proj.weight")
        case "ffn_up_shexp.weight": return affine("mlp.shared_expert.up_proj.weight")
        case "ffn_down_shexp.weight": return affine("mlp.shared_expert.down_proj.weight")
        case "ffn_gate_exps.weight": return try experts("gate")
        case "ffn_up_exps.weight": return try experts("up")
        case "ffn_down_exps.weight": return try experts("down")
        default: throw GGUFImportError.unknownTensor(tensor.name)
        }
    }

    /// Applies `transforms` to a row-major `rows` x `columns` matrix.
    /// lint:allow-long one switch over every transform.
    static func apply(_ transforms: [GGUFImportTensor.Transform], to values: inout [Float],
                      rows: Int, columns: Int, geometry: GGUFLinearAttentionGeometry?) throws {
        for transform in transforms {
            switch transform {
            case .transpose:
                let source = values
                for r in 0..<rows { for c in 0..<columns { values[c * rows + r] = source[r * columns + c] } }
                continue
            case .transposeReversedTaps:
                let source = values
                for channel in 0..<rows {
                    for tap in 0..<columns {
                        values[(columns - 1 - tap) * rows + channel] = source[channel * columns + tap]
                    }
                }
                continue
            case .logOfNegated:
                for index in values.indices {
                    guard values[index] < 0 else {
                        throw GGUFImportError.mismatch("ssm_a holds \(values[index]); -exp(A_log) is always negative")
                    }
                    values[index] = log(-values[index])
                }
                continue
            default:
                break
            }
            guard let g = geometry else {
                throw GGUFImportError.mismatch("value-head untiling needs the linear-attention geometry")
            }
            switch transform {
            case .untileRows(let headDim, let skipRows):
                let heads = (rows - skipRows) / headDim
                guard heads == g.valueHeads, (rows - skipRows) % headDim == 0 else {
                    throw GGUFImportError.mismatch("\(rows - skipRows) value rows are not \(g.valueHeads) heads of \(headDim)")
                }
                let source = values
                for i in 0..<g.tiling {
                    for k in 0..<g.keyHeads {
                        let from = (skipRows + (i * g.keyHeads + k) * headDim) * columns
                        let to = (skipRows + (k * g.tiling + i) * headDim) * columns
                        values.replaceSubrange(to..<(to + headDim * columns),
                                               with: source[from..<(from + headDim * columns)])
                    }
                }
            case .untileColumns(let headDim):
                guard columns == g.valueHeads * headDim else {
                    throw GGUFImportError.mismatch("\(columns) columns are not \(g.valueHeads) heads of \(headDim)")
                }
                let source = values
                for row in 0..<rows {
                    let r = row * columns
                    for i in 0..<g.tiling {
                        for k in 0..<g.keyHeads {
                            let from = r + (i * g.keyHeads + k) * headDim
                            let to = r + (k * g.tiling + i) * headDim
                            for d in 0..<headDim { values[to + d] = source[from + d] }
                        }
                    }
                }
            default:
                break
            }
        }
    }
}
