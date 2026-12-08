import Foundation
import Testing
import TinyTitanFormat

@testable import TinyTitanRepackCore

/// A toy Qwen4 (`qwen4exp`) GGUF run through the real converter: four layers
/// (three DeltaNet, one full attention), the PLE block on layer 1, an MTP
/// block past the trunk and an IQ4_NL n-gram table, with llama.cpp's fused
/// tensors (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`,
/// `ffn_gate_up_exps`). Every row of a fused source carries its own index as
/// its value, so a split at the wrong row or a missed untiling reads as the
/// wrong number rather than as plausible noise.
@Suite struct GGUFQwen4ExpImportTests {
    typealias Writer = GGUFGemma4ImportTests.Writer
    static let hidden = 64, layers = 4, experts = 4, ffn = 64, vocab = 16
    static let hc = 4, lowRank = 64, heads = 2, kvHeads = 1, headDim = 64
    static let indexerHeads = 2, indexerDim = 64
    static let keyHeads = 2, valueHeads = 4, gdnDim = 32
    static let tableRowDim = 32, tableRows = 16
    static let headSizes: [Int64] = [5, 7]
    static var hcDim: Int { hc * hidden }
    static var qkRows: Int { 2 * keyHeads * gdnDim }
    static var qkvRows: Int { qkRows + valueHeads * gdnDim }
    static var zRows: Int { valueHeads * gdnDim }

    static func i64s(_ w: inout Writer, _ k: String, _ v: [Int64]) {
        w.metadata.append((k, 9, Writer.le(UInt32(11)) + Writer.le(UInt64(v.count)) + v.flatMap { Writer.le($0) }))
    }

    /// Row r of a `rows` x `columns` F32 matrix holds r + column / 4096.
    static func indexed(_ rows: Int, _ columns: Int, base: Float = 0) -> [UInt8] {
        GGUFGemma4ImportTests.f32((0..<(rows * columns)).map { base + Float($0 / columns) + Float($0 % columns) / 4096 })
    }

    /// The table's bytes at `blockBytes` per 32 values (IQ4_NL's 18 unless given).
    static func table(blockBytes: Int = 18) -> [UInt8] {
        (0..<(tableRows * tableRowDim / 32 * blockBytes)).map { UInt8(truncatingIfNeeded: $0 &* 37 &+ 11) }
    }

    /// The fixture with its n-gram table in `type`, at `blockBytes` per 32 values.
    static func model(tableType type: GGUFType, blockBytes: Int) throws -> Writer {
        var w = model()
        let index = try #require(w.tensors.firstIndex { $0.name == "per_layer_token_embd.weight" })
        w.tensors[index].type = type.rawValue
        w.tensors[index].data = table(blockBytes: blockBytes)
        return w
    }

    /// lint:allow-long one fixture: every tensor the architecture has.
    static func model() -> Writer {
        var w = Writer()
        w.string("general.architecture", "qwen4exp")
        let a = "qwen4exp."
        for (k, v) in [("embedding_length", hidden), ("block_count", layers + 1), ("nextn_predict_layers", 1),
                       ("expert_count", experts), ("expert_used_count", 2), ("expert_feed_forward_length", ffn),
                       ("attention.head_count", heads), ("attention.head_count_kv", kvHeads),
                       ("attention.key_length", headDim), ("ssm.group_count", keyHeads),
                       ("ssm.time_step_rank", valueHeads), ("ssm.state_size", gdnDim),
                       ("ssm.inner_size", valueHeads * gdnDim), ("hyper_connection.count", hc),
                       ("hyper_connection.low_rank", lowRank), ("attention.indexer.head_count", indexerHeads),
                       ("attention.indexer.key_length", indexerDim), ("attention.indexer.top_k", 32),
                       ("ple.ngram_size", 3), ("ple.heads_per_ngram", 1), ("ple.conv_kernel", 4),
                       ("ple.eos_token_id", 15)] {
            w.u32(a + k, UInt32(v))
        }
        w.u32s(a + "ple.layers", [1])
        i64s(&w, a + "ple.layer_multipliers", [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071])
        i64s(&w, a + "ple.head_offsets", [0, 5])
        i64s(&w, a + "ple.head_vocab_sizes", headSizes)
        let f32 = GGUFType.f32.rawValue, q8 = GGUFType.q8_0.rawValue
        func add(_ name: String, _ dims: [Int], _ data: [UInt8], _ type: UInt32 = GGUFType.f32.rawValue) {
            w.tensors.append((name, dims.map(UInt64.init), type, data))
        }
        func vector(_ n: Int, _ base: Float) -> [UInt8] { GGUFGemma4ImportTests.f32((0..<n).map { base + Float($0) / 64 }) }
        add("token_embd.weight", [hidden, vocab], indexed(vocab, hidden))
        add("output.weight", [hidden, vocab], indexed(vocab, hidden))
        add("output_hc_norm.weight", [hidden, hc], vector(hcDim, 1))
        add("output_hc_down.weight", [hcDim, lowRank], indexed(lowRank, hcDim))
        add("output_hc_up.weight", [lowRank, hcDim], indexed(hcDim, lowRank))
        add("per_layer_token_embd.weight", [tableRowDim, tableRows], table(), GGUFType.iq4NL.rawValue)
        for layer in 0..<layers {
            let p = "blk.\(layer)."
            for module in ["attn", "ffn"] {
                add(p + "hc_\(module)_norm.weight", [hidden, hc], vector(hcDim, 1))
                add(p + "hc_\(module)_up.weight", [lowRank, hcDim], indexed(hcDim, lowRank))
                add(p + "hc_\(module)_down_inject.weight", [hcDim, lowRank + hc], indexed(lowRank + hc, hcDim))
            }
            if layer == 3 {
                add(p + "attn_q.weight", [hidden, 2 * heads * headDim], indexed(2 * heads * headDim, hidden))
                add(p + "attn_k.weight", [hidden, kvHeads * headDim], indexed(kvHeads * headDim, hidden))
                add(p + "attn_v.weight", [hidden, kvHeads * headDim], indexed(kvHeads * headDim, hidden))
                add(p + "attn_output.weight", [heads * headDim, hidden], indexed(hidden, heads * headDim))
                add(p + "attn_q_norm.weight", [headDim], vector(headDim, 1))
                add(p + "attn_k_norm.weight", [headDim], vector(headDim, 1))
                add(p + "indexer.q_proj.weight", [hidden, indexerHeads * indexerDim], indexed(indexerHeads * indexerDim, hidden))
                add(p + "indexer.k_proj.weight", [hidden, indexerDim], indexed(indexerDim, hidden))
                add(p + "indexer.q_norm.weight", [indexerDim], vector(indexerDim, 1))
                add(p + "indexer.k_norm.weight", [indexerDim], vector(indexerDim, 1))
            } else {
                add(p + "attn_qkv_gate.weight", [hidden, qkvRows + zRows], indexed(qkvRows + zRows, hidden))
                add(p + "ssm_beta_alpha.weight", [hidden, 2 * valueHeads], indexed(2 * valueHeads, hidden))
                add(p + "ssm_a", [valueHeads], GGUFGemma4ImportTests.f32((0..<valueHeads).map { -Float($0 + 1) }))
                add(p + "ssm_dt.bias", [valueHeads], vector(valueHeads, 0))
                add(p + "ssm_conv1d.weight", [4, qkvRows], indexed(qkvRows, 4))
                add(p + "ssm_norm.weight", [gdnDim], vector(gdnDim, 1))
                add(p + "ssm_out.weight", [valueHeads * gdnDim, hidden], indexed(hidden, valueHeads * gdnDim))
            }
            add(p + "ffn_gate_inp.weight", [hidden, experts], indexed(experts, hidden))
            add(p + "ffn_gate_inp_shexp.weight", [hidden], vector(hidden, 0))
            add(p + "ffn_gate_shexp.weight", [hidden, ffn], indexed(ffn, hidden))
            add(p + "ffn_up_shexp.weight", [hidden, ffn], indexed(ffn, hidden))
            add(p + "ffn_down_shexp.weight", [ffn, hidden], indexed(hidden, ffn))
            add(p + "ffn_gate_up_exps.weight", [hidden, 2 * ffn, experts],
                GGUFGemma4ImportTests.q8(blocks: experts * 2 * ffn * (hidden / 32), seed: 40 + layer), q8)
            add(p + "ffn_down_exps.weight", [ffn, hidden, experts],
                GGUFGemma4ImportTests.q8(blocks: experts * hidden * (ffn / 32), seed: 50 + layer), q8)
            if layer == 1 {
                add(p + "ple_key.weight", [hidden, hcDim], indexed(hcDim, hidden))
                add(p + "ple_value.weight", [hidden, hidden], indexed(hidden, hidden))
                for norm in ["key", "query", "conv"] { add(p + "ple_norm_\(norm).weight", [hidden, hc], vector(hcDim, 1)) }
                add(p + "ple_conv1d.weight", [4, 1, hcDim], indexed(hcDim, 4))
            }
        }
        add("blk.\(layers).nextn.enorm.weight", [hidden], vector(hidden, 1), f32)
        return w
    }

    static var config: [String: Any] { [
        "model_type": "qwen4_moe",
        "text_config": [
            "hidden_size": hidden, "num_hidden_layers": layers, "num_experts": experts,
            "num_experts_per_tok": 2, "moe_intermediate_size": ffn, "num_attention_heads": heads,
            "num_key_value_heads": kvHeads, "head_dim": headDim, "linear_num_key_heads": keyHeads,
            "linear_num_value_heads": valueHeads, "linear_key_head_dim": gdnDim, "vocab_size": vocab,
            "hc_count": hc, "hc_lowrank": lowRank, "indexer_n_heads": indexerHeads,
            "indexer_head_dim": indexerDim, "indexer_budget": 32, "ngram_size": 3, "heads_per_ngram": 1,
            "ple_conv_kernel_size": 4, "ple_layer_ids": [2],
        ] as [String: Any],
    ] }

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

    static func bf16(_ data: Data) -> [Float] {
        data.withUnsafeBytes { raw in
            (0..<(raw.count / 2)).map { Float(bitPattern: UInt32(raw.loadUnaligned(fromByteOffset: $0 * 2, as: UInt16.self)) << 16) }
        }
    }

    /// Row r's first value of an 8-bit affine tensor (codes, then bf16 scales and biases).
    static func affineFirstColumn(_ tensors: [String: (dtype: String, shape: [Int], data: Data)], _ name: String) -> [Float] {
        let stem = String(name.dropLast(".weight".count))
        let codes = tensors[name]!, scales = bf16(tensors[stem + ".scales"]!.data), biases = bf16(tensors[stem + ".biases"]!.data)
        let rows = codes.shape[0], columns = codes.shape[1] * 4, groups = columns / 64
        return (0..<rows).map { r in Float(codes.data[r * columns]) * scales[r * groups] + biases[r * groups] }
    }

    /// The source row each output row came from, for a value-head untiling of
    /// heads of `headDim` rows after `skip` rows (GGUF head i*Hk+k is HF head k*r+i).
    static func untiledSource(rows: Int, headDim: Int, skip: Int) -> [Int] {
        let tiling = valueHeads / keyHeads
        return (0..<rows).map { row in
            guard row >= skip else { return row }
            let head = (row - skip) / headDim, within = (row - skip) % headDim
            let (k, i) = (head / tiling, head % tiling)
            return skip + (i * keyHeads + k) * headDim + within
        }
    }

    @Test func splitsTheFusedTensorsAndUntilesTheValueHeads() throws {
        let dir = try GGUFGemma4ImportTests.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let (staging, result) = try Self.convert(Self.model(), in: dir)
        let t = try GGUFGemma4ImportTests.stagedTensors(staging)
        let l0 = "model.language_model.layers.0."

        // qkv then z, each untiled within itself. The 8-bit bias is bf16, so a
        // row index past 256 comes back within 2; a wrong split or a missed
        // untiling moves a row by 32 or more.
        func rowsMatch(_ got: [Float], _ want: [Int]) -> Bool {
            got.count == want.count && zip(got, want).allSatisfy { abs($0 - Float($1)) <= 2 }
        }
        let qkv = Self.affineFirstColumn(t, l0 + "linear_attn.in_proj_qkv.weight")
        #expect(rowsMatch(qkv, Self.untiledSource(rows: Self.qkvRows, headDim: Self.gdnDim, skip: Self.qkRows)))
        let z = Self.affineFirstColumn(t, l0 + "linear_attn.in_proj_z.weight")
        #expect(rowsMatch(z, Self.untiledSource(rows: Self.zRows, headDim: Self.gdnDim, skip: 0).map { $0 + Self.qkvRows }))

        // beta then alpha, bf16, one row a head.
        let b = Self.bf16(t[l0 + "linear_attn.in_proj_b.weight"]!.data)
        let aRows = Self.bf16(t[l0 + "linear_attn.in_proj_a.weight"]!.data)
        let perHead = Self.untiledSource(rows: Self.valueHeads, headDim: 1, skip: 0)
        #expect((0..<Self.valueHeads).map { Int(b[$0 * Self.hidden]) } == perHead)
        #expect((0..<Self.valueHeads).map { Int(aRows[$0 * Self.hidden]) } == perHead.map { $0 + Self.valueHeads })

        // The low-rank rows, then the four inject rows.
        for module in ["attn", "mlp"] {
            let stem = l0 + "\(module)_hyper_connection."
            let down = Self.affineFirstColumn(t, stem + "input_mix_weight_down.weight").map { Int($0.rounded()) }
            #expect(down == Array(0..<Self.lowRank))
            let inject = t[stem + "block_inject_weight.weight"]!
            #expect(inject.shape == [Self.hc, Self.hcDim])
            let injectValues = Self.bf16(inject.data)
            let injectRows: [Int] = (0..<Self.hc).map { Int(injectValues[$0 * Self.hcDim]) }
            #expect(injectRows == Array(Self.lowRank..<(Self.lowRank + Self.hc)))
            #expect(t[stem + "hc_norm"]!.shape == [Self.hcDim])
        }

        // A_log back from -exp(A_log), per head untiled.
        let aLog = Self.bf16(t[l0 + "linear_attn.A_log"]!.data)
        #expect(zip(aLog, perHead).allSatisfy { abs($0 - log(Float($1 + 1))) < 0.01 })

        // Gate and up out of the fused experts, each in its own name.
        #expect(t[l0 + "mlp.switch_mlp.gate_proj.weight"]!.shape == [Self.experts, Self.ffn, Self.hidden / 32 * 34 / 4])
        #expect(t[l0 + "mlp.switch_mlp.up_proj.weight"] != nil)
        #expect(result.skippedTensors == ["blk.4.nextn.enorm.weight"])
    }

    @Test func installsTheRuntimeNamesAndTheTable() throws {
        let dir = try GGUFGemma4ImportTests.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let (staging, _) = try Self.convert(Self.model(), in: dir)
        let t = try GGUFGemma4ImportTests.stagedTensors(staging)
        let names = Set(t.keys)
        for name in ["model.language_model.embed_tokens.weight", "lm_head.weight",
                     "model.language_model.hyper_connection_mixer.hc_norm",
                     "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
                     "model.language_model.layers.3.self_attn.indexer.index_q_proj.weight",
                     "model.language_model.layers.3.self_attn.indexer.q_layernorm",
                     "model.language_model.layers.3.self_attn.q_norm",
                     "model.language_model.layers.1.ple.key_proj.weight",
                     "model.language_model.layers.1.ple.value_proj.weight",
                     "model.language_model.layers.1.ple.norm_conv",
                     "model.language_model.layers.1.ple.conv1d",
                     "model.language_model.layers.0.linear_attn.conv1d.weight",
                     "model.language_model.layers.0.mlp.shared_expert_gate.weight"] {
            #expect(names.contains(name), "\(name) missing")
        }
        #expect(t["model.language_model.layers.1.ple.conv1d"]!.shape == [Self.hcDim, 4])
        #expect(t["model.language_model.layers.0.linear_attn.conv1d.weight"]!.shape == [Self.qkvRows, 4, 1])
        #expect(!names.contains { $0.contains("per_layer_token_embd") || $0.contains("nextn") })

        let table = try Data(contentsOf: staging.appendingPathComponent("ngram_table.bin"))
        #expect([UInt8](table) == Self.table())
        let constants = try JSONSerialization.jsonObject(
            with: Data(contentsOf: staging.appendingPathComponent("ple_constants.json"))) as! [String: Any]
        #expect(constants["table_dtype"] as? String == "iq4_nl")
        #expect(constants["ple_head_dim"] as? Int == Self.tableRowDim)
        #expect(constants["ple_n_heads"] as? Int == 2)
        #expect(constants["ngram_heads_vocab_sizes"] as? [Int] == [5, 7])
        #expect(constants["layer_multipliers"] as? [Int] == [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071])

        let quant = (try JSONSerialization.jsonObject(
            with: Data(contentsOf: staging.appendingPathComponent("config.json"))) as! [String: Any])["quantization"] as! [String: Any]
        #expect((quant["model.language_model.layers.0.linear_attn.in_proj_qkv"] as? [String: Any])?["bits"] as? Int == 8)
        #expect(quant["model.language_model.layers.0.linear_attn.in_proj_a"] == nil, "a/b stay bf16")
        #expect((quant["model.language_model.layers.0.mlp.switch_mlp.gate_proj"] as? [String: Any])?["mode"] as? String == "gguf_q8_0")
    }

    /// ISTA-DASLab's `ngram/…-Q8_0.gguf` and Unsloth's `engram/` tables: the
    /// blocks are copied as they are and `table_dtype` names the format.
    @Test func installsAQ8_0OrQ5_1TableAsItIs() throws {
        for (type, blockBytes, dtype) in [(GGUFType.q8_0, 34, "q8_0"), (GGUFType.q5_1, 24, "q5_1")] {
            let dir = try GGUFGemma4ImportTests.temporaryDirectory()
            defer { try? FileManager.default.removeItem(at: dir) }
            let (staging, _) = try Self.convert(Self.model(tableType: type, blockBytes: blockBytes), in: dir)
            let table = try Data(contentsOf: staging.appendingPathComponent("ngram_table.bin"))
            #expect([UInt8](table) == Self.table(blockBytes: blockBytes), "\(dtype)")
            let constants = try JSONSerialization.jsonObject(
                with: Data(contentsOf: staging.appendingPathComponent("ple_constants.json"))) as! [String: Any]
            #expect(constants["table_dtype"] as? String == dtype)
        }
    }

    @Test func refusesATableTheRuntimeCannotGather() throws {
        let dir = try GGUFGemma4ImportTests.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let w = try Self.model(tableType: .q4_0, blockBytes: 18)
        #expect(throws: GGUFImportError.self) { _ = try Self.convert(w, in: dir) }
    }

    @Test func refusesATableThatHeadsAddressPast() throws {
        var w = Self.model()
        w.metadata.removeAll { $0.0 == "qwen4exp.ple.head_vocab_sizes" || $0.0 == "qwen4exp.ple.head_offsets" }
        Self.i64s(&w, "qwen4exp.ple.head_offsets", [0, 9])
        Self.i64s(&w, "qwen4exp.ple.head_vocab_sizes", [9, 9])
        let dir = try GGUFGemma4ImportTests.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        #expect(throws: GGUFImportError.self) { _ = try Self.convert(w, in: dir) }
    }
}
