import Foundation

/// A tiny random-weight `qwen4_exp` checkpoint in the converter's output form
/// (an MLX snapshot plus `ple_constants.json` and `ngram_table.bin`), at any
/// geometry, for driving the repacker, verifier, loader and runner end to end.
///
/// Tensor names and roles are the real checkpoint's (every name in
/// `qwen38_tensor_names.txt`, layers 0-3); shapes follow
/// `tools/qwen38_reference.py`; per-tensor widths follow the installed
/// Flash-Next manifest (embedding, head, router and shared-expert gate at 8
/// bits, the rest at 4). Values are bounded -- scales ~0.01, norms ~1 -- so a
/// forward pass stays finite and the test can say so. There is no numeric
/// reference: this catches geometry assumptions, not wrong math.
struct Qwen4ExpSyntheticModel {
    var hidden: Int
    var layers: Int = 4
    var heads: Int
    var kvHeads: Int = 2
    var headDim: Int = 256
    var vocab: Int = 1024
    var experts: Int
    var topK: Int
    var moeIntermediate: Int = 64
    var sharedIntermediate: Int = 64
    var gdnKHeads: Int = 16
    var gdnVHeads: Int
    var gdnHeadDim: Int = 128
    var hcCount: Int = 4
    var hcLowRank: Int
    var indexerHeads: Int = 4
    var indexerHeadDim: Int = 128
    var indexerBudget: Int = 2048
    var indexerRatio: Int = 4
    var ngramSize: Int = 3
    var headsPerNgram: Int = 8
    /// Write the n-gram table as IQ4_NL blocks (`table_dtype: iq4_nl`), as a
    /// GGUF import installs Qwen4's; needs `pleHeadDim` a multiple of 32.
    var iq4NLTable = false
    /// Width of every tensor but the routed experts' (which stay at 4 bits):
    /// 8 is the UD installs' layout, whose resident projections run the 8-bit
    /// vectorized GEMVs.
    var residentBits = 4
    let groupSize = 64
    let convKernel = 4

    var hcDim: Int { hidden * hcCount }
    var pleHeads: Int { (ngramSize - 1) * headsPerNgram }
    /// The checkpoint's PLE embedding is as wide as the model.
    var pleHeadDim: Int { hidden / pleHeads }
    var qkvDim: Int { 2 * gdnKHeads * gdnHeadDim + gdnVHeads * gdnHeadDim }
    func isFull(_ layer: Int) -> Bool { (layer + 1) % 4 == 0 }

    /// The leaked Qwen4-35B-A3B's ratios (16 heads, 256 experts top-8, 32
    /// DeltaNet V heads) at a test-sized width.
    static func qwen4At35BRatios(indexerBudget: Int = 2048) -> Self {
        Self(hidden: 256, heads: 16, experts: 256, topK: 8, gdnVHeads: 32, hcLowRank: 64,
             indexerBudget: indexerBudget)
    }

    /// Flash-Next's ratios (24 heads, 512 experts top-10, 48 V heads), a width
    /// (320) that is a multiple of 64 but not of 128 or 256.
    static func flashNextRatios(indexerBudget: Int = 2048) -> Self {
        Self(hidden: 320, heads: 24, experts: 512, topK: 10, gdnVHeads: 48, hcLowRank: 128,
             indexerBudget: indexerBudget)
    }

    // MARK: - Writing

    typealias Tensor = (name: String, dtype: String, shape: [Int], bytes: [UInt8])

    func write(to dir: String, seed: UInt64 = 0x51E4_0E59) throws {
        try? FileManager.default.removeItem(atPath: dir)
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        var rng = Rng(state: seed)
        var t: [Tensor] = []
        let p = "model.language_model."

        func q(_ name: String, _ outer: [Int], _ inner: Int, bits: Int? = nil) {
            let bits = bits ?? (name.contains("switch_mlp") ? 4 : residentBits)
            t.append(contentsOf: Self.quantized(name, outer: outer, inner: inner, bits: bits,
                                                groupSize: groupSize, rng: &rng))
        }
        func f(_ name: String, _ shape: [Int], around center: Float, spread: Float) {
            t.append(Self.bf16(name, shape: shape, center: center, spread: spread, rng: &rng))
        }
        func hc(_ prefix: String, inject: Bool) {
            f(prefix + "hc_norm", [hcDim], around: 1, spread: 0.1)
            q(prefix + "input_mix_weight_down", [hcLowRank], hcDim)
            q(prefix + "input_mix_weight_up", [hcDim], hcLowRank)
            if inject { q(prefix + "block_inject_weight", [hcCount], hcDim) }
        }

        q(p + "embed_tokens", [vocab], hidden, bits: 8)
        q("lm_head", [vocab], hidden, bits: 8)
        hc(p + "hyper_connection_mixer.", inject: false)
        for l in 0..<layers {
            let lp = p + "layers.\(l)."
            hc(lp + "attn_hyper_connection.", inject: true)
            hc(lp + "mlp_hyper_connection.", inject: true)
            if isFull(l) {
                q(lp + "self_attn.q_proj", [2 * heads * headDim], hidden)
                q(lp + "self_attn.k_proj", [kvHeads * headDim], hidden)
                q(lp + "self_attn.v_proj", [kvHeads * headDim], hidden)
                q(lp + "self_attn.o_proj", [hidden], heads * headDim)
                f(lp + "self_attn.q_norm", [headDim], around: 1, spread: 0.1)
                f(lp + "self_attn.k_norm", [headDim], around: 1, spread: 0.1)
                q(lp + "self_attn.indexer.index_q_proj", [indexerHeads * indexerHeadDim], hidden)
                q(lp + "self_attn.indexer.index_k_proj", [indexerHeadDim], hidden)
                f(lp + "self_attn.indexer.q_layernorm", [indexerHeadDim], around: 1, spread: 0.1)
                f(lp + "self_attn.indexer.k_layernorm", [indexerHeadDim], around: 1, spread: 0.1)
            } else {
                q(lp + "linear_attn.in_proj_qkv", [qkvDim], hidden)
                q(lp + "linear_attn.in_proj_z", [gdnVHeads * gdnHeadDim], hidden)
                q(lp + "linear_attn.in_proj_a", [gdnVHeads], hidden)
                q(lp + "linear_attn.in_proj_b", [gdnVHeads], hidden)
                f(lp + "linear_attn.conv1d.weight", [qkvDim, convKernel, 1], around: 0, spread: 0.3)
                f(lp + "linear_attn.A_log", [gdnVHeads], around: 0, spread: 0.5)
                f(lp + "linear_attn.dt_bias", [gdnVHeads], around: 0, spread: 0.5)
                f(lp + "linear_attn.norm.weight", [gdnHeadDim], around: 1, spread: 0.1)
                q(lp + "linear_attn.out_proj", [hidden], gdnVHeads * gdnHeadDim)
            }
            q(lp + "mlp.gate", [experts], hidden, bits: 8)
            q(lp + "mlp.shared_expert_gate", [1], hidden, bits: 8)
            q(lp + "mlp.shared_expert.gate_proj", [sharedIntermediate], hidden)
            q(lp + "mlp.shared_expert.up_proj", [sharedIntermediate], hidden)
            q(lp + "mlp.shared_expert.down_proj", [hidden], sharedIntermediate)
            q(lp + "mlp.switch_mlp.gate_proj", [experts, moeIntermediate], hidden)
            q(lp + "mlp.switch_mlp.up_proj", [experts, moeIntermediate], hidden)
            q(lp + "mlp.switch_mlp.down_proj", [experts, hidden], moeIntermediate)
            if l == 1 {   // ple_layer_ids [2] is 1-based
                q(lp + "ple.key_proj", [hcDim], hidden)
                q(lp + "ple.value_proj", [hidden], hidden)
                f(lp + "ple.norm_key", [hcDim], around: 1, spread: 0.1)
                f(lp + "ple.norm_query", [hcDim], around: 1, spread: 0.1)
                f(lp + "ple.norm_conv", [hcDim], around: 1, spread: 0.1)
                f(lp + "ple.conv1d", [hcDim, convKernel], around: 0, spread: 0.3)
            }
        }

        let shard = "model-00001-of-00001.safetensors"
        try Self.writeShard(path: dir + "/" + shard, tensors: t)
        try json(["metadata": ["format": "mlx"],
                  "weight_map": Dictionary(uniqueKeysWithValues: t.map { ($0.name, shard) })],
                 to: dir + "/model.safetensors.index.json")
        try json(config(eightBit: t.map(\.name)), to: dir + "/config.json")
        for name in ["tokenizer.json", "tokenizer_config.json"] {
            try Data(#"{"version":"1.0"}"#.utf8).write(to: URL(fileURLWithPath: dir + "/" + name))
        }
        try writePLE(to: dir, rng: &rng)
    }

    private func config(eightBit names: [String]) -> [String: Any] {
        var quant: [String: Any] = ["bits": 4, "group_size": groupSize, "mode": "affine"]
        for name in names where name.hasSuffix(".weight") {
            let base = String(name.dropLast(".weight".count))
            if base.hasSuffix("embed_tokens") || base == "lm_head"
                || base.hasSuffix(".mlp.gate") || base.hasSuffix(".mlp.shared_expert_gate")
                || (residentBits == 8 && !base.contains("switch_mlp")) {
                quant[base] = ["bits": 8, "group_size": groupSize]
            }
        }
        let text: [String: Any] = [
            "hidden_size": hidden, "num_hidden_layers": layers, "num_attention_heads": heads,
            "num_key_value_heads": kvHeads, "head_dim": headDim, "vocab_size": vocab,
            "num_experts": experts, "num_experts_per_tok": topK,
            "moe_intermediate_size": moeIntermediate,
            "shared_expert_intermediate_size": sharedIntermediate,
            "linear_num_key_heads": gdnKHeads, "linear_num_value_heads": gdnVHeads,
            "linear_key_head_dim": gdnHeadDim, "linear_value_head_dim": gdnHeadDim,
            "linear_conv_kernel_dim": convKernel, "hc_count": hcCount, "hc_lowrank": hcLowRank,
            "indexer_n_heads": indexerHeads, "indexer_kv_heads": 1,
            "indexer_head_dim": indexerHeadDim, "indexer_budget": indexerBudget,
            "indexer_compress_ratio": indexerRatio, "ple_layer_ids": [2], "ple_embed_dim": hidden,
            "ple_conv_kernel_size": convKernel, "ngram_size": ngramSize,
            "ngram_vocab_size_base": 1000, "heads_per_ngram": headsPerNgram,
            "make_ngram_vocab_size_divisible_by": 128, "hidden_act": "silu",
            "output_gate_type": "sigmoid", "tie_word_embeddings": false, "norm_topk_prob": true,
            "rms_norm_eps": 1e-6,
            "layer_types": (0..<layers).map { isFull($0) ? "full_attention" : "linear_attention" },
            "rope_parameters": ["rope_theta": 10_000_000.0, "partial_rotary_factor": 0.25],
        ]
        return ["architectures": ["Qwen4ExpForCausalLM"], "model_type": "qwen4_exp",
                "quantization": quant, "text_config": text]
    }

    /// Hash constants in the converter's form (distinct primes per head,
    /// cumulative offsets) and an fp16 table of exactly that many rows.
    private func writePLE(to dir: String, rng: inout Rng) throws {
        var primes: [Int] = []
        var n = 1000
        while primes.count < pleHeads {
            n += 1
            if (2..<n).allSatisfy({ n % $0 != 0 || $0 * $0 > n }) { primes.append(n) }
        }
        var offsets: [Int] = []
        var total = 0
        for p in primes { offsets.append(total); total += p }
        try json(["layer_multipliers": [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]
                    .prefix(ngramSize).map { $0 },
                  "ngram_heads_offsets": offsets, "ngram_heads_vocab_sizes": primes,
                  "eos_token_id": vocab - 1, "ngram_size": ngramSize,
                  "heads_per_ngram": headsPerNgram, "ple_n_heads": pleHeads,
                  "ple_head_dim": pleHeadDim, "table_file": "ngram_table.bin",
                  "table_dtype": iq4NLTable ? "iq4_nl" : "float16"],
                 to: dir + "/ple_constants.json")
        if iq4NLTable {
            precondition(pleHeadDim % 32 == 0, "IQ4_NL rows are whole 32-value blocks")
            // Per block an fp16 scale (levels reach +-127, so ~0.0008 keeps
            // values near +-0.1) and sixteen bytes of random 4-bit indices.
            var blocks: [UInt8] = []
            blocks.reserveCapacity(total * pleHeadDim / 32 * 18)
            for _ in 0..<(total * pleHeadDim / 32) {
                let scale = Float16(0.0005 + rng.uniform() * 0.0005).bitPattern
                blocks += [UInt8(scale & 0xFF), UInt8(scale >> 8)]
                for _ in 0..<16 { blocks.append(UInt8(truncatingIfNeeded: rng.next())) }
            }
            try Data(blocks).write(to: URL(fileURLWithPath: dir + "/ngram_table.bin"))
            return
        }
        var table = [UInt8](repeating: 0, count: total * pleHeadDim * 2)
        table.withUnsafeMutableBytes { raw in
            let halves = raw.bindMemory(to: Float16.self)
            for i in 0..<halves.count { halves[i] = Float16(rng.uniform() * 0.2 - 0.1) }
        }
        try Data(table).write(to: URL(fileURLWithPath: dir + "/ngram_table.bin"))
    }

    private func json(_ object: Any, to path: String) throws {
        try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
            .write(to: URL(fileURLWithPath: path))
    }

    // MARK: - Tensors

    struct Rng {
        var state: UInt64
        mutating func next() -> UInt64 {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }
        mutating func uniform() -> Float { Float(next() >> 40) / Float(1 << 24) }
    }

    static func bf16Bytes(_ values: [Float]) -> [UInt8] {
        var out = [UInt8](); out.reserveCapacity(values.count * 2)
        for v in values {
            let bits = UInt16(truncatingIfNeeded: v.bitPattern >> 16)
            out.append(UInt8(bits & 0xFF)); out.append(UInt8(bits >> 8))
        }
        return out
    }

    static func bf16(_ name: String, shape: [Int], center: Float, spread: Float,
                     rng: inout Rng) -> Tensor {
        let values = (0..<shape.reduce(1, *)).map { _ in center + (rng.uniform() * 2 - 1) * spread }
        return (name, "BF16", shape, bf16Bytes(values))
    }

    /// MLX affine layout: packed u32 weights `[outer..., inner*bits/32]`, BF16
    /// scales and biases `[outer..., inner/groupSize]`. Scales are small and
    /// biases centre each group, so a dequantized row is ~N(0, 0.05).
    static func quantized(_ name: String, outer: [Int], inner: Int, bits: Int, groupSize: Int,
                          rng: inout Rng) -> [Tensor] {
        precondition(inner % groupSize == 0, "\(name): \(inner) % \(groupSize)")
        let words = outer.reduce(1, *) * inner * bits / 32
        var w = [UInt8](repeating: 0, count: words * 4)
        for i in 0..<w.count { w[i] = UInt8(truncatingIfNeeded: rng.next()) }
        let groups = outer.reduce(1, *) * inner / groupSize
        let maxQ = Float((1 << bits) - 1)
        var scales: [Float] = [], biases: [Float] = []
        for _ in 0..<groups {
            let s = (0.5 + rng.uniform()) * 0.1 / maxQ
            scales.append(s); biases.append(-s * maxQ / 2)
        }
        let side = outer + [inner / groupSize]
        return [(name + ".weight", "U32", outer + [inner * bits / 32], w),
                (name + ".scales", "BF16", side, bf16Bytes(scales)),
                (name + ".biases", "BF16", side, bf16Bytes(biases))]
    }

    static func writeShard(path: String, tensors: [Tensor]) throws {
        var header: [String: Any] = ["__metadata__": ["format": "mlx"]]
        var offset = 0
        for t in tensors {
            header[t.name] = ["dtype": t.dtype, "shape": t.shape,
                              "data_offsets": [offset, offset + t.bytes.count]]
            offset += t.bytes.count
        }
        var head = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        while head.count % 8 != 0 { head.append(0x20) }
        var file = Data()
        withUnsafeBytes(of: UInt64(head.count).littleEndian) { file.append(contentsOf: $0) }
        file.append(head)
        for t in tensors { file.append(contentsOf: t.bytes) }
        try file.write(to: URL(fileURLWithPath: path))
    }
}
