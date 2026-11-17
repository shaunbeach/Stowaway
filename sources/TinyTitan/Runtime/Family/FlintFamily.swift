import Foundation

/// RecursiveSI Flint family knowledge (Flint 40B-A2.5B): the tensor-name
/// contract of the installed `.gturbo`.
///
/// Flint uses standard HuggingFace/Safetensors naming (`model.layers.N.*`),
/// an untied lm_head, learned attention sink softmax offsets
/// (`self_attn.softmax_offset`), an ungated shared expert on MoE layers
/// (`mlp.shared_expert.*_proj.weight`) and dense SwiGLU on layers 0-1
/// (`mlp.*_proj.weight`), unshifted RMSNorms, and router expert bias.
extension TensorSchema {
    private static func flintLayer(_ layer: Int, _ suffix: String) -> String {
        "model.layers.\(layer).\(suffix)"
    }

    public static let flint = TensorSchema(
        embedding: "model.embed_tokens.weight",
        lmHead: "lm_head.weight",
        finalNorm: "model.norm.weight",
        qProj: { flintLayer($0, "self_attn.q_proj.weight") },
        kProj: { flintLayer($0, "self_attn.k_proj.weight") },
        vProj: { flintLayer($0, "self_attn.v_proj.weight") },
        oProj: { flintLayer($0, "self_attn.o_proj.weight") },
        router: { flintLayer($0, "mlp.gate.weight") },
        sharedExpertGate: { layer in
            layer < 2 ? flintLayer(layer, "mlp.gate_proj.weight")
                      : flintLayer(layer, "mlp.shared_expert.gate_proj.weight")
        },
        sharedExpertUp: { layer in
            layer < 2 ? flintLayer(layer, "mlp.up_proj.weight")
                      : flintLayer(layer, "mlp.shared_expert.up_proj.weight")
        },
        sharedExpertDown: { layer in
            layer < 2 ? flintLayer(layer, "mlp.down_proj.weight")
                      : flintLayer(layer, "mlp.shared_expert.down_proj.weight")
        },
        sharedExpertScalarGate: { _ in "flint.has_no_shared_expert_scalar_gate" },
        inputNorm: { flintLayer($0, "input_layernorm.weight") },
        postAttnNorm: { flintLayer($0, "post_attention_layernorm.weight") },
        qNorm: { flintLayer($0, "self_attn.q_norm.weight") },
        kNorm: { flintLayer($0, "self_attn.k_norm.weight") },
        gdnQKV: { _ in "flint.has_no_gdn" },
        gdnZ: { _ in "flint.has_no_gdn" },
        gdnA: { _ in "flint.has_no_gdn" },
        gdnB: { _ in "flint.has_no_gdn" },
        gdnOut: { _ in "flint.has_no_gdn" },
        gdnConv: { _ in "flint.has_no_gdn" },
        gdnALog: { _ in "flint.has_no_gdn" },
        gdnDtBias: { _ in "flint.has_no_gdn" },
        gdnNorm: { _ in "flint.has_no_gdn" },
        shortConvInProj: { _ in "flint.has_no_short_conv" },
        shortConvOutProj: { _ in "flint.has_no_short_conv" },
        shortConvKernel: { _ in "flint.has_no_short_conv" },
        routerExpertBias: { flintLayer($0, "mlp.expert_bias") },
        softmaxOffset: { flintLayer($0, "self_attn.softmax_offset") }
    )
}
