import Foundation

/// Maxwell family knowledge (Maxwell-V1-Flash): the tensor-name contract of the
/// installed `.gturbo`.
///
/// Maxwell uses standard HuggingFace/Safetensors naming (`model.layers.N.*`),
/// an untied lm_head, an ungated shared expert on MoE layers 3-44
/// (`mlp.shared_expert.*_proj.weight`), dense SwiGLU on layers 0-2
/// (`mlp.*_proj.weight`), unshifted RMSNorms, router expert bias, and
/// Manifold Hyper-Connections (mHC).
extension TensorSchema {
    private static func maxwellLayer(_ layer: Int, _ suffix: String) -> String {
        "model.layers.\(layer).\(suffix)"
    }

    public static let maxwell = TensorSchema(
        embedding: "model.embed_tokens.weight",
        lmHead: "lm_head.weight",
        finalNorm: "model.norm.weight",
        qProj: { maxwellLayer($0, "self_attn.q_proj.weight") },
        kProj: { maxwellLayer($0, "self_attn.k_proj.weight") },
        vProj: { maxwellLayer($0, "self_attn.v_proj.weight") },
        oProj: { maxwellLayer($0, "self_attn.o_proj.weight") },
        router: { maxwellLayer($0, "mlp.gate.weight") },
        sharedExpertGate: { layer in
            layer < 3 ? maxwellLayer(layer, "mlp.gate_proj.weight")
                      : maxwellLayer(layer, "mlp.shared_expert.gate_proj.weight")
        },
        sharedExpertUp: { layer in
            layer < 3 ? maxwellLayer(layer, "mlp.up_proj.weight")
                      : maxwellLayer(layer, "mlp.shared_expert.up_proj.weight")
        },
        sharedExpertDown: { layer in
            layer < 3 ? maxwellLayer(layer, "mlp.down_proj.weight")
                      : maxwellLayer(layer, "mlp.shared_expert.down_proj.weight")
        },
        sharedExpertScalarGate: { _ in "maxwell.has_no_shared_expert_scalar_gate" },
        inputNorm: { maxwellLayer($0, "input_layernorm.weight") },
        postAttnNorm: { maxwellLayer($0, "post_attention_layernorm.weight") },
        qNorm: { maxwellLayer($0, "self_attn.q_norm.weight") },
        kNorm: { maxwellLayer($0, "self_attn.k_norm.weight") },
        gdnQKV: { _ in "maxwell.has_no_gdn" },
        gdnZ: { _ in "maxwell.has_no_gdn" },
        gdnA: { _ in "maxwell.has_no_gdn" },
        gdnB: { _ in "maxwell.has_no_gdn" },
        gdnOut: { _ in "maxwell.has_no_gdn" },
        gdnConv: { _ in "maxwell.has_no_gdn" },
        gdnALog: { _ in "maxwell.has_no_gdn" },
        gdnDtBias: { _ in "maxwell.has_no_gdn" },
        gdnNorm: { _ in "maxwell.has_no_gdn" },
        shortConvInProj: { _ in "maxwell.has_no_short_conv" },
        shortConvOutProj: { _ in "maxwell.has_no_short_conv" },
        shortConvKernel: { _ in "maxwell.has_no_short_conv" },
        routerExpertBias: { maxwellLayer($0, "mlp.expert_bias") },
        softmaxOffset: { _ in "maxwell.has_no_softmax_offset" }
    )
}

/// Roles Maxwell-V1-Flash has for Manifold Hyper-Connections (mHC).
public enum MaxwellTensors {
    private static func layer(_ l: Int, _ suffix: String) -> String {
        "model.layers.\(l).\(suffix)"
    }

    public static func attnMapping(_ l: Int) -> String {
        layer(l, "self_attn_hyper_connection.mapping_proj.weight")
    }
    public static func attnAlpha(_ l: Int) -> String {
        layer(l, "self_attn_hyper_connection.alpha")
    }
    public static func attnBias(_ l: Int) -> String {
        layer(l, "self_attn_hyper_connection.bias")
    }

    public static func mlpMapping(_ l: Int) -> String {
        layer(l, "mlp_hyper_connection.mapping_proj.weight")
    }
    public static func mlpAlpha(_ l: Int) -> String {
        layer(l, "mlp_hyper_connection.alpha")
    }
    public static func mlpBias(_ l: Int) -> String {
        layer(l, "mlp_hyper_connection.bias")
    }

    public static let hcHeadFn = "model.hc_head.hc_head_fn"
    public static let hcHeadBase = "model.hc_head.hc_head_base"
    public static let hcHeadScale = "model.hc_head.hc_head_scale"
}

