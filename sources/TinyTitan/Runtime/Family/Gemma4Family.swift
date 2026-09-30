import Foundation

/// Gemma 4 26B-A4B family knowledge: the tensor-name contract of the `.gturbo`
/// TurboFieldfare's repacker writes (`language_model.model.*`). The dense MLP
/// that runs beside the experts fills the shared-expert roles; the head is
/// tied to the embedding; full-attention layers carry no `v_proj` (K = V).
extension TensorSchema {
    private static func gemmaLayer(_ layer: Int, _ suffix: String) -> String {
        "language_model.model.layers.\(layer).\(suffix)"
    }

    /// Gemma has no gated-DeltaNet layers, so those roles name tensors that
    /// cannot exist; asking for one fails at the index lookup with its name.
    private static func absent(_ layer: Int, _ role: String) -> String {
        gemmaLayer(layer, "(no \(role) in gemma4)")
    }

    static let gemma4 = TensorSchema(
        embedding: "language_model.model.embed_tokens.weight",
        lmHead: "language_model.model.embed_tokens.weight",
        finalNorm: "language_model.model.norm.weight",
        qProj: { gemmaLayer($0, "self_attn.q_proj.weight") },
        kProj: { gemmaLayer($0, "self_attn.k_proj.weight") },
        vProj: { gemmaLayer($0, "self_attn.v_proj.weight") },
        oProj: { gemmaLayer($0, "self_attn.o_proj.weight") },
        router: { gemmaLayer($0, "router.proj.weight") },
        sharedExpertGate: { gemmaLayer($0, "mlp.gate_proj.weight") },
        sharedExpertUp: { gemmaLayer($0, "mlp.up_proj.weight") },
        sharedExpertDown: { gemmaLayer($0, "mlp.down_proj.weight") },
        sharedExpertScalarGate: { absent($0, "shared-expert gate") },
        inputNorm: { gemmaLayer($0, "input_layernorm.weight") },
        postAttnNorm: { gemmaLayer($0, "post_attention_layernorm.weight") },
        qNorm: { gemmaLayer($0, "self_attn.q_norm.weight") },
        kNorm: { gemmaLayer($0, "self_attn.k_norm.weight") },
        gdnQKV: { absent($0, "linear attention") },
        gdnZ: { absent($0, "linear attention") },
        gdnA: { absent($0, "linear attention") },
        gdnB: { absent($0, "linear attention") },
        gdnOut: { absent($0, "linear attention") },
        gdnConv: { absent($0, "linear attention") },
        gdnALog: { absent($0, "linear attention") },
        gdnDtBias: { absent($0, "linear attention") },
        gdnNorm: { absent($0, "linear attention") },
        sandwich: SandwichRoles(
            preFFN: { gemmaLayer($0, "pre_feedforward_layernorm.weight") },
            preFFN2: { gemmaLayer($0, "pre_feedforward_layernorm_2.weight") },
            postFFN1: { gemmaLayer($0, "post_feedforward_layernorm_1.weight") },
            postFFN2: { gemmaLayer($0, "post_feedforward_layernorm_2.weight") },
            postFFN: { gemmaLayer($0, "post_feedforward_layernorm.weight") },
            routerScale: { gemmaLayer($0, "router.scale") },
            routerPerExpertScale: { gemmaLayer($0, "router.per_expert_scale") },
            layerScalar: { gemmaLayer($0, "layer_scalar") }))
}
