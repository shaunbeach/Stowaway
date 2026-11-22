import Foundation

/// Inkling 2 family knowledge (Inkling 2 Mini): the tensor-name contract of the
/// installed `.gturbo`.
///
/// Inkling 2 Mini uses:
/// - 24 physical layers: prelude (0-5), looped core (6-17 executed 3 passes), coda (18-23).
/// - 128 routed experts per MoE layer (top-8 routed, router bias). No shared experts.
/// - Factorized attention projections: wq_du, wr_du, wk_dv, wv_dv, wo_ud, gate_attn.
/// - Attention short convolutions (attn_sconv, k_sconv, v_sconv) and MLP short convolution (mlp_sconv).
/// - Relative position attention projections (rel_logits_proj) with L2 clipping (q_l2_clip, rel_l2_clip).
/// - Learned attention sink projection (attn_sink_proj).
/// - Recurrent controllers on looped layers 6-17 for cross-pass state updates.
/// - Attention residual connections (attn_res) across layers.
extension TensorSchema {
    private static func inklingLayer(_ layer: Int, _ suffix: String) -> String {
        "model.layers.\(layer).\(suffix)"
    }

    public static let inkling2 = TensorSchema(
        embedding: "model.embed_tokens.weight",
        lmHead: "lm_head.weight",
        finalNorm: "model.norm.weight",
        qProj: { inklingLayer($0, "self_attn.wq_du.weight") },
        kProj: { inklingLayer($0, "self_attn.wk_dv.weight") },
        vProj: { inklingLayer($0, "self_attn.wv_dv.weight") },
        oProj: { inklingLayer($0, "self_attn.wo_ud.weight") },
        router: { inklingLayer($0, "mlp.gate.weight") },
        sharedExpertGate: { _ in "inkling2.has_no_shared_expert" },
        sharedExpertUp: { _ in "inkling2.has_no_shared_expert" },
        sharedExpertDown: { _ in "inkling2.has_no_shared_expert" },
        sharedExpertScalarGate: { _ in "inkling2.has_no_shared_expert" },
        inputNorm: { layer in
            let isFull = (layer % 6 == 5)
            return isFull ? inklingLayer(layer, "q_input_norm.weight") : inklingLayer(layer, "input_layernorm.weight")
        },
        postAttnNorm: { inklingLayer($0, "post_attention_layernorm.weight") },
        qNorm: { inklingLayer($0, "self_attn.q_norm.weight") },
        kNorm: { inklingLayer($0, "self_attn.k_norm.weight") },
        gdnQKV: { _ in "inkling2.has_no_gdn" },
        gdnZ: { _ in "inkling2.has_no_gdn" },
        gdnA: { _ in "inkling2.has_no_gdn" },
        gdnB: { _ in "inkling2.has_no_gdn" },
        gdnOut: { _ in "inkling2.has_no_gdn" },
        gdnConv: { _ in "inkling2.has_no_gdn" },
        gdnALog: { _ in "inkling2.has_no_gdn" },
        gdnDtBias: { _ in "inkling2.has_no_gdn" },
        gdnNorm: { _ in "inkling2.has_no_gdn" },
        shortConvInProj: { _ in "inkling2.has_no_short_conv_in_proj" },
        shortConvOutProj: { _ in "inkling2.has_no_short_conv_out_proj" },
        shortConvKernel: { inklingLayer($0, "attn_sconv.weight") },
        routerExpertBias: { inklingLayer($0, "mlp.expert_bias") },
        softmaxOffset: { _ in "inkling2.has_no_softmax_offset" }
    )
}

/// Specialized tensor roles for Inkling 2 Mini's looped attention & controllers.
public enum Inkling2Tensors {
    public static func rProj(_ layer: Int) -> String {
        "model.layers.\(layer).self_attn.wr_du.weight"
    }

    public static func gateAttn(_ layer: Int) -> String {
        "model.layers.\(layer).self_attn.gate_attn.weight"
    }

    public static func attnSinkProj(_ layer: Int) -> String {
        "model.layers.\(layer).self_attn.attn_sink_proj.weight"
    }

    public static func qL2Clip(_ layer: Int) -> String {
        "model.layers.\(layer).self_attn.q_l2_clip.scale"
    }

    public static func relL2Clip(_ layer: Int) -> String {
        "model.layers.\(layer).self_attn.rel_l2_clip.scale"
    }

    public static func relLogitsProj(_ layer: Int) -> String {
        "model.layers.\(layer).self_attn.rel_logits_proj.proj"
    }

    public static func kSConv(_ layer: Int) -> String {
        "model.layers.\(layer).self_attn.k_sconv.weight"
    }

    public static func vSConv(_ layer: Int) -> String {
        "model.layers.\(layer).self_attn.v_sconv.weight"
    }

    public static func mlpSConv(_ layer: Int) -> String {
        "model.layers.\(layer).mlp_sconv.weight"
    }

    public static func controllerDown(_ layer: Int, _ role: String) -> String {
        "model.layers.\(layer).controllers.\(role).down_weight"
    }

    public static func controllerForget(_ layer: Int, _ role: String) -> String {
        "model.layers.\(layer).controllers.\(role).forget_weight"
    }

    public static func controllerGain(_ layer: Int, _ role: String) -> String {
        "model.layers.\(layer).controllers.\(role).gain_weight"
    }

    public static func attnResAttnQuery(_ index: Int) -> String {
        "model.attn_res.attn_queries.\(index)"
    }

    public static func attnResMlpQuery(_ index: Int) -> String {
        "model.attn_res.mlp_queries.\(index)"
    }

    public static let attnResOutputQuery = "model.attn_res.output_query"
    public static let middleCycleCrossPassQueries = "model.middle_cycle_cross_pass_queries"
    public static let middleCycleCrossPassKVQueries = "model.middle_cycle_cross_pass_kv_queries"
}
