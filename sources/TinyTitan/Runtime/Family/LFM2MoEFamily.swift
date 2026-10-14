import Foundation

/// LiquidAI LFM2 MoE family knowledge (LFM2.5-24B-A2B): the tensor-name
/// contract of the installed `.gturbo`.
///
/// `tools/prepare_lfm2.py` writes the checkpoint under the
/// `language_model.model.layers.N.*` prefix the repacker classifies, renaming
/// LFM2's roles to the shared ones where the computation is the same
/// (`operator_norm` -> `input_layernorm`, `ffn_norm` ->
/// `post_attention_layernorm`, `out_proj` -> `o_proj`, `q/k_layernorm` ->
/// `q/k_norm`, `embedding_norm` -> the final `norm`, `feed_forward` -> `mlp`).
/// The short convolution and the router's selection bias keep roles of their
/// own.
///
/// The two leading layers' dense SwiGLU is spelled through the shared-expert
/// roles, as the dense Qwen 3.5 family does: that is the stage the runner
/// executes it with. The routed layers have no shared expert, and the runner
/// never asks for one there (`ArchConfig.layerRunsSharedStage`). The GDN roles
/// point at names that cannot exist.
extension TensorSchema {
    private static func lfmLayer(_ layer: Int, _ suffix: String) -> String {
        "language_model.model.layers.\(layer).\(suffix)"
    }

    static let lfm2moe = TensorSchema(
        embedding: "language_model.model.embed_tokens.weight",
        // Tied: the head is the embedding matrix.
        lmHead: "language_model.model.embed_tokens.weight",
        finalNorm: "language_model.model.norm.weight",
        qProj: { lfmLayer($0, "self_attn.q_proj.weight") },
        kProj: { lfmLayer($0, "self_attn.k_proj.weight") },
        vProj: { lfmLayer($0, "self_attn.v_proj.weight") },
        oProj: { lfmLayer($0, "self_attn.o_proj.weight") },
        router: { lfmLayer($0, "mlp.gate.weight") },
        sharedExpertGate: { lfmLayer($0, "mlp.gate_proj.weight") },
        sharedExpertUp: { lfmLayer($0, "mlp.up_proj.weight") },
        sharedExpertDown: { lfmLayer($0, "mlp.down_proj.weight") },
        sharedExpertScalarGate: { _ in "lfm2moe.has_no_shared_expert_gate" },
        inputNorm: { lfmLayer($0, "input_layernorm.weight") },
        postAttnNorm: { lfmLayer($0, "post_attention_layernorm.weight") },
        qNorm: { lfmLayer($0, "self_attn.q_norm.weight") },
        kNorm: { lfmLayer($0, "self_attn.k_norm.weight") },
        gdnQKV: { _ in "lfm2moe.has_no_gdn.in_proj_qkv" },
        gdnZ: { _ in "lfm2moe.has_no_gdn.in_proj_z" },
        gdnA: { _ in "lfm2moe.has_no_gdn.in_proj_a" },
        gdnB: { _ in "lfm2moe.has_no_gdn.in_proj_b" },
        gdnOut: { _ in "lfm2moe.has_no_gdn.out_proj" },
        gdnConv: { _ in "lfm2moe.has_no_gdn.conv1d" },
        gdnALog: { _ in "lfm2moe.has_no_gdn.A_log" },
        gdnDtBias: { _ in "lfm2moe.has_no_gdn.dt_bias" },
        gdnNorm: { _ in "lfm2moe.has_no_gdn.norm" },
        shortConvInProj: { lfmLayer($0, "conv.in_proj.weight") },
        shortConvOutProj: { lfmLayer($0, "conv.out_proj.weight") },
        shortConvKernel: { lfmLayer($0, "conv.conv1d.weight") },
        routerExpertBias: { lfmLayer($0, "mlp.expert_bias") })
}
