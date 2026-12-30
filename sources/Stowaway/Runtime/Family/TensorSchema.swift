import Foundation

/// Maps a model family's logical tensor roles to its on-disk tensor names.
///
/// One schema value per `ModelFamily`, defined in that family's file in this
/// directory. `Model`'s accessors resolve names through the schema, so
/// supporting a family with different naming (or extra roles) means adding a
/// schema — never editing shared accessors. Roles a family does not have are
/// simply absent from its schema file; asking `Model` for them fails at the
/// resident-index lookup with the exact missing name, which is the error a
/// misconfigured install should produce.
public struct TensorSchema: Sendable {
    /// Per-layer roles shared by the current families. Extend by adding
    /// closures here with a default that mirrors the Qwen3.5-MoE names, and
    /// override in the family file that differs.
    public let embedding: String
    public let lmHead: String
    public let finalNorm: String
    public let qProj: @Sendable (Int) -> String
    public let kProj: @Sendable (Int) -> String
    public let vProj: @Sendable (Int) -> String
    public let oProj: @Sendable (Int) -> String
    public let router: @Sendable (Int) -> String
    public let sharedExpertGate: @Sendable (Int) -> String
    public let sharedExpertUp: @Sendable (Int) -> String
    public let sharedExpertDown: @Sendable (Int) -> String
    public let sharedExpertScalarGate: @Sendable (Int) -> String
    public let inputNorm: @Sendable (Int) -> String
    public let postAttnNorm: @Sendable (Int) -> String
    // Per-head attention norms and the gated-DeltaNet bundle. The GDN
    // suffixes happen to match across today's families, but the attention
    // norms do not (`q_norm.weight` against `q_norm`), so all of them resolve
    // per family rather than by prefixing a shared tail.
    public let qNorm: @Sendable (Int) -> String
    public let kNorm: @Sendable (Int) -> String
    public let gdnQKV: @Sendable (Int) -> String
    public let gdnZ: @Sendable (Int) -> String
    public let gdnA: @Sendable (Int) -> String
    public let gdnB: @Sendable (Int) -> String
    public let gdnOut: @Sendable (Int) -> String
    public let gdnConv: @Sendable (Int) -> String
    public let gdnALog: @Sendable (Int) -> String
    public let gdnDtBias: @Sendable (Int) -> String
    public let gdnNorm: @Sendable (Int) -> String
    /// Gemma's dual-branch FFN roles; nil for every family without one.
    public let sandwich: SandwichRoles?
    /// LFM2's short-convolution block (mask-3 layers) and the router's
    /// selection bias. Families without them resolve to names that cannot
    /// exist, so a stray read fails at the index lookup with the name.
    public let shortConvInProj: @Sendable (Int) -> String
    public let shortConvOutProj: @Sendable (Int) -> String
    public let shortConvKernel: @Sendable (Int) -> String
    public let routerExpertBias: @Sendable (Int) -> String
    /// Flint learned attention sink per-head softmax offset logits.
    public let softmaxOffset: @Sendable (Int) -> String

    /// The tensors of a sandwich-norm layer (`ArchConfig.ffnSandwichNorms`):
    /// a norm on the attention output before the residual add, separate
    /// pre-norms for the dense and routed branches, a post-norm on each branch
    /// and one on their sum, the router's input scale and per-expert scale,
    /// and the scalar the whole layer output is multiplied by.
    public struct SandwichRoles: Sendable {
        public let preFFN: @Sendable (Int) -> String
        public let preFFN2: @Sendable (Int) -> String
        public let postFFN1: @Sendable (Int) -> String
        public let postFFN2: @Sendable (Int) -> String
        public let postFFN: @Sendable (Int) -> String
        public let routerScale: @Sendable (Int) -> String
        public let routerPerExpertScale: @Sendable (Int) -> String
        public let layerScalar: @Sendable (Int) -> String
    }

    public init(embedding: String,
                lmHead: String,
                finalNorm: String,
                qProj: @escaping @Sendable (Int) -> String,
                kProj: @escaping @Sendable (Int) -> String,
                vProj: @escaping @Sendable (Int) -> String,
                oProj: @escaping @Sendable (Int) -> String,
                router: @escaping @Sendable (Int) -> String,
                sharedExpertGate: @escaping @Sendable (Int) -> String,
                sharedExpertUp: @escaping @Sendable (Int) -> String,
                sharedExpertDown: @escaping @Sendable (Int) -> String,
                sharedExpertScalarGate: @escaping @Sendable (Int) -> String,
                inputNorm: @escaping @Sendable (Int) -> String,
                postAttnNorm: @escaping @Sendable (Int) -> String,
                qNorm: @escaping @Sendable (Int) -> String,
                kNorm: @escaping @Sendable (Int) -> String,
                gdnQKV: @escaping @Sendable (Int) -> String,
                gdnZ: @escaping @Sendable (Int) -> String,
                gdnA: @escaping @Sendable (Int) -> String,
                gdnB: @escaping @Sendable (Int) -> String,
                gdnOut: @escaping @Sendable (Int) -> String,
                gdnConv: @escaping @Sendable (Int) -> String,
                gdnALog: @escaping @Sendable (Int) -> String,
                gdnDtBias: @escaping @Sendable (Int) -> String,
                gdnNorm: @escaping @Sendable (Int) -> String,
                sandwich: SandwichRoles? = nil,
                shortConvInProj: @escaping @Sendable (Int) -> String = { _ in "no_short_conv.in_proj" },
                shortConvOutProj: @escaping @Sendable (Int) -> String = { _ in "no_short_conv.out_proj" },
                shortConvKernel: @escaping @Sendable (Int) -> String = { _ in "no_short_conv.conv1d" },
                routerExpertBias: @escaping @Sendable (Int) -> String = { _ in "no_router.expert_bias" },
                softmaxOffset: @escaping @Sendable (Int) -> String = { _ in "no_softmax_offset" }) {
        self.sandwich = sandwich
        self.shortConvInProj = shortConvInProj
        self.shortConvOutProj = shortConvOutProj
        self.shortConvKernel = shortConvKernel
        self.routerExpertBias = routerExpertBias
        self.softmaxOffset = softmaxOffset
        self.embedding = embedding
        self.lmHead = lmHead
        self.finalNorm = finalNorm
        self.qProj = qProj
        self.kProj = kProj
        self.vProj = vProj
        self.oProj = oProj
        self.router = router
        self.sharedExpertGate = sharedExpertGate
        self.sharedExpertUp = sharedExpertUp
        self.sharedExpertDown = sharedExpertDown
        self.sharedExpertScalarGate = sharedExpertScalarGate
        self.inputNorm = inputNorm
        self.postAttnNorm = postAttnNorm
        self.qNorm = qNorm
        self.kNorm = kNorm
        self.gdnQKV = gdnQKV
        self.gdnZ = gdnZ
        self.gdnA = gdnA
        self.gdnB = gdnB
        self.gdnOut = gdnOut
        self.gdnConv = gdnConv
        self.gdnALog = gdnALog
        self.gdnDtBias = gdnDtBias
        self.gdnNorm = gdnNorm
    }

    public static func schema(for family: ModelFamily) -> TensorSchema {
        switch family {
        case .qwen36: return .qwen36
        case .qwen36MTP: return .qwen36MTP
        case .qwen38flash: return .qwen38flash
        case .qwen38flashMTP: return .qwen38flashMTP
        case .qwen35Dense: return .qwen35Dense
        case .gemma4: return .gemma4
        case .lfm2moe: return .lfm2moe
        case .flint: return .flint
        case .maxwell: return .maxwell
        case .inkling2: return .inkling2
        }
    }
}
