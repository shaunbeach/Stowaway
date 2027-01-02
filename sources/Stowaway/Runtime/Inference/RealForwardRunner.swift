import Foundation
import StowawayFormat
import Metal

public enum RDAdvicePolicyMode: String, Codable, Sendable, Equatable {
    case `default`
    case off
    case bounded
    case adaptive

    public static func parse(_ raw: String?) -> RDAdvicePolicyMode {
        switch raw?.lowercased() {
        case "off", "none", "disabled":
            return .off
        case "bounded":
            return .bounded
        case "adaptive":
            return .adaptive
        default:
            return .default
        }
    }
}

public struct RDAdviceAdaptivePolicyConfig: Sendable, Equatable {
    public var missCap: Int
    public var byteCap: UInt64
    public var slowCallNanos: UInt64

    public init(missCap: Int,
                byteCap: UInt64,
                slowCallNanos: UInt64) {
        self.missCap = missCap
        self.byteCap = byteCap
        self.slowCallNanos = slowCallNanos
    }

    public static let conservative = RDAdviceAdaptivePolicyConfig(
        missCap: 12,
        byteCap: 384 * 1_048_576,
        slowCallNanos: 1_000_000)
}

struct RDAdviceAdaptivePolicyState: Sendable, Equatable {
    var config: RDAdviceAdaptivePolicyConfig
    var skipUntilPosition: Int = -1
    var recentSlowCallNanos: UInt64 = 0

    init(config: RDAdviceAdaptivePolicyConfig = .conservative) {
        self.config = config
    }

    mutating func reset() {
        skipUntilPosition = -1
        recentSlowCallNanos = 0
    }

    func shouldSkip(position: Int,
                    requestedMisses: Int,
                    estimatedBytes: UInt64,
                    canOverlapUsefulGPUWork: Bool) -> Bool {
        position <= skipUntilPosition ||
        !canOverlapUsefulGPUWork ||
        requestedMisses > config.missCap ||
        estimatedBytes > config.byteCap
    }

    mutating func update(after result: ExpertIOAdviceResult,
                                position: Int) {
        recentSlowCallNanos = max(recentSlowCallNanos, result.maxCallNanos)
        if result.maxCallNanos >= config.slowCallNanos {
            skipUntilPosition = max(skipUntilPosition, position)
        }
    }
}

/// Compatible Qwen3.5-MoE real-forward decode pass.
///
/// Composes the production kernels against the `.gturbo` model:
///
///   embed_lookup_int4(token) * sqrt(H)
///   for L in 0..<40:
///     a = rmsnorm_bf16w(h, input_layernorm)
///     Q = q_proj(a)    K = k_proj(a)    V = v_proj(a)
///     per-head q/k_norm (bf16w)
///     NeoX RoPE on Q + K (full-attention layers; linear layers use
///     Gated-DeltaNet recurrent state instead of K/V slots)
///     write K and V into the cache slots
///     attn = attention(scale, full causal)
///     attn = o_proj(attn)
///     h = h + rmsnorm_bf16w(attn, post_attention_layernorm)
///     h1 = rmsnorm_bf16w(h, pre_feedforward_layernorm)
///     h1 = SharedExpertInt8(h1)  // sigmoid-gated by shared_expert_gate
///     xr = rmsnorm_no_scale(h)
///     idx, w = router_topk(xr, effective_scale[L], per_expert_scale[L])
///     h2 = moe_fused_ffn_streamed_routed(h2, residual=h1, routedBlobs=fetch(idx), w)
///     h = h + h2
///     h = h * layer_scalar[L]
///   logits = DequantInt4GEMV(rmsnorm_bf16w(h, model.norm), lm_head^T)
///   // final softmax happens in the Sampler.
///
/// Direct against `Model`; this is the only production decode forward path.
internal enum PrefillProjectionFamily: Sendable, Equatable {
    case q
    case kv
    case o
}

internal enum PrefillProjectionDispatch: Sendable, Equatable {
    case repeatedGEMV
    case qmm
}

internal enum PrefillProjectionDispatchPolicy {
    static func selectedDispatch(for family: PrefillProjectionFamily,
                                 chunkTokens: Int) -> PrefillProjectionDispatch {
        guard chunkTokens >= 32 else {
            return .repeatedGEMV
        }
        switch family {
        case .q:
            return .repeatedGEMV
        case .kv, .o:
            return .qmm
        }
    }
}

/// unchecked-invariant: exclusively owned by one caller for its lifetime and
/// never shared. In the server it is a `private let` on the `ServerModelSession`
/// actor, so every entry point is already actor-isolated; the CLI and each
/// server model session drive one runner from a single task. Its ~19 mutable
/// properties are decode cursors and scratch handles with no internal locking,
/// so two concurrent callers would corrupt them -- the ownership is the whole
/// safety argument, not an implementation detail.
public final class RealForwardRunner: ChunkedPrefillRunner, ContextWindowReporting, ContinuableLogitProducer, @unchecked Sendable {
    struct LayerSharedExpertProjections {
        let gate: SharedExpertInt8Proj
        let up: SharedExpertInt8Proj
        let down: SharedExpertInt8Proj
        /// Qwen3.5-MoE [1, hidden] scalar gate on the shared expert branch.
        let scalarGate: TensorView?
    }

    let model: Model
    let ctx: MetalContext
    let kv: KVCacheManager?
    let cfg: ArchConfig
    /// How many independent sequences this runner's KV and GDN stores hold.
    /// One unless the server batches; `produce(…slot:)` selects the sequence.
    public let slots: Int
    /// Serializes forward steps so concurrent slots never share the runner's
    /// scratch. Held around each `produce`/`prefillChunked`, not across a whole
    /// generation.
    let forwardStepGate = ForwardStepGate()

    // Kernels
    let embedInt4: EmbedLookupInt4
    let affineEmbed: AffineQuantEmbeddingLookup?
    let rms: RMSNorm
    let int4: DequantInt4GEMV
    let affine: AffineQuantGEMV?
    /// Every affine dispatcher this model's roles need, by width. `int4` covers
    /// 4, which needs no entry here.
    let affineByWidth: [Int: AffineQuantGEMV]
    /// Vocabulary head GEMV, keyed off `lmHeadWeightBits` rather than the
    /// attention slot. Nil when the head is 4-bit.
    let affineHead: AffineQuantGEMV?
    let attention: Attention
    let kvQuantizer: KVCacheQuantizer?
    let shared: SharedExpertRuntime
    let moe: MoE
    let fusionHead: LMHeadChainInt4
    let fusedQKVGEMV: FusedQKVGEMV
    let fusedQRGGEMV: FusedQRGGEMV?
    let fusedQKVEpilogue: FusedQKVEpilogue
    /// Gemma 4 sandwich-norm fusions; nil for every other family.
    let fusedPostAttentionSetup: FusedPostAttentionSetup?
    let fusedLayerTail: FusedLayerTail?
    let prefillPostAttentionSetup: PrefillPostAttentionSetup?
    let prefillLayerTail: PrefillLayerTail?
    /// Each Gemma layer's output multiplier (`layer_scalar`), read once.
    let sandwichLayerScalars: [Float]

    // Qwen 3.6 kernels. Nil on architectures that never dispatch them.
    let elementwise: Elementwise?
    /// The Gated Residual, for families that carry one. Owns its own scratch,
    /// so a family without hyper-connections allocates nothing.
    /// Set by `STOWAWAY_ACT_DUMP`; nil disables every dump call site.
    let activationDumpDirectory: URL?
    /// Dumps recorded mid-layer, performed once the layer's work is awaited.
    /// The runner is single-flight per generation, so this needs no lock; it is
    /// only ever touched from the encoding task.
    var pendingDumps: [PendingActivationDump] = []
    /// DFlash shadow mode (`STOWAWAY_DFLASH_SHADOW`), nil when off.
    var dflashShadow: DFlashShadow?
    /// The multi-row verify pass's per-row buffers (RealForwardRunner+DFlashPass).
    var dflashPassRows: DFlashPassRows?
    /// Whether the multi-row pass stages linear layers with N-row
    /// projections: on under Tempo, off without it
    /// (`dflashPassStagedGDNDefault`; `STOWAWAY_DFLASH_PASS_GEMV` overrides,
    /// tests set it directly).
    public var dflashPassStagedGDN = false
    let hyperConnection: HyperConnection?
    let mhcKernels: MHCKernels?
    let mhcHPre: MTLBuffer?
    let mhcHPost: MTLBuffer?
    let mhcHRes: MTLBuffer?
    let mhcAggregated: MTLBuffer?
    let mhcPrefillHPre: MTLBuffer?
    let mhcPrefillHPost: MTLBuffer?
    let mhcPrefillHRes: MTLBuffer?
    let mhcPrefillAggregated: MTLBuffer?
    /// The n-gram (PLE) block, its row addressing, and the table it reads.
    /// All three or none: a family without PLE layers leaves them nil.
    /// The sparse-attention indexer, for families that have one. Nil leaves
    /// the runtime on dense attention, which is exact only inside
    /// `QSAExactness`'s window.
    let qsaIndexer: QSAIndexer?
    /// Elastic expert slots, when the server turned them on
    /// (`enableElasticExpertSlots`); see `RealForwardRunner+ElasticSlots`.
    var elasticSlots: ElasticExpertSlots?
    /// The loop adapter's kernels and weights when a core loop is on
    /// (STOWAWAY_LOOP_ADAPTER; see `CoreLoopAdapter`), else nil.
    let coreLoopKernels: CoreLoopKernels?
    /// The core-loop pass of the layer visit being encoded; 0 outside one.
    /// `stateLayer(_:)` reads it, so every K/V, indexer and recurrent-state
    /// access of a visit lands in that pass's copy.
    var coreLoopPass = 0
    let pleBlock: PLEBlock?
    let pleHash: PLEHash?
    let ngramTable: NgramTableReader?
    /// The current token and its predecessors, nearest first, as `PLEHash`
    /// wants them. Only `ngramSize` entries are ever consulted.
    var pleContext: [Int32] = []
    let gdn: GDN?
    let gdnState: GDNStateManager?
    let gdnSnapshotPrecision: GDNSnapshotPrecision
    /// LFM2's short-convolution kernel and per-sequence state, with the
    /// `[3 * D]` in_proj output and the gated `[D]` result as scratch. Nil
    /// for families without mask-3 layers.
    let shortConv: ShortConv?
    let shortConvState: ShortConvStateManager?
    let shortConvBCX: MTLBuffer?
    let shortConvY: MTLBuffer?
    let rope: RoPE?
    let int8ScalarGate: DequantInt8GEMV?
    /// Used instead of `int8ScalarGate` when the scalar gate was promoted to
    /// the checkpoint's bf16. Kept as a separate member rather than folded
    /// into SlotGEMV because the quantized one is built with decode-specific
    /// shapes that the generic wrapper does not carry.
    let bf16ScalarGate: BF16GEMV?
    /// Used for any resident projection whose tensor was promoted to the
    /// checkpoint's bf16. Held unconditionally: promotion is a property of the
    /// install, not of the family, and the pipeline costs nothing unused.
    let bf16Projection: BF16GEMV

    // Prefill kernels. These are initialized once per runner so the chunk path
    // cannot accidentally rebuild PSOs inside a per-layer loop.
    let prefillEmbed: PrefillEmbedLookupInt4
    let prefillRMS: PrefillRMSNorm
    let prefillQMM: PrefillInt4QMM
    let prefillMPPAffineInt4: MPPPrefillInt4QMM?
    /// Inkling 2's attention projections at their own width when a mixed
    /// build stores them wider than the manifest's attention slot (4-bit
    /// experts, 8-bit attention): `prefillMPPAffineInt4` is compiled for the
    /// slot's width, so without this every projection fell to the slower
    /// per-width paths. Nil for every other family and every uniform build.
    let prefillMPPAffineRoleWidth: MPPPrefillInt4QMM?
    let prefillQKVEpilogue: PrefillQKVEpilogue
    let prefillAttention: PrefillAttention
    let prefillRouter: PrefillRouter
    let prefillSharedExpert: PrefillSharedExpert
    let prefillGroupedMoE: PrefillGroupedRoutedMoE
    let prefillMoE: PrefillMoE
    let prefillFinalRowHead: PrefillFinalRowHeadInt4

    // Scratch — preallocated per spec'd D / F / vocab.
    let hidden: MTLBuffer        // [D] FP16
    let normed: MTLBuffer        // [D] FP16
    let attnOut: MTLBuffer       // [N_HEADS * head_dim] FP16
    let qScratch: MTLBuffer      // [N_HEADS * head_dim] FP16
    let kStage: MTLBuffer        // [max KV heads * head_dim] FP16, current token
    let vStage: MTLBuffer        // [max KV heads * head_dim] FP16, current token
    let oOut: MTLBuffer          // [D] FP16
    let h1Buf: MTLBuffer         // [D] FP16 (dense MLP output)
    let h2Buf: MTLBuffer         // [D] FP16 (routed output)
    let routedX: MTLBuffer       // [D] FP16 (pre_feedforward_layernorm_2 output)
    let denseX: MTLBuffer        // [D] FP16 (pre_feedforward_layernorm output)
    let denseScratchGate: MTLBuffer // [F=2112] FP16
    let denseScratchUp: MTLBuffer   // [F=2112] FP16
    let denseScratchAct: MTLBuffer  // [F=2112] FP16
    let routerInput: MTLBuffer   // [D] FP16 (rmsnorm_no_scale(h))
    let zeroResidual: MTLBuffer  // [D] FP16 zeros — for routed branch base
    let outIndices: MTLBuffer    // [topK] UInt32
    let outWeights: MTLBuffer    // [topK] FP16
    /// Trace-only next-layer router result. It is never read by inference.
    let prefetchPredictionIndices: MTLBuffer
    let prefetchPredictionWeights: MTLBuffer
    /// STOWAWAY_PROBE2_TRACE=1: a second probe scores layer L+2's router on the
    /// current residual, trace-only, to measure whether a two-layer-ahead
    /// prediction is accurate enough to widen the prefetch window.
    static let probe2TraceEnabled = ProcessInfo.processInfo.environment["STOWAWAY_PROBE2_TRACE"] == "1"
    let prefetchPrediction2Indices: MTLBuffer
    let prefetchPrediction2Weights: MTLBuffer
    var lastPredictedNext2Layer: [Int] = []
    // Persistent MoE scratch, allocated once; about 56 KiB at production shape.
    let moeActs: MTLBuffer       // [topK * FmoE] FP16
    /// Width-2 MTP verify scratch (B2 pair schedule): per-row activation and
    /// output buffers plus two persistent routed argument buffers, created on
    /// first verify. Per-row buffers are deliberately *separate allocations*,
    /// not offsets into one: Metal hazard tracking is whole-buffer, so a
    /// shared acts buffer would falsely serialize row 1's phase 1 behind
    /// row 0's phase 2 and cost real GPU concurrency. The rewrite-per-layer
    /// hazard on the argument buffers is safe because the pair schedule waits
    /// on each layer's routed command before the next layer re-encodes them.
    var verifyPairActs: [MTLBuffer] = []
    var verifyPairY: [MTLBuffer] = []
    var verifyPairArgBuffers: [MTLBuffer] = []
    let moeHitActiveSlots: MTLBuffer // [topK] UInt32
    let moeMissActiveSlots: MTLBuffer // [topK] UInt32
    let residencyHitCount: MTLBuffer
    let residencyHitPositions: MTLBuffer
    let residencyMissCount: MTLBuffer
    let residencyMissPositions: MTLBuffer
    let residencyMissExperts: MTLBuffer
    let residencyResolvedSlots: MTLBuffer
    let residencyResolvedGenerations: MTLBuffer
    let greedyTokenBuf: MTLBuffer // 4 B UInt32 fused-head output
    let verificationHidden: MTLBuffer // [2, D] FP16 shared readback
    let verificationLogits: MTLBuffer // [2, vocab] FP16 shared readback
    // Qwen 3.6 decode scratch (nil on architectures that never use it).
    let qPackedScratch: MTLBuffer?   // [2 * N_HEADS * head_dim] packed [q ; gate]
    let attnGateScratch: MTLBuffer?  // [N_HEADS * head_dim]
    let gdnQKVRaw: MTLBuffer?        // [qkvDim] raw in_proj_qkv output
    let gdnConvOut: MTLBuffer?       // [qkvDim] conv + SiLU output
    let gdnZ: MTLBuffer?             // [valueDim]
    let gdnA: MTLBuffer?             // [numVHeads]
    let gdnB: MTLBuffer?             // [numVHeads]
    let gdnY: MTLBuffer?             // [valueDim] delta-rule output
    let gdnOut: MTLBuffer?           // [valueDim] gated-norm output
    let sharedScalarGateBuf: MTLBuffer? // [1] shared-expert gate logit
    // Inkling 2 AttnRes, Gates & Looped Core
    let inklingAttnRes: Inkling2AttnRes?
    let inklingController: Inkling2Controller?
    let inklingBlocksBuffer: MTLBuffer? // [4 * D] FP16
    let inklingPrelude: MTLBuffer?      // [D] FP16
    let inklingBank: MTLBuffer?         // [D] FP16
    let inklingBankOut: MTLBuffer?      // [D] FP16
    let inklingMessages: MTLBuffer?     // [4 * D] FP16
    let inklingMixOut: MTLBuffer?       // [4 * D] FP16
    let inklingQIn: MTLBuffer?          // [D] FP16
    let inklingKIn: MTLBuffer?          // [D] FP16
    let inklingVIn: MTLBuffer?          // [D] FP16
    let inklingCtrlGateIn: MTLBuffer?   // [2 * D] FP16
    let inklingCtrlGateOut: MTLBuffer?  // [3 * 64] FP16
    let inklingCtrlRms: MTLBuffer?      // [6] FP32
    let inklingCtrlGainOut: MTLBuffer?  // [D] FP16
    let inklingCtrlForgetOut: MTLBuffer? // [D] FP16
    let inklingGPUSelectArgBufs: [MTLBuffer]
    let inklingGPUSelectStatusBufs: [MTLBuffer]
    let inklingGPUSelectOutBufs: [MTLBuffer]
    let inklingGhostRegretBuffer: MTLBuffer?
    let inklingMsgQueries: [MTLBuffer]  // 12 buffers of [4 * D] BF16
    let inklingAttn: Inkling2AttentionDecode?
    let inklingSConv: Inkling2SConv?
    let inklingR: MTLBuffer?
    let inklingSinks: MTLBuffer?
    let inklingGate: MTLBuffer?
    let inklingDynamicTaps: MTLBuffer?
    let inklingSConvState: MTLBuffer?
    /// Speculative checkpoint copy of `inklingSConvState` for Tempo Phase 3B
    /// selective exact rollback; nil unless `tempoMode && tempoRollback`.
    let inklingSConvSpeculativeState: MTLBuffer?
    /// Split-K decode attention scratch (`Inkling2AttentionDecode.splitPartialsBytes`).
    let inklingAttnPartials: MTLBuffer?
    /// Low-latency router and head waits for the Inkling decode loop (see
    /// `CompletionSpinner`); nil for other families or under
    /// `STOWAWAY_DECODE_WAIT=block`.
    let inklingSpinner: CompletionSpinner?
    /// Per layer: routed experts stored as NVFP4 (read by the NVFP4 kernels)
    /// rather than affine. From the manifest's per-tensor schemes.
    let routedExpertNVFP4: [Bool]
    /// Per layer: the GGUF block formats of routed experts installed from a
    /// GGUF (read by the `*_gguf_*` kernels), nil elsewhere.
    let routedExpertGGUF: [GGUFExpertFormats?]
    /// Buffers waited on through `inklingSpinner`, whose timestamps and error
    /// state are read once they are certainly complete.
    var inklingSpunBuffers: [(role: String, cb: MTLCommandBuffer)] = []
    /// The same low-latency wait in the shared decode loop, for the router
    /// readback of every layer and the head: hyper-connection families
    /// (Qwen4) by default, any family under `STOWAWAY_DECODE_WAIT=spin`,
    /// none under `block`. Keys are the layer index, plus `numLayers` for
    /// the head.
    let decodeSpinner: CompletionSpinner?
    /// Buffers waited on through `decodeSpinner`, settled at the next wait.
    var decodeSpunBuffers: [(role: String, cb: MTLCommandBuffer)] = []
    /// Single-CB tagged-atomic router + `MTLSharedEvent` MoE coordinator
    /// (`STOWAWAY_SINGLE_CB_MOE=1`, default on for eligible routed models).
    var singleCBController: SingleCBMoEController?
    /// Where the decode n-gram gather runs (`beginPLEGather`), and the one in
    /// flight.
    let pleGatherQueue = DispatchQueue(label: "stowaway.ple-gather", qos: .userInitiated)
    var pendingPLEGather: PLEGatherTicket?
    /// How long the current prefill chunk's n-gram layer waited for its rows.
    var plePrefillWaitNanos: UInt64 = 0
    // Inkling 2 Prefill Buffers
    var inklingPrefillChunkCapacity: Int = 0
    var inklingPrefillBlocks: MTLBuffer?
    var inklingPrefillPrelude: MTLBuffer?
    var inklingPrefillBank: MTLBuffer?
    var inklingPrefillBankOut: MTLBuffer?
    var inklingPrefillMessages: MTLBuffer?
    var inklingPrefillMixOut: MTLBuffer?
    var inklingPrefillQIn: MTLBuffer?
    var inklingPrefillKIn: MTLBuffer?
    var inklingPrefillVIn: MTLBuffer?
    var inklingPrefillCtrlGateIn: MTLBuffer?
    var inklingPrefillCtrlGateOut: MTLBuffer?
    var inklingPrefillCtrlGainOut: MTLBuffer?
    var inklingPrefillCtrlForgetOut: MTLBuffer?
    var inklingPrefillR: MTLBuffer?
    var inklingPrefillGate: MTLBuffer?
    var inklingPrefillSinks: MTLBuffer?
    var inklingPrefillDynTaps: MTLBuffer?
    /// BF16 ones over [numExperts]; neutral per_expert_scale when the router
    /// has no auxiliary scale tensors.
    let onesPerExpertScale: MTLBuffer?
    var prefillChunkState = PrefillChunkCommitState()
    var prefillScratch: PrefillChunkScratchBuffers?
    /// Test hook overriding `STOWAWAY_PREFILL_HEAP_ALIAS` without mutating process env.
    var prefillHeapAliasOverride: Bool?
    /// Test hook overriding `STOWAWAY_PREFILL_DEMAND_PREFETCH` without mutating process env.
    var prefillDemandPrefetchOverride: Bool?
    static let mtpChunkCapacity = 32
    let mtpTokenBlock: MTLBuffer?
    let mtpEmbeddingBlock: MTLBuffer?
    let mtpNormalizedEmbeddingBlock: MTLBuffer?
    let mtpNormalizedHiddenBlock: MTLBuffer?
    let mtpConcatBlock: MTLBuffer?
    let mtpProjectedBlock: MTLBuffer?
    let mtpTargetHiddenBlock: MTLBuffer?
    var mtpPrefillReadback: MTLBuffer?
    /// Reusable UInt32 token-ID buffer for chunked prefill (R23): sized to the
    /// largest chunk seen so far and grown on demand, so the prefill hot path
    /// never allocates an MTLBuffer per chunk.
    var prefillTokenBuffer: MTLBuffer?
    /// Reads each prefill layer's likely misses during its attention; nil
    /// when STOWAWAY_PREFILL_STAGING=0. Its pool is released after each
    /// prefill, so decode's footprint is unchanged.
    let prefillStager: PrefillExpertStager? = PrefillExpertStager.configuredCapacity > 0
        ? PrefillExpertStager(capacity: PrefillExpertStager.configuredCapacity) : nil

    /// Image embeddings and mRoPE positions for the next prefill of slot 0, set
    /// by `attachVision` and consumed (then cleared) by that prefill. See
    /// `RealForwardRunner+Vision.swift`.
    var pendingVision: VisionPrefillInput?
    /// The whole prompt's mRoPE positions while a vision prefill runs.
    var activeVisionPositions: MRoPEPositions.Plan?
    /// This chunk's slice of those positions, read by the full-attention
    /// prefill; nil for every text-only prefill.
    var prefillMRoPEChunk: MRoPEChunkPositions?
    /// Reused `SIMD4<Int32>` position buffer for vision prefill chunks.
    var prefillMRoPEBuffer: MTLBuffer?
    /// While a prompt with images is prefilled on a sparse-attention model:
    /// each indexer block's first-member mRoPE position, by block number.
    var qsaVisionBlockPositions: MTLBuffer?
    /// Per-slot distance between a token's rotary position and its KV index,
    /// left by a vision prefill (an image's grid advances the position by
    /// max(h, w), not h * w). Zero for any text-only sequence.
    var ropePositionOffsets: [Int] = []
    /// True while a vision prefill runs, whether or not it plans mRoPE
    /// positions (Gemma 4's images keep ordinary ones).
    var visionPrefillActive = false
    /// The image this prefill chunk consists of, in absolute positions, when
    /// the model's sliding layers attend over an image in both directions.
    var prefillBidirectionalBlock: Range<Int>?
    /// Slots whose KV holds image rows. Their state cannot be snapshotted:
    /// the prompt cache keys on tokens, and every image's placeholders are
    /// the same tokens.
    var visionKVSlots: Set<Int> = []

    /// Host scratch reused across prefill chunks (R38) and decode layers (R16).
    /// The runner is single-flight per generation (guarded by
    /// `prefillChunkState` and the callers' serial decode loop), so these
    /// never alias concurrent work.
    var routeIDScratch: [UInt32] = []
    var routeWeightScratch: [Float16] = []
    var decodeExpertsScratch: [Int] = []
    var decodeOriginalExpertsScratch: [Int] = []
    var decodeResidentMaskScratch: [Bool] = []
    var decodeHitSlotsScratch: [UInt32] = []
    var decodeMissSlotsScratch: [UInt32] = []
    var decodeHitSplitRoutedBufsScratch: [MTLBuffer] = []
    var decodeHitSplitRoutedOffsetsScratch: [Int] = []
    var decodeRoutedBufsScratch: [MTLBuffer] = []
    var decodeRoutedOffsetsScratch: [Int] = []

    static let rdadviseBoundedMissCap = 12
    static let rdadviseBoundedMaxCallNanos: UInt64 = 250_000
    static let rdadviseAdaptiveMissCap = 12
    static let rdadviseAdaptiveByteCap: UInt64 = 384 * 1_048_576
    static let rdadviseAdaptiveSlowCallNanos: UInt64 = 1_000_000
    static let prefillRoutedTileSchedulerConfig = PrefillRoutedTileSchedulerConfig()

    /// Per-layer `router.scale * D^-0.5` pre-folded into one BF16 buffer
    /// allocation per layer. ~168 KB total at 30 layers × 2816 BF16 — bounded
    /// host work done once at init.
    let effectiveScaleBuffers: [MTLBuffer]
    /// The (model, width) tuning this runner was built with.
    let profile: ModelProfile
    /// Nil at a layer that runs no shared-expert stage: LFM2's routed layers,
    /// which have no shared expert (`ArchConfig.layerRunsSharedStage`).
    let sharedExpertProjections: [LayerSharedExpertProjections?]
    let layerSoftmaxOffsets: [MTLBuffer?]

    /// The shared-expert (or dense FFN) projections of a layer that has them.
    /// Throws rather than trapping when a path asks a layer that has none.
    func sharedProjections(layer L: Int) throws -> LayerSharedExpertProjections {
        guard let projections = sharedExpertProjections[L] else {
            throw ModelError.internalInconsistency(
                detail: "layer \(L) of \(cfg.family.rawValue) has no shared-expert stage")
        }
        return projections
    }

    public let maxContext: Int

    /// Per-instance head and RDADVISE modes. The fused head (default) skips the
    /// 512 KB logits write and leaves a greedy argmax in `lastGreedyToken`;
    /// callers that sample from the logits buffer (non-greedy configs) must pass
    /// `forceLogitsHead: true` or they read a never-written buffer.
    let useFusedGreedyHead: Bool
    let prefillAttentionPath: RuntimePrefillAttentionPath
    let decodeExpertExecution: RuntimeDecodeExpertExecution
    let expertIOSynchronization: RuntimeExpertIOSynchronization
    let expertIOSubmission: RuntimeExpertIOSubmission
    let expertIOBackend: ExpertIOBackend
    let tempoMode: Bool
    let tempoMinRank: Int
    let tempoBudget: Float
    let tempoRollback: Bool
    let tempoRollbackP: Float
    let tempoRollbackMinRegret: Float
    /// Whether Tempo stand-in substitution is active on this runner.
    public var isTempoActive: Bool { tempoMode }
    /// Whether Tempo Phase 3B selective exact rollback is active on this runner.
    public var isTempoRollbackActive: Bool { tempoMode && tempoRollback }
    /// Final logit softcap (0 when disabled) applied by this model family.
    public var finalLogitSoftcap: Float { Float(cfg.finalLogitSoftcap) }
    /// Effective Tempo minimum rank when Tempo is active, else nil.
    public var activeTempoMinRank: Int? { tempoMode ? tempoMinRank : nil }
    /// Snapshot of active Tempo & expert-cache overhaul levers for telemetry.
    public struct TempoTelemetryFlags: Sendable, Equatable {
        public let knapsack: Bool
        public let regretPromote: Bool
        public let ghostLFU: Bool
        public let prefillSeed: Bool
        public let prefetchGateThreshold: Double?
        public let byteScale: Bool
    }
    public var tempoTelemetryFlags: TempoTelemetryFlags {
        TempoTelemetryFlags(
            knapsack: TempoTuning.knapsack,
            regretPromote: TempoTuning.regretPromote,
            ghostLFU: TempoTuning.ghostLFU,
            prefillSeed: TempoTuning.prefillSeed,
            prefetchGateThreshold: TempoTuning.prefetchGateThreshold(for: cfg.family)
                .flatMap { Double("\($0)") },
            byteScale: TempoTuning.byteScale)
    }
    /// Expert-cache slots in each layer, for diagnostics and verification.
    public var expertSlotCounts: [Int] { model.expertSlotCounts }
    /// Per-layer budget multiplier from expert byte stride (`stride[L] / meanStride`,
    /// clamped `[0.75, 1.35]`), computed once at init for Phase 2B.
    let layerTempoBudgetScales: [Float]
    /// Decayed cumulative regret per `(layer, expert)` for Phase 2A anti-starvation.
    var tempoGhostRegret: [[Float]] = []

    /// The Tempo budget used when none is given. Its units depend on a
    /// family's routing scale (Inkling's eight weights sum to 8, Qwen's to
    /// 1), so it is measured per family. Inkling 2 Mini 4-bit, teacher-forced
    /// over 320 positions each of prose and code after 2.3k/3.5k-token
    /// prefills: 0.25 drifts KL 0.019 / 0.010 from Tempo off with perplexity
    /// unchanged within noise, and lifts decode after a 3.7k-token prompt
    /// from 5.1 to 8.1 tok/s; 1 drifts 0.027 / 0.018 for 9.3 tok/s; 4 and
    /// above cost +4-7% perplexity. The mixed build (8-bit attention,
    /// embedding and head over 4-bit experts) takes 1: it drifts 0.026 /
    /// 0.022 from the 8-bit reference (all-4-bit with Tempo off: 0.037 /
    /// 0.033) for 6.4-6.7 tok/s at 3.7k. The NVFP4 build (the checkpoint's
    /// own experts, 8-bit dense) takes 1.0 under the calibrated
    /// `4 * Δ(sigmoid(logit) + selection_bias)` rule (2026-12-26,
    /// docs/studies/inkling-2-mini.md: 0.0116 code KLD vs 0.0134 at old raw-logit
    /// 2.0, -22% added KLD, at 14.84 tok/s on 48 slots with GPU expert selection
    /// and batched controllers). A GGUF import takes the 8-bit-attention
    /// rule (1). Measured on ISTA-DASLab's GSQ-RCO IQ3_S (2026-11-29, KLD
    /// against llama.cpp on the release's own experts, c2048 x 4, prose /
    /// code, cache at --ram 10): off 0.030 / 0.026, 1 0.033 / 0.029, 2 0.037
    /// / 0.029, against the NVFP4 build's 0.004 / 0.007 off and 0.028 / 0.026
    /// at 2; Tempo gains that install little speed (decode is GPU-bound in
    /// the IQ kernels), so it is best run without. Qwen4 35B-A3B (the
    /// hyper-connection build of the Qwen3.8 family) takes 0.02: after the
    /// Tempo & cache overhaul on UD-Q4_K_M at 96 slots (2026-12-25,
    /// docs/studies/qwen4.md), 0.02 scores 0.0494 WikiText / 0.0102 code KLD
    /// (-55% / -46% added KLD vs pre-overhaul 0.04) while running faster
    /// (17.2 / 17.8 / 16.1 tok/s cold/warm/code). Gemma 4 takes 0.04. Other
    /// routed families take conservative finite defaults (0.02 for Qwen 3.6 /
    /// Qwen3.8 softmax routers; 0.04 for normalized sigmoid-bias routers on
    /// LFM2.5, Flint and Maxwell) so Phase 2 knapsack/regret planning stays
    /// active instead of collapsing to unbounded; `--tempo-budget 1e30`
    /// restores unbounded substitution.
    static func defaultTempoBudget(for family: ModelFamily, attentionBits: Int = 4,
                                    nvfp4Experts: Bool = false,
                                    hyperConnections: Bool = false) -> Float {
        switch family {
        case .inkling2: return nvfp4Experts ? 1.0 : (attentionBits >= 8 ? 1.0 : 0.25)
        case .qwen38flash, .qwen38flashMTP, .qwen36, .qwen36MTP: return 0.02
        case .gemma4, .lfm2moe, .flint, .maxwell: return 0.04
        case .qwen35Dense: return 1e30
        }
    }
    public internal(set) var totalTempoSubstitutions: UInt64 = 0
    /// Number of tokens evaluated as rollback candidates (`substitutions > 0`).
    public internal(set) var totalTempoRollbackCandidates: UInt64 = 0
    /// Number of tokens rolled back and replayed with exact experts.
    public internal(set) var totalTempoRollbacks: UInt64 = 0
    /// Per-token Tempo stand-in summary populated during the latest decode step.
    public internal(set) var lastTokenTempoSubstitutions: Int = 0
    public internal(set) var lastTokenTempoTotalRegret: Float = 0
    public internal(set) var lastTokenTempoMaxLayerRegret: Float = 0
    /// Pre-token PLE hashed token context saved before a speculative Tempo step.
    var tempoRollbackSavedPLEContext: [Int32] = []
    /// Pre-token `tempoGhostRegret` snapshot restored when a Tempo step rolls back
    /// so regret decay and phantom stand-in regrets are not double-counted.
    var tempoRollbackSavedGhostRegret: [[Float]] = []
    /// Pre-token `inklingGhostRegretBuffer` snapshot for Inkling rollback.
    var tempoRollbackSavedInklingGhostRegret: [Float] = []
    /// Pre-token `totalTempoSubstitutions` & rank histogram snapshot so rolled-back
    /// tokens do not inflate committed stand-in counts.
    var tempoRollbackSavedTotalSubstitutions: UInt64 = 0
    var tempoRollbackSavedSubstitutionsByRank: [UInt64] = []
    /// Which experts the router chose while writing, for telemetry.
    public internal(set) var routeUsage = RouteUsage(layers: 0, experts: 0)
    /// The stores' resize counters when `noteStoresReserved` last published
    /// their size.
    var telemetryKVSignature: (kv: Int, indexer: Int) = (-1, -1)
    /// Stand-ins by the router rank of the pick they replaced (0 = top pick),
    /// for diagnostics; grows to top-k on the first stand-in.
    public internal(set) var tempoSubstitutionsByRank: [UInt64] = []
    /// Set once at construction; a `var` only so a test can drop the ring
    /// before the first step, which is the state a profile without
    /// prefetch builds.
    var predictivePrefetch: ExpertPrefetchRing?
    /// Self-tuning per-layer prefetch adoption gate (on by default at 0.15;
    /// `STOWAWAY_PREFETCH_GATE=0` disables it).
    let prefetchGate: PrefetchLayerGate?
    let anePrefill: ANEPrefillAttention?
    public let rdadviseEnabled: Bool
    public let rdadvisePolicyMode: RDAdvicePolicyMode
    var rdadviseSkipUntilPosition: Int = -1
    var rdadviseAdaptiveState: RDAdviceAdaptivePolicyState
    var rdadviseAdaptivePosition: Int = -1
    var rdadviseAdaptivePositionBytes: UInt64 = 0
    /// lint:allow-long the runner's ~200 constants for every model family. Splitting
    /// it means moving each family's state into a type of its own first.
    public init(model: Model, context: MetalContext, maxContext: Int,
                slots: Int = 1,
                runtimeConfiguration: RuntimeConfiguration = .production,
                enableSpeculativeGDN: Bool = false) throws {
        self.model = model
        self.ctx = context
        // A loop adapter turns on the core loop for this runner only: the
        // model's own config stays as installed.
        let coreLoopAdapter = try CoreLoopSettings.fromEnvironment()
            .loadAdapter(config: model.config)
        var runnerConfig = model.config
        if let coreLoopAdapter {
            runnerConfig.coreLoop = CoreLoop(start: coreLoopAdapter.coreStart,
                                             end: coreLoopAdapter.coreEnd,
                                             passes: coreLoopAdapter.passes)
        }
        self.cfg = runnerConfig
        self.maxContext = maxContext
        precondition(slots > 0 && slots <= KVCacheManager.maximumSlots,
                     "slots must be between 1 and \(KVCacheManager.maximumSlots)")
        self.slots = slots
        try runtimeConfiguration.validate(maxContext: maxContext)
        let yarnParameters: YaRNRoPEParameters?
        if runtimeConfiguration.ropeScalingMode == .yarn {
            guard model.config.ropeNeoxSubdim else {
                throw RuntimeConfigurationError.yaRNUnsupportedArchitecture
            }
            yarnParameters = YaRNRoPEParameters(
                headDim: model.config.fullHeadDim,
                partialRotaryFactor: model.config.partialRotaryFactor,
                theta: model.config.fullRopeTheta,
                targetContextTokens: runtimeConfiguration.yarnContextTokens)
        } else {
            yarnParameters = nil
        }
        // The fused greedy head folds a plain RMSNorm into the vocabulary
        // GEMV. A hyper-connection model does not end in an RMSNorm: it ends
        // in the gated mixer that collapses the residual streams, so the
        // fused path would normalize the wide residual and read stream 0 as
        // if it were the whole hidden state. Correct output beats one fused
        // dispatch; the family takes the two-step head.
        self.useFusedGreedyHead = runtimeConfiguration.headPath == .fusedRows
            && !cfg.hyperConnections.enabled
            && model.lmHeadWeightBits == 4
            && model.attentionWeightBits == 4
            && !(runtimeConfiguration.tempoMode && runtimeConfiguration.tempoRollback)
        self.prefillAttentionPath = runtimeConfiguration.prefillAttentionPath
        // The family's measured optimum is the default; an explicit
        // STOWAWAY_PREDICTIVE_PREFETCH still wins either way, so a probe can turn
        // it on where it ships off and off where it ships on.
        let profile = ModelProfile.resolve(modelID: model.modelID, family: cfg.family,
                                           weightBits: model.routedExpertWeightBits)
        self.profile = profile
        self.decodeExpertExecution = runtimeConfiguration.decodeExpertExecution
        self.expertIOSynchronization = runtimeConfiguration.expertIOSynchronization
        self.expertIOSubmission = runtimeConfiguration.expertIOSubmission
        self.expertIOBackend = try ExpertIOBackend.environmentValue()
        self.tempoMode = runtimeConfiguration.tempoMode
        self.tempoMinRank = runtimeConfiguration.tempoMinRank
        self.tempoRollback = runtimeConfiguration.tempoRollback
        self.tempoRollbackP = runtimeConfiguration.tempoRollbackP
        self.tempoRollbackMinRegret = ProcessInfo.processInfo
            .environment["STOWAWAY_TEMPO_ROLLBACK_MIN_REGRET"]
            .flatMap(Float.init)
            .flatMap { ($0.isFinite && $0 >= 0) ? $0 : nil } ?? 0
        let nvfp4Layers = model.routedExpertNVFP4Layers()
        self.routedExpertNVFP4 = nvfp4Layers
        self.routedExpertGGUF = model.routedExpertGGUFLayers()
        self.tempoBudget = runtimeConfiguration.tempoBudget
            ?? Self.defaultTempoBudget(for: model.config.family,
                                        attentionBits: model.qoProjectionWeightBits,
                                        nvfp4Experts: nvfp4Layers.contains(true),
                                        hyperConnections: model.config.hyperConnections.enabled)
        let layerStrides = model.packedExpertsLayout.layers.map { Double($0.expertStride) }
        let nonZeroStrides = layerStrides.filter { $0 > 0 }
        let meanStride = nonZeroStrides.isEmpty
            ? 1.0 : nonZeroStrides.reduce(0, +) / Double(nonZeroStrides.count)
        self.layerTempoBudgetScales = layerStrides.map { s in
            guard s > 0, meanStride > 0 else { return 1.0 }
            return min(1.35, max(0.75, Float(s / meanStride)))
        }
        if tempoMode, TempoTuning.regretPromote, runnerConfig.numExperts > 0 {
            self.tempoGhostRegret = Array(
                repeating: [Float](repeating: 0, count: runnerConfig.numExperts),
                count: runnerConfig.numLayers)
        }
        if ProcessInfo.processInfo.environment[ExpertLayerSlots.environmentKey] != nil {
            let list = model.expertSlotCounts.map(String.init).joined(separator: ",")
            StandardError.write(Data("[slots] by layer: \(list)\n".utf8))
        }
        self.dflashPassStagedGDN = Self.dflashPassStagedGDNDefault(
            environment: ProcessInfo.processInfo.environment["STOWAWAY_DFLASH_PASS_GEMV"],
            tempo: tempoMode)
        if tempoMode {
            let rbSuffix = tempoRollback
                ? " rollback=on p=\(tempoRollbackP)"
                    + (tempoRollbackMinRegret > 0 ? " min_regret=\(tempoRollbackMinRegret)" : "")
                : ""
            StandardError.write(Data("[tempo] active: min_rank=\(tempoMinRank) budget=\(tempoBudget)\(rbSuffix)\n".utf8))
        }
        if ProcessInfo.processInfo.environment["STOWAWAY_RUNNER_STATS"] != nil
            || ProcessInfo.processInfo.environment["STOWAWAY_KERNEL_STATS"] != nil {
            StandardError.write(Data(("Stowaway \(profile.summary)\n").utf8))
        }
        // A model with no routed experts has nothing to prefetch -- the ring
        // reads expert blobs, and `topKExperts`/`prefetchDepth` both describe a
        // mixture. `(1...0)` is not a range, so the guard below trapped the
        // runner's construction for a dense install instead of refusing it:
        // a value from a manifest reaching a range that requires a mixture.
        let denseFFN = cfg.numExperts == 0
        let rawPrefetchEnabled = !denseFFN && profile.prefetchDepth > 0
        // One read deep, not four. The ring depth is a bandwidth decision, not
        // a coverage one: the SSD is saturated while it reads, so a speculative
        // read that misses its layer has stolen service from a demand read that
        // did not. One read has the whole inter-layer window to itself and
        // lands in time; deeper rings contend with the demand traffic and
        // arrive too late to be adopted, which shows up as a *lower* hit rate.
        // Measured on qwen38 4-bit, interleaved against prefetch off:
        // M=1 +12.2% (hit 78.7%), M=2 +6.0% (77.9%), M=4 -9.8% (77.1%).
        // The depth is the profile's, one everywhere it ships: an env override
        // for it was measured negative at every value but 1 and has been
        // removed, so the ring is one read a layer by construction.
        let ringDepth = max(1, profile.prefetchDepth)
        if !denseFFN {
            guard (1...cfg.topKExperts).contains(ringDepth) else {
                throw ModelError.internalInconsistency(
                    detail: "profile prefetch depth \(ringDepth) must be 1...\(cfg.topKExperts)")
            }
        }
        self.predictivePrefetch = rawPrefetchEnabled
            ? try ExpertPrefetchRing(
                device: context.device,
                // The widest layer's stride: the ring serves every layer, and
                // a GGUF import packs layers at different strides.
                expertStride: model.routedExpertMaxByteStride,
                slotCount: ringDepth)
            : nil
        self.prefetchGate = (rawPrefetchEnabled
            ? TempoTuning.prefetchGateThreshold(for: runnerConfig.family) : nil).map {
            PrefetchLayerGate(numLayers: runnerConfig.numLayers, threshold: $0)
        }
        // Track A: the ANE prefill sidecar, opt-in. Only the qwen36 target
        // family qualifies (the one-layer MTP draft has no exported sidecar
        // and must stay silently on the GPU); with the switch on and the
        // sidecar missing, construction fails closed with the export command.
        // Off unless `STOWAWAY_PREFILL_ANE` asks for it. Measured on the
        // 24 GB M3, end to end on an idle machine with a
        // 9,316-token prompt: 313.6 s against 99.9 s at 4-bit, a 3.14x
        // request, and 1.91x at 8-bit. It costs about 0.023 s per generated
        // token in decode, so it does not break even against the ~215 s
        // prefill saving until roughly 9,200 generated tokens.
        //
        // It is not bit-identical to the GPU path: the ANE reduces attention
        // in fp16 in a different order, so a prompt long enough to reach the
        // sidecar (>= one full 4,096-token chunk) can decode to different --
        // equally valid -- greedy text. Shorter prompts never reach it and
        // are unaffected, which is why the golden baselines still hold.
        // Any family may carry a sidecar now: the graph is built from the
        // model's own geometry and `ANEPrefillAttention.init` refuses one that
        // does not match this model, so the gate is the sidecar itself rather
        // than a family name. A family that *selects* keys rather than changing
        // the arithmetic — Qwen 3.8's QSA indexer — is served by folding that
        // selection into the additive mask the graph already takes, which the
        // sidecar records as `selectionFolded`. A family the exporter does not
        // build for (the one-layer MTP draft) simply has none — and 3.8, whose
        // fold is wired and verified, is measured *slower* on the ANE
        // (benchmark/ane-prefill/README.md), so no sidecar is installed for it
        // and the chunk stays here on the GPU.
        let wantsANE = try RuntimePrefillANE.environmentValue() == .on
        if wantsANE {
            do {
                self.anePrefill = try ANEPrefillAttention(
                    modelDirectory: model.directoryURL,
                    device: context.device,
                    hiddenSize: model.config.hiddenSize,
                    kvDim: model.config.numFullKVHeads * model.config.fullHeadDim,
                    weightsSha256: model.weightsDigestFromManifest,
                    family: model.config.family,
                    fullAttentionLayerMask: model.config.fullAttentionLayerMask,
                    sparseIndexer: model.config.sparseIndexer,
                    configChunkTokens: runtimeConfiguration.prefillChunkTokens)
            } catch {
                // An explicit request must fail loudly with the export
                // command; the default must degrade to the GPU, because a
                // model without a sidecar is the normal case.
                guard !RuntimePrefillANE.wasRequestedExplicitly() else { throw error }
                self.anePrefill = nil
            }
        } else {
            self.anePrefill = nil
        }
        let useFP16Ring = runtimeConfiguration.fp16RingEnabled
        self.rdadvisePolicyMode = runtimeConfiguration.rdadvisePolicy
        self.rdadviseAdaptiveState = RDAdviceAdaptivePolicyState(
            config: RDAdviceAdaptivePolicyConfig(
                missCap: Self.rdadviseAdaptiveMissCap,
                byteCap: Self.rdadviseAdaptiveByteCap,
                slowCallNanos: Self.rdadviseAdaptiveSlowCallNanos))
        self.rdadviseEnabled = runtimeConfiguration.rdadviseEnabled
        self.gdnSnapshotPrecision = runtimeConfiguration.gdnSnapshotPrecision
        let effectiveKVPrecision = KVCachePrecisionPair.effective(
            requested: runtimeConfiguration.kvCachePrecisionPair,
            family: cfg.family)
        self.kv = try KVCacheManager(device: context.device,
                                     config: cfg,
                                     maxContext: maxContext,
                                     slots: slots,
                                     fp16RingEnabled: useFP16Ring,
                                     keyPrecision: effectiveKVPrecision.key,
                                     valuePrecision: effectiveKVPrecision.value,
                                     slidingWindow: cfg.slidingWindow,
                                     maxPrefillChunkTokens: runtimeConfiguration.prefillChunkTokens,
                                     // 40 of Inkling's 48 layer visits are rings.
                                     snapshotsKeepWindowOnly: cfg.family == .inkling2,
                                     compactRings: KVCacheManager.usesCompactRings(
                                         family: cfg.family))
        // Replaced K/V stores are emptied through this queue once the GPU is
        // done with them (KVCacheManager.retireQueue).
        self.kv?.retireQueue = context.queue

        let silu = cfg.hiddenActivation == "silu" && cfg.family != .inkling2
        let situ = cfg.family == .inkling2
        self.embedInt4 = try EmbedLookupInt4(context: context)
        self.affineEmbed = model.embeddingWeightBits == 4 ? nil
            : try AffineQuantEmbeddingLookup(context: context,
                                             weightBits: model.embeddingWeightBits)
        self.rms       = try RMSNorm(context: context)
        self.int4      = try DequantInt4GEMV(
            context: context,
            additionalShapes: cfg.decodeInt4GEMVShapes)
        // One affine dispatcher per width the model's *roles* actually use.
        // Most families need one (their roles share the attention slot); the
        // dense Qwen 3.5 installs need two at once, because their full-attention
        // `k_proj`/`v_proj` are 8-bit while `q_proj`/`o_proj` are 4-bit. Asking
        // the roles rather than the slot is also what keeps an 8-bit tensor
        // from being read as nibbles.
        var affineByWidth: [Int: AffineQuantGEMV] = [:]
        for width in Set([model.attentionWeightBits, model.qoProjectionWeightBits,
                          model.kvProjectionWeightBits,
                          model.gdnProjectionWeightBits,
                          // The three families that read the attention slot
                          // until a per-tensor override promotes them.
                          model.hyperConnectionWeightBits, model.pleKeyWeightBits,
                          model.qsaIndexerWeightBits,
                          cfg.hasShortConvLayers ? model.shortConvWeightBits : 4]).sorted()
            where width != 4 {
            affineByWidth[width] = try AffineQuantGEMV(context: context, weightBits: width)
        }
        self.affineByWidth = affineByWidth
        self.affine = affineByWidth[model.attentionWeightBits]
        // The vocabulary head carries its own bit width. It matched the
        // attention slot in every earlier family, so the head simply reused
        // the attention GEMV -- which reads an 8-bit head as packed 4-bit the
        // moment a model quantizes the two differently, as this one does
        // (4-bit attention, 8-bit embedding and head). The result is a full
        // logit vector of confident nonsense, so the width is selected here
        // rather than inherited.
        self.affineHead = model.lmHeadWeightBits == 4 ? nil
            : try AffineQuantGEMV(context: context,
                                  weightBits: model.lmHeadWeightBits)
        self.attention = try Attention(context: context)
        self.attention.simdPartialOverride = profile.attentionSimdPartial
        self.kvQuantizer = effectiveKVPrecision.isQuantized
            ? try KVCacheQuantizer(context: context) : nil
        self.shared    = try SharedExpertRuntime(context: context,
                                                  weightBits: model.ffnWeightBits,
                                                  siluActivation: silu)
        if ProcessInfo.processInfo.environment["STOWAWAY_DEBUG_PROMOTION"] != nil {
            StandardError.write(Data((
                "promotion: routerBits=\(model.effectiveRouterWeightBits) "
                + "slotRouterBits=\(model.routerWeightBits) "
                + "gdnAB_bf16=\(model.gdnABIsBF16)\n").utf8))
        }
        self.moe       = try MoE(context: context,
                                 routerTopKSimd: profile.routerTopKSimd,
                                 siluActivation: silu,
                                 situActivation: situ,
                                 routedWeightBits: model.routedExpertWeightBits,
                                 routerWeightBits: model.effectiveRouterWeightBits,
                                 eventGatedIO: expertIOSynchronization == .event
                                     || (cfg.family == .inkling2 && TempoTuning.inklingGPUSelect)
                                     || (SingleCBMoEController.enabled
                                         && cfg.family != .inkling2
                                         && cfg.numExperts > 0),
                                 specializedD: UInt32(cfg.hiddenSize),
                                 specializedF: UInt32(cfg.moeIntermediateSize),
                                 specializedNumExperts: UInt32(cfg.numExperts),
                                 topKExperts: cfg.topKExperts,
                                 // Routed expert wide kernels (2048/2304 x F, top-K, uint4 vector loads):
                                 // LFM2 and Inkling 2. STOWAWAY_WIDE_MOE=0 for A/B.
                                 wideExpertKernels: (cfg.family == .lfm2moe || cfg.family == .inkling2)
                                     && ProcessInfo.processInfo.environment["STOWAWAY_WIDE_MOE"] != "0")
        self.fusionHead = try LMHeadChainInt4(context: context,
                                              maxD: cfg.hiddenSize,
                                              maxVocab: cfg.vocabSize)
        self.fusedQKVGEMV = try FusedQKVGEMV(context: context)
        self.fusedQRGGEMV = (cfg.family == .inkling2) ? try FusedQRGGEMV(context: context) : nil
        self.fusedQKVEpilogue = try FusedQKVEpilogue(context: context)
        if cfg.ffnSandwichNorms {
            self.fusedPostAttentionSetup = try FusedPostAttentionSetup(context: context)
            self.fusedLayerTail = try FusedLayerTail(context: context)
            self.prefillPostAttentionSetup = try PrefillPostAttentionSetup(context: context)
            self.prefillLayerTail = try PrefillLayerTail(context: context)
            self.sandwichLayerScalars = try (0..<cfg.numLayers).map { L in
                let view = try model.layerScalar(layer: L)
                let bits = view.buffer.contents().advanced(by: Int(view.offset))
                    .assumingMemoryBound(to: UInt16.self)[0]
                return Quantization.bf16ToFloat(bits)
            }
        } else {
            self.fusedPostAttentionSetup = nil
            self.fusedLayerTail = nil
            self.prefillPostAttentionSetup = nil
            self.prefillLayerTail = nil
            self.sandwichLayerScalars = []
        }
        self.prefillEmbed = try PrefillEmbedLookupInt4(
            context: context,
            weightBits: model.embeddingWeightBits)
        self.prefillRMS = try PrefillRMSNorm(context: context)
        self.prefillQMM = try PrefillInt4QMM(
            context: context,
            weightBits: model.attentionWeightBits)
        self.prefillMPPAffineInt4 = MPPPrefillInt4QMM(
            context: context,
            weightBits: model.attentionWeightBits)
        self.prefillMPPAffineRoleWidth =
            cfg.family == .inkling2 && model.qoProjectionWeightBits != model.attentionWeightBits
                ? MPPPrefillInt4QMM(context: context, weightBits: model.qoProjectionWeightBits)
                : nil
        self.prefillQKVEpilogue = try PrefillQKVEpilogue(context: context,
                                                         yarn: yarnParameters)
        self.prefillAttention = try PrefillAttention(context: context)
        self.prefillRouter = try PrefillRouter(context: context,
                                               weightBits: model.effectiveRouterWeightBits)
        self.prefillSharedExpert = try PrefillSharedExpert(
            context: context,
            weightBits: model.ffnWeightBits,
            siluActivation: silu)
        self.prefillGroupedMoE = try PrefillGroupedRoutedMoE(
            context: context,
            siluActivation: silu,
            situActivation: situ,
            weightBits: model.routedExpertWeightBits)
        self.prefillMoE = try PrefillMoE(context: context)
        self.prefillFinalRowHead = try PrefillFinalRowHeadInt4(
            context: context,
            maxD: cfg.hiddenSize,
            weightBits: model.lmHeadWeightBits)

        // Elementwise kernels: residual adds, HC stream broadcast/expand, gate multiplications.
        self.elementwise = try Elementwise(context: context)
        self.activationDumpDirectory = ProcessInfo.processInfo
            .environment["STOWAWAY_ACT_DUMP"].map { URL(fileURLWithPath: $0) }
        // Both gated blocks keep a whole prefill chunk resident: the write
        // gate consumes what its matching read produced, and the block runs
        // in between, so the rows cannot be streamed one at a time.
        let gateRows = max(1, runtimeConfiguration.prefillChunkTokens)
        self.hyperConnection = (cfg.hyperConnections.enabled && cfg.family != .maxwell)
            ? try HyperConnection(context: context,
                                  dim: cfg.hiddenSize,
                                  streams: cfg.hyperConnections.count,
                                  lowRank: cfg.hyperConnections.lowRank,
                                  maxRows: gateRows,
                                  weightBits: model.hyperConnectionWeightBits)
            : nil
        self.mhcKernels = (cfg.family == .maxwell)
            ? try MHCKernels(context: context)
            : nil
        self.coreLoopKernels = try coreLoopAdapter.map {
            try CoreLoopKernels(context: context, adapter: $0)
        }
        if let coreLoopAdapter {
            StandardError.write(Data(coreLoopAdapter.summary.utf8))
        }
        self.qsaIndexer = cfg.sparseIndexer.enabled
            ? try QSAIndexer(context: context,
                             config: cfg.sparseIndexer,
                             budget: Self.qsaBudget(cfg.sparseIndexer),
                             ropeTheta: Float(cfg.fullRopeTheta),
                             rotaryDim: QSAIndexer.rotaryDim(for: cfg),
                             capacity: maxContext,
                             weightBits: model.qsaIndexerWeightBits)
            : nil
        // Replaced indexer buffers are emptied through this queue once the GPU
        // is done with them (QSAIndexer.retireQueue).
        self.qsaIndexer?.retireQueue = context.queue
        if cfg.ple.enabled {
            let constants = try PLEConstants.load(
                directoryURL: model.directoryURL)
            // Before anything derives buffer sizes or row addressing from the
            // sidecar. Its values are geometry, and `PLEBlock`'s embedding
            // buffer is sized from `cfg.ple.embedDim` while the gather width
            // comes from this file -- a disagreement writes past that buffer
            // (host heap, not a GPU fault) or feeds the block wrong-width rows,
            // silently. `PLEHash`'s own checks are preconditions, so this has
            // to run first to make a corrupt sidecar a report rather than a trap.
            try constants.validate(embedDim: cfg.ple.embedDim,
                                   ngramSize: cfg.ple.ngramSize,
                                   headsPerNgram: cfg.ple.headsPerNgram)
            self.pleHash = constants.makeHash()
            // The install's own table, or the one its `ngram_table.location`
            // names on another drive (see `NgramTableLocation`).
            self.ngramTable = try NgramTableReader(
                path: try NgramTableLocation.resolve(installDirectory: model.directoryURL.path)
                    ?? model.directoryURL.appendingPathComponent(
                        Qwen38FlashTensors.ngramTableFile).path,
                rowDim: constants.pleHeadDim,
                rowCount: constants.tableRowCount,
                format: try constants.tableRowFormat())
            self.pleBlock = try PLEBlock(
                context: context,
                dim: cfg.hiddenSize,
                streams: cfg.hyperConnections.count,
                embedDim: cfg.ple.embedDim,
                kernelSize: cfg.ple.convKernelSize,
                // The dilation is the n-gram size, not a constant of its own.
                dilation: cfg.ple.ngramSize,
                maxRows: gateRows,
                weightBits: model.pleKeyWeightBits)
        } else {
            self.pleHash = nil
            self.ngramTable = nil
            self.pleBlock = nil
        }
        if cfg.hasLinearAttentionLayers {
            self.gdn = try GDN(context: context, config: cfg.linearAttention,
                               specializedHiddenSize: cfg.hiddenSize,
                               abBF16: model.gdnABIsBF16)
            self.gdnState = try GDNStateManager(
                device: context.device,
                config: cfg,
                slots: slots,
                // A DFlash block or Tempo Phase 3B selective exact rollback
                // checkpoints the GDN state so rejected steps can be undone.
                enableSpeculativeCheckpoint: enableSpeculativeGDN
                    || DFlashShadow.verifyRequested
                    || (runtimeConfiguration.tempoMode && runtimeConfiguration.tempoRollback))
        } else {
            self.gdn = nil
            self.gdnState = nil
        }
        if cfg.hasShortConvLayers {
            self.shortConv = try ShortConv(context: context)
            self.shortConvState = try ShortConvStateManager(
                device: context.device,
                config: cfg,
                slots: slots,
                enableSpeculativeCheckpoint: runtimeConfiguration.tempoMode
                    && runtimeConfiguration.tempoRollback)
        } else {
            self.shortConv = nil
            self.shortConvState = nil
        }
        self.rope = cfg.ropeNeoxSubdim
            ? try RoPE(context: context, yarn: yarnParameters) : nil
        self.int8ScalarGate = cfg.sharedExpertGated
            ? try DequantInt8GEMV(context: context,
                                  additionalShapes: cfg.decodeInt8GEMVShapes)
            : nil
        self.bf16ScalarGate = cfg.sharedExpertGated
            ? try BF16GEMV(context: context) : nil
        self.bf16Projection = try BF16GEMV(context: context)

        let device = context.device
        let D = cfg.hiddenSize
        let F = cfg.maxIntermediateSize
        let maxQ = cfg.numHeads * max(cfg.headDim, cfg.fullHeadDim)

        func buf(_ count: Int,
                 _ stride: Int = MemoryLayout<Float16>.size,
                 label: String) throws -> MTLBuffer {
            guard let b = device.makeBuffer(length: max(count, 1) * stride,
                                            options: .storageModeShared) else {
                throw ModelError.residentBufferWrapFailed
            }
            b.label = label
            return b
        }
        // The residual is the one scratch buffer whose width is not D. A
        // hyper-connection family carries `hc_count` parallel streams of D and
        // reads a single D-wide vector out of them per sublayer, so only this
        // allocation widens -- every downstream buffer stays D. Families
        // without them get exactly D, as before.
        let residualElements = cfg.hyperConnections.enabled
            ? D * cfg.hyperConnections.count
            : D
        self.hidden        = try buf(residualElements, label: "decode.hidden")
        self.normed        = try buf(D, label: "decode.normed")
        self.attnOut       = try buf(maxQ, label: "decode.attnOut")
        self.qScratch      = try buf(maxQ, label: "decode.qScratch")
        self.kStage        = try buf(max(cfg.numKVHeads * cfg.headDim,
                                         cfg.numFullKVHeads * cfg.fullHeadDim), label: "decode.kStage")
        self.vStage        = try buf(max(cfg.numKVHeads * cfg.headDim,
                                         cfg.numFullKVHeads * cfg.fullHeadDim), label: "decode.vStage")
        self.oOut          = try buf(D, label: "decode.oOut")
        self.h1Buf         = try buf(D, label: "decode.h1")
        self.h2Buf         = try buf(D, label: "decode.h2")
        self.routedX       = try buf(D, label: "decode.routedX")
        self.denseX        = try buf(D, label: "decode.denseX")
        self.denseScratchGate = try buf(F, label: "decode.denseScratchGate")
        self.denseScratchUp   = try buf(F, label: "decode.denseScratchUp")
        self.denseScratchAct  = try buf(F, label: "decode.denseScratchAct")
        self.routerInput   = try buf(D, label: "decode.routerInput")
        self.zeroResidual  = try buf(D, label: "decode.zeroResidual")
        // The routed MoE kernel seeds y[d] = residual[d]; pinning this buffer
        // to zero once at init makes the routed branch's residual contribution
        // exactly zero (it's combined with the dense MLP downstream).
        memset(self.zeroResidual.contents(), 0, self.zeroResidual.length)
        self.outIndices    = try buf(cfg.topKExperts, MemoryLayout<UInt32>.size, label: "decode.outIndices")
        self.outWeights    = try buf(cfg.topKExperts, label: "decode.outWeights")
        self.prefetchPredictionIndices = try buf(
            cfg.topKExperts, MemoryLayout<UInt32>.size, label: "decode.prefetchPredictionIndices")
        self.prefetchPrediction2Indices = try buf(
            cfg.topKExperts, MemoryLayout<UInt32>.size, label: "decode.prefetchPrediction2Indices")
        self.prefetchPrediction2Weights = try buf(
            cfg.topKExperts, MemoryLayout<Float16>.size, label: "decode.prefetchPrediction2Weights")
        self.prefetchPredictionWeights = try buf(
            cfg.topKExperts, label: "decode.prefetchPredictionWeights")
        self.moeActs       = try buf(cfg.topKExperts * cfg.moeIntermediateSize, label: "decode.moeActs")
        self.moeHitActiveSlots = try buf(cfg.topKExperts, MemoryLayout<UInt32>.size, label: "decode.moeHitActiveSlots")
        self.moeMissActiveSlots = try buf(cfg.topKExperts, MemoryLayout<UInt32>.size, label: "decode.moeMissActiveSlots")
        self.residencyHitCount = try buf(1, MemoryLayout<UInt32>.size,
                                         label: "decode.residencyHitCount")
        self.residencyHitPositions = try buf(cfg.topKExperts, MemoryLayout<UInt32>.size,
                                             label: "decode.residencyHitPositions")
        self.residencyMissCount = try buf(1, MemoryLayout<UInt32>.size,
                                          label: "decode.residencyMissCount")
        self.residencyMissPositions = try buf(cfg.topKExperts, MemoryLayout<UInt32>.size,
                                              label: "decode.residencyMissPositions")
        self.residencyMissExperts = try buf(cfg.topKExperts, MemoryLayout<UInt32>.size,
                                            label: "decode.residencyMissExperts")
        self.residencyResolvedSlots = try buf(cfg.topKExperts, MemoryLayout<UInt32>.size,
                                              label: "decode.residencyResolvedSlots")
        self.residencyResolvedGenerations = try buf(cfg.topKExperts,
                                                    MemoryLayout<UInt64>.size,
                                                    label: "decode.residencyResolvedGenerations")
        guard let tok = device.makeBuffer(length: MemoryLayout<UInt32>.size,
                                          options: .storageModeShared) else {
            throw ModelError.residentBufferWrapFailed
        }
        tok.label = "decode.greedyToken"
        self.greedyTokenBuf = tok
        // Two rows of the residual as this family carries it: wide for a
        // hyper-connection model, because the draft's fusion reads all four
        // streams rather than a collapsed one.
        self.verificationHidden = try buf(2 * Self.residualWidthFor(cfg),
                                          label: "decode.verificationHidden")
        self.verificationLogits = try buf(2 * cfg.vocabSize, label: "decode.verificationLogits")

        // Qwen 3.6 & Inkling 2 decode scratch — allocated once here, never in the hot path.
        if cfg.attnOutputGate || cfg.family == .inkling2 {
            self.qPackedScratch = cfg.attnOutputGate ? (try buf(2 * maxQ, label: "decode.qPackedScratch")) : nil
            self.attnGateScratch = try buf(maxQ, label: "decode.attnGateScratch")
        } else {
            self.qPackedScratch = nil
            self.attnGateScratch = nil
        }
        if cfg.hasLinearAttentionLayers {
            let la = cfg.linearAttention
            self.gdnQKVRaw = try buf(la.qkvDim, label: "decode.gdnQKVRaw")
            self.gdnConvOut = try buf(la.qkvDim, label: "decode.gdnConvOut")
            self.gdnZ = try buf(la.valueDim, label: "decode.gdnZ")
            self.gdnA = try buf(la.numVHeads, label: "decode.gdnA")
            self.gdnB = try buf(la.numVHeads, label: "decode.gdnB")
            self.gdnY = try buf(la.valueDim, label: "decode.gdnY")
            self.gdnOut = try buf(la.valueDim, label: "decode.gdnOut")
        } else {
            self.gdnQKVRaw = nil
            self.gdnConvOut = nil
            self.gdnZ = nil
            self.gdnA = nil
            self.gdnB = nil
            self.gdnY = nil
            self.gdnOut = nil
        }
        self.sharedScalarGateBuf = cfg.sharedExpertGated ? try buf(1, label: "decode.sharedScalarGate") : nil
        self.shortConvBCX = cfg.hasShortConvLayers ? try buf(3 * D, label: "decode.shortConvBCX") : nil
        self.shortConvY = cfg.hasShortConvLayers ? try buf(D, label: "decode.shortConvY") : nil
        if cfg.family == .maxwell {
            self.mhcHPre = try buf(4, label: "decode.mhcHPre")
            self.mhcHPost = try buf(4, label: "decode.mhcHPost")
            self.mhcHRes = try buf(16, label: "decode.mhcHRes")
            self.mhcAggregated = try buf(D, label: "decode.mhcAggregated")
            let chunk = max(1, runtimeConfiguration.prefillChunkTokens)
            self.mhcPrefillHPre = try buf(chunk * 4, label: "prefill.mhcHPre")
            self.mhcPrefillHPost = try buf(chunk * 4, label: "prefill.mhcHPost")
            self.mhcPrefillHRes = try buf(chunk * 16, label: "prefill.mhcHRes")
            self.mhcPrefillAggregated = try buf(chunk * D, label: "prefill.mhcAggregated")
        } else {
            self.mhcHPre = nil
            self.mhcHPost = nil
            self.mhcHRes = nil
            self.mhcAggregated = nil
            self.mhcPrefillHPre = nil
            self.mhcPrefillHPost = nil
            self.mhcPrefillHRes = nil
            self.mhcPrefillAggregated = nil
        }
        if cfg.family == .inkling2 {
            self.inklingAttnRes = try Inkling2AttnRes(context: ctx)
            self.inklingController = try Inkling2Controller(context: ctx)
            self.inklingBlocksBuffer = try buf(4 * D, label: "inkling.blocks")
            self.inklingPrelude = try buf(D, label: "inkling.prelude")
            self.inklingBank = try buf(D, label: "inkling.bank")
            self.inklingBankOut = try buf(D, label: "inkling.bankOut")
            self.inklingMessages = try buf(4 * D, label: "inkling.messages")
            self.inklingMixOut = try buf(4 * D, label: "inkling.mixOut")
            self.inklingQIn = try buf(D, label: "inkling.qIn")
            self.inklingKIn = try buf(D, label: "inkling.kIn")
            self.inklingVIn = try buf(D, label: "inkling.vIn")
            self.inklingCtrlGateIn = try buf(2 * D, label: "inkling.ctrlGateIn")
            self.inklingCtrlGateOut = try buf(3 * 64, label: "inkling.ctrlGateOut")
            self.inklingCtrlRms = try buf(6, MemoryLayout<Float>.stride, label: "inkling.ctrlRms")
            self.inklingCtrlGainOut = try buf(D, label: "inkling.ctrlGainOut")
            self.inklingCtrlForgetOut = try buf(D, label: "inkling.ctrlForgetOut")
            var gpuArgBufs: [MTLBuffer] = []
            var gpuStatusBufs: [MTLBuffer] = []
            var gpuOutBufs: [MTLBuffer] = []
            for p in 0..<2 {
                guard let arg = self.moe.makeEmptyRoutedArgumentBuffer(device: ctx.device) else {
                    throw ModelError.residentBufferWrapFailed
                }
                arg.label = "inkling.gpuSelectArg.\(p)"
                gpuArgBufs.append(arg)
                gpuStatusBufs.append(try buf(1, MemoryLayout<UInt32>.stride,
                                             label: "inkling.gpuSelectStatus.\(p)"))
                gpuOutBufs.append(try buf(cfg.topKExperts + 1, MemoryLayout<UInt32>.stride,
                                          label: "inkling.gpuSelectOut.\(p)"))
            }
            self.inklingGPUSelectArgBufs = gpuArgBufs
            self.inklingGPUSelectStatusBufs = gpuStatusBufs
            self.inklingGPUSelectOutBufs = gpuOutBufs
            let regretBytes = max(1, cfg.numLayers * cfg.numExperts) * MemoryLayout<Float>.stride
            guard let regretBuf = ctx.device.makeBuffer(length: regretBytes,
                                                        options: .storageModeShared) else {
                throw ModelError.residentBufferWrapFailed
            }
            regretBuf.label = "inkling.ghostRegret"
            memset(regretBuf.contents(), 0, regretBytes)
            self.inklingGhostRegretBuffer = regretBuf

            let qView = try model.loopCrossPassQueries()
            let kvView = try model.loopCrossPassKVQueries()
            let qPtr = qView.buffer.contents().advanced(by: Int(qView.offset))
            let kvPtr = kvView.buffer.contents().advanced(by: Int(kvView.offset))
            let rowBytes = D * 2 // BF16
            var msgQueries: [MTLBuffer] = []
            for i in 0..<12 {
                guard let b = ctx.device.makeBuffer(length: 4 * rowBytes, options: .storageModeShared) else {
                    throw ModelError.residentBufferWrapFailed
                }
                b.label = "inkling.loopMsgQueries.\(i)"
                let dst = b.contents()
                memcpy(dst, qPtr.advanced(by: (2 * i) * rowBytes), rowBytes)
                memcpy(dst.advanced(by: rowBytes), kvPtr.advanced(by: (2 * i) * rowBytes), rowBytes)
                memcpy(dst.advanced(by: 2 * rowBytes), kvPtr.advanced(by: (2 * i + 1) * rowBytes), rowBytes)
                memcpy(dst.advanced(by: 3 * rowBytes), qPtr.advanced(by: (2 * i + 1) * rowBytes), rowBytes)
                msgQueries.append(b)
            }
            self.inklingMsgQueries = msgQueries
            self.inklingAttn = try Inkling2AttentionDecode(
                context: ctx,
                kBits: kv?.keyPrecision == .int8 ? 8 : 16,
                vBits: kv?.valuePrecision == .int8 ? 8 : 16)
            self.inklingSConv = try Inkling2SConv(context: ctx)
            self.inklingR = try buf(384, label: "inkling.r")
            self.inklingSinks = try buf(24, label: "inkling.sinks")
            self.inklingGate = try buf(3072, label: "inkling.gate")
            self.inklingDynamicTaps = try buf(32, label: "inkling.dynamicTaps")
            let sconvBytes = 48 * 19968 * MemoryLayout<Float>.stride
            guard let sconvBuf = ctx.device.makeBuffer(length: sconvBytes, options: .storageModeShared) else {
                throw ModelError.residentBufferWrapFailed
            }
            sconvBuf.label = "inkling.sconvState"
            memset(sconvBuf.contents(), 0, sconvBytes)
            self.inklingSConvState = sconvBuf
            if runtimeConfiguration.tempoMode && runtimeConfiguration.tempoRollback {
                guard let specBuf = ctx.device.makeBuffer(length: sconvBytes,
                                                          options: .storageModeShared) else {
                    throw ModelError.residentBufferWrapFailed
                }
                specBuf.label = "inkling.sconvSpeculativeState"
                memset(specBuf.contents(), 0, sconvBytes)
                self.inklingSConvSpeculativeState = specBuf
            } else {
                self.inklingSConvSpeculativeState = nil
            }
            guard let partials = ctx.device.makeBuffer(length: Inkling2AttentionDecode.splitPartialsBytes,
                                                       options: .storageModePrivate) else {
                throw ModelError.residentBufferWrapFailed
            }
            partials.label = "inkling.attnSplitPartials"
            self.inklingAttnPartials = partials
            // 48 layer visits plus the head.
            self.inklingSpinner = CompletionSpinner.enabled
                ? CompletionSpinner(device: ctx.device, keys: 49) : nil
        } else {
            self.inklingAttnRes = nil
            self.inklingController = nil
            self.inklingBlocksBuffer = nil
            self.inklingPrelude = nil
            self.inklingBank = nil
            self.inklingBankOut = nil
            self.inklingMessages = nil
            self.inklingMixOut = nil
            self.inklingQIn = nil
            self.inklingKIn = nil
            self.inklingVIn = nil
            self.inklingCtrlGateIn = nil
            self.inklingCtrlGateOut = nil
            self.inklingCtrlRms = nil
            self.inklingCtrlGainOut = nil
            self.inklingCtrlForgetOut = nil
            self.inklingGPUSelectArgBufs = []
            self.inklingGPUSelectStatusBufs = []
            self.inklingGPUSelectOutBufs = []
            self.inklingGhostRegretBuffer = nil
            self.inklingMsgQueries = []
            self.inklingAttn = nil
            self.inklingSConv = nil
            self.inklingR = nil
            self.inklingSinks = nil
            self.inklingGate = nil
            self.inklingDynamicTaps = nil
            self.inklingSConvState = nil
            self.inklingSConvSpeculativeState = nil
            self.inklingAttnPartials = nil
            self.inklingSpinner = nil
        }
        let spinDecode = CompletionSpinner.forcedOn
            || (CompletionSpinner.enabled && cfg.hyperConnections.enabled)
        // The awake buffer was measured on the hyper-connection families
        // (Qwen4, Qwen3.8) only; a spinner forced on elsewhere
        // (STOWAWAY_DECODE_WAIT=spin) runs without it.
        let awakePipeline = CompletionSpinner.awakeEnabled && cfg.hyperConnections.enabled
            ? try ctx.pipeline("decode_awake_noop") : nil
        self.decodeSpinner = cfg.family != .inkling2 && spinDecode
            ? CompletionSpinner(device: ctx.device, keys: cfg.numLayers + 1,
                                awakePipeline: awakePipeline) : nil
        if cfg.family == .qwen36MTP || cfg.family == .qwen38flashMTP {
            guard let tokenBlock = ctx.device.makeBuffer(
                length: Self.mtpChunkCapacity * MemoryLayout<UInt32>.stride,
                options: .storageModeShared) else {
                throw ModelError.residentBufferWrapFailed
            }
            self.mtpTokenBlock = tokenBlock
            self.mtpEmbeddingBlock = try buf(Self.mtpChunkCapacity * D, label: "mtp.embedding")
            self.mtpNormalizedEmbeddingBlock = try buf(Self.mtpChunkCapacity * D, label: "mtp.normalizedEmbedding")
            self.mtpNormalizedHiddenBlock = try buf(Self.mtpChunkCapacity * D, label: "mtp.normalizedHidden")
            // Qwen 3.6 concatenates the two normalized branches and runs one
            // projection; Qwen3.8-Flash-Next projects each separately and adds.
            // The wider block covers the concatenation the first needs and the
            // wide residual the second reads.
            let fuseWidth = max(2 * D, Self.residualWidthFor(cfg))
            self.mtpConcatBlock = try buf(Self.mtpChunkCapacity * fuseWidth,
                                          label: "mtp.concat")
            self.mtpProjectedBlock = try buf(Self.mtpChunkCapacity * D, label: "mtp.projected")
            self.mtpTargetHiddenBlock = try buf(
                Self.mtpChunkCapacity * Self.residualWidthFor(cfg),
                label: "mtp.targetHidden")
        } else {
            self.mtpTokenBlock = nil
            self.mtpEmbeddingBlock = nil
            self.mtpNormalizedEmbeddingBlock = nil
            self.mtpNormalizedHiddenBlock = nil
            self.mtpConcatBlock = nil
            self.mtpProjectedBlock = nil
            self.mtpTargetHiddenBlock = nil
        }
        self.mtpPrefillReadback = nil

        func sharedProj(_ view: TensorView, rows: UInt32, cols: UInt32) -> SharedExpertProjection {
            SharedExpertProjection(weights: view.buffer,
                                 scales: view.buffer,
                                 biases: view.buffer,
                                 weightsOffset: Int(view.offset),
                                 scalesOffset: Int(view.scaleOffset),
                                 biasesOffset: Int(view.biasOffset),
                                 rows: rows,
                                 cols: cols)
        }
        var sharedViews: [LayerSharedExpertProjections?] = []
        sharedViews.reserveCapacity(cfg.numLayers)
        for L in 0..<cfg.numLayers {
            guard cfg.layerRunsSharedStage(L) else {
                sharedViews.append(nil)
                continue
            }
            let F_L = cfg.layerIntermediateSize(L)
            let gate = try model.sharedExpertGate(layer: L)
            let up = try model.sharedExpertUp(layer: L)
            let down = try model.sharedExpertDown(layer: L)
            sharedViews.append(LayerSharedExpertProjections(
                gate: sharedProj(gate, rows: UInt32(F_L), cols: UInt32(D)),
                up: sharedProj(up, rows: UInt32(F_L), cols: UInt32(D)),
                down: sharedProj(down, rows: UInt32(D), cols: UInt32(F_L)),
                scalarGate: cfg.sharedExpertGated
                    ? try model.sharedExpertScalarGate(layer: L) : nil))
        }
        self.sharedExpertProjections = sharedViews

        func bf16OnesBuffer(count: Int, label: String) throws -> MTLBuffer {
            // `max(count, 1)`: a dense model has no experts, so its per-expert
            // scale holds nothing -- and Metal needs a non-empty allocation.
            // Nothing reads it on that path (the router stage is skipped), so
            // the one element is a placeholder, not a value.
            guard let buf = device.makeBuffer(
                length: max(count, 1) * MemoryLayout<UInt16>.size,
                options: .storageModeShared) else {
                throw ModelError.residentBufferWrapFailed
            }
            let dst = buf.contents().assumingMemoryBound(to: UInt16.self)
            for i in 0..<count { dst[i] = 0x3F80 }  // BF16 1.0
            buf.label = label
            return buf
        }

        // Plain linear router (Qwen): one shared BF16 ones buffer keeps
        // the router kernel's effective_scale multiply neutral, and a ones
        // per_expert_scale keeps the top-k weights untouched. (Softmax
        // over top-k then renormalize equals Qwen's softmax over all
        // experts then renormalize the selected top-k.)
        if cfg.routerScaled {
            // Gemma 4: the router reads rms_norm(h) * router.scale * D^-0.5.
            // The per-layer product is folded once into a bf16 vector the
            // router kernel multiplies its input by.
            let scale = 1.0 / Float(D).squareRoot()
            var perLayer: [MTLBuffer] = []
            perLayer.reserveCapacity(cfg.numLayers)
            for L in 0..<cfg.numLayers {
                let routerScale = try model.routerScale(layer: L)
                let src = routerScale.buffer.contents()
                    .advanced(by: Int(routerScale.offset))
                    .assumingMemoryBound(to: UInt16.self)
                guard let buf = device.makeBuffer(length: Int(D) * MemoryLayout<UInt16>.size,
                                                  options: .storageModeShared) else {
                    throw ModelError.residentBufferWrapFailed
                }
                let dst = buf.contents().assumingMemoryBound(to: UInt16.self)
                for i in 0..<Int(D) {
                    dst[i] = Quantization.bf16Bits(Quantization.bf16ToFloat(src[i]) * scale)
                }
                buf.label = "effective_scale.L\(L)"
                perLayer.append(buf)
            }
            self.effectiveScaleBuffers = perLayer
        } else {
            let ones = try bf16OnesBuffer(count: D, label: "effective_scale.ones")
            self.effectiveScaleBuffers = [MTLBuffer](repeating: ones,
                                                     count: cfg.numLayers)
        }
        self.onesPerExpertScale = try bf16OnesBuffer(count: cfg.numExperts,
                                                     label: "per_expert_scale.ones")
        var softmaxOffsets: [MTLBuffer?] = []
        softmaxOffsets.reserveCapacity(cfg.numLayers)
        for L in 0..<cfg.numLayers {
            if cfg.family == .flint {
                let view = try model.softmaxOffset(layer: L)
                let byteCount = cfg.numHeads * MemoryLayout<UInt16>.size
                guard let buf = device.makeBuffer(
                    bytes: view.buffer.contents().advanced(by: Int(view.offset)),
                    length: byteCount,
                    options: .storageModeShared) else {
                    throw ModelError.residentBufferWrapFailed
                }
                buf.label = "flint.softmaxOffset.L\(L)"
                softmaxOffsets.append(buf)
            } else {
                softmaxOffsets.append(nil)
            }
        }
        self.layerSoftmaxOffsets = softmaxOffsets
        if profile.keepExpertCacheWired {
            model.setKeepExpertCacheWired(true)
            model.setExpertCachePinned(true)
        }
        // Last, after everything that can throw, and paired with the
        // `moe.slotResidency` deinit checks: an init that throws earlier
        // leaves nothing attached.
        if let slotResidency = model.slotResidency {
            slotResidency.attach(to: context.queue)
            moe.slotResidency = slotResidency
        }
        self.dflashShadow = DFlashShadow.fromEnvironment(model: model, context: context)
        let singleCBEligible = SingleCBMoEController.enabled
            && cfg.family != .inkling2
            && cfg.numExperts > 0
            && moe.slotResidency != nil
            && cfg.topKExperts <= moe.maxStreamedExperts
            && cfg.executionVisits.count == cfg.numLayers
            && decodeExpertExecution != .gpuResidency
        self.singleCBController = singleCBEligible
            ? SingleCBMoEController(runner: self) : nil
    }

    /// The DFlash shadow's scores so far, one line, or nil when shadow mode is off.
    public func dflashShadowSummary() -> String? { dflashShadow?.summary() }

    deinit {
        // Set only together with the attach at the end of init.
        if let slotResidency = moe.slotResidency {
            slotResidency.detach(from: ctx.queue)
        }
    }

    /// The window in which dense attention is exact for this model, or nil
    /// for a family without sparse attention.
    var qsaExactness: QSAExactness? {
        guard cfg.sparseIndexer.enabled else { return nil }
        return QSAExactness(budget: Self.qsaBudget(cfg.sparseIndexer),
                            compressRatio: cfg.sparseIndexer.compressRatio)
    }

    /// The indexer's key budget, with `STOWAWAY_QSA_BUDGET` able to lower it.
    ///
    /// Verification knob, not a tuning one. At the shipped budget the sparse
    /// path only engages past 2,051 tokens, which makes every check of it a
    /// multi-thousand-token run; lowering the budget moves the boundary down
    /// so the same code runs against a reference at a length that can be
    /// diffed in seconds. It only ever lowers.
    static func qsaBudget(_ config: SparseIndexerConfig) -> Int {
        guard let raw = ProcessInfo.processInfo.environment["STOWAWAY_QSA_BUDGET"],
              let value = Int(raw), value > 0 else { return config.budget }
        return min(value, config.budget)
    }

    /// Refuses a position the sparse-attention path cannot serve faithfully.
    /// See `QSAIndexerRequired` for why this is an error rather than a note.
    func requireQSAExact(visibleKeys: Int) throws {
        guard qsaIndexer == nil, let exactness = qsaExactness,
              !exactness.isDenseExact(visibleKeys: visibleKeys) else { return }
        throw QSAIndexerRequired(visibleKeys: visibleKeys,
                                 exactWindow: exactness.maximumExactVisibleKeys)
    }

    /// The same gate for prefill.
    ///
    /// Both paths select now, so this only fires for a family that declares a
    /// sparse indexer without one being built -- which nothing does today,
    /// and which would otherwise attend densely and say nothing about it.
    func requireQSADensePrefill(visibleKeys: Int) throws {
        try requireQSAExact(visibleKeys: visibleKeys)
    }

    /// The full-attention layer whose indexer state the dumps capture: the
    /// first one, where the decode and prefill paths still share an input.
    static let qsaSnapshotLayer = 3

    /// Forces the one-token-at-a-time prefill for hyper-connection families
    /// (`STOWAWAY_SEQUENTIAL_HC_PREFILL=1`). It is the reference the batched
    /// path is checked against, and far too slow to ship.
    static let sequentialHyperConnectionPrefill =
        ProcessInfo.processInfo.environment["STOWAWAY_SEQUENTIAL_HC_PREFILL"] == "1"

    /// Residual width for a config, before `self` is fully initialized.
    private static func residualWidthFor(_ config: ArchConfig) -> Int {
        config.hyperConnections.enabled
            ? config.hiddenSize * config.hyperConnections.count
            : config.hiddenSize
    }

    /// Expert-cache statistics as of the prefill/decode handover, so the
    /// decode phase's own I/O can be reported (`STOWAWAY_DECODE_IO_TRACE=1`).
    static let decodeIOTraceEnabled =
        ProcessInfo.processInfo.environment["STOWAWAY_DECODE_IO_TRACE"] == "1"
    var decodeIOBaseline: ExpertStreamingStatistics?

    /// Expert I/O attributable to decode alone: totals now, minus the
    /// handover snapshot.
    public func decodeExpertIO() -> (hits: UInt64, misses: UInt64, bytes: UInt64)? {
        guard let baseline = decodeIOBaseline else { return nil }
        let now = model.routedExpertStatistics()
        return (now.hits &- baseline.hits,
                now.misses &- baseline.misses,
                now.bytesRead &- baseline.bytesRead)
    }

    /// Keep the routed-expert slot cache wired across prefill as well as
    /// decode. The decision is `profile.keepExpertCacheWired`, the row's own
    /// measured value; the tri-state env override that used to force it either
    /// way measured a wash (-0.37%) and is gone.
    ///
    /// Decode reads the same expert bytes either way -- measured identical,
    /// 9.18 against 9.16 GiB at the same 70.5% hit rate -- but with ANE
    /// prefill it waits 3.6x longer on them (3129 ms against 859 ms). Same
    /// reads, far longer awaits, which points at the read *destinations*
    /// faulting rather than at the reads themselves. Holding the cache wired
    /// through prefill is the direct test of that.

    public func reset() {
        kv?.reset()
        gdnState?.reset()
        shortConvState?.reset()
        if let inklingSConvState {
            // A drain failure leaves the taps to be zeroed by the next
            // position-0 prefill, which is what happened before this reset.
            try? drainQueueForInklingState(inklingSConvState)
            memset(inklingSConvState.contents(), 0, inklingSConvState.length)
        }
        try? settleInklingSpunBuffers()
        resetPLEState()
        qsaIndexer?.reset()
        noteStoresReserved()
        resetTransientState()
        resetTempoGhostRegret()
        resetLastTokenTempoState()
        clearVisionState()
    }

    /// Waits until every command buffer already committed to the queue has
    /// finished, so the CPU may read or overwrite Inkling's convolution taps.
    /// The decode path commits each layer's MLP convolution without waiting.
    func drainQueueForInklingState(_ state: MTLBuffer) throws {
        guard let cb = ctx.queue.makeCommandBuffer() else {
            throw ModelError.residentBufferWrapFailed
        }
        cb.label = "inkling.sconvState.drain"
        cb.commit()
        cb.waitUntilCompleted()
        if let error = cb.error { throw error }
    }

    /// Reset one slot's KV rows and GDN state, leaving the other sequences'
    /// live state intact. Used when a single batched sequence fails. It does not
    /// advise pages back to the OS (`KVCacheManager.reset(slot:)` only moves the
    /// cursor), so it is safe while another slot is mid-step.
    ///
    /// PLE and QSA transient state is per-runner, not per-slot, and is left to
    /// the whole-runner `reset()`.
    public func reset(slot: Int) {
        kv?.reset(slot: slot)
        gdnState?.reset(slot: slot)
        shortConvState?.reset(slot: slot)
        clearVisionState(slot: slot)
    }

    /// Clear one sequence's state under the step gate, for starting a batched
    /// request. The KV and GDN regions are per-slot; the PLE latch and the
    /// transient cursors are per-runner, and are cleared here because the gate
    /// means no other step is in flight. The QSA indexer is per-sequence and
    /// only slot 0 may reset it.
    public func resetSequence(slot: Int) async {
        // A cancelled start has nothing to reset; skip rather than trap.
        do { try await forwardStepGate.acquire() } catch { return }
        kv?.reset(slot: slot)
        gdnState?.reset(slot: slot)
        shortConvState?.reset(slot: slot)
        resetPLEState()
        if slot == 0 { qsaIndexer?.reset() }
        resetTransientState()
        if slot == 0 { resetLastTokenTempoState() }
        // A vision input attached for this request survives the reset that
        // starts it; only the previous sequence's rotary offset goes.
        setRopePositionOffset(0, slot: slot)
        await forwardStepGate.release()
    }

    public var continuationPosition: Int {
        kv?.position ?? 0
    }

    public func prepareForContinuation(expectedPosition: Int) throws {
        guard let kv else {
            throw PrefillError.prefillCursorMismatch(
                "continuation requires an initialized KV cache")
        }
        guard expectedPosition > 0, kv.position == expectedPosition else {
            throw PrefillError.prefillCursorMismatch(
                "continuation expected KV position \(expectedPosition), current \(kv.position)")
        }
        resetTransientState()
    }

    /// `byteCount` bytes in a mapping of their own, filled by `fill`.
    private static func mappedPayload(
        byteCount: Int, fill: (UnsafeMutableRawPointer) throws -> Void
    ) throws -> Data {
        guard byteCount > 0,
              let base = mmap(nil, byteCount, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0),
              base != MAP_FAILED else {
            throw ModelError.residentBufferWrapFailed
        }
        do {
            try fill(base)
        } catch {
            munmap(base, byteCount)
            throw error
        }
        return Data(bytesNoCopy: base, count: byteCount, deallocator: .unmap)
    }

    /// Payload bytes a snapshot of the current state would take.
    public func inferenceStateBytes() -> Int {
        guard let kv, kv.position > 0 else { return 0 }
        let kvBytes = (try? kv.snapshotSegmentLengths(at: kv.position).reduce(0, +)) ?? 0
        let stateBytes = gdnState?.snapshotSegmentLengths(precision: gdnSnapshotPrecision).reduce(0, +)
            ?? shortConvState?.snapshotSegmentLengths().reduce(0, +)
            ?? inklingSConvState?.length ?? 0
        let sparseBytes = (try? sparseSnapshotLayout(position: kv.position).allLengths
            .reduce(0, +)) ?? 0
        return kvBytes + stateBytes + sparseBytes
    }

    /// Whether snapshots are large enough that a session keeps only the newest
    /// of a conversation and saves it once the session is quiet (or released),
    /// never once per reply: Inkling 2's 48 layer visits, and Qwen4's ~64 MB
    /// of recurrent state plus ~14 KB a token, which an agent loop would
    /// otherwise write to the SSD at every tool call.
    public var snapshotsAreLarge: Bool { cfg.family == .inkling2 || qsaIndexer != nil }

    /// Bytes the K/V cache holds now (it grows with the conversation).
    /// Bytes the K/V cache and the sparse indexer's key caches hold now:
    /// both grow with the conversation, and the `--ram` plan budgets both.
    public var kvAllocatedBytes: Int { (kv?.allocatedBytes ?? 0) + (qsaIndexer?.allocatedBytes ?? 0) }

    private struct PreparedInferenceStateCapture {
        let kv: KVCacheManager
        let position: Int
        let kvLengths: [Int]
        let gdnPrecision: GDNSnapshotPrecision
        let gdnLengths: [Int]
        let sparse: SparseSnapshotLayout
        let payloadBytes: Int
        let descriptor: InferenceStateSnapshotDescriptor
    }

    private func prepareInferenceStateCapture(
        maximumBytes: Int?
    ) throws -> PreparedInferenceStateCapture {
        guard let kv, kv.position > 0 else {
            throw InferenceStateSnapshotError.invalidPosition(kv?.position ?? 0)
        }
        // KV written under image positions restores only with its rotary
        // offset, so the snapshot carries it. An image still waiting to be
        // prefilled is not state yet.
        guard pendingVision == nil else {
            throw VisionError.unsupportedPrefill("an attached image has not been prefilled")
        }
        let kvLengths = try kv.snapshotSegmentLengths(at: kv.position)
        let gdnPrecision = gdnState != nil ? gdnSnapshotPrecision : .fp32
        let gdnLengths = gdnState?.snapshotSegmentLengths(precision: gdnPrecision)
            ?? shortConvState?.snapshotSegmentLengths()
            ?? inklingSConvState.map { [$0.length] } ?? []
        if let inklingSConvState {
            // The last layer's convolution update is committed without a
            // wait; drain the queue so the buffer holds this prefix's taps.
            try drainQueueForInklingState(inklingSConvState)
        }
        // Qwen4's indexer keys and n-gram window (`+SparseSnapshot`).
        if snapshotNeedsDrain { try drainQueueForSnapshot() }
        let sparse = try sparseSnapshotLayout(position: kv.position)
        var payloadBytes = 0
        for length in kvLengths + gdnLengths + sparse.allLengths {
            let (next, overflow) = payloadBytes.addingReportingOverflow(length)
            guard !overflow else { throw InferenceStateSnapshotError.integerOverflow }
            payloadBytes = next
        }
        if let maximumBytes, payloadBytes > maximumBytes {
            throw InferenceStateSnapshotError.exceedsLimit(
                bytes: payloadBytes,
                limit: maximumBytes)
        }
        let expertWarm = model.routedExpertSnapshotWarmHints(
            maxPerLayer: Self.snapshotExpertWarmMaxPerLayer)
        let descriptor = InferenceStateSnapshotDescriptor(
            position: kv.position,
            kvSegmentLengths: kvLengths,
            gdnSegmentLengths: gdnLengths,
            payloadBytes: payloadBytes,
            ropePositionOffset: ropePositionOffset(slot: 0),
            holdsImages: visionKVSlots.contains(0),
            indexerLayers: sparse.indexerLayers,
            indexerSegmentLengths: sparse.indexerLengths,
            pleSegmentLengths: sparse.pleLengths,
            gdnStateFormat: gdnState != nil ? gdnPrecision.label : nil,
            expertWarm: expertWarm)
        return PreparedInferenceStateCapture(
            kv: kv, position: kv.position, kvLengths: kvLengths,
            gdnPrecision: gdnPrecision, gdnLengths: gdnLengths,
            sparse: sparse, payloadBytes: payloadBytes, descriptor: descriptor)
    }

    public func captureInferenceState(
        maximumBytes: Int? = nil
    ) throws -> InferenceStateSnapshot {
        let prepared = try prepareInferenceStateCapture(maximumBytes: maximumBytes)
        // Hundreds of megabytes, a different size each reply: malloc keeps
        // such a block's pages after it is freed, so the process held one it
        // no longer used. A mapping goes back to the system at once.
        let payload = try Self.mappedPayload(byteCount: prepared.payloadBytes) { base in
            var used = try prepared.kv.writeSnapshotPayload(
                to: base, segmentLengths: prepared.kvLengths)
            if let gdnState {
                used += try gdnState.writeSnapshotPayload(
                    to: base + used, segmentLengths: prepared.gdnLengths,
                    precision: prepared.gdnPrecision)
            } else if let shortConvState {
                used += try shortConvState.writeSnapshotPayload(
                    to: base + used, segmentLengths: prepared.gdnLengths)
            } else if let inklingSConvState {
                memcpy(base + used, inklingSConvState.contents(), inklingSConvState.length)
                used += inklingSConvState.length
            }
            used += try writeSparseSnapshot(
                to: base + used, position: prepared.position, layout: prepared.sparse)
            guard used == prepared.payloadBytes else {
                throw InferenceStateSnapshotError.invalidPayloadSize(
                    expected: prepared.payloadBytes, actual: used)
            }
        }
        guard payload.count == prepared.payloadBytes else {
            throw InferenceStateSnapshotError.invalidPayloadSize(
                expected: prepared.payloadBytes, actual: payload.count)
        }
        return InferenceStateSnapshot(descriptor: prepared.descriptor, payload: payload)
    }

    /// Streams the inference state directly from `.storageModeShared` Metal
    /// buffers to `payloadURL` in bounded `F_NOCACHE` chunks while computing a
    /// running SHA-256 — zero full-payload RAM allocation and identical on-disk
    /// bytes to `captureInferenceState`.
    public func captureInferenceStateStreaming(
        to payloadURL: URL,
        maximumBytes: Int? = nil
    ) throws -> (descriptor: InferenceStateSnapshotDescriptor, sha256: String) {
        let prepared = try prepareInferenceStateCapture(maximumBytes: maximumBytes)
        let writer = try SnapshotStreamWriter(url: payloadURL)
        var used = try prepared.kv.writeSnapshotPayload(
            to: writer, segmentLengths: prepared.kvLengths)
        if let gdnState {
            used += try gdnState.writeSnapshotPayload(
                to: writer, segmentLengths: prepared.gdnLengths,
                precision: prepared.gdnPrecision)
        } else if let shortConvState {
            used += try shortConvState.writeSnapshotPayload(
                to: writer, segmentLengths: prepared.gdnLengths)
        } else if let inklingSConvState {
            try writer.write(from: inklingSConvState.contents(), count: inklingSConvState.length)
            used += inklingSConvState.length
        }
        used += try writeSparseSnapshot(
            to: writer, position: prepared.position, layout: prepared.sparse)
        guard used == prepared.payloadBytes else {
            throw InferenceStateSnapshotError.invalidPayloadSize(
                expected: prepared.payloadBytes, actual: used)
        }
        let finished = try writer.finish()
        guard finished.bytesWritten == prepared.payloadBytes else {
            throw InferenceStateSnapshotError.invalidPayloadSize(
                expected: prepared.payloadBytes, actual: finished.bytesWritten)
        }
        return (prepared.descriptor, finished.sha256)
    }









    /// Whether a captured snapshot can ever be put back. A runner with a
    /// sparse indexer or an n-gram block (Qwen4, Qwen3.8-Flash-Next) carries
    /// both in its snapshots (`+SparseSnapshot`) and restores them, except
    /// with the opt-in DFlash drafter attached: its context is not in the
    /// snapshot, so such a runner resumes only from its live KV, and saving
    /// would be SSD writes no request can use. Fixed for the runner's
    /// lifetime: all three are set at load.
    public var canRestoreInferenceState: Bool {
        (qsaIndexer == nil && pleBlock == nil) || dflashShadow == nil
    }

    public func restoreInferenceState(_ snapshot: InferenceStateSnapshot) throws {
        // Whatever image state the live KV had goes; the snapshot's own is
        // put back once its KV is in place.
        clearVisionState()
        do {
            let descriptor = snapshot.descriptor
            guard descriptor.version == InferenceStateSnapshotDescriptor.currentVersion else {
                throw InferenceStateSnapshotError.unsupportedVersion(descriptor.version)
            }
            guard descriptor.position > 0, descriptor.position <= maxContext else {
                throw InferenceStateSnapshotError.invalidPosition(descriptor.position)
            }
            let expectedBytes = try descriptor.validatedPayloadBytes()
            guard snapshot.payload.count == expectedBytes else {
                throw InferenceStateSnapshotError.invalidPayloadSize(
                    expected: expectedBytes,
                    actual: snapshot.payload.count)
            }
            guard let kv else { throw InferenceStateSnapshotError.invalidLayout }
            // A drafter's context is not in a snapshot (`canRestoreInferenceState`).
            guard canRestoreInferenceState else {
                throw InferenceStateSnapshotError.stateNotInSnapshot("DFlash drafter")
            }
            guard let gdnPrecision = descriptor.resolvedGDNSnapshotPrecision else {
                throw InferenceStateSnapshotError.invalidLayout
            }
            try snapshot.payload.withUnsafeBytes { bytes in
                var offset = 0
                prepareElasticExpertSlots(forTokens: descriptor.position, slot: 0)
                try kv.restoreSnapshot(
                    position: descriptor.position,
                    segmentLengths: descriptor.kvSegmentLengths,
                    bytes: bytes,
                    offset: &offset)
                if let gdnState {
                    try gdnState.restoreSnapshot(
                        segmentLengths: descriptor.gdnSegmentLengths,
                        bytes: bytes,
                        offset: &offset,
                        precision: gdnPrecision)
                } else if descriptor.gdnStateFormat != nil {
                    throw InferenceStateSnapshotError.invalidLayout
                } else if let shortConvState {
                    try shortConvState.restoreSnapshot(
                        segmentLengths: descriptor.gdnSegmentLengths,
                        bytes: bytes,
                        offset: &offset)
                } else if let inklingSConvState {
                    try drainQueueForInklingState(inklingSConvState)
                    let length = inklingSConvState.length
                    guard descriptor.gdnSegmentLengths == [length],
                          offset >= 0, offset <= bytes.count - length,
                          let source = bytes.baseAddress?.advanced(by: offset) else {
                        throw InferenceStateSnapshotError.invalidLayout
                    }
                    memcpy(inklingSConvState.contents(), source, length)
                    offset += length
                } else if !descriptor.gdnSegmentLengths.isEmpty {
                    throw InferenceStateSnapshotError.invalidLayout
                }
                // Qwen4's indexer keys and n-gram state, or a refusal when
                // this model has them and the snapshot does not.
                try restoreSparseSnapshot(descriptor, bytes: bytes, offset: &offset)
                guard offset == bytes.count else {
                    throw InferenceStateSnapshotError.invalidLayout
                }
            }
            noteStoresReserved()
            resetTransientState()
            resetTempoGhostRegret()
            setRopePositionOffset(descriptor.ropePositionOffset ?? 0, slot: 0)
            if descriptor.holdsImages == true { visionKVSlots.insert(0) }
        } catch {
            reset()
            throw error
        }
    }

    /// Streams a snapshot payload directly from `payloadURL` (`F_NOCACHE`,
    /// bounded chunks) into `.storageModeShared` Metal buffers while computing
    /// a running SHA-256. Calls `reset()` on any size, layout, I/O, or hash
    /// mismatch so partial or corrupt state never survives.
    public func restoreInferenceStateStreaming(
        descriptor: InferenceStateSnapshotDescriptor,
        from payloadURL: URL,
        expectedSHA256: String? = nil
    ) throws {
        clearVisionState()
        do {
            guard descriptor.version == InferenceStateSnapshotDescriptor.currentVersion else {
                throw InferenceStateSnapshotError.unsupportedVersion(descriptor.version)
            }
            guard descriptor.position > 0, descriptor.position <= maxContext else {
                throw InferenceStateSnapshotError.invalidPosition(descriptor.position)
            }
            let expectedBytes = try descriptor.validatedPayloadBytes()
            guard let kv else { throw InferenceStateSnapshotError.invalidLayout }
            guard canRestoreInferenceState else {
                throw InferenceStateSnapshotError.stateNotInSnapshot("DFlash drafter")
            }
            guard let gdnPrecision = descriptor.resolvedGDNSnapshotPrecision else {
                throw InferenceStateSnapshotError.invalidLayout
            }
            let reader = try SnapshotStreamReader(url: payloadURL)
            guard reader.fileSize == expectedBytes else {
                throw InferenceStateSnapshotError.invalidPayloadSize(
                    expected: expectedBytes, actual: reader.fileSize)
            }
            prepareElasticExpertSlots(forTokens: descriptor.position, slot: 0)
            try kv.restoreSnapshot(
                position: descriptor.position,
                segmentLengths: descriptor.kvSegmentLengths,
                from: reader)
            if let gdnState {
                try gdnState.restoreSnapshot(
                    segmentLengths: descriptor.gdnSegmentLengths,
                    from: reader,
                    precision: gdnPrecision)
            } else if descriptor.gdnStateFormat != nil {
                throw InferenceStateSnapshotError.invalidLayout
            } else if let shortConvState {
                try shortConvState.restoreSnapshot(
                    segmentLengths: descriptor.gdnSegmentLengths,
                    from: reader)
            } else if let inklingSConvState {
                try drainQueueForInklingState(inklingSConvState)
                let length = inklingSConvState.length
                guard descriptor.gdnSegmentLengths == [length] else {
                    throw InferenceStateSnapshotError.invalidLayout
                }
                try reader.read(into: inklingSConvState.contents(), count: length)
            } else if !descriptor.gdnSegmentLengths.isEmpty {
                throw InferenceStateSnapshotError.invalidLayout
            }
            try restoreSparseSnapshot(descriptor, from: reader)
            _ = try reader.verifyAndFinish(
                expectedBytes: expectedBytes,
                expectedSHA256: expectedSHA256)
            noteStoresReserved()
            resetTransientState()
            resetTempoGhostRegret()
            setRopePositionOffset(descriptor.ropePositionOffset ?? 0, slot: 0)
            if descriptor.holdsImages == true { visionKVSlots.insert(0) }
        } catch {
            reset()
            throw error
        }
    }

    func resetTransientState() {
        prefillChunkState.reset()
        rdadviseSkipUntilPosition = -1
        rdadviseAdaptiveState.reset()
        rdadviseAdaptivePosition = -1
        rdadviseAdaptivePositionBytes = 0
    }

    /// Clears Tempo's cross-token anti-starvation regret. Only called on a
    /// full runner reset or snapshot restore (after any Inkling GPU queue
    /// drain), never between DFlash verify blocks or per-slot resets.
    func resetTempoGhostRegret() {
        for L in tempoGhostRegret.indices {
            for e in tempoGhostRegret[L].indices { tempoGhostRegret[L][e] = 0 }
        }
        if let regretBuf = inklingGhostRegretBuffer {
            memset(regretBuf.contents(), 0, regretBuf.length)
        }
    }

    public internal(set) var totalIoNanos: UInt64 = 0
    public internal(set) var totalCb1Nanos: UInt64 = 0
    public internal(set) var totalCb2Nanos: UInt64 = 0
    public internal(set) var totalHeadNanos: UInt64 = 0
    public internal(set) var totalHeadFusedNanos: UInt64 = 0
    public internal(set) var totalInklingAttnWaitNanos: UInt64 = 0
    public internal(set) var totalInklingAttnGPUNanos: UInt64 = 0
    public internal(set) var totalInklingMoEGPUNanos: UInt64 = 0
    public internal(set) var totalInklingMoEWaitNanos: UInt64 = 0
    public internal(set) var totalInklingHeadWaitNanos: UInt64 = 0
    // Overlap-analysis counters (STOWAWAY_RUNNER_STATS): the per-layer wall spent
    // waiting on the attention+router command buffer (covers the previous
    // layer's routed CB plus this layer's cb1 on the GPU) and the per-layer
    // loop-body wall. body = cb1 + wait + readback/plan + rdadvise + io + cb2.
    public internal(set) var totalWaitNanos: UInt64 = 0
    public internal(set) var totalBodyNanos: UInt64 = 0
    // Between-token segments (STOWAWAY_RUNNER_STATS): what a decode step spends
    // before its layer loop starts -- the produce preamble (cache pin, KV
    // reserve, QSA check), the embed dispatches, the n-gram gather -- and,
    // filled in by the completion loop, the sampler wait, the progress
    // callback and the loop's own remainder. Together with `body` and `head`
    // these account for the whole token, so a GPU gap can be placed.
    /// Prefetch accounting (STOWAWAY_RUNNER_STATS): ring reads issued, and
    /// prefetched experts the cache plan adopted (each one a miss avoided).
    public var totalPrefetchIssued: UInt64 { UInt64(predictivePrefetch?.issuedReads ?? 0) }
    public var totalPrefetchMatchedCompleted: UInt64 { UInt64(predictivePrefetch?.matchedCompleted ?? 0) }
    public var totalPrefetchMatchedInFlight: UInt64 { UInt64(predictivePrefetch?.matchedInFlight ?? 0) }
    public var totalPrefetchMatchedInFlightSkipped: UInt64 { UInt64(predictivePrefetch?.matchedInFlightSkipped ?? 0) }
    public var totalPrefetchMatchedWrong: UInt64 { UInt64(predictivePrefetch?.matchedWrong ?? 0) }
    public var prefetchRingSummary: String? { predictivePrefetch?.summary }
    public internal(set) var totalPrefetchAdopted: UInt64 = 0
    public internal(set) var totalPreambleNanos: UInt64 = 0
    public internal(set) var totalPreambleReleaseNanos: UInt64 = 0
    public internal(set) var totalPreamblePinNanos: UInt64 = 0
    public internal(set) var totalPreambleReserveNanos: UInt64 = 0
    public internal(set) var totalEmbedNanos: UInt64 = 0
    public internal(set) var totalGatherNanos: UInt64 = 0
    public var totalLoopSampleNanos: UInt64 = 0
    public var totalLoopProgressNanos: UInt64 = 0
    public var totalLoopOtherNanos: UInt64 = 0
    public internal(set) var totalMissIoNanos: UInt64 = 0
    public internal(set) var totalExposedIoNanos: UInt64 = 0
    public internal(set) var totalHitFixupLayers: UInt64 = 0
    public internal(set) var totalRouterReadbackNanos: UInt64 = 0
    public internal(set) var totalCachePlanNanos: UInt64 = 0
    public internal(set) var totalIOQueueNanos: UInt64 = 0
    public internal(set) var totalIOCompletionToFixupSubmitNanos: UInt64 = 0
    public internal(set) var totalExpertIOHostWaits: UInt64 = 0
    public internal(set) var totalExpertIOHostWaitsAvoided: UInt64 = 0
    public internal(set) var totalGPUClassifiedHits: UInt64 = 0
    public internal(set) var totalGPUClassifiedMisses: UInt64 = 0
    public internal(set) var totalGPUResidencyAllHitLayers: UInt64 = 0
    public internal(set) var lastGreedyToken: UInt32 = 0
    public var usesFusedGreedyHead: Bool { useFusedGreedyHead }
    public internal(set) var totalRDAdviseNanos: UInt64 = 0
    public internal(set) var totalRDAdviseCalls: UInt64 = 0
    public internal(set) var totalRDAdviseBytes: UInt64 = 0
    public internal(set) var totalRDAdviseFailures: UInt64 = 0
    public internal(set) var totalRDAdviseSkipped: UInt64 = 0

    public func expertStreamingStatistics() -> ExpertStreamingStatistics {
        model.routedExpertStatistics()
    }


    // MARK: - Per-command-buffer GPU timing (STOWAWAY_KERNEL_STATS)

    /// One command buffer's GPU span for a named kernel role. The decode path
    /// is synchronous (commit + wait), so `gpuStartTime`/`gpuEndTime` are
    /// valid right after completion and cost nothing to read.
    struct KernelGPUTiming {
        let role: String
        let start: TimeInterval
        let end: TimeInterval
    }
    var kernelGPUTimings: [KernelGPUTiming] = []
    /// Command buffers split out per kernel under STOWAWAY_KERNEL_SPLIT, awaiting
    /// their GPU timestamps; drained into `kernelGPUTimings` after the layer's
    /// tail wait.
    var splitTimedBuffers: [(role: String, cb: MTLCommandBuffer)] = []
    let kernelGPUTimingsEnabled =
        ProcessInfo.processInfo.environment["STOWAWAY_KERNEL_STATS"] != nil
    let runnerStatsEnabled =
        ProcessInfo.processInfo.environment["STOWAWAY_RUNNER_STATS"] != nil

    /// Open file descriptor for STOWAWAY_ROUTE_TRACE, or -1. Opened once and
    /// never closed: the runner lives as long as the process, and a decode
    /// loop is the wrong place to manage a diagnostic file's lifetime.
    let routeTraceFD: Int32 = {
        guard let path = ProcessInfo.processInfo.environment["STOWAWAY_ROUTE_TRACE"],
              !path.isEmpty else { return -1 }
        return open(path, O_WRONLY | O_CREAT | O_TRUNC, 0o644)
    }()

    /// JSONL trace for the v4.3 predictive-prefetch qualification probe.
    /// It deliberately records only exact routing and authoritative cache
    /// residency before planning; enabling it cannot submit I/O or alter cache
    /// decisions. Kept separate from STOWAWAY_ROUTE_TRACE for compatibility.
    let prefetchTraceFD: Int32 = {
        guard let path = ProcessInfo.processInfo.environment["STOWAWAY_PREFETCH_TRACE"],
              !path.isEmpty else { return -1 }
        return open(path, O_WRONLY | O_CREAT | O_TRUNC, 0o644)
    }()

    var nextLayerPredictionEnabled: Bool {
        prefetchTraceFD >= 0 || predictivePrefetch != nil
    }






    // MARK: - Routing trace (STOWAWAY_ROUTE_TRACE)


















    nonisolated func waitForCompletion(_ cb: MTLCommandBuffer) throws {
        cb.waitUntilCompleted()
        if let err = cb.error {
            throw ModelError.commandBufferFailed(detail: String(describing: err))
        }
    }


    /// The experts this runner's model has cached, per layer, most valuable
    /// first: what a warm start saves when a session is released.
    public func expertWarmList() -> [[Int]] {
        model.routedExpertWarmList()
    }

    /// Exports the model's cumulative decayed expert hotness table (30-minute
    /// half-life) for persistence across restarts. Nil for dense models.
    public func exportExpertHotnessSnapshot(
        nowUnixSeconds: Double = Date().timeIntervalSince1970
    ) -> ExpertHotnessSnapshot? {
        guard cfg.numExperts > 0 else { return nil }
        return model.expertHotness.exportSnapshot(nowUnixSeconds: nowUnixSeconds)
    }

    /// Ranked warm-start expert lists derived from the cumulative decayed
    /// hotness table (capped per layer by slot count), falling back to the
    /// currently resident priority list for layers without hotness samples.
    public func expertWarmListFromHotness(
        nowUnixSeconds: Double = Date().timeIntervalSince1970
    ) -> [[Int]] {
        guard cfg.numExperts > 0 else { return Array(repeating: [], count: cfg.numLayers) }
        let ranked = model.expertHotness.rankedExperts(
            maxPerLayer: model.expertSlotCounts,
            nowUnixSeconds: nowUnixSeconds)
        let resident = model.routedExpertWarmList()
        return (0..<cfg.numLayers).map { layer in
            let hot = layer < ranked.count ? ranked[layer] : []
            if !hot.isEmpty { return hot }
            return layer < resident.count ? resident[layer] : []
        }
    }

    /// Maximum hot/active expert IDs recorded per layer in snapshot metadata.
    public static let snapshotExpertWarmMaxPerLayer = 32

    /// Maximum hinted experts per layer pre-warmed on snapshot restore.
    /// `STOWAWAY_SNAPSHOT_WARM_PER_LAYER=0` disables restore pre-warming for A/B.
    public static let snapshotExpertWarmRestoreLimit: Int = {
        guard let raw = ProcessInfo.processInfo.environment["STOWAWAY_SNAPSHOT_WARM_PER_LAYER"],
              let value = Int(raw) else { return 16 }
        return max(0, min(value, snapshotExpertWarmMaxPerLayer))
    }()

    /// Pre-warms missing experts listed in a restored snapshot's `expert_warm`
    /// metadata so the first decoded tokens after a restore do not stutter on
    /// cold SSD reads. Already-resident experts are skipped at zero I/O cost.
    @discardableResult
    public func warmSnapshotExpertHints(
        _ hints: [[Int]]?,
        maxPerLayer: Int = snapshotExpertWarmRestoreLimit
    ) async -> Int {
        guard let hints, maxPerLayer > 0, cfg.numExperts > 0 else { return 0 }
        let layerLimit = min(hints.count, cfg.numLayers)
        var read = 0
        for layer in 0..<layerLimit {
            guard !cfg.layerHasDenseFFN(layer) else { continue }
            let layerHints = Array(hints[layer].prefix(maxPerLayer))
            guard !layerHints.isEmpty else { continue }
            do { try await forwardStepGate.acquire() } catch { return read }
            let loaded = (try? model.warmRoutedExperts(
                layer: layer, experts: layerHints, allowEviction: true)) ?? 0
            await forwardStepGate.release()
            read += loaded
        }
        return read
    }

    /// Model-intrinsic cold-boot warm-start lists ranked by `||gate.weight[e]||_2`.
    public func routerNormWarmList() -> [[Int]] {
        model.routerNormWarmList()
    }

    /// Warm start: reloads hot or router-norm-ranked experts in breadth-first
    /// priority rounds across all layers so an early request still benefits
    /// from top experts on every layer rather than only the first few layers.
    /// Each batch takes the forward-step gate, so it never overlaps a prefill
    /// or decode step, and `shouldStop` is checked before every batch. Which
    /// experts are resident never changes output. Returns experts read.
    public func warmExpertCache(_ lists: [[Int]], batchSize: Int = 16,
                                shouldStop: @Sendable () -> Bool) async -> Int {
        let step = max(1, batchSize)
        let layerLimit = min(lists.count, cfg.numLayers)
        let maxDepth = lists.prefix(layerLimit).map(\.count).max() ?? 0
        var read = 0
        var start = 0
        while start < maxDepth {
            for layer in 0..<layerLimit {
                let experts = lists[layer]
                guard start < experts.count else { continue }
                if shouldStop() { return read }
                let batch = Array(experts[start..<min(experts.count, start + step)])
                do { try await forwardStepGate.acquire() } catch { return read }
                let loaded = (try? model.warmRoutedExperts(layer: layer, experts: batch)) ?? 0
                await forwardStepGate.release()
                read += loaded
            }
            start += step
        }
        return read
    }

    // MARK: - Chunked prefill helpers













    // MARK: - Decode routed-expert helpers

    /// A routed-expert command whose completion is deferred to the next layer.
    struct PendingRoutedCommand {
        let cb: MTLCommandBuffer
        let sharedCB: MTLCommandBuffer?
        let phase1HitCB: MTLCommandBuffer?
        let expertLease: RoutedExpertLease?
        let storageOperation: RoutedExpertLoadOperation?
        let overlapCompletionClock: CommandCompletionClock?
        let expectedOverlapCompletions: Int
        let kernelRole: String
        let encodeAndCommitNanos: UInt64
    }

    /// Diagnostic-only completion clock used to measure the I/O tail left
    /// after already-runnable GPU work. It is allocated only with
    /// STOWAWAY_RUNNER_STATS, never in the production hot path.
    /// unchecked-invariant: completion timestamps are mutated and read only
    /// while holding `lock`.
    final class CommandCompletionClock: @unchecked Sendable {
        let lock = NSLock()
        var completionCount = 0
        var latestCompletion: UInt64 = 0

        func track(_ commandBuffer: MTLCommandBuffer) {
            commandBuffer.addCompletedHandler { [self] _ in
                lock.lock()
                completionCount += 1
                latestCompletion = max(
                    latestCompletion,
                    clock_gettime_nsec_np(CLOCK_UPTIME_RAW))
                lock.unlock()
            }
        }

        func latest(expected: Int) -> UInt64? {
            lock.lock()
            defer { lock.unlock() }
            guard completionCount == expected else { return nil }
            return latestCompletion
        }
    }





}
