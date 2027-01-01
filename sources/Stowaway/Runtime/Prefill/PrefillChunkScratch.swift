import Foundation
import Metal

struct PrefillChunkScratchLayout: Sendable, Equatable {
    /// Opt-in gate (`STOWAWAY_PREFILL_HEAP_ALIAS=1`, default `0`) that places
    /// disjoint prefill scratch buffers into a single `.placement` `MTLHeap`
    /// and shrinks unused Gemma-only buffers to 1-element placeholders.
    static let heapAliasEnvironmentKey = "STOWAWAY_PREFILL_HEAP_ALIAS"

    static func heapAliasEnabled(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        environment[heapAliasEnvironmentKey] == "1"
    }

    let chunkTokens: Int
    let hiddenSize: Int
    let maxQElementsPerToken: Int
    let maxKVElementsPerToken: Int
    let sharedIntermediate: Int
    let routedIntermediate: Int
    let topK: Int
    let routedPairMicrobatchRows: Int
    /// Rows of the widest per-token projection written into `q`: the packed
    /// [query ; gate] q_proj when `attnOutputGate`, and the gated-DeltaNet
    /// `in_proj_qkv` rows on architectures with linear-attention layers.
    let qProjElementsPerToken: Int
    /// Non-zero when the architecture gates attention output (Qwen): sizes
    /// the split q / gate buffers.
    let attnGateElementsPerToken: Int
    /// Gated-DeltaNet dims (all zero when the mask has no linear layers).
    let gdnQKVDim: Int
    let gdnValueDim: Int
    let gdnVHeads: Int
    /// Non-zero when the shared expert output is scalar-gated (Qwen).
    let sharedScalarGateElements: Int
    /// Parallel residual streams the architecture carries: 1 for pre-norm
    /// families, `hc_count` for the hyper-connection ones. Only the residual
    /// buffer widens; every block input and output stays `hiddenSize`.
    let residualStreams: Int
    /// True for architectures that write `denseX` (Gemma sandwich norms and
    /// Inkling 2 attention output).
    let needsDenseX: Bool
    /// True for architectures that write `routerX` (Gemma sandwich norms).
    let needsRouterX: Bool
    /// Whether disjoint attention/GDN/MoE scratch buffers alias inside a
    /// `.placement` `MTLHeap`.
    let heapAliased: Bool

    init(config: ArchConfig,
                chunkTokens: Int,
                routedPairMicrobatchRows: Int = 32,
                heapAliased: Bool = false) {
        self.chunkTokens = max(1, min(chunkTokens, PrefillRuntimeConfig.maxChunkTokens))
        self.hiddenSize = config.hiddenSize
        self.maxQElementsPerToken = config.numHeads * max(config.headDim, config.fullHeadDim)
        self.maxKVElementsPerToken = max(config.numKVHeads * config.headDim,
                                         config.numFullKVHeads * config.fullHeadDim)
        self.sharedIntermediate = config.maxIntermediateSize
        self.routedIntermediate = config.moeIntermediateSize
        self.topK = config.topKExperts
        self.routedPairMicrobatchRows = max(1, min(routedPairMicrobatchRows, 128))
        let qDim = config.numHeads * max(config.headDim, config.fullHeadDim)
        let hasLinear = config.hasLinearAttentionLayers
        // `q` also holds LFM2's short-convolution in_proj output, [B | C | x].
        self.qProjElementsPerToken = max(config.attnOutputGate ? 2 * qDim : qDim,
                                         hasLinear ? config.linearAttention.qkvDim : 0,
                                         config.hasShortConvLayers ? 3 * config.hiddenSize : 0)
        self.attnGateElementsPerToken = config.attnOutputGate ? qDim : 0
        self.gdnQKVDim = hasLinear ? config.linearAttention.qkvDim : 0
        self.gdnValueDim = hasLinear ? config.linearAttention.valueDim : 0
        self.gdnVHeads = hasLinear ? config.linearAttention.numVHeads : 0
        self.sharedScalarGateElements = config.sharedExpertGated ? 1 : 0
        self.residualStreams = config.hyperConnections.enabled
            ? config.hyperConnections.count : 1
        self.needsDenseX = config.ffnSandwichNorms || config.family == .inkling2
        self.needsRouterX = config.ffnSandwichNorms
        self.heapAliased = heapAliased
    }

    init(config: ArchConfig, runtime: PrefillRuntimeConfig, heapAliased: Bool = false) {
        self.init(config: config,
                  chunkTokens: runtime.chunkTokens,
                  heapAliased: heapAliased)
    }

    /// The residual itself, which is the one buffer that widens.
    var hiddenElements: Int { chunkTokens * hiddenSize * residualStreams }
    /// Block inputs and outputs are always one stream wide.
    var blockElements: Int { chunkTokens * hiddenSize }
    var normedElements: Int { blockElements }
    var qElements: Int { chunkTokens * qProjElementsPerToken }
    var attnElements: Int { chunkTokens * maxQElementsPerToken }
    var attnQElements: Int { chunkTokens * attnGateElementsPerToken }
    var attnGateElements: Int { attnQElements }
    var gdnConvOutElements: Int { chunkTokens * gdnQKVDim }
    var gdnZElements: Int { chunkTokens * gdnValueDim }
    var gdnAElements: Int { chunkTokens * gdnVHeads }
    var gdnBElements: Int { gdnAElements }
    var gdnYElements: Int { gdnZElements }
    var sharedScalarGateBufferElements: Int { chunkTokens * sharedScalarGateElements }
    var kStageElements: Int { chunkTokens * maxKVElementsPerToken }
    var vStageElements: Int { kStageElements }
    var attentionOutputElements: Int { attnElements }
    var denseXElements: Int { (heapAliased && !needsDenseX) ? 0 : blockElements }
    var routedXElements: Int { blockElements }
    var routerXElements: Int { (heapAliased && !needsRouterX) ? 0 : blockElements }
    var h1Elements: Int { blockElements }
    var h2Elements: Int { blockElements }
    var routePartialElements: Int { chunkTokens * topK * hiddenSize }
    var routeIDElements: Int { chunkTokens * topK }
    var routeWeightElements: Int { routeIDElements }
    var sharedExpertScratchElements: Int { sharedIntermediate }
    var routedGateUpActElements: Int { 3 * routedPairMicrobatchRows * routedIntermediate }
    var routedDownOutputElements: Int { routedPairMicrobatchRows * hiddenSize }

    /// Elements of the aliased `.placement` heap pool (max of disjoint live
    /// stages: linear attention, full/SWA attention, and routed MoE partials).
    var aliasedPoolElements: Int {
        let common = qElements + attentionOutputElements
        let linearBranch = common + gdnConvOutElements + gdnZElements
            + gdnAElements + gdnBElements + gdnYElements
        let fullBranch = common + kStageElements + vStageElements
            + attnQElements + attnGateElements
        return max(linearBranch, fullBranch, routePartialElements)
    }

    var devicePrivateBytes: Int {
        let persistentElements = hiddenElements
            + normedElements
            + denseXElements
            + routedXElements
            + routerXElements
            + h1Elements
            + h2Elements
            + 3 * sharedExpertScratchElements
            + routedGateUpActElements
            + routedDownOutputElements
            + sharedScalarGateBufferElements
        let poolElements: Int
        if heapAliased {
            poolElements = aliasedPoolElements
        } else {
            poolElements = qElements
                + kStageElements
                + vStageElements
                + attentionOutputElements
                + routePartialElements
                + attnQElements
                + attnGateElements
                + gdnConvOutElements
                + gdnZElements
                + gdnAElements
                + gdnBElements
                + gdnYElements
        }
        return (persistentElements + poolElements) * MemoryLayout<Float16>.stride
    }

    var sharedMetadataBytes: Int {
        routeIDElements * MemoryLayout<UInt32>.stride
            + routeWeightElements * MemoryLayout<Float16>.stride
    }

    var totalPersistentBytes: Int {
        devicePrivateBytes + sharedMetadataBytes
    }
}

struct PrefillChunkScratchBuffers {
    let layout: PrefillChunkScratchLayout
    /// Non-nil when `layout.heapAliased` is enabled: holds the `.placement`
    /// heap backing the disjoint attention/GDN and `routePartials` buffers.
    let aliasedHeap: MTLHeap?
    /// The residual every stage of the chunk reads and writes. Layer-major
    /// prefill kept one of these per chunk in a band and substituted it here;
    /// that schedule is gone, so one chunk owns the one buffer.
    let hidden: MTLBuffer
    let normed: MTLBuffer
    let q: MTLBuffer
    let kStage: MTLBuffer
    let vStage: MTLBuffer
    let attentionOutput: MTLBuffer
    let denseX: MTLBuffer
    let routedX: MTLBuffer
    let routerX: MTLBuffer
    let h1: MTLBuffer
    let h2: MTLBuffer
    let routePartials: MTLBuffer
    let routeIDs: MTLBuffer
    let routeWeights: MTLBuffer
    let sharedGateScratch: MTLBuffer
    let sharedUpScratch: MTLBuffer
    let sharedActScratch: MTLBuffer
    let routedGateUpActScratch: MTLBuffer
    let routedDownScratch: MTLBuffer
    // Qwen 3.6 additions. Placeholder-sized (1 element) when the arch does
    // not use them, so the struct stays non-optional.
    let attnQ: MTLBuffer
    let attnGate: MTLBuffer
    let gdnConvOut: MTLBuffer
    let gdnZ: MTLBuffer
    let gdnA: MTLBuffer
    let gdnB: MTLBuffer
    let gdnY: MTLBuffer
    let sharedScalarGate: MTLBuffer

    private struct AliasedPool {
        let heap: MTLHeap
        let q: MTLBuffer
        let kStage: MTLBuffer
        let vStage: MTLBuffer
        let attentionOutput: MTLBuffer
        let routePartials: MTLBuffer
        let attnQ: MTLBuffer
        let attnGate: MTLBuffer
        let gdnConvOut: MTLBuffer
        let gdnZ: MTLBuffer
        let gdnA: MTLBuffer
        let gdnB: MTLBuffer
        let gdnY: MTLBuffer
    }

    private static func alignUp(_ offset: Int, alignment: Int) -> Int {
        guard alignment > 1 else { return offset }
        return ((offset + alignment - 1) / alignment) * alignment
    }

    /// Allocates a single `.private` `.placement` `MTLHeap` aliasing strictly
    /// non-overlapping prefill stages:
    /// - Attention/GDN stage (active inside attention `cb` before CPU
    ///   `waitForCompletion(cb)`):
    ///   - Common prefix: `q`, `attentionOutput`
    ///   - Linear-only layers: `gdnConvOut`, `gdnZ`, `gdnA`, `gdnB`, `gdnY`
    ///   - Full/SWA-only layers: `kStage`, `vStage`, `attnQ`, `attnGate`
    /// - Routed MoE stage (active in `tileCB`s / `tailCB`, strictly after
    ///   `waitForCompletion(cb)` and drained by `waitForCompletion(tailCB)`
    ///   before the next layer's `cb` begins):
    ///   - `routePartials`
    ///
    /// Every buffer active inside a single command buffer occupies disjoint
    /// byte offsets, and `hazardTrackingMode = .tracked` preserves automatic
    /// encoder-to-encoder dependency tracking within each command buffer.
    private static func allocateAliasedPool(
        device: MTLDevice,
        layout: PrefillChunkScratchLayout
    ) throws -> AliasedPool {
        let options: MTLResourceOptions = [.storageModePrivate, .hazardTrackingModeTracked]
        let f16 = MemoryLayout<Float16>.stride
        func reserve(_ elements: Int, cursor: inout Int) -> (offset: Int, length: Int) {
            let length = max(elements, 1) * f16
            let sa = device.heapBufferSizeAndAlign(length: length, options: options)
            let offset = alignUp(cursor, alignment: sa.align)
            cursor = offset + sa.size
            return (offset, length)
        }

        // Common attention prefix (`q`, `attentionOutput`).
        var commonCursor = 0
        let qSpec = reserve(layout.qElements, cursor: &commonCursor)
        let attnOutSpec = reserve(layout.attentionOutputElements, cursor: &commonCursor)

        // Linear-only branch (GDN layers).
        var linearCursor = commonCursor
        let gdnConvSpec = reserve(layout.gdnConvOutElements, cursor: &linearCursor)
        let gdnZSpec = reserve(layout.gdnZElements, cursor: &linearCursor)
        let gdnASpec = reserve(layout.gdnAElements, cursor: &linearCursor)
        let gdnBSpec = reserve(layout.gdnBElements, cursor: &linearCursor)
        let gdnYSpec = reserve(layout.gdnYElements, cursor: &linearCursor)

        // Full/SWA-only branch (softmax-attention layers).
        var fullCursor = commonCursor
        let kSpec = reserve(layout.kStageElements, cursor: &fullCursor)
        let vSpec = reserve(layout.vStageElements, cursor: &fullCursor)
        let attnQSpec = reserve(layout.attnQElements, cursor: &fullCursor)
        let attnGateSpec = reserve(layout.attnGateElements, cursor: &fullCursor)

        // Routed MoE branch (strictly after attention `cb` wait).
        var moeCursor = 0
        let partialsSpec = reserve(layout.routePartialElements, cursor: &moeCursor)

        let heapDesc = MTLHeapDescriptor()
        heapDesc.type = .placement
        heapDesc.storageMode = .private
        heapDesc.hazardTrackingMode = .tracked
        heapDesc.size = max(linearCursor, fullCursor, moeCursor, 4096)
        guard let heap = device.makeHeap(descriptor: heapDesc) else {
            throw ModelError.residentBufferWrapFailed
        }
        heap.label = "prefill.scratch.aliasedHeap"

        func placed(_ spec: (offset: Int, length: Int), label: String) throws -> MTLBuffer {
            guard let buf = heap.makeBuffer(
                length: spec.length, options: options, offset: spec.offset) else {
                throw ModelError.residentBufferWrapFailed
            }
            buf.label = label
            return buf
        }

        return AliasedPool(
            heap: heap,
            q: try placed(qSpec, label: "prefill.q"),
            kStage: try placed(kSpec, label: "prefill.kStage"),
            vStage: try placed(vSpec, label: "prefill.vStage"),
            attentionOutput: try placed(attnOutSpec, label: "prefill.attnOut"),
            routePartials: try placed(partialsSpec, label: "prefill.routePartials"),
            attnQ: try placed(attnQSpec, label: "prefill.attnQ"),
            attnGate: try placed(attnGateSpec, label: "prefill.attnGate"),
            gdnConvOut: try placed(gdnConvSpec, label: "prefill.gdnConvOut"),
            gdnZ: try placed(gdnZSpec, label: "prefill.gdnZ"),
            gdnA: try placed(gdnASpec, label: "prefill.gdnA"),
            gdnB: try placed(gdnBSpec, label: "prefill.gdnB"),
            gdnY: try placed(gdnYSpec, label: "prefill.gdnY"))
    }

    static func allocate(device: MTLDevice,
                         layout: PrefillChunkScratchLayout) throws -> PrefillChunkScratchBuffers {
        func privateBuffer(_ elements: Int, label: String) throws -> MTLBuffer {
            guard let buffer = device.makeBuffer(
                length: max(elements, 1) * MemoryLayout<Float16>.stride,
                options: .storageModePrivate)
            else {
                throw ModelError.residentBufferWrapFailed
            }
            buffer.label = label
            return buffer
        }

        func sharedBuffer(_ bytes: Int, label: String) throws -> MTLBuffer {
            guard let buffer = device.makeBuffer(length: max(bytes, 1),
                                                options: .storageModeShared) else {
                throw ModelError.residentBufferWrapFailed
            }
            buffer.label = label
            return buffer
        }

        let pool = layout.heapAliased
            ? try allocateAliasedPool(device: device, layout: layout) : nil

        return PrefillChunkScratchBuffers(
            layout: layout,
            aliasedHeap: pool?.heap,
            hidden: try privateBuffer(layout.hiddenElements, label: "prefill.hidden"),
            normed: try privateBuffer(layout.normedElements, label: "prefill.normed"),
            q: try pool?.q ?? privateBuffer(layout.qElements, label: "prefill.q"),
            kStage: try pool?.kStage ?? privateBuffer(layout.kStageElements, label: "prefill.kStage"),
            vStage: try pool?.vStage ?? privateBuffer(layout.vStageElements, label: "prefill.vStage"),
            attentionOutput: try pool?.attentionOutput
                ?? privateBuffer(layout.attentionOutputElements, label: "prefill.attnOut"),
            denseX: try privateBuffer(layout.denseXElements, label: "prefill.denseX"),
            routedX: try privateBuffer(layout.routedXElements, label: "prefill.routedX"),
            routerX: try privateBuffer(layout.routerXElements, label: "prefill.routerX"),
            h1: try privateBuffer(layout.h1Elements, label: "prefill.h1"),
            h2: try privateBuffer(layout.h2Elements, label: "prefill.h2"),
            routePartials: try pool?.routePartials
                ?? privateBuffer(layout.routePartialElements, label: "prefill.routePartials"),
            routeIDs: try sharedBuffer(layout.routeIDElements * MemoryLayout<UInt32>.stride,
                                       label: "prefill.routeIDs"),
            routeWeights: try sharedBuffer(layout.routeWeightElements * MemoryLayout<Float16>.stride,
                                           label: "prefill.routeWeights"),
            sharedGateScratch: try privateBuffer(layout.sharedExpertScratchElements,
                                                 label: "prefill.sharedGateScratch"),
            sharedUpScratch: try privateBuffer(layout.sharedExpertScratchElements,
                                               label: "prefill.sharedUpScratch"),
            sharedActScratch: try privateBuffer(layout.sharedExpertScratchElements,
                                                label: "prefill.sharedActScratch"),
            routedGateUpActScratch: try privateBuffer(layout.routedGateUpActElements,
                                                      label: "prefill.routedGateUpActScratch"),
            routedDownScratch: try privateBuffer(layout.routedDownOutputElements,
                                                 label: "prefill.routedDownScratch"),
            attnQ: try pool?.attnQ ?? privateBuffer(layout.attnQElements, label: "prefill.attnQ"),
            attnGate: try pool?.attnGate
                ?? privateBuffer(layout.attnGateElements, label: "prefill.attnGate"),
            gdnConvOut: try pool?.gdnConvOut
                ?? privateBuffer(layout.gdnConvOutElements, label: "prefill.gdnConvOut"),
            gdnZ: try pool?.gdnZ ?? privateBuffer(layout.gdnZElements, label: "prefill.gdnZ"),
            gdnA: try pool?.gdnA ?? privateBuffer(layout.gdnAElements, label: "prefill.gdnA"),
            gdnB: try pool?.gdnB ?? privateBuffer(layout.gdnBElements, label: "prefill.gdnB"),
            gdnY: try pool?.gdnY ?? privateBuffer(layout.gdnYElements, label: "prefill.gdnY"),
            sharedScalarGate: try privateBuffer(layout.sharedScalarGateBufferElements,
                                                label: "prefill.sharedScalarGate"))
    }
}

public enum PrefillScratchEstimate {
    /// Bytes of prefill activation scratch a chunk of `chunkTokens` allocates
    /// for this architecture -- the part of a running server's memory that
    /// grows with the chunk size. Measured on Ornith at a 2.5 GiB target:
    /// 4,096-token chunks held 392 MiB more than 1,024-token ones, and this
    /// predicts 403 MiB.
    /// Inkling 2 reads prompts through its own buffers, sized the same way.
    public static func bytes(config: ArchConfig, chunkTokens: Int) -> Int {
        if config.family == .inkling2 {
            return RealForwardRunner.inkling2PrefillBufferElements(
                cap: max(chunkTokens, 128), hidden: config.hiddenSize)
                * MemoryLayout<Float16>.stride
        }
        return PrefillChunkScratchLayout(
            config: config,
            chunkTokens: chunkTokens,
            heapAliased: PrefillChunkScratchLayout.heapAliasEnabled())
            .totalPersistentBytes
            + QSAIndexer.prefillScratchBytes(config: config.sparseIndexer,
                                             chunkTokens: chunkTokens)
    }
}
