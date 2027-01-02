import Foundation
import StowawayFormat
import Metal
import Darwin

enum PrefillGroupedRoutedMoEBufferIndex {
    static let hidden = 0
    static let sortedPairs = 1
    static let routePartials = 5
    static let gateUpActScratch = 7
    static let downScratch = 8
    static let expertArgumentState = 9
    static let params = 10
}

struct PrefillGroupedRoutedMoEStreamedMetadataBuffers {
    let sortedPairs: MTLBuffer
}

struct PrefillStreamedTileArgumentBuffer {
    let buffer: MTLBuffer
}

public struct PrefillStreamedTileFetchResult {
    public let expertIDs: [Int]
    public let binding: PrefillStreamedTileBinding
    public let usedPlannedFetch: Bool
    public let plannedHits: Int
    public let plannedMissIndices: [Int]
    public let plannedAssignedSlots: [Int]
    public let plannedMissSlots: [Int]

    public init(expertIDs: [Int],
                binding: PrefillStreamedTileBinding,
                usedPlannedFetch: Bool,
                plannedHits: Int,
                plannedMissIndices: [Int],
                plannedAssignedSlots: [Int],
                plannedMissSlots: [Int]) {
        self.expertIDs = expertIDs
        self.binding = binding
        self.usedPlannedFetch = usedPlannedFetch
        self.plannedHits = plannedHits
        self.plannedMissIndices = plannedMissIndices
        self.plannedAssignedSlots = plannedAssignedSlots
        self.plannedMissSlots = plannedMissSlots
    }
}

enum PrefillStreamedTileLifetimeError: Error, Equatable, CustomStringConvertible {
    case duplicateSlots(tileIndex: Int, slots: [Int])
    case slotReuseBeforeCompletion(tileIndex: Int, conflictingTileIndex: Int, slots: [Int])
    case completeWithoutInFlightTile(tileIndex: Int)

    public var description: String {
        switch self {
        case .duplicateSlots(let tileIndex, let slots):
            return "prefill streamed tile \(tileIndex) has duplicate planned slots \(slots)"
        case .slotReuseBeforeCompletion(let tileIndex, let conflictingTileIndex, let slots):
            return "prefill streamed tile \(tileIndex) would reuse planned slots \(slots) while tile \(conflictingTileIndex) is in flight"
        case .completeWithoutInFlightTile(let tileIndex):
            return "prefill streamed tile \(tileIndex) completed without a matching in-flight tile"
        }
    }
}

struct PrefillStreamedTileSlotLifetime: Sendable, Equatable {
    private var inFlightSlotsByTile: [Int: Set<Int>] = [:]

    init() {}

    mutating func begin(tileIndex: Int, plannedSlots: [Int]) throws {
        let slots = try normalizedSlots(tileIndex: tileIndex, plannedSlots: plannedSlots)
        for (otherTile, otherSlots) in inFlightSlotsByTile {
            let overlap = slots.intersection(otherSlots)
            if !overlap.isEmpty {
                throw PrefillStreamedTileLifetimeError.slotReuseBeforeCompletion(
                    tileIndex: tileIndex,
                    conflictingTileIndex: otherTile,
                    slots: overlap.sorted())
            }
        }
        inFlightSlotsByTile[tileIndex] = slots
    }

    mutating func complete(tileIndex: Int) throws {
        guard inFlightSlotsByTile.removeValue(forKey: tileIndex) != nil else {
            throw PrefillStreamedTileLifetimeError.completeWithoutInFlightTile(tileIndex: tileIndex)
        }
    }

    private func normalizedSlots(tileIndex: Int, plannedSlots: [Int]) throws -> Set<Int> {
        var slots = Set<Int>()
        for slot in plannedSlots {
            guard slots.insert(slot).inserted else {
                throw PrefillStreamedTileLifetimeError.duplicateSlots(
                    tileIndex: tileIndex,
                    slots: plannedSlots.sorted())
            }
        }
        return slots
    }
}

struct PrefillGroupedRoutedMoEStreamedParams: Equatable, Sendable {
    var pairStart: UInt32
    var pairCount: UInt32
    var d: UInt32
    var routedIntermediate: UInt32
    var topK: UInt32
    var hiddenStrideElements: UInt32
    var liveExpertCount: UInt32
    var localExpert0: UInt32
    var localExpert1: UInt32
    var localExpert2: UInt32
    var localExpert3: UInt32
    var localExpert4: UInt32
    var localExpert5: UInt32
    var localExpert6: UInt32
    var localExpert7: UInt32
    var localExpert8: UInt32
    var localExpert9: UInt32
    var localExpert10: UInt32
    var localExpert11: UInt32
    var localExpert12: UInt32
    var localExpert13: UInt32
    var localExpert14: UInt32
    var localExpert15: UInt32
    var gateWOff: UInt32
    var gateSOff: UInt32
    var gateBOff: UInt32
    var upWOff: UInt32
    var upSOff: UInt32
    var upBOff: UInt32
    var downWOff: UInt32
    var downSOff: UInt32
    var downBOff: UInt32

    init(pairStart: UInt32,
                pairCount: UInt32,
                d: UInt32,
                routedIntermediate: UInt32,
                topK: UInt32,
                hiddenStrideElements: UInt32,
                binding: PrefillStreamedTileBinding,
                offsets: MoEExpertOffsets) {
        var ids = Array(repeating: UInt32.max, count: 16)
        for (index, expert) in binding.expertIDs.enumerated() {
            ids[index] = UInt32(expert)
        }
        self.pairStart = pairStart
        self.pairCount = pairCount
        self.d = d
        self.routedIntermediate = routedIntermediate
        self.topK = topK
        self.hiddenStrideElements = hiddenStrideElements
        self.liveExpertCount = UInt32(binding.expertIDs.count)
        self.localExpert0 = ids[0]
        self.localExpert1 = ids[1]
        self.localExpert2 = ids[2]
        self.localExpert3 = ids[3]
        self.localExpert4 = ids[4]
        self.localExpert5 = ids[5]
        self.localExpert6 = ids[6]
        self.localExpert7 = ids[7]
        self.localExpert8 = ids[8]
        self.localExpert9 = ids[9]
        self.localExpert10 = ids[10]
        self.localExpert11 = ids[11]
        self.localExpert12 = ids[12]
        self.localExpert13 = ids[13]
        self.localExpert14 = ids[14]
        self.localExpert15 = ids[15]
        self.gateWOff = offsets.gateWOff
        self.gateSOff = offsets.gateSOff
        self.gateBOff = offsets.gateBOff
        self.upWOff = offsets.upWOff
        self.upSOff = offsets.upSOff
        self.upBOff = offsets.upBOff
        self.downWOff = offsets.downWOff
        self.downSOff = offsets.downSOff
        self.downBOff = offsets.downBOff
    }
}

public struct PrefillStreamedTileBinding: Sendable, Equatable {
    public let expertIDs: [Int]
    public let views: [TensorView]

    public init(expertIDs: [Int], views: [TensorView]) throws {
        guard !expertIDs.isEmpty else {
            throw PrefillGroupedRoutedMoEError.invalidStreamedTileBinding("tile binding must include at least one expert")
        }
        guard expertIDs.count <= 16 else {
            throw PrefillGroupedRoutedMoEError.invalidStreamedTileBinding(
                "tile binding has \(expertIDs.count) experts; maximum is 16")
        }
        guard expertIDs.count == views.count else {
            throw PrefillGroupedRoutedMoEError.invalidStreamedTileBinding(
                "expertIDs.count \(expertIDs.count) != views.count \(views.count)")
        }
        var seen = Set<Int>()
        for expert in expertIDs {
            guard expert >= 0 else {
                throw PrefillGroupedRoutedMoEError.invalidStreamedTileBinding(
                    "expert id \(expert) must be non-negative")
            }
            guard seen.insert(expert).inserted else {
                throw PrefillGroupedRoutedMoEError.invalidStreamedTileBinding(
                    "duplicate expert id \(expert) in tile binding")
            }
        }
        self.expertIDs = expertIDs
        self.views = views
    }

    public func localSlot(for expert: UInt32) -> Int? {
        expertIDs.firstIndex(of: Int(expert))
    }

    public static func expertIDs(forTile tileIndex: Int,
                                 routes: PrefillMoEGroupedRoutes) throws -> [Int] {
        guard routes.tiles.indices.contains(tileIndex) else {
            throw PrefillGroupedRoutedMoEError.invalidStreamedTileBinding(
                "tile index \(tileIndex) is out of range")
        }
        let tile = routes.tiles[tileIndex]
        let groupStart = Int(tile.groupStart)
        let groupCount = Int(tile.groupCount)
        guard groupCount > 0, groupCount <= 16 else {
            throw PrefillGroupedRoutedMoEError.invalidStreamedTileBinding(
                "tile has \(groupCount) live experts; expected 1...16")
        }
        guard groupStart >= 0, groupStart + groupCount <= routes.groups.count else {
            throw PrefillGroupedRoutedMoEError.invalidStreamedTileBinding(
                "tile group range \(groupStart)..<\(groupStart + groupCount) exceeds \(routes.groups.count)")
        }
        return routes.groups[groupStart..<(groupStart + groupCount)].map { Int($0.expert) }
    }

    public static func fetchBindingForTile(model: Model,
                                           layer: Int,
                                           tileIndex: Int,
                                           routes: PrefillMoEGroupedRoutes,
                                           plannedFetch: RoutedExpertFetchPlan? = nil,
                                           avoidingSlots: Set<Int> = [],
                                           staged: [Int: TensorView] = [:]) async throws
        -> PrefillStreamedTileFetchResult {
        let tileExpertIDs = try expertIDs(forTile: tileIndex, routes: routes)
        // Staged experts (PrefillExpertStager) are bound from their pool
        // buffers; only the rest go through the slot cache.
        let expertIDs = tileExpertIDs.filter { staged[$0] == nil }
        if expertIDs.isEmpty {
            let binding = try PrefillStreamedTileBinding(
                expertIDs: tileExpertIDs,
                views: try tileExpertIDs.map { expert in
                    guard let view = staged[expert] else {
                        throw PrefillGroupedRoutedMoEError.invalidStreamedTileBinding(
                            "staged expert \(expert) has no view")
                    }
                    return view
                })
            return PrefillStreamedTileFetchResult(expertIDs: tileExpertIDs, binding: binding,
                                                  usedPlannedFetch: false, plannedHits: 0,
                                                  plannedMissIndices: [],
                                                  plannedAssignedSlots: [],
                                                  plannedMissSlots: [])
        }
        let plan = try plannedFetch ?? model.planRoutedExperts(layer: layer,
                                                               experts: expertIDs,
                                                               avoidingSlots: avoidingSlots)
        let cachedViews: [TensorView]
        let usedPlannedFetch: Bool
        let plannedHits: Int
        let plannedMissIndices: [Int]
        let plannedAssignedSlots: [Int]
        let plannedMissSlots: [Int]
        if let plan {
            guard plan.layer == layer, plan.experts == expertIDs else {
                throw PrefillGroupedRoutedMoEError.invalidStreamedTileBinding(
                    "preplanned fetch does not match tile \(tileIndex)")
            }
            cachedViews = try await model.fetchRoutedExperts(plan: plan)
            usedPlannedFetch = true
            plannedHits = plan.hits
            plannedMissIndices = plan.misses
            plannedAssignedSlots = plan.assignedSlots
            plannedMissSlots = plan.misses.map { plan.assignedSlots[$0] }
        } else {
            cachedViews = try await model.fetchRoutedExperts(layer: layer, experts: expertIDs)
            usedPlannedFetch = false
            plannedHits = 0
            plannedMissIndices = []
            plannedAssignedSlots = []
            plannedMissSlots = []
        }
        var cachedByExpert: [Int: TensorView] = [:]
        for (expert, view) in zip(expertIDs, cachedViews) { cachedByExpert[expert] = view }
        let views = try tileExpertIDs.map { expert in
            guard let view = staged[expert] ?? cachedByExpert[expert] else {
                throw PrefillGroupedRoutedMoEError.invalidStreamedTileBinding(
                    "tile expert \(expert) has no view")
            }
            return view
        }
        let binding = try PrefillStreamedTileBinding(expertIDs: tileExpertIDs, views: views)
        return PrefillStreamedTileFetchResult(expertIDs: tileExpertIDs,
                                             binding: binding,
                                             usedPlannedFetch: usedPlannedFetch,
                                             plannedHits: plannedHits,
                                             plannedMissIndices: plannedMissIndices,
                                             plannedAssignedSlots: plannedAssignedSlots,
                                             plannedMissSlots: plannedMissSlots)
    }

    public func validateCoversPairs(_ pairs: [PrefillTokenExpertPair],
                                    pairStart: Int,
                                    pairCount: Int) throws {
        guard pairStart >= 0, pairCount >= 0, pairStart + pairCount <= pairs.count else {
            throw PrefillGroupedRoutedMoEError.invalidStreamedTileBinding(
                "pair range \(pairStart)..<\(pairStart + pairCount) exceeds \(pairs.count)")
        }
        for pair in pairs[pairStart..<(pairStart + pairCount)] {
            guard localSlot(for: pair.expert) != nil else {
                throw PrefillGroupedRoutedMoEError.invalidStreamedTileBinding(
                    "route expert \(pair.expert) is not bound in tile")
            }
        }
    }

    public static func == (lhs: PrefillStreamedTileBinding,
                           rhs: PrefillStreamedTileBinding) -> Bool {
        guard lhs.expertIDs == rhs.expertIDs, lhs.views.count == rhs.views.count else {
            return false
        }
        for index in lhs.views.indices {
            let l = lhs.views[index]
            let r = rhs.views[index]
            guard l.buffer === r.buffer,
                  l.offset == r.offset,
                  l.length == r.length,
                  l.scaleOffset == r.scaleOffset,
                  l.scaleLength == r.scaleLength,
                  l.biasOffset == r.biasOffset,
                  l.biasLength == r.biasLength,
                  l.shape == r.shape,
                  l.dtype == r.dtype else {
                return false
            }
        }
        return true
    }
}

enum PrefillGroupedRoutedMoEError: Error, Equatable, CustomStringConvertible {
    case invalidStreamedTileBinding(String)
    case allocationFailed(String)

    public var description: String {
        switch self {
        case .invalidStreamedTileBinding(let reason):
            return "invalid streamed tile binding: \(reason)"
        case .allocationFailed(let label):
            return "failed to allocate \(label)"
        }
    }
}

final class PrefillGroupedRoutedMoE {
    private let batchedPhase1PSO: MTLComputePipelineState
    private let batchedDownPSO: MTLComputePipelineState
    private let streamedArgEncoder: MTLArgumentEncoder

    func makeStreamedArgumentBuffer(device: MTLDevice,
                                           binding: PrefillStreamedTileBinding) throws -> PrefillStreamedTileArgumentBuffer {
        guard let buffer = device.makeBuffer(length: streamedArgEncoder.encodedLength,
                                             options: .storageModeShared) else {
            throw PrefillGroupedRoutedMoEError.allocationFailed("prefill streamed expert argument buffer")
        }
        buffer.label = "prefill.groupedMoe.streamedArgumentBuffer"

        streamedArgEncoder.setArgumentBuffer(buffer, offset: 0)
        for index in binding.views.indices {
            let view = binding.views[index]
            streamedArgEncoder.setBuffer(view.buffer, offset: Int(view.offset), index: index)
        }

        return PrefillStreamedTileArgumentBuffer(buffer: buffer)
    }

    /// Simdgroup-matrix routed tiles (`prefill_routed_moe_sgmm_*`): one
    /// dispatch pair per tile instead of per 32-pair microbatch.
    /// STOWAWAY_ROUTED_SGMM=0 keeps the batched kernels; tests set it.
    /// STOWAWAY_PREFILL_SMALL_ROW_MOE=0 disables it (default 1): route
    /// 1..8-row expert entries to dedicated small-row kernels (8 active SGs /
    /// 9 KB TG phase-1, 4 active SGs / 5 KB TG down) and use dual-half weight
    /// loading + `out_d` TG union on >8-row entries. Bit-identical to the
    /// baseline SGMM kernels.
    static let smallRowMoEEnvironmentKey = "STOWAWAY_PREFILL_SMALL_ROW_MOE"
    static let smallRowMoEEnabled =
        smallRowMoEFlag(environment: ProcessInfo.processInfo.environment)
    static let smallRowThreshold = 8

    static func smallRowMoEFlag(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        environment[smallRowMoEEnvironmentKey] != "0"
    }

    var smallRowMoEOverride: Bool?
    var sgmmEnabled: Bool =
        ProcessInfo.processInfo.environment["STOWAWAY_ROUTED_SGMM"] != "0"
    private var sgmmPhase1PSO: MTLComputePipelineState?
    private var sgmmDownPSO: MTLComputePipelineState?
    /// The same kernels reading NVFP4 experts (function constant 121).
    private var sgmmPhase1NVFP4PSO: MTLComputePipelineState?
    private var sgmmDownNVFP4PSO: MTLComputePipelineState?
    /// Lazily compiled pipelines keyed by kernel name + quant suffix (GGUF /
    /// small-row / dual-half / down-union variants).
    private var sgmmVariantPSOs: [String: MTLComputePipelineState] = [:]
    private var sgmmPhase1Constants: [MetalFunctionConstant] = []
    private var sgmmDownConstants: [MetalFunctionConstant] = []
    private let sgmmContext: MetalContext
    private var sgmmActScratch: MTLBuffer?
    private let sgmmDevice: MTLDevice
    static let sgmmRows = 64
    static let sgmmCols = 32

    struct SgmmEntry {
        var pairOffset: UInt32
        var rows: UInt32
        var localSlot: UInt32
        var reserved: UInt32 = 0
    }

    /// Splits a tile's expert-sorted pairs into runs of at most `sgmmRows`
    /// pairs of one expert. Pairs whose expert the binding does not hold are
    /// left out, as the batched kernels skip them.
    static func sgmmEntries(pairs: [PrefillTokenExpertPair],
                            pairStart: Int,
                            pairCount: Int,
                            binding: PrefillStreamedTileBinding) -> [SgmmEntry] {
        var entries: [SgmmEntry] = []
        var i = 0
        while i < pairCount {
            let expert = pairs[pairStart + i].expert
            var run = 1
            while i + run < pairCount, pairs[pairStart + i + run].expert == expert { run += 1 }
            if let slot = binding.localSlot(for: expert) {
                var offset = 0
                while offset < run {
                    let rows = min(sgmmRows, run - offset)
                    entries.append(SgmmEntry(pairOffset: UInt32(i + offset),
                                             rows: UInt32(rows),
                                             localSlot: UInt32(slot)))
                    offset += rows
                }
            }
            i += run
        }
        return entries
    }

    private func variantPipeline(
        name: String,
        base: [MetalFunctionConstant],
        nvfp4: Bool,
        ggufFormat: GGUFExpertBlockFormat?
    ) throws -> MTLComputePipelineState {
        let suffix = ggufFormat?.kernelSuffix ?? (nvfp4 ? "nvfp4" : "affine")
        let key = name + "/" + suffix
        if let pso = sgmmVariantPSOs[key] { return pso }
        var constants = base
        if let ggufFormat {
            constants.append(MetalFunctionConstant(index: 122, value: .uint32(ggufFormat.rawValue)))
        } else if nvfp4 {
            constants.append(MetalFunctionConstant(index: 121, value: .bool(true)))
        }
        let pso = try sgmmContext.pipeline(name, constants: constants)
        sgmmVariantPSOs[key] = pso
        return pso
    }

    private func sgmmPipelines(
        phase1Name: String,
        downName: String,
        nvfp4: Bool,
        gguf: GGUFExpertFormats?,
        params: PrefillGroupedRoutedMoEStreamedParams
    ) throws -> (phase1: MTLComputePipelineState, down: MTLComputePipelineState) {
        if let gguf {
            guard gguf.gateUp.rowBytes(columns: Int(params.d)) != nil,
                  gguf.down.rowBytes(columns: Int(params.routedIntermediate)) != nil else {
                throw MetalError.invalidState(
                    "GGUF experts \(gguf.gateUp.kernelSuffix)/\(gguf.down.kernelSuffix): "
                        + "d \(params.d), f \(params.routedIntermediate) are not whole blocks")
            }
        }
        let p1 = try variantPipeline(
            name: phase1Name, base: sgmmPhase1Constants, nvfp4: nvfp4, ggufFormat: gguf?.gateUp)
        let down = try variantPipeline(
            name: downName, base: sgmmDownConstants, nvfp4: nvfp4, ggufFormat: gguf?.down)
        return (p1, down)
    }

    private func encodeSgmmEntryGroup(
        commandBuffer: MTLCommandBuffer,
        entries: [SgmmEntry],
        phase1: MTLComputePipelineState,
        phase1Threads: Int,
        down: MTLComputePipelineState,
        downThreads: Int,
        hidden: MTLBuffer,
        hiddenOffset: Int,
        sortedPairs: MTLBuffer,
        sortedPairsOffset: Int,
        act: MTLBuffer,
        routePartials: MTLBuffer,
        routePartialsOffset: Int,
        argumentBuffer: PrefillStreamedTileArgumentBuffer,
        binding: PrefillStreamedTileBinding,
        params: PrefillGroupedRoutedMoEStreamedParams
    ) throws {
        guard !entries.isEmpty else { return }
        let entryBytes = entries.count * MemoryLayout<SgmmEntry>.stride
        guard let entryBuffer = entries.withUnsafeBytes({
            sgmmDevice.makeBuffer(bytes: $0.baseAddress!, length: entryBytes, options: .storageModeShared)
        }) else {
            throw PrefillGroupedRoutedMoEError.allocationFailed("prefill routed sgmm entries")
        }
        var p = params
        for (pso, threads, columns, isDown) in [
            (phase1, phase1Threads, Int(params.routedIntermediate), false),
            (down, downThreads, Int(params.d), true),
        ] {
            guard let enc = commandBuffer.makeComputeCommandEncoder() else {
                throw MetalError.commandEncoderFailed
            }
            enc.setComputePipelineState(pso)
            if !isDown {
                enc.setBuffer(hidden, offset: hiddenOffset, index: PrefillGroupedRoutedMoEBufferIndex.hidden)
            } else {
                enc.setBuffer(routePartials, offset: routePartialsOffset,
                              index: PrefillGroupedRoutedMoEBufferIndex.routePartials)
            }
            enc.setBuffer(sortedPairs, offset: sortedPairsOffset,
                          index: PrefillGroupedRoutedMoEBufferIndex.sortedPairs)
            enc.setBuffer(entryBuffer, offset: 0, index: 2)
            enc.setBuffer(act, offset: 0, index: PrefillGroupedRoutedMoEBufferIndex.gateUpActScratch)
            enc.setBuffer(argumentBuffer.buffer, offset: 0,
                          index: PrefillGroupedRoutedMoEBufferIndex.expertArgumentState)
            enc.setBytes(&p, length: MemoryLayout<PrefillGroupedRoutedMoEStreamedParams>.stride,
                         index: PrefillGroupedRoutedMoEBufferIndex.params)
            for view in binding.views {
                enc.useResource(view.buffer, usage: .read)
            }
            enc.dispatchThreadgroups(
                MTLSize(width: (columns + Self.sgmmCols - 1) / Self.sgmmCols,
                        height: entries.count, depth: 1),
                threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
            enc.endEncoding()
        }
    }

    /// Encodes the tile on the simdgroup-matrix kernels. Returns false (and
    /// encodes nothing) when they are off or do not cover the shape.
    func encodeStreamedSgmm(commandBuffer: MTLCommandBuffer,
                            hidden: MTLBuffer,
                            hiddenOffset: Int = 0,
                            sortedPairs: MTLBuffer,
                            sortedPairsOffset: Int = 0,
                            hostPairs: [PrefillTokenExpertPair],
                            routePartials: MTLBuffer,
                            routePartialsOffset: Int = 0,
                            argumentBuffer: PrefillStreamedTileArgumentBuffer,
                            binding: PrefillStreamedTileBinding,
                            params: PrefillGroupedRoutedMoEStreamedParams,
                            nvfp4: Bool = false,
                            gguf: GGUFExpertFormats? = nil) throws -> Bool {
        guard sgmmEnabled,
              params.d % 64 == 0, params.routedIntermediate % 64 == 0,
              params.pairCount > 0,
              params.liveExpertCount == UInt32(binding.views.count),
              Int(params.pairStart) + Int(params.pairCount) <= hostPairs.count else {
            return false
        }
        let entries = Self.sgmmEntries(pairs: hostPairs,
                                       pairStart: Int(params.pairStart),
                                       pairCount: Int(params.pairCount),
                                       binding: binding)
        guard !entries.isEmpty else { return true }
        let actBytes = Int(params.pairCount) * Int(params.routedIntermediate)
            * MemoryLayout<Float16>.stride
        if (sgmmActScratch?.length ?? 0) < actBytes {
            guard let buffer = sgmmDevice.makeBuffer(length: actBytes, options: .storageModePrivate) else {
                throw PrefillGroupedRoutedMoEError.allocationFailed("prefill routed sgmm activations")
            }
            buffer.label = "prefill.groupedMoe.sgmmAct"
            sgmmActScratch = buffer
        }
        let act = sgmmActScratch!
        let useSmallRow = smallRowMoEOverride ?? Self.smallRowMoEEnabled
        if useSmallRow {
            let small = entries.filter { Int($0.rows) <= Self.smallRowThreshold }
            let large = entries.filter { Int($0.rows) > Self.smallRowThreshold }
            if !small.isEmpty {
                let smallPair = try sgmmPipelines(
                    phase1Name: "prefill_routed_moe_small_phase1",
                    downName: "prefill_routed_moe_small_down",
                    nvfp4: nvfp4, gguf: gguf, params: params)
                try encodeSgmmEntryGroup(
                    commandBuffer: commandBuffer, entries: small,
                    phase1: smallPair.phase1, phase1Threads: 256,
                    down: smallPair.down, downThreads: 128,
                    hidden: hidden, hiddenOffset: hiddenOffset,
                    sortedPairs: sortedPairs, sortedPairsOffset: sortedPairsOffset,
                    act: act, routePartials: routePartials,
                    routePartialsOffset: routePartialsOffset,
                    argumentBuffer: argumentBuffer, binding: binding, params: params)
            }
            if !large.isEmpty {
                let largePair = try sgmmPipelines(
                    phase1Name: "prefill_routed_moe_sgmm_phase1_dual",
                    downName: "prefill_routed_moe_sgmm_down_union",
                    nvfp4: nvfp4, gguf: gguf, params: params)
                try encodeSgmmEntryGroup(
                    commandBuffer: commandBuffer, entries: large,
                    phase1: largePair.phase1, phase1Threads: 256,
                    down: largePair.down, downThreads: 256,
                    hidden: hidden, hiddenOffset: hiddenOffset,
                    sortedPairs: sortedPairs, sortedPairsOffset: sortedPairsOffset,
                    act: act, routePartials: routePartials,
                    routePartialsOffset: routePartialsOffset,
                    argumentBuffer: argumentBuffer, binding: binding, params: params)
            }
            return true
        }
        let defaultPair: (phase1: MTLComputePipelineState, down: MTLComputePipelineState)?
        if let gguf {
            defaultPair = try sgmmPipelines(
                phase1Name: "prefill_routed_moe_sgmm_phase1",
                downName: "prefill_routed_moe_sgmm_down",
                nvfp4: false, gguf: gguf, params: params)
        } else if let p1 = nvfp4 ? sgmmPhase1NVFP4PSO : sgmmPhase1PSO,
                  let down = nvfp4 ? sgmmDownNVFP4PSO : sgmmDownPSO {
            defaultPair = (p1, down)
        } else {
            defaultPair = nil
        }
        guard let defaultPair else { return false }
        try encodeSgmmEntryGroup(
            commandBuffer: commandBuffer, entries: entries,
            phase1: defaultPair.phase1, phase1Threads: 256,
            down: defaultPair.down, downThreads: 256,
            hidden: hidden, hiddenOffset: hiddenOffset,
            sortedPairs: sortedPairs, sortedPairsOffset: sortedPairsOffset,
            act: act, routePartials: routePartials,
            routePartialsOffset: routePartialsOffset,
            argumentBuffer: argumentBuffer, binding: binding, params: params)
        return true
    }

    init(context: MetalContext,
         siluActivation: Bool = false,
         situActivation: Bool = false,
         weightBits: Int = 4) throws {
        precondition([4, 8].contains(weightBits))
        var activationConstants: [MetalFunctionConstant] = [
            MetalFunctionConstant(index: 78,
                                  value: .uint32(UInt32(weightBits)))
        ]
        if siluActivation {
            activationConstants.append(
                MetalFunctionConstant(index: 77, value: .bool(true)))
        }
        if situActivation {
            activationConstants.append(
                MetalFunctionConstant(index: 120, value: .bool(true)))
        }
        self.batchedPhase1PSO = try context.pipeline(
            "prefill_grouped_routed_moe_batched_phase1",
            constants: activationConstants)
        self.batchedDownPSO = try context.pipeline(
            "prefill_grouped_routed_moe_batched_down",
            constants: [MetalFunctionConstant(index: 78,
                                               value: .uint32(UInt32(weightBits)))])
        self.sgmmDevice = context.device
        self.sgmmContext = context
        self.sgmmPhase1Constants = activationConstants
        self.sgmmDownConstants = [MetalFunctionConstant(index: 78,
                                                        value: .uint32(UInt32(weightBits)))]
        self.sgmmPhase1PSO = try? context.pipeline(
            "prefill_routed_moe_sgmm_phase1", constants: activationConstants)
        self.sgmmDownPSO = try? context.pipeline(
            "prefill_routed_moe_sgmm_down",
            constants: [MetalFunctionConstant(index: 78,
                                               value: .uint32(UInt32(weightBits)))])
        let nvfp4Constant = MetalFunctionConstant(index: 121, value: .bool(true))
        self.sgmmPhase1NVFP4PSO = try? context.pipeline(
            "prefill_routed_moe_sgmm_phase1", constants: activationConstants + [nvfp4Constant])
        self.sgmmDownNVFP4PSO = try? context.pipeline(
            "prefill_routed_moe_sgmm_down",
            constants: [MetalFunctionConstant(index: 78, value: .uint32(UInt32(weightBits))),
                        nvfp4Constant])
        guard let streamedFn = context.library.makeFunction(name: "prefill_grouped_routed_moe_batched_phase1") else {
            throw MetalError.missingFunction("prefill_grouped_routed_moe_batched_phase1")
        }
        self.streamedArgEncoder = streamedFn.makeArgumentEncoder(
            bufferIndex: PrefillGroupedRoutedMoEBufferIndex.expertArgumentState)
    }

    func makeStreamedMetadataBuffers(
        device: MTLDevice,
        routes: PrefillMoEGroupedRoutes
    ) throws -> PrefillGroupedRoutedMoEStreamedMetadataBuffers {
        let bytes = routes.sortedPairs.count * MemoryLayout<PrefillTokenExpertPair>.stride
        // K13: sortedPairs can be empty (zero routed pairs for the chunk).
        // withUnsafeBufferPointer on an empty array yields a nil baseAddress,
        // so guard the empty case and hand out a zero-length buffer instead of
        // force-unwrapping. The batched kernels guard on pair_count == 0.
        guard !routes.sortedPairs.isEmpty else {
            guard let empty = device.makeBuffer(length: 0, options: .storageModeShared) else {
                throw PrefillGroupedRoutedMoEError.allocationFailed("prefill sorted route pairs")
            }
            return PrefillGroupedRoutedMoEStreamedMetadataBuffers(sortedPairs: empty)
        }
        guard let sortedPairs = routes.sortedPairs.withUnsafeBufferPointer({ ptr in
            device.makeBuffer(bytes: ptr.baseAddress!,
                              length: bytes,
                              options: .storageModeShared)
        }) else {
            throw PrefillGroupedRoutedMoEError.allocationFailed("prefill sorted route pairs")
        }
        return PrefillGroupedRoutedMoEStreamedMetadataBuffers(sortedPairs: sortedPairs)
    }

    @discardableResult
    func encodeStreamedBatched(commandBuffer: MTLCommandBuffer,
                                      hidden: MTLBuffer,
                                      hiddenOffset: Int = 0,
                                      sortedPairs: MTLBuffer,
                                      sortedPairsOffset: Int = 0,
                                      routePartials: MTLBuffer,
                                      routePartialsOffset: Int = 0,
                                      gateUpActScratch: MTLBuffer,
                                      gateUpActScratchOffset: Int = 0,
                                      downScratch: MTLBuffer,
                                      downScratchOffset: Int = 0,
                                      argumentBuffer: PrefillStreamedTileArgumentBuffer,
                                      binding: PrefillStreamedTileBinding,
                                      params: PrefillGroupedRoutedMoEStreamedParams,
                                      pairMicrobatchRows: Int = 32) throws -> Int {
        guard params.pairCount > 0,
              params.liveExpertCount == UInt32(binding.views.count),
              pairMicrobatchRows > 0 else { return 0 }
        var consumed: UInt32 = 0
        var microbatchCount = 0
        while consumed < params.pairCount {
            var p = params
            p.pairStart = params.pairStart + consumed
            p.pairCount = min(UInt32(pairMicrobatchRows), params.pairCount - consumed)

            guard let enc1 = commandBuffer.makeComputeCommandEncoder() else {
                throw MetalError.commandEncoderFailed
            }
            enc1.setComputePipelineState(batchedPhase1PSO)
            enc1.setBuffer(hidden, offset: hiddenOffset, index: PrefillGroupedRoutedMoEBufferIndex.hidden)
            enc1.setBuffer(sortedPairs, offset: sortedPairsOffset, index: PrefillGroupedRoutedMoEBufferIndex.sortedPairs)
            enc1.setBuffer(gateUpActScratch, offset: gateUpActScratchOffset,
                          index: PrefillGroupedRoutedMoEBufferIndex.gateUpActScratch)
            enc1.setBuffer(argumentBuffer.buffer, offset: 0,
                          index: PrefillGroupedRoutedMoEBufferIndex.expertArgumentState)
            enc1.setBytes(&p,
                         length: MemoryLayout<PrefillGroupedRoutedMoEStreamedParams>.stride,
                         index: PrefillGroupedRoutedMoEBufferIndex.params)
            for view in binding.views {
                enc1.useResource(view.buffer, usage: .read)
            }
            enc1.dispatchThreads(MTLSize(width: Int(p.routedIntermediate),
                                        height: Int(p.pairCount),
                                        depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
            enc1.endEncoding()

            guard let enc2 = commandBuffer.makeComputeCommandEncoder() else {
                throw MetalError.commandEncoderFailed
            }
            enc2.setComputePipelineState(batchedDownPSO)
            enc2.setBuffer(sortedPairs, offset: sortedPairsOffset, index: PrefillGroupedRoutedMoEBufferIndex.sortedPairs)
            enc2.setBuffer(routePartials, offset: routePartialsOffset,
                          index: PrefillGroupedRoutedMoEBufferIndex.routePartials)
            enc2.setBuffer(gateUpActScratch, offset: gateUpActScratchOffset,
                          index: PrefillGroupedRoutedMoEBufferIndex.gateUpActScratch)
            enc2.setBuffer(downScratch, offset: downScratchOffset,
                          index: PrefillGroupedRoutedMoEBufferIndex.downScratch)
            enc2.setBuffer(argumentBuffer.buffer, offset: 0,
                          index: PrefillGroupedRoutedMoEBufferIndex.expertArgumentState)
            enc2.setBytes(&p,
                         length: MemoryLayout<PrefillGroupedRoutedMoEStreamedParams>.stride,
                         index: PrefillGroupedRoutedMoEBufferIndex.params)
            for view in binding.views {
                enc2.useResource(view.buffer, usage: .read)
            }
            enc2.dispatchThreads(MTLSize(width: Int(p.d),
                                        height: Int(p.pairCount),
                                        depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
            enc2.endEncoding()

            consumed += p.pairCount
            microbatchCount += 1
        }
        return microbatchCount
    }

}
