import Foundation
import StowawayFormat
import Metal

public struct RoutedExpertFetchPlan: Sendable {
    public let layer: Int
    public let cachePlan: ExpertCachePlan

    public var experts: [Int] { cachePlan.experts }
    public var misses: [Int] { cachePlan.misses }
    public var hits: Int { cachePlan.hits }
    public var assignedSlots: [Int] { cachePlan.assignedSlots }

    public init(layer: Int, cachePlan: ExpertCachePlan) {
        self.layer = layer
        self.cachePlan = cachePlan
    }
}

/// unchecked-invariant: the wrapped cache lease is thread-safe and immutable;
/// this forwarding owner adds no mutable state.
final class RoutedExpertLease: @unchecked Sendable {
    private let cacheLease: ExpertCacheLease

    init(cacheLease: ExpertCacheLease) {
        self.cacheLease = cacheLease
    }

    func release() { cacheLease.release() }
}

/// Model-level storage ticket. Expert views are derivable from the reserved
/// plan immediately; callers must await `completion()` before consuming miss
/// slots unless a GPU event dependency enforces the same ordering.
/// unchecked-invariant: immutable model, plan, and thread-safe storage ticket.
public final class RoutedExpertLoadOperation: @unchecked Sendable {
    public let plan: RoutedExpertFetchPlan
    public let storage: ExpertLoadOperation
    private let model: Model

    init(model: Model,
         plan: RoutedExpertFetchPlan,
         storage: ExpertLoadOperation) {
        self.model = model
        self.plan = plan
        self.storage = storage
    }

    public var state: ExpertLoadOperationState { storage.state }

    public func wait() throws -> [TensorView] {
        try storage.wait()
        return try model.routedExpertBuffers(for: plan)
    }

    public func completion() async throws -> [TensorView] {
        try await storage.completion()
        return try model.routedExpertBuffers(for: plan)
    }
}

extension Model {
    public func routedExpertStatistics() -> ExpertStreamingStatistics {
        let streamers = streamersQueue.sync { streamersBox.streamers.compactMap { $0 } }
        return streamers.reduce(.zero) { $0.adding($1.statistics()) }
    }

    /// Whether each layer's routed experts are stored as NVFP4 (the
    /// manifest's per-tensor scheme for the layer's gate projection); the
    /// rest are affine at `routedExpertWeightBits`.
    public func routedExpertNVFP4Layers() -> [Bool] {
        let schemes = manifest.quantOverrideSchemes ?? [:]
        return (0..<config.numLayers).map { layer in
            let suffix = ".layers.\(layer).mlp.switch_mlp.gate_proj"
            return schemes.contains { $0.key.hasSuffix(suffix) && $0.value == "nvfp4" }
        }
    }

    /// Per layer, the number format its routed experts are stored in, as the
    /// manifest names it (`nvfp4`, a GGUF type), or `affine4` and the like.
    public func routedExpertFormatNames() -> [String] {
        let schemes = manifest.quantOverrideSchemes ?? [:]
        let projections = schemes.filter { $0.key.contains(".mlp.switch_mlp.") }
        return (0..<config.numLayers).map { layer in
            let names = Set(projections.filter { $0.key.contains(".layers.\(layer).") }.values)
            return names.isEmpty ? "affine\(routedExpertWeightBits)"
                : names.sorted().joined(separator: "+")
        }
    }

    /// Per layer, the GGUF block formats its routed experts are kept in, or
    /// nil for affine/NVFP4 layers. Validated at load
    /// (`Model.ggufExpertLayers`).
    public func routedExpertGGUFLayers() -> [GGUFExpertFormats?] {
        let layers = (try? Self.ggufExpertLayers(schemes: manifest.quantOverrideSchemes ?? [:],
                                                 config: config)) ?? [:]
        return (0..<config.numLayers).map { layers[$0] }
    }

    public func routedExpertOffsets(layer: Int) throws -> MoEExpertOffsets {
        let expert = try packedExpertsLayout.expert(layer: layer, expert: 0)
        func offset(_ role: String) -> UInt32 {
            UInt32(expert.subTensors[role]?.offset ?? 0)
        }
        return MoEExpertOffsets(
            gateWOff: offset("gate"),
            gateSOff: offset("gate_scales"),
            gateBOff: offset("gate_biases"),
            upWOff: offset("up"),
            upSOff: offset("up_scales"),
            upBOff: offset("up_biases"),
            downWOff: offset("down"),
            downSOff: offset("down_scales"),
            downBOff: offset("down_biases"))
    }

    public func routedExpertPhysicalOffsets(layer: Int) -> [UInt64] {
        packedExpertsLayout.layers[layer].experts.map(\.offset)
    }

    public func adviseRoutedExperts(layer: Int,
                                    experts: [Int]) throws -> ExpertIOAdviceResult {
        try ensureLayerOpened(layer)
        let streamer = streamersQueue.sync { streamersBox.streamers[layer]! }
        return streamer.adviseExpertMisses(experts: experts)
    }

    public func routedExpertAdviceByteEstimate(layer: Int,
                                               missCount: Int) throws -> UInt64 {
        guard missCount > 0 else { return 0 }
        try ensureLayerOpened(layer)
        let streamer = streamersQueue.sync { streamersBox.streamers[layer]! }
        return UInt64(missCount) * streamer.layout.expertStride
    }

    public func planRoutedExperts(layer: Int,
                                  experts: [Int],
                                  avoidingSlots: Set<Int> = [],
                                  prefetched: [Int: MTLBuffer] = [:],
                                  accountingExperts: [Int]? = nil,
                                  isDecodeStep: Bool = false,
                                  skipDecodeAccounting: Bool = false) throws
        -> RoutedExpertFetchPlan? {
        try ensureLayerOpened(layer)
        let streamer = streamersQueue.sync { streamersBox.streamers[layer]! }
        let validSlots = Set(avoidingSlots.filter { $0 >= 0 && $0 < streamer.slotCount })
        let prefetchPointers = prefetched.mapValues { $0.contents() }
        let plan = RoutedExpertFetchPlan(
            layer: layer, cachePlan: try streamer.planExpertsCached(
                experts: experts, avoidingSlots: validSlots, prefetched: prefetchPointers,
                accountingExperts: accountingExperts, isDecodeStep: isDecodeStep,
                skipDecodeAccounting: skipDecodeAccounting))
        if isDecodeStep && !skipDecodeAccounting {
            expertHotness.record(layer: layer, experts: accountingExperts ?? experts)
        }
        return plan
    }

    public func recordRoutedDecodeRouteUsage(layer: Int,
                                             experts: [Int],
                                             executedExperts: [Int]? = nil,
                                             executedCount: Int = 0,
                                             skipDecodeAccounting: Bool = false) throws {
        try ensureLayerOpened(layer)
        let streamer = streamersQueue.sync { streamersBox.streamers[layer]! }
        streamer.recordDecodeRouteUsage(experts: experts,
                                        executedExperts: executedExperts,
                                        executedCount: executedCount,
                                        skipDecodeAccounting: skipDecodeAccounting)
        if !experts.isEmpty && !skipDecodeAccounting {
            expertHotness.record(layer: layer, experts: experts)
        }
    }

    @discardableResult
    public func adoptPrefetchedRoutedExperts(layer: Int,
                                             prefetched: [Int: MTLBuffer],
                                             avoidingExperts: [Int] = []) throws -> Int {
        guard !prefetched.isEmpty else { return 0 }
        try ensureLayerOpened(layer)
        let streamer = streamersQueue.sync { streamersBox.streamers[layer]! }
        return streamer.adoptPrefetchedExperts(prefetched.mapValues { $0.contents() },
                                               avoidingExperts: avoidingExperts)
    }

    @discardableResult
    public func seedRoutedExpertsFromPrefill(layer: Int,
                                             scores: [Double],
                                             sumRecency: Double,
                                             stagedPointers: [Int: UnsafeMutableRawPointer]) throws -> Int {
        try ensureLayerOpened(layer)
        let streamer = streamersQueue.sync { streamersBox.streamers[layer]! }
        let seeded = streamer.seedFromPrefill(
            scores: scores, sumRecency: sumRecency, stagedPointers: stagedPointers)
        expertHotness.recordScores(layer: layer, scores: scores,
                                   scale: 1.0 / max(1e-6, sumRecency))
        return seeded
    }

    public func boostRoutedExpertsFromShortPrefill(layer: Int,
                                                   scores: [Double],
                                                   sumRecency: Double,
                                                   tokenCount: Int) throws {
        try ensureLayerOpened(layer)
        let streamer = streamersQueue.sync { streamersBox.streamers[layer]! }
        streamer.boostFromShortPrefill(
            scores: scores, sumRecency: sumRecency, tokenCount: tokenCount)
        expertHotness.recordScores(layer: layer, scores: scores,
                                   scale: 1.0 / max(1e-6, sumRecency))
    }

    public func planRoutedExpertsIfPossible(layer: Int,
                                            experts: [Int],
                                            avoidingSlots: Set<Int> = []) throws
        -> RoutedExpertFetchPlan? {
        try ensureLayerOpened(layer)
        let streamer = streamersQueue.sync { streamersBox.streamers[layer]! }
        let validSlots = Set(avoidingSlots.filter { $0 >= 0 && $0 < streamer.slotCount })
        guard let cachePlan = streamer.planExpertsCachedIfPossible(
            experts: experts,
            avoidingSlots: validSlots)
        else {
            return nil
        }
        return RoutedExpertFetchPlan(layer: layer, cachePlan: cachePlan)
    }

    /// The smallest routed layer's slot count: what a check that must hold on
    /// every routed layer (the MTP pair plan's 2 x top-k) has to compare against.
    public func routedExpertCacheSlotCount() -> Int? {
        guard case .pread = streamingMode else { return nil }
        let routedMin = expertSlotCounts.enumerated().compactMap { layer, count -> Int? in
            guard packedExpertsLayout.layers.indices.contains(layer),
                  !packedExpertsLayout.layers[layer].experts.isEmpty else {
                return nil
            }
            return count
        }.min()
        return routedMin ?? expertSlotCounts.min()
    }

    /// One layer's slot count; layers differ under non-uniform `ExpertSlotLayout` profiles.
    public func routedExpertCacheSlotCount(layer: Int) -> Int? {
        guard case .pread = streamingMode, expertSlotCounts.indices.contains(layer) else {
            return nil
        }
        return expertSlotCounts[layer]
    }

    /// One layer's currently active (non-retired) slot count; reflects elastic
    /// slot retirements once the layer streamer is open.
    public func routedExpertActiveSlotCount(layer: Int) -> Int? {
        guard case .pread = streamingMode, expertSlotCounts.indices.contains(layer) else {
            return nil
        }
        return streamersQueue.sync {
            streamersBox.streamers[layer]?.activeSlotCount ?? expertSlotCounts[layer]
        }
    }

    /// Ensures layer `layer`'s routed streamer is open and its slot buffers are
    /// registered in `slotResidency` before pre-encoding single-CB routed MoE.
    func ensureRoutedLayerOpened(_ layer: Int) throws {
        try ensureLayerOpened(layer)
    }

    /// Synchronously executes a reserved fetch plan directly on the calling
    /// thread (used by the dedicated single-CB `USER_INTERACTIVE` pthread).
    func executeRoutedExpertPlanSync(_ plan: RoutedExpertFetchPlan) throws -> [TensorView] {
        try ensureLayerOpened(plan.layer)
        let streamer = streamersQueue.sync { streamersBox.streamers[plan.layer]! }
        let buffers = try streamer.executeExpertCachePlan(plan.cachePlan)
        return Self.makeExpertViews(buffers, layer: plan.layer, experts: plan.experts)
    }

    /// Safe fallback slot buffer for a layer if a single-CB I/O error occurs
    /// and the GPU event must still be signaled to avoid a queue hang.
    func firstAvailableSlotBuffer(layer: Int) -> (buffer: MTLBuffer, offset: Int)? {
        streamersQueue.sync { streamersBox.streamers[layer]?.firstAvailableSlotBuffer }
    }

    public func routedExpertBuffers(for plan: RoutedExpertFetchPlan) throws -> [TensorView] {
        try ensureLayerOpened(plan.layer)
        let streamer = streamersQueue.sync { streamersBox.streamers[plan.layer]! }
        return Self.makeExpertViews(
            streamer.expertCachePlanBuffers(plan.cachePlan),
            layer: plan.layer,
            experts: plan.experts)
    }

    public func routedExpertResidency(layer: Int) throws -> ExpertResidencyResources {
        try ensureLayerOpened(layer)
        let streamer = streamersQueue.sync { streamersBox.streamers[layer]! }
        return streamer.expertResidencyResources()
    }

    /// Returns only fully valid routed experts immediately before cache
    /// planning. This is used by the optional v4.3 trace probe and never
    /// changes cache state or inference behavior.
    /// Zero every open layer's LFU use counts (see
    /// `PreadExpertStreamer.resetExpertUseCounts`).
    public func resetRoutedExpertUseCounts() {
        let streamers = streamersQueue.sync { streamersBox.streamers }
        for streamer in streamers { streamer?.resetExpertUseCounts() }
    }

    /// Retention for one prefill chunk of a looped model, on every open layer.
    func setRoutedExpertChunkRetention(_ on: Bool) {
        let streamers = streamersQueue.sync { streamersBox.streamers }
        for streamer in streamers {
            if on { streamer?.beginChunkRetention() } else { streamer?.endChunkRetention() }
        }
    }

    /// Every layer's resident experts, most valuable first; an unopened layer
    /// has none. What a warm start reloads (`warmRoutedExperts`).
    public func routedExpertWarmList() -> [[Int]] {
        let streamers = streamersQueue.sync { streamersBox.streamers }
        return streamers.map { $0?.residentExpertsByPriority() ?? [] }
    }

    public func beginShortPrefillShield(layer: Int, experts: Set<Int>) throws {
        guard !experts.isEmpty else { return }
        try ensureLayerOpened(layer)
        let streamer = streamersQueue.sync { streamersBox.streamers[layer]! }
        streamer.beginShortPrefillShield(experts: experts)
    }

    public func endShortPrefillShield(layer: Int) {
        let streamer = streamersQueue.sync { streamersBox.streamers[layer] }
        streamer?.endShortPrefillShield()
    }

    /// Top active/hot routed expert IDs per layer for lightweight snapshot
    /// `expert_warm` metadata. Prefers the live session's resident priority
    /// order and falls back to cumulative decayed hotness for unopened layers.
    public func routedExpertSnapshotWarmHints(maxPerLayer: Int) -> [[Int]]? {
        guard config.numExperts > 0, maxPerLayer > 0 else { return nil }
        let resident = routedExpertWarmList()
        let hot = expertHotness.rankedExperts(limit: maxPerLayer)
        let hints: [[Int]] = (0..<config.numLayers).map { layer in
            guard !config.layerHasDenseFFN(layer) else { return [] }
            let live = layer < resident.count ? resident[layer] : []
            if !live.isEmpty { return Array(live.prefix(maxPerLayer)) }
            return layer < hot.count ? Array(hot[layer].prefix(maxPerLayer)) : []
        }
        return hints.contains(where: { !$0.isEmpty }) ? hints : nil
    }

    /// Reads `experts` of `layer` into its cache as ordinary demand loads,
    /// skipping any already resident and keeping at most the layer's slot
    /// count (or empty slots only when `allowEviction` is false). Returns how
    /// many were read.
    public func warmRoutedExperts(layer: Int,
                                  experts: [Int],
                                  allowEviction: Bool = false) throws -> Int {
        try ensureLayerOpened(layer)
        let streamer = streamersQueue.sync { streamersBox.streamers[layer]! }
        var seen = Set(streamer.residentExperts())
        let wanted = experts.filter {
            $0 >= 0 && $0 < streamer.layout.expertsPerLayer && seen.insert($0).inserted
        }
        let room = allowEviction
            ? streamer.activeSlotCount
            : (streamer.activeSlotCount - streamer.residentExperts().count)
        let chosen = Array(wanted.prefix(max(0, room)))
        guard !chosen.isEmpty,
              // Each streamer owns one layer file: its plans address layer 0
              // of that file, as every other caller's do.
              let plan = streamer.planExpertsCachedIfPossible(experts: chosen) else {
            return 0
        }
        _ = try streamer.executeExpertCachePlan(plan)
        return plan.misses.count
    }

    public func routedExpertResidentIDs(layer: Int) throws -> [Int] {
        try ensureLayerOpened(layer)
        let streamer = streamersQueue.sync { streamersBox.streamers[layer]! }
        return streamer.residentExperts()
    }

    public func copyRoutedExpertResidentMask(layer: Int, into mask: inout [Bool]) throws {
        try ensureLayerOpened(layer)
        let streamer = streamersQueue.sync { streamersBox.streamers[layer]! }
        streamer.copyResidentMask(into: &mask)
    }

    /// The widest layer's expert size: what a buffer serving every layer needs.
    public var routedExpertMaxByteStride: Int { Int(packedExpertsLayout.expertStride) }

    public func routedExpertByteStride(layer: Int) throws -> Int {
        try ensureLayerOpened(layer)
        let streamer = streamersQueue.sync { streamersBox.streamers[layer]! }
        return Int(streamer.layout.expertStride)
    }

    public func beginRoutedExpertPrefetch(layer: Int,
                                           experts: [Int],
                                           into buffers: [MTLBuffer],
                                           purpose: ExpertReadPurpose = .prefetch) throws
        -> ExpertLoadOperation {
        try ensureLayerOpened(layer)
        let streamer = streamersQueue.sync { streamersBox.streamers[layer]! }
        return try streamer.beginPrefetch(experts: experts,
                                          destinations: buffers.map { $0.contents() },
                                          owners: buffers,
                                          purpose: purpose)
    }

    func pinRoutedExperts(for plan: RoutedExpertFetchPlan) throws -> RoutedExpertLease {
        try ensureLayerOpened(plan.layer)
        let streamer = streamersQueue.sync { streamersBox.streamers[plan.layer]! }
        return RoutedExpertLease(cacheLease: try streamer.pin(plan.cachePlan))
    }

    public func adviseRoutedExperts(plan: RoutedExpertFetchPlan) throws -> ExpertIOAdviceResult {
        try ensureLayerOpened(plan.layer)
        let streamer = streamersQueue.sync { streamersBox.streamers[plan.layer]! }
        return streamer.adviseExpertCachePlanMisses(plan.cachePlan)
    }

    public func fetchRoutedExperts(plan: RoutedExpertFetchPlan) async throws -> [TensorView] {
        try await beginFetchRoutedExperts(plan: plan).completion()
    }

    public func beginFetchRoutedExperts(
        plan: RoutedExpertFetchPlan,
        eventDriven: Bool = false
    ) throws -> RoutedExpertLoadOperation {
        try ensureLayerOpened(plan.layer)
        let streamer = streamersQueue.sync { streamersBox.streamers[plan.layer]! }
        return RoutedExpertLoadOperation(
            model: self,
            plan: plan,
            storage: try streamer.beginExpertCachePlan(
                plan.cachePlan,
                eventDriven: eventDriven))
    }

    /// Publishes the cache slots filled by an event-gated Metal staging copy.
    /// Call only after the command buffer that copied staging into the slots
    /// has completed; until then the cache deliberately reports these experts
    /// as `LOADING` to both CPU and GPU residency lookups.
    func finalizeRoutedExpertStagingTransfer(
        plan: RoutedExpertFetchPlan
    ) throws {
        try ensureLayerOpened(plan.layer)
        let streamer = streamersQueue.sync { streamersBox.streamers[plan.layer]! }
        try streamer.markStagedMetalPlanResident(plan.cachePlan)
    }

    /// Clears a staged plan whose dependent GPU command failed before its
    /// staging bytes could become a valid cache entry.
    func failRoutedExpertStagingTransfer(
        plan: RoutedExpertFetchPlan
    ) {
        guard (try? ensureLayerOpened(plan.layer)) != nil else { return }
        let streamer = streamersQueue.sync { streamersBox.streamers[plan.layer]! }
        streamer.failStagedMetalPlan(plan.cachePlan)
    }

    public func fetchRoutedExperts(layer: Int, experts: [Int]) async throws -> [TensorView] {
        try ensureLayerOpened(layer)
        let streamer = streamersQueue.sync { streamersBox.streamers[layer]! }
        return try await withCheckedThrowingContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                do {
                    let buffers = try streamer.loadExpertsCached(experts: experts)
                    continuation.resume(returning: Self.makeExpertViews(
                        buffers,
                        layer: layer,
                        experts: experts))
                } catch {
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    private static func makeExpertViews(
        _ buffers: [(buffer: MTLBuffer, offset: UInt64, size: UInt64)],
        layer: Int,
        experts: [Int]
    ) -> [TensorView] {
        buffers.enumerated().map { index, entry in
            routedExpertView(buffer: entry.buffer, offset: entry.offset, size: entry.size,
                             layer: layer, expert: experts[index])
        }
    }

    /// The view a routed-expert kernel reads: one whole packed expert record,
    /// whether it sits in a cache slot or in a staging buffer.
    static func routedExpertView(buffer: MTLBuffer, offset: UInt64, size: UInt64,
                                 layer: Int, expert: Int) -> TensorView {
        TensorView(
            buffer: buffer,
            offset: offset,
            length: size,
            scaleOffset: 0,
            scaleLength: 0,
            biasOffset: 0,
            biasLength: 0,
            shape: (UInt32(layer), UInt32(expert), 0, 0),
            dtype: 0)
    }
}
