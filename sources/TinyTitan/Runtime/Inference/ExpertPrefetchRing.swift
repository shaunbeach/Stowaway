import Foundation
import Metal

/// A fixed raw-byte staging ring for v4.3 predictive routed-expert reads.
///
/// Slots are intentionally outside the authoritative expert cache. A completed
/// entry becomes a cache resident only when the exact router selects it and the
/// ordinary cache planner adopts its bytes. Failed or incorrect predictions
/// are simply discarded without changing cache mappings or slot generations.
/// unchecked-invariant: slot ownership and operation association are guarded
/// by `lock`, and backing buffers are retained while an operation can write.
final class ExpertPrefetchRing: @unchecked Sendable {
    private struct Slot {
        let buffer: MTLBuffer
        var layer = -1
        var targetStep = -1
        var expert = -1
        var operation: ExpertLoadOperation?
    }

    private let lock = NSLock()
    private var slots: [Slot]

    init(device: MTLDevice, expertStride: Int, slotCount: Int) throws {
        guard expertStride > 0, slotCount > 0 else {
            throw ModelError.internalInconsistency(detail: "invalid prefetch ring geometry")
        }
        var allocated: [Slot] = []
        allocated.reserveCapacity(slotCount)
        for index in 0..<slotCount {
            guard let buffer = device.makeBuffer(length: expertStride,
                                                 options: .storageModeShared) else {
                throw ModelError.residentBufferWrapFailed
            }
            buffer.label = "decode.prefetch.\(index)"
            allocated.append(Slot(buffer: buffer))
        }
        slots = allocated
    }

    /// Begins missing next-layer reads in unused staging slots. Already queued
    /// predictions are deduplicated; finished entries are reclaimed only when
    /// they have not been selected by a later exact route.
    /// `currentLayer` is the layer whose demand reads have just been
    /// planned; slots for it and earlier layers are stale and reclaimed.
    /// Slots for later layers (a two-layer-ahead read still waiting for its
    /// layer) are kept, which is what lets more than one layer be in flight.
    /// Reads issued by every `begin`, for the runner's per-token stats.
    private(set) var issuedReads = 0
    /// Slot states observed at each `begin`, summed: why the ring had no
    /// free slot. `held` = completed but its layer has not been planned yet.
    private(set) var observedSubmitted = 0
    private(set) var observedInFlight = 0
    private(set) var observedHeld = 0
    private(set) var observedFree = 0
    private(set) var begins = 0
    /// Queue wait and load time of every speculative operation reclaimed or
    /// consumed, summed, with the count.
    private(set) var reclaimedOps = 0
    private(set) var reclaimedQueueNanos: UInt64 = 0
    private(set) var reclaimedLoadNanos: UInt64 = 0

    func begin(model: Model, layer: Int, targetStep: Int = -1,
               experts: [Int], resident: Set<Int>,
               currentLayer: Int, currentStep: Int = -1) throws {
        try begin(model: model, layer: layer, targetStep: targetStep,
                  experts: experts, isResident: { resident.contains($0) },
                  currentLayer: currentLayer, currentStep: currentStep)
    }

    func begin(model: Model, layer: Int, targetStep: Int = -1,
               experts: [Int], isResident: (Int) -> Bool,
               currentLayer: Int, currentStep: Int = -1) throws {
        lock.lock()
        reclaimTerminalSlotsUnlocked(through: currentStep >= 0 ? currentStep : currentLayer)
        begins &+= 1
        for slot in slots {
            if slot.expert < 0 { observedFree &+= 1; continue }
            switch slot.operation?.state {
            case .submitted: observedSubmitted &+= 1
            case .inFlight: observedInFlight &+= 1
            default: observedHeld &+= 1
            }
        }
        let active = Set(slots.compactMap { slot in
            slot.layer == layer && slot.expert >= 0 ? slot.expert : nil
        })
        var seen: Set<Int> = []
        let wanted = experts.filter {
            !isResident($0) && !active.contains($0) && seen.insert($0).inserted
        }
        let free = slots.indices.filter { slots[$0].expert < 0 }
        let count = min(wanted.count, free.count)
        guard count > 0 else {
            lock.unlock()
            return
        }
        let selectedSlots = Array(free.prefix(count))
        let selectedExperts = Array(wanted.prefix(count))
        let staged = zip(selectedSlots, selectedExperts).map { slot, expert in
            (slot: slot, expert: expert, buffer: slots[slot].buffer)
        }
        for item in staged {
            slots[item.slot].layer = layer
            slots[item.slot].targetStep = targetStep >= 0 ? targetStep : layer
            slots[item.slot].expert = item.expert
            slots[item.slot].operation = nil
        }
        lock.unlock()

        do {
            let operation = try model.beginRoutedExpertPrefetch(
                layer: layer, experts: selectedExperts, into: staged.map(\.buffer))
            lock.lock()
            for item in staged { slots[item.slot].operation = operation }
            issuedReads &+= staged.count
            lock.unlock()
        } catch {
            lock.lock()
            for item in staged {
                slots[item.slot].layer = -1
                slots[item.slot].targetStep = -1
                slots[item.slot].expert = -1
                slots[item.slot].operation = nil
            }
            lock.unlock()
            throw error
        }
    }

    /// Completed raw bytes for one exact route. In-flight reads are not
    /// awaited: a demand miss remains authoritative and may start immediately.
    /// Marks a token boundary: every finished read in the ring belongs to
    /// the token that just ended, so its slot is free. Without this, a
    /// wrong prediction for one of the last layers kept its slot until the
    /// next token's layer index caught up -- which for layer 47 is never --
    /// and the ring ran with ~0.2 free slots (measured: 1.78 of 2 held).
    func beginToken() {
        lock.lock()
        reclaimTerminalSlotsUnlocked(through: Int.max)
        lock.unlock()
    }

    /// One line for the stats footer.
    var summary: String {
        lock.withLock {
            let b = Double(max(1, begins))
            let n = Double(max(1, reclaimedOps))
            return String(format: "prefetch_ring begins=%d free=%.2f submitted=%.2f inflight=%.2f held=%.2f "
                          + "spec_ops=%d spec_queue_ms=%.2f spec_load_ms=%.2f",
                          begins, Double(observedFree) / b, Double(observedSubmitted) / b,
                          Double(observedInFlight) / b, Double(observedHeld) / b,
                          reclaimedOps, Double(reclaimedQueueNanos) / n / 1e6, Double(reclaimedLoadNanos) / n / 1e6)
        }
    }

    public private(set) var matchedCompleted = 0
    public private(set) var matchedInFlight = 0
    public private(set) var matchedInFlightSkipped = 0
    public private(set) var matchedWrong = 0

    private func collectReadyAndPending(
        layer: Int,
        experts: [Int],
        awaitMinRank: Int
    ) -> (
        ready: [Int: MTLBuffer],
        pending: [(expert: Int, buffer: MTLBuffer, op: ExpertLoadOperation)]
    ) {
        lock.withLock {
            var ready: [Int: MTLBuffer] = [:]
            var pending: [(expert: Int, buffer: MTLBuffer, op: ExpertLoadOperation)] = []
            var rankOf: [Int: Int] = [:]
            for (rank, exp) in experts.enumerated() {
                if rankOf[exp] == nil { rankOf[exp] = rank }
            }

            for slot in slots where slot.layer == layer && slot.expert >= 0 {
                if let rank = rankOf[slot.expert] {
                    if slot.operation?.state == .completed {
                        matchedCompleted += 1
                        ready[slot.expert] = slot.buffer
                    } else if let op = slot.operation {
                        if rank < awaitMinRank {
                            matchedInFlight += 1
                            pending.append((expert: slot.expert, buffer: slot.buffer, op: op))
                        } else {
                            matchedInFlightSkipped += 1
                        }
                    }
                } else {
                    matchedWrong += 1
                }
            }
            return (ready, pending)
        }
    }

    /// Snapshot of prefetch slots targeting `layer`:
    /// - `completed`: every finished read for `layer` (including non-top-k
    ///   prefetches that HotRod may evaluate as paid-for stand-in candidates).
    /// - `urgentPending`: in-flight reads matching `rank < awaitMinRank`.
    /// - `deferredPending`: in-flight reads matching `rank >= awaitMinRank`,
    ///   awaited only if HotRod keeps the expert instead of substituting it.
    /// - `wrongCount`: slots targeting `layer` whose expert is not in `experts`.
    struct LayerPrefetchInspection {
        let completed: [Int: MTLBuffer]
        let urgentPending: [(expert: Int, buffer: MTLBuffer, op: ExpertLoadOperation)]
        let deferredPending: [(expert: Int, buffer: MTLBuffer, op: ExpertLoadOperation)]
        let wrongCount: Int
    }

    func inspectLayer(
        layer: Int,
        experts: [Int],
        awaitMinRank: Int
    ) -> LayerPrefetchInspection {
        lock.withLock {
            var completed: [Int: MTLBuffer] = [:]
            var urgentPending: [(expert: Int, buffer: MTLBuffer, op: ExpertLoadOperation)] = []
            var deferredPending: [(expert: Int, buffer: MTLBuffer, op: ExpertLoadOperation)] = []
            var wrongCount = 0
            var rankOf: [Int: Int] = [:]
            for (rank, exp) in experts.enumerated() where rankOf[exp] == nil {
                rankOf[exp] = rank
            }
            for slot in slots where slot.layer == layer && slot.expert >= 0 {
                if let rank = rankOf[slot.expert] {
                    if slot.operation?.state == .completed {
                        matchedCompleted += 1
                        completed[slot.expert] = slot.buffer
                    } else if let op = slot.operation {
                        if rank < awaitMinRank {
                            matchedInFlight += 1
                            urgentPending.append((expert: slot.expert, buffer: slot.buffer, op: op))
                        } else {
                            deferredPending.append((expert: slot.expert, buffer: slot.buffer, op: op))
                        }
                    }
                } else {
                    matchedWrong += 1
                    wrongCount += 1
                    // Already paid for and landed: expose to HotRod as an
                    // optional zero-I/O stand-in candidate.
                    if slot.operation?.state == .completed {
                        completed[slot.expert] = slot.buffer
                    }
                }
            }
            return LayerPrefetchInspection(
                completed: completed,
                urgentPending: urgentPending,
                deferredPending: deferredPending,
                wrongCount: wrongCount)
        }
    }

    /// Resolves deferred in-flight prefetches after HotRod has chosen stand-ins:
    /// experts HotRod kept are awaited directly (eliminating duplicate SSD
    /// reads), while substituted ones are skipped without waiting.
    func resolveDeferred(
        _ deferred: [(expert: Int, buffer: MTLBuffer, op: ExpertLoadOperation)],
        keptExperts: [Int]
    ) async -> [Int: MTLBuffer] {
        var resolved: [Int: MTLBuffer] = [:]
        var awaited = 0
        var skipped = 0
        for item in deferred {
            if keptExperts.contains(item.expert) {
                awaited += 1
                do {
                    try await item.op.completion()
                    resolved[item.expert] = item.buffer
                } catch {
                    // Fall back to demand fetch if the speculative read failed.
                }
            } else {
                skipped += 1
            }
        }
        if awaited > 0 || skipped > 0 {
            lock.withLock {
                matchedInFlight += awaited
                matchedInFlightSkipped += skipped
            }
        }
        return resolved
    }

    /// Marks `count` deferred in-flight prefetches as skipped without waiting
    /// (used when a GPU fast-path already resolved the layer without host I/O).
    func skipDeferred(_ count: Int) {
        guard count > 0 else { return }
        lock.withLock {
            matchedInFlightSkipped += count
        }
    }

    func readyBuffers(
        layer: Int,
        experts: [Int],
        awaitMinRank: Int = Int.max
    ) async throws -> [Int: MTLBuffer] {
        let (ready, pending) = collectReadyAndPending(
            layer: layer, experts: experts, awaitMinRank: awaitMinRank)
        var result = ready
        for item in pending {
            do {
                try await item.op.completion()
                result[item.expert] = item.buffer
            } catch {
                // If the speculative prefetch threw, fall back to demand fetch.
            }
        }
        return result
    }

    func consume(layer: Int, experts: Set<Int>) {
        lock.lock()
        defer { lock.unlock() }
        for index in slots.indices where slots[index].layer == layer
            && experts.contains(slots[index].expert) {
            if let op = slots[index].operation {
                reclaimedOps &+= 1
                reclaimedQueueNanos &+= op.submissionToStartNanos
                reclaimedLoadNanos &+= op.loadNanos
            }
            slots[index].layer = -1
            slots[index].targetStep = -1
            slots[index].expert = -1
            slots[index].operation = nil
        }
    }

    private func reclaimTerminalSlotsUnlocked(through passedStep: Int) {
        let reclaimAll = passedStep == Int.max
        for index in slots.indices where (reclaimAll || slots[index].targetStep <= passedStep) {
            switch slots[index].operation?.state {
            case .completed, .failed, .none:
                if let op = slots[index].operation {
                    reclaimedOps &+= 1
                    reclaimedQueueNanos &+= op.submissionToStartNanos
                    reclaimedLoadNanos &+= op.loadNanos
                }
                slots[index].layer = -1
                slots[index].targetStep = -1
                slots[index].expert = -1
                slots[index].operation = nil
            case .submitted, .inFlight:
                break
            }
        }
    }
}
