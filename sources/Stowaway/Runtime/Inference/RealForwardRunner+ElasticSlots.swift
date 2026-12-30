import Foundation

/// Elastic expert slots: the expert cache pays for K/V past the `--ram`
/// plan's covered context.
///
/// A `--ram` target plans K/V for a covered context (32,768 tokens unless
/// `--context` says otherwise) and gives the expert cache the rest. Past that
/// context the K/V cache and the sparse indexer's key caches keep growing
/// (16,384 tokens a step), and the process goes over its target by what they
/// add. With elastic slots on, before a growing `reserve` or snapshot restore
/// allocates larger buffers, the runner retires what the growth will cost,
/// one slot in every routed layer at a time, rounded up; a trimmed or new
/// conversation that shrinks them takes the slots back once the old buffers
/// have been retired. Short conversations keep the whole cache.
///
/// Both sides of the comparison come from the same stores and the same
/// capacity ladder (`allocatedBytes(holding:)`), not from the planner's
/// estimate, so the slots given back match what the stores actually added.
/// Retiring evicts the least valuable experts and changes no arithmetic:
/// with HotRod off output is the same at any slot count; under HotRod fewer
/// slots means more stand-ins, as a smaller cache always does.
struct ElasticExpertSlots {
    /// The context the plan covered with K/V.
    let coveredTokens: Int
    /// The fewest slots a layer keeps.
    let minimumSlots: Int
    /// Bytes one slot takes across every routed layer.
    let slotBytes: Int
    /// The stores' resize counters when last checked: nothing to do until
    /// one moves.
    var signature: (kv: Int, indexer: Int) = (-1, -1)
    /// Slots each layer was last asked to retire.
    var retired = 0
    /// A layer could not retire all it was asked (its free slots were busy):
    /// ask again at the next step.
    var pending = false
    /// Pre-reserve retirement ran and must be reconciled against the actual
    /// post-reserve stores (even if the signature matches, e.g. a failed cold
    /// `restoreInferenceState` followed by `reset()`).
    var needsReconcile = false

    /// Slots to retire for stores holding `held` bytes when they would hold
    /// `covered` at the covered context: the excess over a slot's size,
    /// rounded up, never negative.
    static func slotsToRetire(held: Int, covered: Int, slotBytes: Int) -> Int {
        guard slotBytes > 0 else { return 0 }
        let excess = max(0, held - covered)
        return (excess + slotBytes - 1) / slotBytes
    }

    /// Predicted slots to retire before growing stores for `slot`. Only
    /// `slot == 0` grows `QSAIndexer`; non-zero slots keep its current bytes
    /// so they never over-retire and immediately bounce back.
    static func predictedSlotsToRetire(
        slot: Int,
        kvHeld: Int,
        kvCovered: Int,
        currentIndexerBytes: Int,
        predictedIndexerBytes: Int,
        indexerCovered: Int,
        slotBytes: Int
    ) -> Int {
        let indexerHeld = slot == 0 ? predictedIndexerBytes : currentIndexerBytes
        return slotsToRetire(held: kvHeld + indexerHeld,
                             covered: kvCovered + indexerCovered,
                             slotBytes: slotBytes)
    }

    /// Grow-only pre-reserve decision: returns the target retired count when
    /// more slots must be freed before allocation, or nil otherwise (never
    /// pre-restores on shrink). Leaves `signature` untouched so post-reserve
    /// reconciliation always runs.
    mutating func planPreRetire(predictedWanted: Int) -> Int? {
        guard predictedWanted > retired else { return nil }
        needsReconcile = true
        return predictedWanted
    }

    /// Records the outcome of a pre-reserve retirement while keeping
    /// `needsReconcile` armed until the post-reserve check confirms actual bytes.
    mutating func recordPreRetire(wanted: Int, complete: Bool) {
        retired = wanted
        pending = !complete
        needsReconcile = true
    }

    /// Decides whether the post-reserve check needs to call into the model
    /// and/or log a change. Clears `needsReconcile` and records `signature`.
    mutating func reconcile(
        signature: (kv: Int, indexer: Int),
        actualWanted: Int
    ) -> (shouldApply: Bool, changed: Bool) {
        guard pending || needsReconcile || signature != self.signature else {
            return (false, false)
        }
        needsReconcile = false
        self.signature = signature
        let changed = actualWanted != retired
        return (changed || pending, changed)
    }
}

extension RealForwardRunner {
    /// Turns elastic expert slots on for this runner (the server does, under
    /// `TINYTITAN_ELASTIC_SLOTS=1` with a `--ram` target). Without elastic
    /// slot memory (the switch off) this does nothing.
    public func enableElasticExpertSlots(coveredTokens: Int, minimumSlots: Int) {
        guard PreadExpertStreamer.elasticSlotsEnabled else { return }
        elasticSlots = ElasticExpertSlots(coveredTokens: coveredTokens,
                                          minimumSlots: minimumSlots,
                                          slotBytes: model.expertSlotBytesAcrossLayers)
        adjustElasticExpertSlots()
    }

    /// Slots each routed layer has given back; 0 without elastic slots.
    public var retiredExpertSlots: Int { elasticSlots?.retired ?? 0 }

    /// Grows the K/V cache (and slot 0's QSA indexer) for `tokens`, retiring
    /// elastic expert slots *before* allocating larger buffers and reconciling
    /// once resizing completes.
    func reserveStores(tokens: Int, slot: Int) throws {
        prepareElasticExpertSlots(forTokens: tokens, slot: slot)
        try kv?.reserve(tokens: tokens, slot: slot)
        if slot == 0 { try qsaIndexer?.reserve(tokens: tokens) }
        noteStoresReserved()
    }

    /// Pre-retires expert slots before `reserve` or `restoreSnapshot` allocates
    /// larger K/V or indexer buffers. Zero work on non-growing steps.
    func prepareElasticExpertSlots(forTokens tokens: Int, slot: Int = 0) {
        guard var state = elasticSlots, let kv else { return }
        let indexerWillGrow = slot == 0 && (qsaIndexer?.willGrow(forTokens: tokens) ?? false)
        guard kv.willGrow(forTokens: tokens) || indexerWillGrow else { return }
        let kvHeld = kv.allocatedBytes(holding: tokens)
        let kvCovered = kv.allocatedBytes(holding: state.coveredTokens)
        let indexerAllocated = qsaIndexer?.allocatedBytes ?? 0
        let predictedIndexerBytes: Int
        let indexerCovered: Int
        if let indexer = qsaIndexer {
            if indexerAllocated > 0 {
                predictedIndexerBytes = indexer.allocatedBytes(holding: tokens)
                indexerCovered = indexer.allocatedBytes(holding: state.coveredTokens)
            } else if slot == 0 {
                predictedIndexerBytes = QSAIndexer.plannedBytes(
                    config: cfg, tokens: tokens, maxContext: maxContext)
                indexerCovered = QSAIndexer.plannedBytes(
                    config: cfg, tokens: state.coveredTokens, maxContext: maxContext)
            } else {
                predictedIndexerBytes = 0
                indexerCovered = 0
            }
        } else {
            predictedIndexerBytes = 0
            indexerCovered = 0
        }
        let predictedWanted = ElasticExpertSlots.predictedSlotsToRetire(
            slot: slot,
            kvHeld: kvHeld,
            kvCovered: kvCovered,
            currentIndexerBytes: indexerAllocated,
            predictedIndexerBytes: predictedIndexerBytes,
            indexerCovered: indexerCovered,
            slotBytes: state.slotBytes)
        guard let wanted = state.planPreRetire(predictedWanted: predictedWanted) else { return }
        let complete = model.setRetiredExpertSlots(wanted, minimumActive: state.minimumSlots)
        let held = kvHeld + (slot == 0 ? predictedIndexerBytes : indexerAllocated)
        let covered = kvCovered + indexerCovered
        logElasticSlots(wanted: wanted, held: held, covered: covered,
                        coveredTokens: state.coveredTokens, slotBytes: state.slotBytes,
                        pending: !complete)
        state.recordPreRetire(wanted: wanted, complete: complete)
        elasticSlots = state
    }

    /// Matches the expert cache to the K/V the stores hold now. Called right
    /// after every `reserve` (by `noteStoresReserved`), before anything for
    /// the new positions is encoded: no plan is outstanding then, and the
    /// slots a finished step still pins are skipped (and asked for again next
    /// step). Cheap when nothing moved: two counters compared.
    func adjustElasticExpertSlots() {
        guard var state = elasticSlots, let kv else { return }
        let signature = (kv: kv.resizeCount, indexer: qsaIndexer?.reservedTokens ?? 0)
        guard state.pending || state.needsReconcile || signature != state.signature else { return }
        let held = kv.allocatedBytes + (qsaIndexer?.allocatedBytes ?? 0)
        let covered = kv.allocatedBytes(holding: state.coveredTokens)
            + (qsaIndexer?.allocatedBytes(holding: state.coveredTokens) ?? 0)
        let wanted = ElasticExpertSlots.slotsToRetire(held: held, covered: covered,
                                                      slotBytes: state.slotBytes)
        let decision = state.reconcile(signature: signature, actualWanted: wanted)
        if decision.shouldApply {
            state.pending = !model.setRetiredExpertSlots(wanted, minimumActive: state.minimumSlots)
            if decision.changed {
                logElasticSlots(wanted: wanted, held: held, covered: covered,
                                coveredTokens: state.coveredTokens, slotBytes: state.slotBytes,
                                pending: state.pending)
            }
            state.retired = wanted
        }
        elasticSlots = state
    }

    private func logElasticSlots(wanted: Int, held: Int, covered: Int,
                                 coveredTokens: Int, slotBytes: Int, pending: Bool) {
        let gib = { (bytes: Int) in Double(bytes) / 1_073_741_824 }
        let slots = model.expertSlotCounts.max() ?? 0
        let active = max(elasticSlots?.minimumSlots ?? 1, slots - wanted)
        print(String(format: "Stowaway elastic_slots slots=%d of %d kv=%.2fG "
                     + "covered=%.2fG@%d slot=%.0fM%@",
                     active, slots, gib(held), gib(covered),
                     coveredTokens, Double(slotBytes) / 1_048_576,
                     pending ? " (some slots busy, retrying)" : ""))
        // Standard output is block-buffered into a log file; flush so a
        // monitor sees the line when the slots change, not at exit.
        fflush(stdout)
    }
}
