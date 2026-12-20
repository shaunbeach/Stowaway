import Foundation

/// Elastic expert slots: the expert cache pays for K/V past the `--ram`
/// plan's covered context.
///
/// A `--ram` target plans K/V for a covered context (32,768 tokens unless
/// `--context` says otherwise) and gives the expert cache the rest. Past that
/// context the K/V cache and the sparse indexer's key caches keep growing
/// (16,384 tokens a step), and the process goes over its target by what they
/// add. With elastic slots on, every time they grow or shrink the runner
/// works out how far they hold more than they would at the covered context
/// and retires that much expert cache, one slot in every routed layer at a
/// time, rounded up; a trimmed or new conversation that shrinks them takes
/// the slots back. Short conversations keep the whole cache.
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

    /// Slots to retire for stores holding `held` bytes when they would hold
    /// `covered` at the covered context: the excess over a slot's size,
    /// rounded up, never negative.
    static func slotsToRetire(held: Int, covered: Int, slotBytes: Int) -> Int {
        guard slotBytes > 0 else { return 0 }
        let excess = max(0, held - covered)
        return (excess + slotBytes - 1) / slotBytes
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

    /// Matches the expert cache to the K/V the stores hold now. Called right
    /// after every `reserve` (by `noteStoresReserved`), before anything for
    /// the new positions is encoded: no plan is outstanding then, and the
    /// slots a finished step still pins are skipped (and asked for again next
    /// step). Cheap when nothing moved: two counters compared.
    func adjustElasticExpertSlots() {
        guard var state = elasticSlots, let kv else { return }
        let signature = (kv: kv.resizeCount, indexer: qsaIndexer?.reservedTokens ?? 0)
        guard state.pending || signature != state.signature else { return }
        state.signature = signature
        let held = kv.allocatedBytes + (qsaIndexer?.allocatedBytes ?? 0)
        let covered = kv.allocatedBytes(holding: state.coveredTokens)
            + (qsaIndexer?.allocatedBytes(holding: state.coveredTokens) ?? 0)
        let wanted = ElasticExpertSlots.slotsToRetire(held: held, covered: covered,
                                                      slotBytes: state.slotBytes)
        state.pending = !model.setRetiredExpertSlots(wanted, minimumActive: state.minimumSlots)
        if wanted != state.retired {
            let gib = { (bytes: Int) in Double(bytes) / 1_073_741_824 }
            let slots = model.expertSlotCounts.max() ?? 0
            print(String(format: "Stowaway elastic_slots slots=%d of %d kv=%.2fG "
                         + "covered=%.2fG@%d slot=%.0fM%@",
                         max(state.minimumSlots, slots - wanted), slots, gib(held), gib(covered),
                         state.coveredTokens, Double(state.slotBytes) / 1_048_576,
                         state.pending ? " (some slots busy, retrying)" : ""))
            // Standard output is block-buffered into a log file; flush so a
            // monitor sees the line when the slots change, not at exit.
            fflush(stdout)
        }
        state.retired = wanted
        elasticSlots = state
    }
}
