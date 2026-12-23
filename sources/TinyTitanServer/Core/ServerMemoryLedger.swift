import Foundation
import Synchronization
import TinyTitan

/// What the loaded model's memory is made of, for `/metrics` and the RAM
/// log lines: the parts `--ram-budget` plans for, and what they hold now.
///
/// One process serves one model at a time, so a single ledger is enough; the
/// session writes it at load and after every request, `/metrics` reads it.
struct ServerMemoryLedger: Sendable, Equatable {
    /// `--ram-budget`, nil when the cache was sized from the profile instead.
    var targetBytes: Int?
    var residentWeightBytes = 0
    /// What the expert cache holds: every slot, less any elastic slots have
    /// given back.
    var expertCacheBytes = 0
    /// Slots per layer at load, and bytes one slot takes across every routed
    /// layer, so `expertCacheBytes` can follow elastic slots.
    var expertCacheSlots = 0
    var expertCacheSlotBytes = 0.0
    /// The fixed runtime allowance (Metal, pipelines, scratch, tokenizer).
    var runtimeReserveBytes = 0
    /// The vision encoder's weights, loaded at launch when a pack is found.
    var visionBytes = 0
    /// K/V planned for `coveredContextTokens` of conversation.
    var kvAllowanceBytes = 0
    var coveredContextTokens = 0
    /// The prompt cache's RAM tier, the most it holds.
    var promptCacheRAMLimitBytes = 0
    /// What the K/V cache and the prompt cache's RAM tier hold now.
    var kvBytes = 0
    var promptCacheRAMBytes = 0

    static let shared = Mutex(ServerMemoryLedger())

    /// Replaces the ledger (a model was loaded).
    static func publish(_ ledger: ServerMemoryLedger) {
        shared.withLock { $0 = ledger }
    }

    /// Resets the ledger (the resident model was unloaded), so `/metrics`
    /// stops reporting freed weights and cache against the idle footprint.
    static func clear() {
        shared.withLock { $0 = ServerMemoryLedger() }
    }

    /// Edits the ledger in place and returns the result.
    static func update(_ body: (inout ServerMemoryLedger) -> Void) -> ServerMemoryLedger {
        shared.withLock { ledger in
            body(&ledger)
            return ledger
        }
    }

    static var current: ServerMemoryLedger { shared.withLock { $0 } }

    /// The `memory` object of `/metrics`, beside the measured footprint.
    func metricsFields(footprintMiB: Double) -> [String: Any] {
        func mib(_ bytes: Int) -> Double { (Double(bytes) / 1_048_576 * 10).rounded() / 10 }
        var fields: [String: Any] = [
            "weights_mib": mib(residentWeightBytes),
            "expert_cache_mib": mib(expertCacheBytes),
            "kv_mib": mib(kvBytes),
            "prompt_cache_ram_mib": mib(promptCacheRAMBytes),
            "prompt_cache_ram_limit_mib": mib(promptCacheRAMLimitBytes),
            "vision_mib": mib(visionBytes),
        ]
        let accounted = residentWeightBytes + expertCacheBytes + kvBytes + promptCacheRAMBytes
            + visionBytes
        fields["other_mib"] = ((footprintMiB - Double(accounted) / 1_048_576) * 10).rounded() / 10
        if let targetBytes {
            fields["target_mib"] = mib(targetBytes)
            fields["kv_allowance_mib"] = mib(kvAllowanceBytes)
            fields["covered_context"] = coveredContextTokens
            fields["runtime_reserve_mib"] = mib(runtimeReserveBytes)
        }
        return fields
    }
}

/// How a `--ram-budget` target is split for one model, and what had to give
/// when the target is small.
///
/// The target holds the resident weights, the runtime, the prefill scratch,
/// the vision encoder, the smallest expert cache the model can run on, K/V for
/// the planned conversation and the prompt cache's RAM tier. When it cannot
/// hold all of them, the parts the user did not name shrink, in the order that
/// costs the least: the prompt cache's RAM tier first (snapshots still go to
/// disk), then the prefill chunk (long prompts read a little slower), then the
/// conversation length the K/V is planned for (longer chats still work, and
/// the server says when one passes the target). Only when even the smallest of
/// everything does not fit is the target refused, naming this model's floor.
struct RAMTargetPlan: Equatable {
    struct Inputs {
        var targetBytes: Int
        /// Resident weights plus the runtime reserve.
        var residentFloorBytes: Int
        var visionBytes: Int
        /// One slot in every routed layer.
        var cachePerSlotBytes: Double
        var minimumSlots: Int
        var coveredContextTokens: Int
        /// The user named the context with `--max-context`, so it does not shrink.
        var coveredContextIsExplicit: Bool
        var promptCacheRAMBytes: Int
        /// The prompt cache's RAM size came from the `--ram` default, not the user.
        var promptCacheRAMIsAdjustable: Bool
        var prefillChunkTokens: Int
        /// The user named the chunk with `--prefill-chunk`, so it does not shrink.
        var prefillChunkIsExplicit: Bool
        /// Prefill activation scratch for a chunk of the given size.
        var prefillScratchBytes: (Int) -> Int
        /// K/V bytes for a conversation of the given length, read in chunks of
        /// the given size.
        var kvBytes: (_ tokens: Int, _ chunk: Int) -> Int
    }

    /// The shortest conversation a target plans K/V for before it is refused.
    static let minimumCoveredContextTokens = 8_192
    /// The smallest prefill chunk a small target steps down to.
    static let minimumPrefillChunkTokens = 1_024
    /// The prompt cache's RAM tier steps down through these, then to zero.
    static let promptCacheRAMSteps = [256 << 20]

    var coveredContextTokens: Int
    var kvAllowanceBytes: Int
    var promptCacheRAMBytes: Int
    var prefillChunkTokens: Int
    var prefillScratchBytes: Int
    /// What the cache may use; never below the minimum cache.
    var cacheBytes: Int
    /// Lines for the log saying what shrank and why; empty when nothing did.
    var adjustments: [String]

    static func minimumCacheBytes(_ inputs: Inputs) -> Int {
        Int((Double(inputs.minimumSlots) * inputs.cachePerSlotBytes).rounded(.up))
    }

    static func smallestContext(_ inputs: Inputs) -> Int {
        inputs.coveredContextIsExplicit
            ? inputs.coveredContextTokens
            : min(inputs.coveredContextTokens, minimumCoveredContextTokens)
    }

    static func smallestChunk(_ inputs: Inputs) -> Int {
        inputs.prefillChunkIsExplicit
            ? inputs.prefillChunkTokens
            : min(inputs.prefillChunkTokens, minimumPrefillChunkTokens)
    }

    /// The smallest target this model can run under: everything at its
    /// minimum, which is what `plan` refuses below.
    static func floorBytes(_ inputs: Inputs) -> Int {
        let chunk = smallestChunk(inputs)
        let promptCache = inputs.promptCacheRAMIsAdjustable ? 0 : inputs.promptCacheRAMBytes
        return inputs.residentFloorBytes + inputs.visionBytes + minimumCacheBytes(inputs)
            + inputs.prefillScratchBytes(chunk)
            + inputs.kvBytes(smallestContext(inputs), chunk) + promptCache
    }

    /// The split, or nil when the target is below `floorBytes`.
    static func plan(_ inputs: Inputs) -> RAMTargetPlan? {
        guard inputs.targetBytes >= floorBytes(inputs) else { return nil }
        let minimumCache = minimumCacheBytes(inputs)
        var context = inputs.coveredContextTokens
        var chunk = inputs.prefillChunkTokens
        var promptCache = inputs.promptCacheRAMBytes
        var adjustments: [String] = []
        func room() -> Int {
            inputs.targetBytes - inputs.residentFloorBytes - inputs.visionBytes
                - inputs.prefillScratchBytes(chunk) - inputs.kvBytes(context, chunk) - promptCache
        }
        if inputs.promptCacheRAMIsAdjustable, room() < minimumCache, promptCache > 0 {
            let before = promptCache
            promptCache = 0
            for step in promptCacheRAMSteps where step < before {
                promptCache = step
                if room() >= minimumCache { break }
                promptCache = 0
            }
            adjustments.append(promptCache == 0
                ? "prompt-cache RAM tier off (snapshots go to disk only)"
                : "prompt-cache RAM tier \(before >> 20) MiB -> \(promptCache >> 20) MiB")
        }
        if !inputs.prefillChunkIsExplicit, room() < minimumCache {
            let before = chunk
            while room() < minimumCache, chunk > minimumPrefillChunkTokens {
                chunk = max(minimumPrefillChunkTokens, chunk / 2)
            }
            if chunk != before {
                adjustments.append("prefill chunk \(before) -> \(chunk) tokens "
                                   + "(long prompts read a little slower)")
            }
        }
        if !inputs.coveredContextIsExplicit, room() < minimumCache {
            let before = context
            while room() < minimumCache, context > minimumCoveredContextTokens {
                context = max(minimumCoveredContextTokens, context / 2)
            }
            if context != before {
                adjustments.append("K/V planned for \(context) tokens instead of \(before) "
                                   + "(longer chats go past the target)")
            }
        }
        return RAMTargetPlan(coveredContextTokens: context,
                             kvAllowanceBytes: inputs.kvBytes(context, chunk),
                             promptCacheRAMBytes: promptCache,
                             prefillChunkTokens: chunk,
                             prefillScratchBytes: inputs.prefillScratchBytes(chunk),
                             cacheBytes: max(minimumCache, room()),
                             adjustments: adjustments)
    }
}

/// The prompt cache's RAM tier a `--ram-budget` target settled on, for the
/// ready banner; nil when no target planned it (no target, or no model loaded
/// yet), and the banner then shows the configured size.
public func plannedPromptCacheMemoryMiB() -> Int? {
    let ledger = ServerMemoryLedger.current
    guard ledger.targetBytes != nil else { return nil }
    return ledger.promptCacheRAMLimitBytes >> 20
}
