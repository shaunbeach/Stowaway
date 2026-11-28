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
    var expertCacheBytes = 0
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
