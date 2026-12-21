import Foundation
import Metal

/// DFlash verification (docs/studies/qwen4-dflash.md, phase 4): the bookkeeping of a
/// speculative block, run with the decode step itself so its numerics are
/// decode's by construction.
///
/// A block feeds the anchor (the token the loop just emitted) and `k` drafts
/// as rows `0...k` at positions `p...p+k`. Row `j`'s output is the target's
/// token for position `p+j+1`; draft `j` (the row `j+1` token) is kept while
/// it equals that token. With `n` drafts kept, the block emits them and the
/// target's token after the last kept row, and the state must end as if rows
/// `0...n` alone had run.
///
/// Every row is run, the rejected ones too: this is the work and the state
/// damage phase 5's one-pass verify will do, so the rollback is exercised
/// here first. What a row past the last kept one leaves behind, and how it
/// is undone:
/// - GDN state and convolution tails (carried): copied aside after row `n`
///   (`encodeSpeculativeCapture`) and copied back.
/// - The n-gram block's convolution window and its hashed token context
///   (carried): saved after row `n` and put back.
/// - K/V rows past `p+n` (append-only): the cursor is rewound; the rows are
///   unreachable and the next step overwrites them.
/// - The sparse indexer's raw keys and pooled blocks: raw keys past `p+n` are
///   unreachable like K/V rows. A pooled block a rejected row repooled is the
///   block position `p+n+1` falls in, or a later one: the next decode step
///   appends its key and repools that block from raw keys before it scores,
///   and a later block is repooled from its first member when a kept row
///   first reaches it. Scoring reads blocks up to the current position only.
/// - The drafter's context: rows' taps are committed only for kept rows.
/// - Transient cursors (`resetTransientState`), as the MTP rollback does.
extension RealForwardRunner {
    /// The speculative rule for one-hot drafts: row `j`'s target token (its
    /// sample, or its argmax at temperature 0) keeps draft `j` while they are
    /// equal; the block emits the kept drafts and then the first row's target
    /// that is not a kept draft (a correction, or after every draft the bonus
    /// token). Each emitted token is therefore the target's own sample at its
    /// position given the tokens before it, so the output's distribution is
    /// the target's, and with a seeded sampler its bytes (`DFlashAcceptTests`).
    /// `targets` has one entry a row: `drafts.count + 1`.
    static func dflashEmitted(drafts: [Int32], targets: [Int32]) -> (tokens: [Int32], kept: Int) {
        precondition(targets.count == drafts.count + 1)
        var kept = 0
        while kept < drafts.count, targets[kept] == drafts[kept] { kept += 1 }
        return (Array(drafts.prefix(kept)) + [targets[kept]], kept)
    }

    /// `TINYTITAN_DFLASH_PASS=0` verifies a block row by row through the
    /// decode step (phase 4) instead of the multi-row pass (phase 5).
    static let dflashPassEnabled = ProcessInfo.processInfo.environment["TINYTITAN_DFLASH_PASS"] != "0"
    /// `TINYTITAN_DFLASH_PASS_ROW_ROUTED=0` waits for all of a layer's reads
    /// and runs its rows' routed MLPs in one buffer, instead of each row's
    /// as soon as its experts are in.
    static let dflashPassRowRouted = ProcessInfo.processInfo.environment["TINYTITAN_DFLASH_PASS_ROW_ROUTED"] != "0"
    /// `TINYTITAN_DFLASH_PASS_IOWAKE=0` drops the buffer that keeps the GPU
    /// awake while the pass waits on expert reads.
    static let dflashPassIOWake = ProcessInfo.processInfo.environment["TINYTITAN_DFLASH_PASS_IOWAKE"] != "0"
    /// Whether the pass stages its linear layers with N-row projections
    /// (`encodeGDNLayerRows`): `TINYTITAN_DFLASH_PASS_GEMV=1` or `=0` when
    /// set, otherwise on exactly under HotRod. Identical output either way;
    /// the speed flips with HotRod (docs/studies/qwen4-dflash.md). Without it the
    /// expert reads hid under the slower row-by-row attention and staging
    /// exposed them (code prompt, 256 tokens: 21.2-21.6 s against 19.65 s);
    /// under HotRod 0.05 the reads are short and staging wins on every
    /// prompt (code 14.0-14.3 s against 16.3 s row by row).
    static func dflashPassStagedGDNDefault(environment value: String?, hotrod: Bool) -> Bool {
        switch value {
        case "1": return true
        case "0": return false
        default: return hotrod
        }
    }
    /// `TINYTITAN_DFLASH_PASS_HEAD=0` keeps the pass's head row by row.
    /// Off as well under `TINYTITAN_INT8_GEMV=affine`, where decode's head is
    /// not the kernel the N-row one reproduces.
    static let dflashPassRowHead = ProcessInfo.processInfo.environment["TINYTITAN_DFLASH_PASS_HEAD"] != "0"
        && ProcessInfo.processInfo.environment["TINYTITAN_INT8_GEMV"] != "affine"

    /// Whether this runner verifies DFlash blocks (`TINYTITAN_DFLASH`).
    public var dflashVerifying: Bool { dflashShadow?.verifying == true }

    /// The generation loop's adaptive switch, as a line for the `[dflash]`
    /// summary.
    var dflashAdaptiveSummary: String? {
        get { dflashShadow?.adaptiveSummary }
        set { dflashShadow?.adaptiveSummary = newValue }
    }

    /// One DFlash block anchored at `anchor`, `position`, for slot 0: drafts
    /// at most `maxDrafts` (and never a token of `stopTokens`), verifies them
    /// and returns the kept drafts followed by the target's own next token,
    /// and the drafts it ran. All but the last returned token are in the K/V
    /// afterwards; the last is not, as after a plain decode step.
    /// `target(j, fed)` reads the target's token from row `j`'s output (the
    /// fused greedy head's argmax, or a sample of the logits); `fed` are the
    /// drafts fed before that row, which a penalized sample counts as
    /// history. With nothing to draft (the drafter cannot here, or is
    /// unsure of the first draft) it is one plain decode step, never a pass:
    /// a pass of one row costs more than the step and emits the same token.
    /// `draftNanos` is the draft pass's wall time.
    public func produceDFlashBlock(anchor: Int32, position: Int, maxDrafts: Int,
                                   stopTokens: Set<Int32>, into logits: MTLBuffer,
                                   target: (Int, ArraySlice<Int32>) throws -> Int32) async throws
        -> (tokens: [Int32], drafts: [Int32], draftNanos: UInt64) {
        try await forwardStepGate.acquire()
        do {
            try prefillChunkState.requireClean(operation: "produceDFlashBlock")
            guard pendingVision == nil else {
                throw VisionError.unsupportedPrefill("images need the chunked prefill")
            }
            guard let dflash = dflashShadow, dflash.verifying else {
                throw GeneratorError.invalidGenerationConfig("DFlash verification is not on")
            }
            let draftStart = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            let drafts = try dflash.draftBlock(anchor: anchor, position: position,
                                               limit: maxDrafts, stopTokens: stopTokens)
            let draftNanos = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - draftStart
            if drafts.isEmpty {
                // The decode step commits its own taps to the drafter.
                try await produceToken(token: anchor, position: position, slot: 0,
                                       into: logits, emitHead: true, outputMode: .greedyIfAvailable)
                let token = try target(0, [])
                dflash.recordPlainStep()
                await forwardStepGate.release()
                return ([token], [], draftNanos)
            }
            let rows = [anchor] + drafts
            let keep: (Int, Int32) -> Bool = { j, token in j < drafts.count && token == drafts[j] }
            let (targets, kept) = Self.dflashPassEnabled && dflashPassSupported
                ? try await verifyRowsPass(rows, position: position, into: logits, keep: keep) { j in
                    try target(j, drafts.prefix(j))
                }
                : try await verifyRows(rows, position: position, into: logits, keep: keep) { j in
                    try target(j, drafts.prefix(j))
                }
            try dflash.commitKept(range: position..<(position + kept + 1))
            dflash.recordBlock(drafted: drafts.count, kept: kept)
            await forwardStepGate.release()
            let emitted = Self.dflashEmitted(drafts: drafts, targets: targets)
            assert(emitted.kept == kept)
            return (emitted.tokens, drafts, draftNanos)
        } catch {
            dflashShadow?.deferCommit = false
            await forwardStepGate.release()
            throw error
        }
    }

    /// Runs `rows` at `position...` through the decode step, keeping rows
    /// `1...n` where `n` counts the leading rows `j` whose output `keep(j, token)`
    /// accepts, then rolls the state back to just after row `n`. Returns
    /// every row's target token and `n`. Called with the step gate held.
    ///
    /// The checkpoint is taken after the first row whose output is not kept
    /// (row `n`), unless that is the last row, which needs no rollback.
    func verifyRows(_ rows: [Int32], position: Int, into logits: MTLBuffer,
                    keep: (Int, Int32) -> Bool,
                    target: (Int) throws -> Int32) async throws -> (targets: [Int32], kept: Int) {
        precondition(!rows.isEmpty, "a block has at least its anchor row")
        dflashShadow?.deferCommit = true
        defer { dflashShadow?.deferCommit = false }
        var targets: [Int32] = []
        targets.reserveCapacity(rows.count)
        var kept: Int?
        var savedContext: [Int32] = []
        for (j, token) in rows.enumerated() {
            try await produceToken(token: token, position: position + j, slot: 0,
                                   into: logits, emitHead: true,
                                   outputMode: .greedyIfAvailable)
            let out = try target(j)
            targets.append(out)
            guard kept == nil, !keep(j, out) else { continue }
            kept = j
            if j < rows.count - 1 {
                savedContext = pleContext
                try saveSpeculativeState()
            }
        }
        let n = kept ?? rows.count - 1
        if n < rows.count - 1 {
            try restoreSpeculativeState(context: savedContext, keptPosition: position + n)
        }
        return (targets, n)
    }

    /// Copies aside what a rejected row would overwrite and cannot rewind:
    /// the GDN state and the n-gram window. Queued after the rows before it.
    private func saveSpeculativeState() throws {
        guard let cb = ctx.queue.makeCommandBuffer() else { throw ModelError.residentBufferWrapFailed }
        cb.label = "dflash.checkpoint"
        try gdnState?.encodeSpeculativeCapture(commandBuffer: cb)
        try pleBlock?.encodeSaveWindow(commandBuffer: cb)
        cb.commit()
    }

    /// Puts the state back to just after the row at `keptPosition`.
    private func restoreSpeculativeState(context: [Int32], keptPosition: Int) throws {
        guard let cb = ctx.queue.makeCommandBuffer() else { throw ModelError.residentBufferWrapFailed }
        cb.label = "dflash.rollback"
        try gdnState?.encodeSpeculativeRestore(commandBuffer: cb)
        try pleBlock?.encodeRestoreWindow(commandBuffer: cb)
        cb.commit()
        try waitForCompletion(cb)
        if pleBlock != nil { pleContext = context }
        try kv?.rewind(slot: 0, to: keptPosition + 1)
        resetTransientState()
    }
}
