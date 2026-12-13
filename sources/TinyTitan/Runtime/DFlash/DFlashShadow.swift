import Foundation
import Metal

/// DFlash shadow mode (docs/plan-dflash.md, phase 3): the drafter proposes
/// a block at every decode step and the target decodes exactly as it would
/// without it. Each draft is then scored against the tokens the target went
/// on to emit, which is what verification would have accepted: under greedy
/// decoding, and under sampling with the per-position seeds the sampler uses
/// (phase 6's sample-and-compare rule accepts a draft when the target's
/// sample at that position equals it). Output is untouched.
///
/// `TINYTITAN_DFLASH_SHADOW` names the drafter directory, or `1` for one
/// next to the target install whose manifest pairs with it.
/// `TINYTITAN_DFLASH_SHADOW_LOG` names a JSON-lines file that gets one line
/// per scored draft: the drafts, the emitted tokens, the selector's
/// confidence and the head's top candidate per slot, and the pass's GPU time.
///
/// Only slot 0 is shadowed, and a context the drafter did not see (a prompt
/// restored from the prompt cache past its window) is not drafted on.
///
/// `TINYTITAN_DFLASH` (phase 4) instead verifies: the generation loop asks
/// the runner for a block (`produceDFlashBlock`), whose drafts the target
/// checks row by row, keeping the agreeing prefix and rolling back the rest.
/// The drafter, its taps and its context commits are the same object; in
/// that mode the decode step leaves drafting and committing to the block.
/// `TINYTITAN_DFLASH_CUT` (default 0.7) cuts a block at the first draft after
/// the first whose selector confidence falls below it;
/// `TINYTITAN_DFLASH_CUT0` (default 0.5) drops the first draft too below it,
/// and the block is then a plain decode step; `TINYTITAN_DFLASH_KMAX`
/// (default 7, at most block - 1) caps it.
final class DFlashShadow {
    let drafter: DFlashDrafter
    let queue: MTLCommandQueue
    private let log: FileHandle?
    /// Verify mode: blocks are drafted and committed by the runner's block
    /// step, never by the decode step.
    let verifying: Bool
    let cut: Float
    /// The first draft's own cut: below it the block drafts nothing. Lower
    /// than `cut`, because a first draft decides whether the block is a pass
    /// at all. The drafter's logs (phase 1, HotRod off and 0.05) keep a first
    /// draft below 0.5 confidence 0-40% of the time on a document and about
    /// 80% above 0.6; a two-row pass costs 1.2-1.8 plain decode tokens.
    let cutFirst: Float
    let kMax: Int
    /// Set while a block runs its rows: their taps are committed only for
    /// the rows that are kept, after the block.
    var deferCommit = false
    /// Verify-mode counts: blocks, drafts run, drafts kept, draft-pass GPU.
    private(set) var blocks = 0
    private(set) var draftedRows = 0
    private(set) var keptRows = 0
    private(set) var blockDraftGPUMs: [Double] = []
    /// Blocks that drafted nothing and ran as plain decode steps.
    private(set) var plainSteps = 0
    /// The generation loop's adaptive switch, for the summary (its last
    /// generation's line).
    var adaptiveSummary: String?
    /// Blocks per drafted count (index k), and kept per block, for the summary.
    private(set) var keptHistogram: [Int] = []

    /// A draft whose block is still being emitted.
    private struct Open {
        let anchor: Int
        let draft: DFlashDraft
        var truth: [Int32] = []
        let gpuMs: Double
        let walkMs: Double
    }

    /// A draft pass committed this step, read at its end.
    struct InFlight {
        let anchor: Int
        let token: Int32
        let cb: MTLCommandBuffer
    }

    private var open: [Open] = []
    /// The last commit, timed at the next step (it has finished by then).
    private var lastCommit: MTLCommandBuffer?
    private(set) var accepted: [Int] = []
    private(set) var draftGPUMs: [Double] = []
    private(set) var walkMs: [Double] = []
    private(set) var commitGPUMs: [Double] = []

    private init(drafter: DFlashDrafter, queue: MTLCommandQueue, log: FileHandle?,
                 verifying: Bool, cut: Float, cutFirst: Float, kMax: Int) {
        self.drafter = drafter
        self.queue = queue
        self.log = log
        self.verifying = verifying
        self.cut = cut
        self.cutFirst = cutFirst
        self.kMax = kMax
        self.keptHistogram = Array(repeating: 0, count: drafter.blockSize)
    }

    /// Whether the environment asks for verify mode. Read before the runner
    /// allocates its GDN state: verify mode needs the speculative copy.
    static var verifyRequested: Bool {
        let value = ProcessInfo.processInfo.environment["TINYTITAN_DFLASH"] ?? ""
        return !value.isEmpty && value != "0"
    }

    /// The shadow the environment asks for, or nil. A drafter that cannot
    /// pair with this target is reported on stderr and left off: shadow mode
    /// never stops the target from serving.
    static func fromEnvironment(model: Model, context: MetalContext) -> DFlashShadow? {
        let env = ProcessInfo.processInfo.environment
        let verifying = verifyRequested
        let shadowRequest = env["TINYTITAN_DFLASH_SHADOW"] ?? ""
        let shadowing = !shadowRequest.isEmpty && shadowRequest != "0"
        guard verifying || shadowing else { return nil }
        let request = verifying ? env["TINYTITAN_DFLASH"] ?? "1" : shadowRequest
        let tag = verifying ? "[dflash]" : "[dflash-shadow]"
        if verifying, shadowing {
            FileHandle.standardError.write(Data("[dflash] TINYTITAN_DFLASH_SHADOW ignored: verify mode is on\n".utf8))
        }
        do {
            let directory = try locate(request: request, model: model)
            let weights = try DFlashDrafterWeights.load(directoryURL: directory, device: context.device)
            try weights.checkPairing(targetFamily: model.config.family.rawValue,
                                     hiddenSize: model.config.hiddenSize,
                                     vocabSize: model.config.vocabSize, numLayers: model.config.numLayers)
            let drafter = try DFlashDrafter(weights: weights, context: context,
                                            embedding: model.embedding(), embeddingBits: model.embeddingWeightBits,
                                            head: model.lmHead(), headBits: model.lmHeadWeightBits,
                                            vocab: model.config.vocabSize)
            var log: FileHandle?
            if let path = env["TINYTITAN_DFLASH_SHADOW_LOG"], !path.isEmpty {
                FileManager.default.createFile(atPath: path, contents: nil)
                log = FileHandle(forWritingAtPath: path)
            }
            let cut = Float(env["TINYTITAN_DFLASH_CUT"] ?? "") ?? 0.7
            let cutFirst = Float(env["TINYTITAN_DFLASH_CUT0"] ?? "") ?? 0.5
            let kMax = min(max(Int(env["TINYTITAN_DFLASH_KMAX"] ?? "") ?? 7, 1), drafter.blockSize - 1)
            let mode = verifying ? String(format: ", verify cut %.2f (first %.2f) k<=%d", cut, cutFirst, kMax) : ""
            FileHandle.standardError.write(Data(
                "\(tag) drafter \(weights.modelID) (\(directory.path)), block \(drafter.blockSize), taps \(drafter.targetLayers)\(mode)\n".utf8))
            return DFlashShadow(drafter: drafter, queue: context.queue, log: log,
                                verifying: verifying, cut: cut, cutFirst: cutFirst, kMax: kMax)
        } catch {
            FileHandle.standardError.write(Data("\(tag) off: \(error)\n".utf8))
            return nil
        }
    }

    /// The drafter directory: the request itself, or for `1` the one
    /// drafter install beside the target that names the target's family.
    private static func locate(request: String, model: Model) throws -> URL {
        if request != "1" { return URL(fileURLWithPath: (request as NSString).expandingTildeInPath) }
        let parent = model.directoryURL.deletingLastPathComponent()
        let siblings = (try? FileManager.default.contentsOfDirectory(
            at: parent, includingPropertiesForKeys: nil)) ?? []
        let drafters = siblings.filter { DFlashDrafterWeights.isDrafterDirectory($0) }.sorted { $0.path < $1.path }
        guard let first = drafters.first else {
            throw ModelError.missingFile(name: "a DFlash drafter install beside \(model.directoryURL.path)")
        }
        return first
    }

    // MARK: The decode step

    /// Start of the decode step that feeds `token` at `position`: score the
    /// open drafts against it, and when `draft`, commit a draft pass anchored
    /// here (it runs on the GPU ahead of the target's layers).
    func begin(token: Int32, position: Int, draft: Bool) throws -> InFlight? {
        if verifying { return nil }
        settle(token: token, position: position)
        guard draft, drafter.canDraft(at: position), let cb = queue.makeCommandBuffer() else { return nil }
        cb.label = "dflash.shadow.draft"
        try drafter.encodeDraft(cb, anchor: token, position: position)
        cb.commit()
        return InFlight(anchor: position, token: token, cb: cb)
    }

    /// End of the step: commit `position` (its taps are written by now, the
    /// target's layers having been encoded ahead of this) and read the draft.
    func end(_ inFlight: InFlight?, position: Int) throws {
        if deferCommit { return }
        if let last = lastCommit, last.status == .completed {
            commitGPUMs.append((last.gpuEndTime - last.gpuStartTime) * 1e3)
        }
        guard let cb = queue.makeCommandBuffer() else { throw ModelError.residentBufferWrapFailed }
        cb.label = "dflash.shadow.commit"
        try drafter.encodeCommit(cb, range: position..<(position + 1))
        cb.commit()
        lastCommit = cb
        guard let inFlight else { return }
        inFlight.cb.waitUntilCompleted()
        if let error = inFlight.cb.error { throw error }
        let started = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        let draft = try drafter.readDraft(anchor: inFlight.token)
        let walk = Double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - started) / 1e6
        let gpu = (inFlight.cb.gpuEndTime - inFlight.cb.gpuStartTime) * 1e3
        open.append(Open(anchor: inFlight.anchor, draft: draft, gpuMs: gpu, walkMs: walk))
    }

    /// After a chunked prefill of `range`: commit its last window.
    func afterPrefill(range: Range<Int>) throws {
        guard !range.isEmpty, let cb = queue.makeCommandBuffer() else { return }
        cb.label = "dflash.shadow.prefill-commit"
        if range.lowerBound > 0, drafter.committed.upperBound != range.lowerBound {
            // A prompt continued from cache: the drafter missed what came before.
            drafter.resetContext()
        }
        try drafter.encodeCommit(cb, range: range)
        cb.commit()
        cb.waitUntilCompleted()
        if let error = cb.error { throw error }
    }

    private func settle(token: Int32, position: Int) {
        let S = drafter.blockSize - 1
        var still: [Open] = []
        for var entry in open {
            let j = position - entry.anchor - 1
            if j < 0 || j >= S { continue }   // a rewound or new sequence, or already full
            entry.truth.append(token)
            if entry.truth.count == S { finish(entry) } else { still.append(entry) }
        }
        open = still
    }

    private func finish(_ entry: Open) {
        var n = 0
        while n < entry.truth.count, entry.draft.tokens[n] == entry.truth[n] { n += 1 }
        accepted.append(n)
        draftGPUMs.append(entry.gpuMs)
        walkMs.append(entry.walkMs)
        guard let log else { return }
        let line: [String: Any] = [
            "anchor": entry.anchor, "accepted": n,
            "drafts": entry.draft.tokens.map(Int.init), "truth": entry.truth.map(Int.init),
            "confidence": entry.draft.confidence.map(Double.init),
            "head_top1": entry.draft.headTop1.map(Int.init),
            "gpu_ms": entry.gpuMs, "walk_ms": entry.walkMs,
        ]
        if var data = try? JSONSerialization.data(withJSONObject: line, options: [.sortedKeys]) {
            data.append(0x0A)
            log.write(data)
        }
    }

    // MARK: Verify mode

    /// The block's drafts: `k` of them, cut by confidence (`draftCount`) and
    /// `limit`, and ending before the first stop token (a stop token is never
    /// fed; when the target agrees, it comes back as the block's own token).
    /// Empty when the drafter cannot draft here or is unsure of the first.
    func draftBlock(anchor: Int32, position: Int, limit: Int, stopTokens: Set<Int32>) throws -> [Int32] {
        guard limit > 0, drafter.canDraft(at: position), let cb = queue.makeCommandBuffer() else { return [] }
        cb.label = "dflash.draft"
        try drafter.encodeDraft(cb, anchor: anchor, position: position)
        cb.commit()
        cb.waitUntilCompleted()
        if let error = cb.error { throw error }
        blockDraftGPUMs.append((cb.gpuEndTime - cb.gpuStartTime) * 1e3)
        let draft = try drafter.readDraft(anchor: anchor)
        let k = Self.draftCount(confidence: draft.confidence, cap: min(kMax, limit, draft.tokens.count),
                                cutFirst: cutFirst, cut: cut)
        var drafts = Array(draft.tokens.prefix(k))
        if let stop = drafts.firstIndex(where: { stopTokens.contains($0) }) {
            drafts.removeSubrange(stop...)
        }
        return drafts
    }

    /// How many leading drafts a block feeds: none when the first falls
    /// below `cutFirst`, otherwise up to the first later one below `cut`, at
    /// most `cap`.
    static func draftCount(confidence: [Float], cap: Int, cutFirst: Float, cut: Float) -> Int {
        guard cap > 0, let first = confidence.first, first >= cutFirst else { return 0 }
        var k = 1
        while k < cap, k < confidence.count, confidence[k] >= cut { k += 1 }
        return k
    }

    /// Commits the kept rows' taps, `range`, to the drafter's context.
    func commitKept(range: Range<Int>) throws {
        guard let cb = queue.makeCommandBuffer() else { throw ModelError.residentBufferWrapFailed }
        cb.label = "dflash.commit"
        try drafter.encodeCommit(cb, range: range)
        cb.commit()
        lastCommit = cb
    }

    func recordPlainStep() { plainSteps += 1 }

    func recordBlock(drafted: Int, kept: Int) {
        blocks += 1
        draftedRows += drafted
        keptRows += kept
        keptHistogram[min(kept, keptHistogram.count - 1)] += 1
    }

    /// One line: scored drafts, tokens a pass for each verify length, and
    /// the draft pass's cost.
    func summary() -> String {
        if verifying {
            guard blocks > 0 else {
                return "[dflash] no block verified; \(plainSteps) blocks drafted nothing"
                    + (adaptiveSummary.map { "; " + $0 } ?? "")
            }
            func median(_ v: [Double]) -> Double { v.isEmpty ? 0 : v.sorted()[v.count / 2] }
            return String(format: "[dflash] %d blocks; %.2f tokens a block; %.2f drafts a block, %.1f%% kept; draft pass GPU median %.2f ms; kept per block ",
                          blocks, Double(blocks + keptRows) / Double(blocks),
                          Double(draftedRows) / Double(blocks),
                          draftedRows > 0 ? 100 * Double(keptRows) / Double(draftedRows) : 0,
                          median(blockDraftGPUMs)) + keptHistogram.map(String.init).joined(separator: "/")
                + "; \(plainSteps) blocks drafted nothing" + (adaptiveSummary.map { "; " + $0 } ?? "")
        }
        guard !accepted.isEmpty else { return "[dflash-shadow] no draft scored" }
        let S = drafter.blockSize - 1
        let perK = (1...S).map { k in
            String(format: "%.2f", Double(accepted.map { 1 + min($0, k) }.reduce(0, +)) / Double(accepted.count))
        }
        func median(_ v: [Double]) -> Double { v.isEmpty ? 0 : v.sorted()[v.count / 2] }
        return "[dflash-shadow] \(accepted.count) drafts; tokens a pass at k=1…\(S): \(perK.joined(separator: " "))"
            + String(format: "; first-draft acceptance %.3f", Double(accepted.filter { $0 >= 1 }.count) / Double(accepted.count))
            + String(format: "; draft pass GPU median %.2f ms, selector walk %.2f ms, commit %.2f ms",
                     median(draftGPUMs), median(walkMs), median(commitGPUMs))
    }
}
