import Foundation

/// Decides, step by step, whether the generation loop drafts a DFlash block
/// or takes a plain decode step (docs/studies/qwen4-dflash.md, "adaptive switch").
///
/// A block pays when it emits tokens faster than plain decode would: with
/// `rows` rows run and `emitted` tokens out, when tokens kept per row run
/// (`emitted / rows`) exceed what a row costs in plain decode tokens
/// (`blockTime / rows / plainTime`). Both sides are measured here, on line:
/// the row cost changes with context length, HotRod and the expert cache,
/// so no fixed threshold fits (measured 0.62-0.99 across prompts).
///
/// - It starts with `warmup` plain steps, to know what a plain token costs.
/// - It then drafts, and judges each run of `window` blocks as a whole.
/// - A run that lost pauses drafting for `pause` plain steps, doubled after
///   each run that loses again up to `maxPause`, then probes with a new run.
///   A run that won resets the pause.
/// - The plain time is an average of recent plain steps: those while
///   paused, and blocks that drafted nothing, less their draft pass.
///
/// Every step is timed by the caller from the start of one step to the
/// start of the next, so the loop's own work between them (sampling,
/// detokenizing, the callback) counts for both kinds alike. Both paths
/// produce exactly the target's tokens, so switching never changes output.
struct DFlashAdaptiveSwitch {
    /// `TINYTITAN_DFLASH_ADAPTIVE=0` drafts every step.
    static let enabledByEnvironment = ProcessInfo.processInfo.environment["TINYTITAN_DFLASH_ADAPTIVE"] != "0"

    let enabled: Bool
    let warmup: Int
    let window: Int
    let basePause: Int
    let maxPause: Int

    /// Average plain step, in nanoseconds; nil until the first sample.
    private(set) var plainNanos: Double?
    private var plainSamples = 0
    /// Plain steps still owed before drafting (warm-up, or a pause).
    private var plainOwed: Int
    private var pause: Int
    /// The current run of blocks.
    private var runBlocks = 0
    private var runRows = 0
    private var runEmitted = 0
    private var runNanos: UInt64 = 0

    /// Counts for the summary.
    private(set) var pauses = 0
    private(set) var plainSteps = 0
    private(set) var blockSteps = 0
    /// The last judged run: tokens kept per row run, and a row's cost in
    /// plain decode tokens.
    private(set) var lastKeptPerRow: Double?
    private(set) var lastRowCost: Double?

    init(enabled: Bool = DFlashAdaptiveSwitch.enabledByEnvironment,
         warmup: Int = 8, window: Int = 8, pause: Int = 16, maxPause: Int = 256) {
        self.enabled = enabled
        self.warmup = warmup
        self.window = window
        self.basePause = pause
        self.maxPause = maxPause
        self.pause = pause
        self.plainOwed = enabled ? warmup : 0
    }

    /// Whether the next step drafts a block.
    var shouldDraft: Bool { !enabled || plainOwed == 0 }

    /// A plain decode step took `nanos`.
    mutating func recordPlain(nanos: UInt64) {
        plainSteps += 1
        if plainOwed > 0 { plainOwed -= 1 }
        notePlainTime(Double(nanos))
    }

    /// A block ran `rows` rows (anchor and drafts) and emitted `emitted`
    /// tokens in `nanos`, of which `draftNanos` were its draft pass. A block
    /// that drafted nothing (`rows == 1`) was a plain step behind the draft
    /// pass, so it also says what a plain step costs.
    mutating func recordBlock(nanos: UInt64, rows: Int, emitted: Int, draftNanos: UInt64) {
        blockSteps += 1
        if rows == 1, nanos > draftNanos { notePlainTime(Double(nanos - draftNanos)) }
        guard enabled else { return }
        runBlocks += 1
        runRows += rows
        runEmitted += emitted
        runNanos &+= nanos
        guard runBlocks >= window, let plain = plainNanos, plain > 0 else { return }
        let keptPerRow = Double(runEmitted) / Double(runRows)
        let rowCost = Double(runNanos) / Double(runRows) / plain
        lastKeptPerRow = keptPerRow
        lastRowCost = rowCost
        runBlocks = 0; runRows = 0; runEmitted = 0; runNanos = 0
        if keptPerRow < rowCost {
            pauses += 1
            plainOwed = pause
            pause = min(pause * 2, maxPause)
        } else {
            pause = basePause
        }
    }

    /// Recent plain steps weigh most: an average over the first eight, then
    /// a moving average that keeps a quarter of each new sample.
    private mutating func notePlainTime(_ nanos: Double) {
        plainSamples += 1
        guard let old = plainNanos else { plainNanos = nanos; return }
        let weight = max(0.25, 1 / Double(min(plainSamples, 8)))
        plainNanos = old + weight * (nanos - old)
    }

    /// One line for the `[dflash]` summary.
    var summary: String {
        guard enabled else { return "adaptive off" }
        var line = "adaptive: \(pauses) pauses, \(plainSteps) plain steps, \(blockSteps) blocks"
        if let kept = lastKeptPerRow, let cost = lastRowCost {
            line += String(format: "; last run kept %.2f a row against a row cost of %.2f", kept, cost)
        }
        return line
    }
}
