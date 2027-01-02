import Foundation
import Metal

/// Streaming callbacks from `runRawCompletion`. `.prefill` reports monotonic
/// producer-defined prompt progress; scalar replay reports per token, while a
/// prefill-capable producer may report per internal chunk. `.token` fires per
/// decoded non-stop token; `.tail` carries the detokenizer flush remainder at a
/// stop boundary.
public enum RawDecodeProgress: Sendable {
    case prefill(done: Int, total: Int)
    case token(index: Int, id: Int32, delta: String)
    case tail(String)
}

public enum RawCompletionStart: Sendable, Equatable {
    case reset
    case resume(cachedPromptTokens: Int)
}

/// A point inside the prompt where the caller wants the state: prefill stops
/// after token `position - 1`, awaits `capture` (which may snapshot the
/// producer's state, now holding exactly the first `position` tokens), then
/// reads the rest. Honoured only by the chunked prefill of slot 0, and only
/// when the position lies strictly inside the tokens still to be read.
public struct RawCompletionCheckpoint: Sendable {
    public let position: Int
    public let capture: @Sendable () async -> Void

    public init(position: Int, capture: @escaping @Sendable () async -> Void) {
        self.position = position
        self.capture = capture
    }
}

public struct RawDecodeResult: Sendable {
    public let prefillTokens: Int
    public let cachedPromptTokens: Int
    public let computedPrefillTokens: Int
    public let prefillSeconds: Double
    public let newTokens: Int
    public let decodeSeconds: Double
    public let reason: StopReason
    public let kvPosition: Int
    public let kvBackedTokenIDs: [Int32]
    public let uncommittedBoundaryTokenIDs: [Int32]
    /// Tokens the model spent inside its thinking markers (forced budget
    /// tokens excluded), and whether a reasoning budget closed a thought.
    public var thinkingTokens = 0
    public var reasoningBudgetHit = false
}

/// Preallocated per-generation buffers (two 512 KiB vocab buffers plus a token
/// slot) and sampler. A warm session reuses them for every token, avoiding
/// per-token Metal buffer allocation.
///
/// unchecked-invariant: the buffers and sampler are exclusively owned by one
/// generation at a time — the single-in-flight guard upstream is the contract.
public struct RawCompletionScratch: @unchecked Sendable {
    let logits: MTLBuffer
    let probs: MTLBuffer
    let outToken: MTLBuffer
    let sampler: Sampler

    /// `vocab` sizes the logits buffers the head writes into; `samplingVocab`,
    /// when smaller, is the width the sampler may pick from -- the ids the
    /// detokenizer can decode (upstream AUD-0101).
    public init(context: MetalContext, vocab: Int, samplingVocab: Int? = nil,
                logitSoftcap: Float = 0.0) throws {
        guard let logits = context.device.makeBuffer(length: vocab * MemoryLayout<Float16>.size,
                                                     options: .storageModeShared),
              let probs = context.device.makeBuffer(length: vocab * MemoryLayout<Float16>.size,
                                                    options: .storageModeShared),
              let outToken = context.device.makeBuffer(length: MemoryLayout<UInt32>.size,
                                                       options: .storageModeShared)
        else {
            throw ModelError.residentBufferWrapFailed
        }
        self.logits = logits
        self.probs = probs
        self.outToken = outToken
        self.sampler = try Sampler(context: context,
                                   vocab: min(vocab, max(1, samplingVocab ?? vocab)),
                                   logitSoftcap: logitSoftcap)
    }
}

extension GenerationConfig {
    /// A pure-greedy config can use the fused head's GPU argmax
    /// (`RealForwardRunner.lastGreedyToken`) instead of sampling from the
    /// logits buffer. Anything else needs real logits.
    public var isPureGreedy: Bool {
        temperature == 0 && presencePenalty == 0 && repetitionPenalty == 1
    }

}

/// Raw-completion prefill + decode loop shared by the CLI and the server.
/// Consumes pre-encoded `promptIds` (BOS + verbatim encode upstream — no chat
/// template). Stop handling, detokenizer flush ordering, and history append
/// ordering are shared by both front ends.
///
/// When the producer runs the fused lm_head (`RealForwardRunner` default) the
/// logits buffer is never written; the loop then requires a pure-greedy config
/// and reads `lastGreedyToken`. Callers with sampling configs must construct
/// the runner with `forceLogitsHead: true`.
/// lint:allow-long the generation loop: continuation validation, the prefill
/// mode switch, then token-by-token decode with stop matching and progress
/// reporting. The loop body reads and writes the same half-dozen pieces of
/// decode state on every iteration, so splitting it would thread that state
/// back through parameters on every call.
public func runRawCompletion(producer: any LogitProducer,
                             tokenizer: GFTokenizer,
                             promptIds: [Int32],
                             config: GenerationConfig,
                             context: MetalContext,
                             scratch: RawCompletionScratch,
                             prefillConfig: PrefillRuntimeConfig = .defaultChunked,
                             start: RawCompletionStart = .reset,
                             slot: Int = 0,
                             checkpoint: RawCompletionCheckpoint? = nil,
                             shouldStop: () -> Bool = { false },
                             onProgress: (RawDecodeProgress) -> Void) async throws -> RawDecodeResult {
    if let mtp = producer as? StreamingMTPDecoder {
        // One draft decoder drafts for one sequence; a batched slot has no MTP
        // state of its own yet (see the plan's MTP note).
        guard slot == 0 else {
            throw GeneratorError.invalidGenerationConfig(
                "the MTP decode path is single-sequence; slot \(slot) is not supported")
        }
        // A grammar is a per-token contract with the sampler, and the MTP path
        // drafts several tokens ahead of it; its own sampling never consults a
        // mask. Serving a schema through MTP would emit unconstrained tokens,
        // so the request takes the ordinary path instead.
        guard config.constraint == nil else {
            throw GeneratorError.invalidGenerationConfig(
                "constrained decoding does not support the MTP decode path")
        }
        // A forced close has to replace the next token; the draft decoder
        // proposes several ahead of it, so a budget takes the ordinary path.
        guard config.reasoningBudget?.isActive != true else {
            throw GeneratorError.invalidGenerationConfig(
                "a reasoning budget does not support the MTP decode path")
        }
        return try await runStreamingMTPCompletion(
            decoder: mtp,
            tokenizer: tokenizer,
            promptIds: promptIds,
            config: config,
            scratch: scratch,
            prefillConfig: prefillConfig,
            start: start,
            shouldStop: shouldStop,
            onProgress: onProgress)
    }
    try config.validate()
    guard !promptIds.isEmpty else {
        throw GeneratorError.emptyPrompt
    }
    let fusedRunner = producer as? RealForwardRunner
    let fusedGreedy = fusedRunner?.usesFusedGreedyHead == true
    guard !fusedGreedy || config.isPureGreedy else {
        throw PrefillError.unsupportedPrefillSeed(
            "the fused-head producer cannot serve this sampling configuration; use a logits head")
    }
    // The fused head picks its token without ever writing the logits buffer a
    // mask would edit, so a constrained request must take the logits path.
    guard !fusedGreedy || config.constraint == nil else {
        throw GeneratorError.invalidGenerationConfig(
            "constrained decoding needs the logits head; the fused greedy head cannot be masked")
    }

    let cachedPromptTokens: Int
    switch start {
    case .reset:
        cachedPromptTokens = 0
    case .resume(let count):
        guard count > 0, count < promptIds.count else {
            throw GeneratorError.invalidContinuation(
                "cached prompt token count must be greater than zero and less than the effective prompt")
        }
        guard producer is any ContinuableLogitProducer else {
            throw GeneratorError.invalidContinuation(
                "producer does not support continuation")
        }
        cachedPromptTokens = count
    }
    let computedPrefillTokens = promptIds.count - cachedPromptTokens

    var detok = GFDetokenizer(tokenizer: tokenizer)
    var history = Array(promptIds.prefix(cachedPromptTokens))
    history.reserveCapacity(promptIds.count + config.maxNewTokens)

    if let context = producer as? any ContextWindowReporting {
        // A resume already occupies `cachedPromptTokens` KV rows, so only the
        // uncached prompt plus the response is new work — it must fit the
        // remaining capacity. Algebraically this is the final-KV-position
        // bound (`promptIds.count + maxNewTokens <= maxContext`); written in
        // remaining-capacity form so near-maxContext continuations are not
        // over-rejected (R9).
        let newRows = (promptIds.count - cachedPromptTokens) + config.maxNewTokens
        let remainingCapacity = context.maxContext - cachedPromptTokens
        if newRows > remainingCapacity {
            throw GeneratorError.contextOverflow(prompt: promptIds.count,
                                                 maxNew: config.maxNewTokens,
                                                 maxContext: context.maxContext)
        }
    }
    switch start {
    case .reset:
        await producer.resetSequence(slot: slot)
    case .resume:
        // Re-derive the conformance rather than force-cast on the guard 30
        // lines above: a trap here would take down the server process, and the
        // invariant is far enough away to be broken by an unrelated edit.
        guard let continuable = producer as? any ContinuableLogitProducer else {
            throw GeneratorError.invalidContinuation(
                "producer does not support continuation")
        }
        try continuable.prepareForContinuation(expectedPosition: cachedPromptTokens)
    }
    let prefillStart = Date()
    var position = cachedPromptTokens
    var prefillSeed: PrefillSeed?
    let prefillTokens = promptIds[cachedPromptTokens...]
    // Only slot 0 can use chunked prefill: that path writes slot 0's KV region
    // (slot-aware chunked prefill is not implemented yet). Another slot prefills
    // by running its prompt through the decode step, which is slot-aware. Slot 0
    // keeps the chunked fast path, so the single-sequence behaviour is unchanged.
    let prefillMode: PrefillRuntimeConfig.Mode = prefillConfig.mode
    switch prefillMode {
    case .chunked where producer is any ChunkedPrefillRunner:
        // lint:allow-force the `where` clause one line above is the guard; a
        // producer without the conformance falls through to plain `.chunked`.
        let chunked = producer as! any ChunkedPrefillRunner
        let mode: PrefillOutputMode = fusedGreedy ? .greedyIfAvailable : .logits
        if let checkpoint, slot == 0,
           checkpoint.position > position, checkpoint.position < promptIds.count {
            // Read up to the checkpoint, hand the state over, then go on. The
            // head's output (logits or a greedy token for its last row) is
            // never used: the rest of the prompt writes the one that counts.
            let headStart = position
            let head = try await chunked.prefillChunked(
                tokens: promptIds[position..<checkpoint.position],
                startPosition: position,
                slot: slot,
                outputMode: mode,
                config: prefillConfig,
                into: scratch.logits) { done in
                    onProgress(.prefill(done: headStart + done, total: promptIds.count))
                }
            guard head.newPosition == checkpoint.position else {
                throw PrefillError.prefillCursorMismatch(
                    "checkpoint prefill ended at \(head.newPosition), expected \(checkpoint.position)")
            }
            position = head.newPosition
            await checkpoint.capture()
        }
        let restStart = position
        let result = try await chunked.prefillChunked(tokens: promptIds[position...],
                                                      startPosition: position,
                                                      slot: slot,
                                                      outputMode: mode,
                                                      config: prefillConfig,
                                                      into: scratch.logits) { done in
            onProgress(.prefill(done: restStart + done, total: promptIds.count))
        }
        if mode == .logits, result.seed != .logitsWritten {
            throw PrefillError.unsupportedPrefillSeed(
                "RawCompletion chunked prefill requested logits but producer returned \(result.seed)")
        }
        if case .greedyToken = result.seed, !config.isPureGreedy {
            throw PrefillError.unsupportedPrefillSeed(
                "RawCompletion chunked prefill returned a greedy token for a sampling config")
        }
        position = result.newPosition
        prefillSeed = result.seed
        history.append(contentsOf: prefillTokens)
    case .chunked:
        throw PrefillError.chunkedUnsupported(
            PrefillError.chunkedRequiresChunkedRunnerReason)
    case .off:
        for t in prefillTokens {
            try Task.checkCancellation()
            try await producer.produce(token: t, position: position, slot: slot,
                                       into: scratch.logits)
            position += 1
            history.append(t)
            onProgress(.prefill(done: position, total: promptIds.count))
        }
    }

    let decodeStart = Date()
    let prefillSeconds = decodeStart.timeIntervalSince(prefillStart)
    if ProcessInfo.processInfo.environment["STOWAWAY_ANE_MEMORY_TRACE"] == "1" {
        // The other end of the TT-004 question: whatever the ANE's E5RT arena
        // was, is it still resident once decode begins? Compare this line
        // between an ANE-prefilled run and a GPU-prefilled one.
        StandardError.write(Data(String(format:
            "[ane-mem] decode-start footprint=%.1f MiB prompt=%d tok\n",
            ProcessMemory.physFootprintMiB(), promptIds.count).utf8))
    }
    // The scratch sampler persists across generations; its incremental
    // repetition-penalty history is per-generation (R25).
    scratch.sampler.resetPenaltyHistory()
    var stopMatcher = StreamingStopMatcher(stops: config.stopStrings)
    var generated = 0
    var reason: StopReason = .maxTokens
    var uncommittedBoundaryTokenIDs: [Int32] = []
    var toolCallMarkers = ToolCallMarkerCounter()
    // Counts thinking for the log, and under an active budget forces the
    // close; a JSON grammar owns every token, so it only counts there.
    var thinking = ReasoningBudgetTracker(
        budget: config.constraint == nil ? config.reasoningBudget : nil,
        tokenizer: tokenizer, promptIDs: promptIds)
    var loopMark = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
    // DFlash verification (docs/studies/qwen4-dflash.md, phases 4-6): a block
    // replaces the decode step and hands back several tokens, which the loop
    // then takes in order instead of sampling. Each row is sampled with the
    // ordinary sampler at its own position, with the drafts before it in its
    // history, and the block keeps drafts while the sample equals them: a
    // one-hot draft makes that the exact speculative rule, and the sampler's
    // per-position seed makes a seeded run byte-identical to DFlash off.
    // Slot 0 only, no grammar, and never under a reasoning budget: a forced
    // close has to replace the next token, and a block has already fed the
    // ones after it.
    let dflash = fusedRunner.flatMap {
        $0.dflashVerifying && slot == 0 && config.constraint == nil
            && config.reasoningBudget?.isActive != true ? $0 : nil
    }
    let stopTokens = tokenizer.stopTokenIDs.union(config.extraStopTokens)
    // A block's tokens not yet through the loop; the first `pendingFed` of
    // them are in the K/V already. `fedToken` is this iteration's token
    // when it is one of those.
    var pending: [Int32] = []
    var pendingFed = 0
    var fedToken: Int32?
    // Whether each step drafts a block or decodes plainly, from what each
    // has cost in this generation (DFlashAdaptiveSwitch). A step is timed
    // from its start to the next step's start; `openStep` is the one running.
    var adaptive = DFlashAdaptiveSwitch()
    var openStep: (start: UInt64, rows: Int, emitted: Int, draftNanos: UInt64)?
    defer { dflash?.dflashAdaptiveSummary = adaptive.summary }
    // The token fed to the latest `producer.produce` call, used by Tempo Phase
    // 3B selective exact rollback to replay that single position if `p_top1`
    // drops below `tempoRollbackP`.
    var lastProducedToken: Int32?

    while true {
        try Task.checkCancellation()

        var tokenID: Int32
        let tSample = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        if !pending.isEmpty {
            tokenID = pending.removeFirst()
            if pendingFed > 0 {
                pendingFed -= 1
                fedToken = tokenID
            }
        } else if let forced = thinking.forcedToken() {
            // The budget is spent: the message and the end-of-thinking tag
            // replace what the model would have sampled here.
            tokenID = forced
        } else if generated == 0, let seed = prefillSeed {
            switch seed {
            case .greedyToken(let token):
                tokenID = Int32(bitPattern: token)
            case .logitsWritten:
                bar(thinking.barredToken, in: scratch)
                tokenID = try sampleOnce(scratch: scratch, context: context,
                                     history: history, config: config, position: generated,
                                     timing: fusedRunner)
            }
        } else if fusedGreedy {
            tokenID = Int32(bitPattern: fusedRunner!.lastGreedyToken)
        } else {
            bar(thinking.barredToken, in: scratch)
            tokenID = try sampleOnce(scratch: scratch, context: context,
                                 history: history, config: config, position: generated,
                                 timing: fusedRunner)
            if let runner = fusedRunner, slot == 0,
               let replayToken = lastProducedToken,
               runner.shouldRollbackLastTempoToken(top1Prob: scratch.sampler.lastTop1Prob) {
                try await runner.rollbackAndReproduceExact(
                    token: replayToken,
                    position: position - 1,
                    slot: slot,
                    into: scratch.logits)
                bar(thinking.barredToken, in: scratch)
                tokenID = try sampleOnce(scratch: scratch, context: context,
                                         history: history, config: config, position: generated,
                                         timing: runner)
            }
        }
        fusedRunner?.totalLoopSampleNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tSample
        generated += 1
        // The mask was built from the state before this token; move the
        // grammar over it now, so the next position's mask is the next
        // position's. A rejection here cannot be the model's fault -- the
        // sampler only ever saw allowed ids -- so it is reported, never
        // shrugged off, exactly like an out-of-range id.
        if let constraint = config.constraint, !constraint.observe(tokenID) {
            throw GeneratorError.constrainedDecodeViolation(id: tokenID)
        }
        thinking.observe(tokenID)
        uncommittedBoundaryTokenIDs = [tokenID]
        toolCallMarkers.observe(tokenID,
                                start: tokenizer.toolCallStartID,
                                end: tokenizer.toolCallEndID)

        if tokenizer.stopTokenIDs.contains(tokenID) || config.extraStopTokens.contains(tokenID) {
            if tokenID == tokenizer.endOfTurnID {
                // The stop token says the turn ended, not why: `<|im_end|>`
                // closes both a prose answer and a tool call. `toolCalls` is
                // the reason the callers branch on, so it has to come from the
                // turn's own tokens.
                reason = toolCallMarkers.isCompleteToolTurn ? .toolCalls : .endOfTurn
            } else if tokenizer.dialect == .gemma, tokenID == tokenizer.toolResponseID {
                // Gemma hands the turn over for tool results with
                // `<|tool_response>` rather than closing it.
                reason = .toolCalls
            } else {
                reason = .eos
            }
            let tail = stopMatcher.push(detok.flush()) + stopMatcher.finish()
            if !tail.isEmpty { onProgress(.tail(tail)) }
            break
        }

        let delta = try detok.push(tokenID)
        let visible = stopMatcher.push(delta)
        let tProgress = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        onProgress(.token(index: generated - 1, id: tokenID, delta: visible))
        fusedRunner?.totalLoopProgressNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tProgress

        let hitStopString = stopMatcher.isStopped || shouldStop()
        let hitMax = generated >= config.maxNewTokens
        if hitStopString || hitMax {
            let tail = stopMatcher.push(detok.flush()) + stopMatcher.finish()
            if !tail.isEmpty { onProgress(.tail(tail)) }
            if hitStopString {
                // A configured stop string truncates output; the caller's
                // external stop signal reports `.external` instead (R35).
                reason = stopMatcher.isStopped ? .stopString : .external
            } else {
                reason = .maxTokens
            }
            break
        }

        history.append(tokenID)
        // Everything since the previous produce returned that is neither the
        // sampler nor the callback: stop matching, detokenizing, bookkeeping.
        if let fusedRunner {
            let now = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            fusedRunner.totalLoopOtherNanos &+= now - loopMark
        }
        let stepStart = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        if fedToken == nil, dflash != nil, let step = openStep {
            let nanos = stepStart - step.start
            if step.rows == 0 {
                adaptive.recordPlain(nanos: nanos)
            } else {
                adaptive.recordBlock(nanos: nanos, rows: step.rows, emitted: step.emitted,
                                     draftNanos: step.draftNanos)
            }
            openStep = nil
        }
        if fedToken != nil {
            // A block already ran this row.
            fedToken = nil
            lastProducedToken = nil
        } else if let dflash, adaptive.shouldDraft {
            // At most the tokens still allowed, so a max-tokens stop always
            // falls on the block's last (unfed) token, as it does on a step.
            // Row j samples as the plain loop would after the drafts before
            // it were emitted: they are in its history (the penalties).
            let sampleHistory = history
            let block = try await dflash.produceDFlashBlock(
                anchor: tokenID, position: position,
                maxDrafts: config.maxNewTokens - generated - 1,
                stopTokens: stopTokens, into: scratch.logits) { row, fed in
                    if fusedGreedy { return Int32(bitPattern: dflash.lastGreedyToken) }
                    return try sampleOnce(scratch: scratch, context: context,
                                          history: sampleHistory + fed, config: config,
                                          position: generated + row, timing: dflash)
                }
            pending = block.tokens
            pendingFed = pending.count - 1
            lastProducedToken = nil
            openStep = (stepStart, block.drafts.count + 1, block.tokens.count, block.draftNanos)
            if !fusedGreedy {
                // The last row counted every draft; keep the kept ones.
                scratch.sampler.unfoldPenaltyHistory(block.drafts[pendingFed...],
                                                     to: sampleHistory.count + pendingFed)
            }
        } else {
            try await producer.produce(token: tokenID, position: position, slot: slot,
                                       into: scratch.logits)
            lastProducedToken = tokenID
            if dflash != nil { openStep = (stepStart, 0, 1, 0) }
        }
        loopMark = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        position += 1
        uncommittedBoundaryTokenIDs.removeAll(keepingCapacity: true)
    }

    // A stop inside a DFlash block (a stop string, or the caller's) leaves
    // the block's later rows in the K/V: report them, so the K/V-backed
    // tokens stay exactly what the K/V holds. A stop token or max tokens
    // always ends on the block's unfed last token, so this is empty then.
    let outstanding = (fedToken.map { [$0] } ?? []) + pending.prefix(pendingFed)
    return RawDecodeResult(prefillTokens: promptIds.count,
                           cachedPromptTokens: cachedPromptTokens,
                           computedPrefillTokens: computedPrefillTokens,
                           prefillSeconds: prefillSeconds,
                           newTokens: generated,
                           decodeSeconds: Date().timeIntervalSince(decodeStart),
                           reason: reason,
                           kvPosition: position + outstanding.count,
                           kvBackedTokenIDs: history + outstanding,
                           uncommittedBoundaryTokenIDs: outstanding.isEmpty
                               ? uncommittedBoundaryTokenIDs : [],
                           thinkingTokens: thinking.thinkingTokens,
                           reasoningBudgetHit: thinking.budgetHit)
}

private func runStreamingMTPCompletion(
    decoder: StreamingMTPDecoder,
    tokenizer: GFTokenizer,
    promptIds: [Int32],
    config: GenerationConfig,
    scratch: RawCompletionScratch,
    prefillConfig: PrefillRuntimeConfig,
    start: RawCompletionStart,
    shouldStop: () -> Bool,
    onProgress: (RawDecodeProgress) -> Void
) async throws -> RawDecodeResult {
    try config.validate()
    guard config.isPureGreedy else { throw StreamingMTPError.greedyOnly }
    guard case .reset = start else {
        throw GeneratorError.invalidContinuation(
            "MTP continuation snapshots are not yet persisted; start a fresh request")
    }
    guard !promptIds.isEmpty else { throw GeneratorError.emptyPrompt }

    let prefillStart = Date()
    var boundary = try await decoder.prepare(
        promptIds: promptIds,
        config: config,
        prefillConfig: prefillConfig,
        logits: scratch.logits) { done in
            onProgress(.prefill(done: done, total: promptIds.count))
        }
    let decodeStart = Date()
    let prefillSeconds = decodeStart.timeIntervalSince(prefillStart)
    if ProcessInfo.processInfo.environment["STOWAWAY_ANE_MEMORY_TRACE"] == "1" {
        // The other end of the TT-004 question: whatever the ANE's E5RT arena
        // was, is it still resident once decode begins? Compare this line
        // between an ANE-prefilled run and a GPU-prefilled one.
        StandardError.write(Data(String(format:
            "[ane-mem] decode-start footprint=%.1f MiB prompt=%d tok\n",
            ProcessMemory.physFootprintMiB(), promptIds.count).utf8))
    }

    var detok = GFDetokenizer(tokenizer: tokenizer)
    var stopMatcher = StreamingStopMatcher(stops: config.stopStrings)
    var generated = 0
    var reason: StopReason = .maxTokens
    var backedHistory = promptIds
    var uncommitted: [Int32] = []
    var pending: [(token: Int32, backed: Bool)] = [(boundary, false)]
    var toolCallMarkers = ToolCallMarkerCounter()
    var thinking = ReasoningBudgetTracker(budget: nil, tokenizer: tokenizer, promptIDs: promptIds)

    decodeLoop: while true {
        while !pending.isEmpty {
            try Task.checkCancellation()
            let item = pending.removeFirst()
            boundary = item.token
            generated += 1
            // Mirrors the scalar loop: `uncommitted` holds the last emitted
            // token iff advance has not yet committed it to the target KV
            // (R10). A token reported backed by the batch is already in the
            // KV, so it never sits uncommitted.
            uncommitted = item.backed ? [] : [item.token]
            thinking.observe(item.token)
            toolCallMarkers.observe(item.token,
                                    start: tokenizer.toolCallStartID,
                                    end: tokenizer.toolCallEndID)

            if tokenizer.stopTokenIDs.contains(item.token)
                || config.extraStopTokens.contains(item.token) {
                // Same classification as the scalar loop above.
                if item.token == tokenizer.endOfTurnID {
                    reason = toolCallMarkers.isCompleteToolTurn ? .toolCalls : .endOfTurn
                }
                else { reason = .eos }
                let tail = stopMatcher.push(detok.flush()) + stopMatcher.finish()
                if !tail.isEmpty { onProgress(.tail(tail)) }
                break decodeLoop
            }
            let visible = stopMatcher.push(try detok.push(item.token))
            onProgress(.token(index: generated - 1, id: item.token, delta: visible))
            let hitStop = stopMatcher.isStopped || shouldStop()
            let hitMax = generated >= config.maxNewTokens
            if hitStop || hitMax {
                let tail = stopMatcher.push(detok.flush()) + stopMatcher.finish()
                if !tail.isEmpty { onProgress(.tail(tail)) }
                if hitStop {
                    reason = stopMatcher.isStopped ? .stopString : .external
                } else {
                    reason = .maxTokens
                }
                break decodeLoop
            }
        }

        // The boundary is reported backed only after the advance that commits
        // it to the target KV succeeds (R10): "reported backed" strictly means
        // "committed by a completed advance", so the final boundary token is
        // always accounted for in `kvBackedTokenIDs`.
        let batch = try await decoder.advance(boundaryToken: boundary)
        backedHistory.append(boundary)
        pending = batch.tokenIDs.enumerated().map { index, token in
            (token, index < batch.backedPrefixCount)
        }
        if batch.backedPrefixCount > 0 {
            backedHistory.append(contentsOf: batch.tokenIDs.prefix(batch.backedPrefixCount))
        }
    }

    return RawDecodeResult(
        prefillTokens: promptIds.count,
        cachedPromptTokens: 0,
        computedPrefillTokens: promptIds.count,
        prefillSeconds: prefillSeconds,
        newTokens: generated,
        decodeSeconds: Date().timeIntervalSince(decodeStart),
        reason: reason,
        kvPosition: decoder.targetPosition,
        kvBackedTokenIDs: backedHistory,
        uncommittedBoundaryTokenIDs: uncommitted,
        thinkingTokens: thinking.thinkingTokens)
}

/// Writes the lowest fp16 logit into `id`'s slot of the head's row, so the
/// sampler cannot pick it (a softcap maps it to exactly -cap, as LogitMask's
/// floor). The fused greedy head writes no row; there a reopened thought is
/// closed again instead.
private func bar(_ id: Int32?, in scratch: RawCompletionScratch) {
    guard let id, id >= 0, Int(id) < scratch.logits.length / MemoryLayout<Float16>.size else { return }
    scratch.logits.contents().bindMemory(to: Float16.self, capacity: Int(id) + 1)[Int(id)]
        = -Float16.greatestFiniteMagnitude
}

/// Samples one token id.
///
/// `timing` is the runner whose `STOWAWAY_KERNEL_STATS` timeline this command
/// buffer joins, when the producer is one. Without it the sampler's GPU span
/// is invisible to the role summary *and* to the gap accounting, so it lands
/// inside the `head_logits->embed` transition and inflates what reads as idle.
/// That is not hypothetical: it hid a 15.45 ms/token Top-K kernel until the
/// gap was traced by hand.
private func sampleOnce(scratch: RawCompletionScratch, context: MetalContext,
                        history: [Int32], config: GenerationConfig, position: Int,
                        timing: RealForwardRunner? = nil) throws -> Int32 {
    guard let cb = context.queue.makeCommandBuffer() else {
        throw ModelError.residentBufferWrapFailed
    }
    try scratch.sampler.sample(commandBuffer: cb, logits: scratch.logits, probs: scratch.probs,
                               history: history, config: config, position: position,
                               outToken: scratch.outToken)
    cb.commit(); cb.waitUntilCompleted()
    timing?.recordKernelGPU(role: "sample", cb)
    if CPUSampler.logitTrace {
        // The top-2 of this step's raw head output, for engine-agreement work
        // (TT-002): greedy argmax alone hides *how close* the decision was, and
        // a 4-bit install can lose a near-tie on one engine and not the other.
        // The head writes the logits buffer on any path that is not the fused
        // greedy one, which is what the servers build; a fused-head CLI run
        // would print a stale row, so the callers that need this pass
        // `forceLogitsHead`. Costs one linear scan of the vocabulary.
        let vocab = scratch.sampler.vocab
        let row = scratch.logits.contents().bindMemory(to: Float16.self, capacity: vocab)
        var first = -Float.greatestFiniteMagnitude
        var second = first
        var firstID = 0
        var secondID = 0
        for index in 0..<vocab {
            let value = Float(row[index])
            if value > first {
                second = first; secondID = firstID
                first = value; firstID = index
            } else if value > second {
                second = value; secondID = index
            }
        }
        let chosen = Int(scratch.outToken.contents().load(as: UInt32.self))
        StandardError.write(Data(String(
            format: "[logit] pos=%d chosen=%d top1=%d:%.4f top2=%d:%.4f margin=%.4f\n",
            position, chosen, firstID, first, secondID, second, first - second).utf8))
    }
    // Read after completion, while the row max is still the one this dispatch
    // wrote. A row with no finite logit leaves the sampler's in-range fallback
    // in `outToken`; returning it would report a broken model as a valid token,
    // and the generation would then feed that token back and loop on it.
    guard scratch.sampler.lastRowHadFiniteLogit else {
        throw GeneratorError.degenerateLogitsRow
    }
    return try validatedToken(scratch.outToken.contents().load(as: UInt32.self),
                              vocab: scratch.sampler.vocab)
}

/// Checks a sampled id against the vocabulary before anything uses it.
///
/// The sampler's contract is an in-range id and its tests pin that, but an
/// out-of-range one has been seen intermittently under full-suite GPU load and
/// never identified. A token id indexes the embedding table and extends the KV
/// history, so an unchecked one is silent corruption exactly like the traps this
/// audit converted into reports; this makes it a named error instead, with the
/// id in it, so the next occurrence identifies itself.
func validatedToken(_ raw: UInt32, vocab: Int) throws -> Int32 {
    guard raw < UInt32(vocab) else {
        throw GeneratorError.samplerReturnedOutOfRangeToken(id: raw, vocab: vocab)
    }
    return Int32(bitPattern: raw)
}
