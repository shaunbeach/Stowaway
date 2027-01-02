import Foundation
import Metal
import StowawayKernelsC

private struct SingleCBAbortContext {
    var controller: UnsafeMutableRawPointer?
    var slotIndex: Int32
}

/// Coordinates single-CB tagged-atomic router publication and pre-encoded
/// `routedMoE` execution behind an `MTLSharedEvent` on a dedicated
/// `pthread_create` worker with `QOS_CLASS_USER_INTERACTIVE`.
///
/// Each layer's attention + router + tagged atomic publish + shared expert +
/// `encodeWaitForEvent(slotEvent, waitValue)` + pre-encoded `routedMoE` + tail
/// execute inside one command buffer without splitting CBs for router readback.
/// While the GPU runs `sharedExpert`, the dedicated worker polls only the
/// `.storageModeShared` self-tagged atomic mailbox words, resolves cache/Tempo
/// slots, writes the layer's routed argument buffer, and signals `slotEvent`
/// before the GPU reaches `encodeWaitForEvent`.
///
/// unchecked-invariant: `worker` serializes per-layer resolution on one pthread;
/// `stateLock` guards the shared `slots` metadata, `tokenError`, and `aborted`
/// flag between the main encode thread and the worker thread.
final class SingleCBMoEController: @unchecked Sendable {
    static let enabled: Bool =
        ProcessInfo.processInfo.environment["STOWAWAY_SINGLE_CB_MOE"] != "0"

    static let ringCapacity = 8

    static let maxInFlightDepth: Int = {
        guard let raw = ProcessInfo.processInfo.environment["STOWAWAY_SINGLE_CB_DEPTH"],
              let value = Int(raw) else { return 2 }
        return max(1, min(value, ringCapacity - 1))
    }()

    struct SlotReservation {
        let slotIndex: Int
        let tag: UInt8
        let waitValue: UInt64
        let mailbox: MTLBuffer
        let routedArgBuffer: MTLBuffer
        let routedWeightsBuffer: MTLBuffer
        let ioStatusBuffer: MTLBuffer
        let waitReachedBuffer: MTLBuffer
    }

    private final class RingSlot {
        let index: Int
        let mailbox: MTLBuffer
        let routedArgBuffer: MTLBuffer
        let routedWeightsBuffer: MTLBuffer
        let ioStatusBuffer: MTLBuffer
        let waitReachedBuffer: MTLBuffer
        var tag: UInt8 = 0
        var occupied = false
        var workerSeq: UInt64 = 0
        var layer: Int = -1
        var position: Int = 0
        var waitValue: UInt64 = 0
        var publishPrediction = false
        var publishTempo = false
        var targetLayer: Int = -1
        var recordWaitReached = false
        var commandBuffer: MTLCommandBuffer?
        var auxiliaryCBs: [(role: String, cb: MTLCommandBuffer)] = []
        var expertLease: RoutedExpertLease?

        init(index: Int,
             mailbox: MTLBuffer,
             routedArgBuffer: MTLBuffer,
             routedWeightsBuffer: MTLBuffer,
             ioStatusBuffer: MTLBuffer,
             waitReachedBuffer: MTLBuffer) {
            self.index = index
            self.mailbox = mailbox
            self.routedArgBuffer = routedArgBuffer
            self.routedWeightsBuffer = routedWeightsBuffer
            self.ioStatusBuffer = ioStatusBuffer
            self.waitReachedBuffer = waitReachedBuffer
        }
    }

    private unowned let runner: RealForwardRunner
    private let workerArgEncoder: MTLArgumentEncoder
    let slotEvent: MTLSharedEvent
    private let slots: [RingSlot]
    private let abortContexts: UnsafeMutablePointer<SingleCBAbortContext>
    private var worker: OpaquePointer?

    private let stateLock = NSLock()
    private var nextRingSlot = 0
    private var nextWaitValue: UInt64 = 0
    private var tokenSeqs: [UInt64] = []
    private var tokenError: (any Error)?
    private var tokenAborted = false
    /// When true (Tempo Phase 3B rollback exact replay), suppress Tempo
    /// stand-ins and skip duplicate Ghost-LFU/decay cache accounting.
    private var tokenForceExact = false

    // Worker-thread-only scratch (zero per-layer heap allocations).
    private var workerExperts: [Int] = []
    private var workerPredictedNext: [Int] = []
    private var workerTempoWeights: [Float] = []
    private var workerTempoWeightBits: [UInt16] = []
    private var workerTempoLogits: [Float] = []
    private var workerRoutedBufs: [MTLBuffer] = []
    private var workerRoutedOffsets: [Int] = []

    var workerQoSApplied: Bool {
        guard let worker else { return false }
        return stowaway_single_cb_worker_qos_applied(worker) != 0
    }

    init?(runner: RealForwardRunner) {
        let device = runner.ctx.device
        guard let event = device.makeSharedEvent() else { return nil }
        event.label = "decode.singleCB.slotEvent"
        let mailboxBytes = Int(STOWAWAY_MAX_TAGGED_ROUTER_WORDS) * MemoryLayout<UInt32>.stride
        let weightsBytes = max(MemoryLayout<UInt16>.stride, runner.outWeights.length)
        var builtSlots: [RingSlot] = []
        builtSlots.reserveCapacity(Self.ringCapacity)
        for i in 0..<Self.ringCapacity {
            guard let mailbox = device.makeBuffer(length: mailboxBytes, options: .storageModeShared),
                  let argBuf = runner.moe.makeEmptyRoutedArgumentBuffer(device: device),
                  let weightsBuf = device.makeBuffer(length: weightsBytes, options: .storageModeShared),
                  let ioStatus = device.makeBuffer(length: MemoryLayout<UInt32>.stride,
                                                   options: .storageModeShared),
                  let waitReached = device.makeBuffer(length: MemoryLayout<UInt32>.stride,
                                                      options: .storageModeShared) else {
                return nil
            }
            mailbox.label = "decode.singleCB.mailbox.\(i)"
            argBuf.label = "decode.singleCB.arg.\(i)"
            weightsBuf.label = "decode.singleCB.weights.\(i)"
            ioStatus.label = "decode.singleCB.ioStatus.\(i)"
            waitReached.label = "decode.singleCB.waitReached.\(i)"
            memset(mailbox.contents(), 0, mailboxBytes)
            memset(weightsBuf.contents(), 0, weightsBytes)
            ioStatus.contents().storeBytes(of: UInt32(1), as: UInt32.self)
            waitReached.contents().storeBytes(of: UInt32(0), as: UInt32.self)
            builtSlots.append(RingSlot(index: i,
                                       mailbox: mailbox,
                                       routedArgBuffer: argBuf,
                                       routedWeightsBuffer: weightsBuf,
                                       ioStatusBuffer: ioStatus,
                                       waitReachedBuffer: waitReached))
        }
        self.runner = runner
        self.workerArgEncoder = runner.moe.makeWorkerArgumentEncoder()
        self.slotEvent = event
        self.slots = builtSlots
        self.abortContexts = UnsafeMutablePointer<SingleCBAbortContext>.allocate(capacity: Self.ringCapacity)
        self.workerTempoLogits = [Float](repeating: 0, count: max(1, runner.cfg.numExperts))

        let ownerPtr = Unmanaged.passUnretained(self).toOpaque()
        for i in 0..<Self.ringCapacity {
            abortContexts.advanced(by: i).initialize(
                to: SingleCBAbortContext(controller: ownerPtr, slotIndex: Int32(i)))
        }
        guard let handle = stowaway_single_cb_worker_create(
            ownerPtr,
            singleCBWorkerResolveTrampoline,
            singleCBWorkerAbortTrampoline) else {
            abortContexts.deinitialize(count: Self.ringCapacity)
            abortContexts.deallocate()
            return nil
        }
        self.worker = handle
    }

    deinit {
        if let worker {
            stowaway_single_cb_worker_destroy(worker)
            self.worker = nil
        }
        abortContexts.deinitialize(count: Self.ringCapacity)
        abortContexts.deallocate()
    }

    /// Resets per-token tracking state before the layer loop begins.
    func beginToken(forceExact: Bool = false) {
        stateLock.lock()
        tokenSeqs.removeAll(keepingCapacity: true)
        tokenError = nil
        tokenAborted = false
        tokenForceExact = forceExact
        stateLock.unlock()
    }

    /// Reserves the next ring slot, applying pipeline backpressure when
    /// `maxInFlightDepth` layers are already in flight and settling any prior
    /// GPU command buffer that owned this slot.
    func reserveSlot(layer: Int,
                     position: Int,
                     publishPrediction: Bool,
                     publishTempo: Bool,
                     targetLayer: Int,
                     recordWaitReached: Bool) throws -> SlotReservation {
        let depth = Self.maxInFlightDepth
        if tokenSeqs.count >= depth, let worker {
            let waitSeq = tokenSeqs[tokenSeqs.count - depth]
            let tWait = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            stowaway_single_cb_worker_wait(worker, waitSeq)
            runner.totalWaitNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tWait
        }
        if let err = currentTokenError() { throw err }

        let slotIndex = nextRingSlot
        nextRingSlot = (nextRingSlot + 1) % Self.ringCapacity
        let slot = slots[slotIndex]
        if slot.occupied {
            try settleSlot(slot, waitForGPU: true)
        }
        slot.tag = TaggedRouterWord.nextTag(after: slot.tag)
        nextWaitValue &+= 1
        let waitVal = nextWaitValue
        slot.layer = layer
        slot.position = position
        slot.waitValue = waitVal
        slot.publishPrediction = publishPrediction
        slot.publishTempo = publishTempo
        slot.targetLayer = targetLayer
        slot.recordWaitReached = recordWaitReached
        slot.commandBuffer = nil
        slot.auxiliaryCBs.removeAll(keepingCapacity: true)
        slot.expertLease = nil
        slot.workerSeq = 0
        slot.occupied = true
        return SlotReservation(
            slotIndex: slotIndex,
            tag: slot.tag,
            waitValue: waitVal,
            mailbox: slot.mailbox,
            routedArgBuffer: slot.routedArgBuffer,
            routedWeightsBuffer: slot.routedWeightsBuffer,
            ioStatusBuffer: slot.ioStatusBuffer,
            waitReachedBuffer: slot.waitReachedBuffer)
    }

    /// Commits slot metadata and submits the polling/resolution job to the
    /// dedicated `USER_INTERACTIVE` pthread worker.
    func enqueue(reservation: SlotReservation,
                 commandBuffer: MTLCommandBuffer,
                 auxiliaryCBs: [(role: String, cb: MTLCommandBuffer)],
                 wordCount: Int) throws {
        guard let worker else {
            throw ModelError.internalInconsistency(detail: "single-CB worker unavailable")
        }
        let slot = slots[reservation.slotIndex]
        stateLock.lock()
        slot.commandBuffer = commandBuffer
        slot.auxiliaryCBs = auxiliaryCBs
        stateLock.unlock()

        let mailboxPtr = UnsafePointer<UInt32>(
            slot.mailbox.contents().assumingMemoryBound(to: UInt32.self))
        let seq = stowaway_single_cb_worker_enqueue(
            worker,
            UInt32(reservation.slotIndex),
            mailboxPtr,
            UInt32(wordCount),
            reservation.tag,
            abortContexts.advanced(by: reservation.slotIndex))
        guard seq > 0 else {
            throw ModelError.internalInconsistency(detail: "single-CB worker enqueue failed")
        }
        slot.workerSeq = seq
        tokenSeqs.append(seq)
    }

    /// Drains the dedicated worker (waiting for all enqueued layers to signal
    /// their `MTLSharedEvent` values) and rethrows any worker-captured error.
    func drainWorker() throws {
        guard let worker else { return }
        let tWait = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        stowaway_single_cb_worker_drain(worker)
        runner.totalWaitNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tWait
        if let err = currentTokenError() {
            throw err
        }
    }

    /// Waits for (when `waitForGPU` is true) and checks every occupied slot's
    /// GPU command buffers, releases all pinned expert leases, and records
    /// GPU timings into `CausalProfiler` and `kernelGPUTimings`.
    func settleAllOccupied(waitForGPU: Bool) throws {
        var firstError: (any Error)? = currentTokenError()
        for slot in slots where slot.occupied {
            do {
                try settleSlot(slot, waitForGPU: waitForGPU)
            } catch {
                if firstError == nil { firstError = error }
            }
        }
        if let firstError { throw firstError }
    }

    /// Error-path cleanup: marks the token aborted, drains the worker so every
    /// committed GPU `encodeWaitForEvent` is signaled, waits for GPU completion,
    /// and releases all pinned expert leases.
    func abortAndCleanup() {
        stateLock.lock()
        tokenAborted = true
        stateLock.unlock()
        if let worker {
            stowaway_single_cb_worker_drain(worker)
        }
        for slot in slots where slot.occupied {
            try? settleSlot(slot, waitForGPU: true)
        }
    }

    // MARK: - Private helpers

    private func currentTokenError() -> (any Error)? {
        stateLock.lock()
        defer { stateLock.unlock() }
        return tokenError
    }

    private func settleSlot(_ slot: RingSlot, waitForGPU: Bool) throws {
        defer {
            stateLock.lock()
            let lease = slot.expertLease
            slot.expertLease = nil
            slot.commandBuffer = nil
            slot.auxiliaryCBs.removeAll(keepingCapacity: true)
            slot.occupied = false
            stateLock.unlock()
            lease?.release()
        }
        if slot.workerSeq > 0, let worker {
            stowaway_single_cb_worker_wait(worker, slot.workerSeq)
            slot.workerSeq = 0
        }
        stateLock.lock()
        let cb = slot.commandBuffer
        let aux = slot.auxiliaryCBs
        let layer = slot.layer
        let position = slot.position
        stateLock.unlock()

        for (role, auxCB) in aux {
            if waitForGPU {
                try runner.waitForCompletion(auxCB)
            } else if let err = auxCB.error {
                throw ModelError.commandBufferFailed(detail: "\(role) command buffer: \(err)")
            }
            runner.recordKernelGPU(role: role, auxCB)
            CausalProfiler.recordGlobalGPU(
                role: .attn, layer: UInt32(max(0, layer)),
                position: UInt32(max(0, position)), commandBuffer: auxCB)
        }
        if let cb {
            if waitForGPU {
                try runner.waitForCompletion(cb)
            } else if let err = cb.error {
                throw ModelError.commandBufferFailed(
                    detail: "single-CB layer \(layer) command buffer: \(err)")
            }
            runner.recordKernelGPU(role: "single_cb_layer", cb)
            CausalProfiler.recordGlobalGPU(
                role: .singleCBLayer, layer: UInt32(max(0, layer)),
                position: UInt32(max(0, position)), commandBuffer: cb)
        }
    }

    fileprivate func shouldAbortPoll(slotIndex: Int) -> Bool {
        stateLock.lock()
        let aborted = tokenAborted || tokenError != nil
        let cb = slots[slotIndex].commandBuffer
        stateLock.unlock()
        if aborted { return true }
        if let cb, cb.status == .error { return true }
        return false
    }

    /// Runs on the dedicated `USER_INTERACTIVE` pthread immediately after
    /// `stowaway_poll_tagged_router` observes all self-tagged atomic words.
    /// lint:allow-long end-to-end single-layer slot resolution, I/O, arg-buffer write, and event signal.
    fileprivate func resolveOnWorker(slotIndex: Int,
                                     payloads: UnsafePointer<UInt32>?,
                                     wordCount: Int,
                                     pollOK: Bool) {
        let slot = slots[slotIndex]
        let layer = slot.layer
        let position = slot.position
        let waitValue = slot.waitValue
        let k = runner.cfg.topKExperts
        let numExperts = runner.cfg.numExperts

        // Always signal `slotEvent` before returning so the GPU can never hang.
        if !pollOK || payloads == nil || shouldAbortPoll(slotIndex: slotIndex) {
            signalFallbackOnFailure(slot: slot, error: nil)
            return
        }

        CausalProfiler.recordGlobal(.routerPublishObserved,
                                    layer: UInt32(layer),
                                    aux0: UInt32(position),
                                    aux1: UInt32(slot.tag))
        let tReadback = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        guard let payloads else {
            signalFallbackOnFailure(slot: slot, error: nil)
            return
        }
        workerExperts.removeAll(keepingCapacity: true)
        workerExperts.reserveCapacity(k)
        for i in 0..<k {
            workerExperts.append(min(Int(payloads[i]), numExperts - 1))
        }
        var offset = k
        workerPredictedNext.removeAll(keepingCapacity: true)
        if slot.publishPrediction, offset + k <= wordCount {
            workerPredictedNext.reserveCapacity(k)
            for i in 0..<k {
                workerPredictedNext.append(min(Int(payloads[offset + i]), numExperts - 1))
            }
            offset += k
        }
        workerTempoWeights.removeAll(keepingCapacity: true)
        workerTempoWeightBits.removeAll(keepingCapacity: true)
        if slot.publishTempo, offset + k + 2 * numExperts <= wordCount {
            workerTempoWeights.reserveCapacity(k)
            workerTempoWeightBits.reserveCapacity(k)
            for i in 0..<k {
                let bits = UInt16(truncatingIfNeeded: payloads[offset + i])
                workerTempoWeightBits.append(bits)
                workerTempoWeights.append(Float(Float16(bitPattern: bits)))
            }
            offset += k
            for e in 0..<numExperts {
                workerTempoLogits[e] = TaggedRouterWord.unpackFloat32Halves(
                    loPayload: payloads[offset + 2 * e],
                    hiPayload: payloads[offset + 2 * e + 1])
            }
        }
        runner.totalRouterReadbackNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tReadback

        CausalProfiler.recordGlobal(.slotResolveStart,
                                    layer: UInt32(layer),
                                    aux0: UInt32(position),
                                    aux1: 0)
        do {
            var experts = workerExperts
            let originalExperts = experts
            runner.recordRouteTrace(layer: layer, position: position, experts: experts)
            runner.routeUsage.note(layer: layer, position: position, experts: experts)

            // Populate this RingSlot's private weights buffer from the
            // atomically received mailbox bits so Tempo stand-in rescaling
            // (Gemma 4) never reads or mutates shared `runner.outWeights`
            // while `tailCB` is still executing on the GPU.
            if slot.publishTempo {
                Self.writeFP16WeightBits(workerTempoWeightBits, into: slot.routedWeightsBuffer)
            }

            let forceExact = tokenForceExact
            let (readyPrefetches, prefetchWrongCount) = resolvePrefetchAndTempo(
                layer: layer,
                experts: &experts,
                tempoWeights: workerTempoWeights,
                tempoLogits: workerTempoLogits,
                weightsBuffer: slot.routedWeightsBuffer,
                publishTempo: slot.publishTempo && !forceExact,
                forceExact: forceExact)

            let adoptedPrefetches: [Int: MTLBuffer] = readyPrefetches.isEmpty
                ? [:] : readyPrefetches.filter { experts.contains($0.key) }
            if let gate = runner.prefetchGate, !forceExact {
                let adoptedCount = adoptedPrefetches.count
                let standInAdopted = adoptedPrefetches.keys.count(where: { !originalExperts.contains($0) })
                gate.recordOutcome(layer: layer,
                                   adopted: adoptedCount,
                                   wrong: max(0, prefetchWrongCount - standInAdopted))
            }

            let tPlan = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            guard let plan = try runner.model.planRoutedExperts(
                layer: layer,
                experts: experts,
                prefetched: adoptedPrefetches,
                accountingExperts: originalExperts,
                isDecodeStep: true,
                skipDecodeAccounting: forceExact) else {
                throw ModelError.internalInconsistency(
                    detail: "single-CB layer \(layer) returned nil cache plan")
            }
            runner.totalCachePlanNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tPlan
            if !adoptedPrefetches.isEmpty {
                runner.predictivePrefetch?.consume(layer: layer, experts: Set(adoptedPrefetches.keys))
                runner.totalPrefetchAdopted &+= UInt64(adoptedPrefetches.count)
            }

            let lease = try runner.model.pinRoutedExperts(for: plan)
            stateLock.lock()
            slot.expertLease = lease
            stateLock.unlock()

            let blobs: [TensorView]
            let missCount = plan.misses.count
            if missCount == 0 {
                blobs = try runner.model.routedExpertBuffers(for: plan)
                runner.totalExpertIOHostWaitsAvoided &+= 1
            } else {
                let tIO = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
                runner.totalExpertIOHostWaits &+= 1
                blobs = try runner.model.executeRoutedExpertPlanSync(plan)
                let ioNanos = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tIO
                runner.totalIoNanos &+= ioNanos
                runner.totalMissIoNanos &+= ioNanos
            }

            let tArg = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            workerRoutedBufs.removeAll(keepingCapacity: true)
            workerRoutedOffsets.removeAll(keepingCapacity: true)
            for blob in blobs {
                workerRoutedBufs.append(blob.buffer)
                workerRoutedOffsets.append(Int(blob.offset))
            }
            MoE.writeRoutedArgumentBuffer(encoder: workerArgEncoder,
                                          buffer: slot.routedArgBuffer,
                                          routedBlobs: workerRoutedBufs,
                                          routedBufferOffsets: workerRoutedOffsets)
            slot.ioStatusBuffer.contents().storeBytes(of: UInt32(1), as: UInt32.self)

            let preSatisfied: Bool
            if slot.recordWaitReached {
                let ptr = UnsafePointer<UInt32>(
                    slot.waitReachedBuffer.contents().assumingMemoryBound(to: UInt32.self))
                preSatisfied = stowaway_atomic_load_u32(ptr) != UInt32(slot.tag)
            } else {
                preSatisfied = false
            }
            CausalProfiler.recordGlobal(.slotResolveEnd,
                                        layer: UInt32(layer),
                                        aux0: UInt32(position),
                                        aux1: UInt32(missCount))
            CausalProfiler.recordGlobal(.sharedEventSignal,
                                        layer: UInt32(layer),
                                        aux0: CausalProfiler.packSignalAux(
                                            preSatisfied: preSatisfied,
                                            missCount: missCount,
                                            measured: slot.recordWaitReached),
                                        aux1: UInt32(truncatingIfNeeded: waitValue))

            slotEvent.signaledValue = waitValue
            runner.totalCb2Nanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tArg

            if !workerPredictedNext.isEmpty, slot.targetLayer >= 0, slot.targetLayer < runner.cfg.numLayers {
                try? runner.beginPredictivePrefetch(targetLayer: slot.targetLayer,
                                                    targetStep: slot.targetLayer,
                                                    currentLayer: layer,
                                                    currentStep: layer,
                                                    predicted: workerPredictedNext)
            }
        } catch {
            signalFallbackOnFailure(slot: slot, error: error)
        }
    }

    /// Copies atomically received FP16 routing weight bit patterns into a
    /// per-slot `.storageModeShared` buffer (`[topK]` FP16) without touching
    /// GPU-owned `runner.outWeights`.
    static func writeFP16WeightBits(_ bits: [UInt16], into buffer: MTLBuffer) {
        let count = min(bits.count, buffer.length / MemoryLayout<UInt16>.stride)
        guard count > 0 else { return }
        let dst = buffer.contents().bindMemory(to: UInt16.self, capacity: count)
        for i in 0..<count {
            dst[i] = bits[i]
        }
    }

    private func resolvePrefetchAndTempo(
        layer: Int,
        experts: inout [Int],
        tempoWeights: [Float],
        tempoLogits: [Float],
        weightsBuffer: MTLBuffer,
        publishTempo: Bool,
        forceExact: Bool
    ) -> (readyPrefetches: [Int: MTLBuffer], wrongCount: Int) {
        var readyPrefetches: [Int: MTLBuffer] = [:]
        var wrongCount = 0
        if let predictivePrefetch = runner.predictivePrefetch {
            let awaitMinRank = (runner.tempoMode && !forceExact) ? runner.tempoMinRank : Int.max
            let inspection = predictivePrefetch.inspectLayer(
                layer: layer, experts: experts, awaitMinRank: awaitMinRank)
            readyPrefetches = inspection.completed
            for item in inspection.urgentPending {
                if (try? item.op.wait()) != nil {
                    readyPrefetches[item.expert] = item.buffer
                }
            }
            if publishTempo {
                applyWorkerTempoStandIns(layer: layer, experts: &experts,
                                         readyPrefetches: readyPrefetches,
                                         weights: tempoWeights, logits: tempoLogits,
                                         weightsBuffer: weightsBuffer)
            }
            if !inspection.deferredPending.isEmpty {
                let kept = Set(experts)
                for item in inspection.deferredPending where kept.contains(item.expert) {
                    if (try? item.op.wait()) != nil {
                        readyPrefetches[item.expert] = item.buffer
                    }
                }
            }
            wrongCount = inspection.wrongCount
        } else if publishTempo {
            applyWorkerTempoStandIns(layer: layer, experts: &experts,
                                     readyPrefetches: readyPrefetches,
                                     weights: tempoWeights, logits: tempoLogits,
                                     weightsBuffer: weightsBuffer)
        }
        return (readyPrefetches, wrongCount)
    }

    private func applyWorkerTempoStandIns(
        layer: Int,
        experts: inout [Int],
        readyPrefetches: [Int: MTLBuffer],
        weights: [Float],
        logits: [Float],
        weightsBuffer: MTLBuffer
    ) {
        guard runner.tempoMode else { return }
        do {
            try runner.model.copyRoutedExpertResidentMask(
                layer: layer, into: &runner.decodeResidentMaskScratch)
            for prefetchedExpert in readyPrefetches.keys
                where prefetchedExpert >= 0
                && prefetchedExpert < runner.decodeResidentMaskScratch.count {
                runner.decodeResidentMaskScratch[prefetchedExpert] = true
            }
            // Write atomically received logits into a scratch copy or pass directly
            // to `chooseTempoStandInsWithLogits`.
            let plan = try runner.chooseTempoStandInsWithArray(
                layer: layer,
                experts: experts,
                weight: { $0 < weights.count ? weights[$0] : 0 },
                logits: logits,
                availableMask: runner.decodeResidentMaskScratch)
            if plan.substitutions > 0 {
                if runner.tempoSubstitutionsByRank.count < experts.count {
                    runner.tempoSubstitutionsByRank += [UInt64](
                        repeating: 0, count: experts.count - runner.tempoSubstitutionsByRank.count)
                }
                for i in experts.indices where experts[i] != plan.experts[i] {
                    runner.tempoSubstitutionsByRank[i] &+= 1
                }
                try runner.rescaleGemmaStandInWeights(
                    layer: layer, original: experts,
                    replaced: plan.experts, weightsBuffer: weightsBuffer)
            }
            experts = plan.experts
            runner.totalTempoSubstitutions &+= UInt64(plan.substitutions)
            runner.recordTokenTempoStep(substitutions: plan.substitutions,
                                        layerRegret: plan.totalRegret)
            runner.model.telemetry.layers[layer].noteStandIns(plan.substitutions)
        } catch {
            // Non-fatal: fall through to exact experts on Tempo lookup error.
        }
    }

    private func signalFallbackOnFailure(slot: RingSlot, error: (any Error)?) {
        if let fallback = runner.model.firstAvailableSlotBuffer(layer: slot.layer) {
            let k = runner.cfg.topKExperts
            MoE.writeRoutedArgumentBuffer(
                encoder: workerArgEncoder,
                buffer: slot.routedArgBuffer,
                routedBlobs: [MTLBuffer](repeating: fallback.buffer, count: k),
                routedBufferOffsets: [Int](repeating: fallback.offset, count: k))
        }
        slot.ioStatusBuffer.contents().storeBytes(of: UInt32(2), as: UInt32.self)
        stateLock.lock()
        if tokenError == nil {
            if let error {
                tokenError = error
            } else if let cbErr = slot.commandBuffer?.error {
                tokenError = ModelError.commandBufferFailed(
                    detail: "single-CB layer \(slot.layer) command buffer: \(cbErr)")
            } else if !tokenAborted {
                tokenError = ModelError.internalInconsistency(
                    detail: "single-CB router poll aborted for layer \(slot.layer)")
            }
        }
        tokenAborted = true
        stateLock.unlock()
        slotEvent.signaledValue = slot.waitValue
    }
}

private func singleCBWorkerResolveTrampoline(
    owner: UnsafeMutableRawPointer?,
    slotIndex: UInt32,
    payloads: UnsafePointer<UInt32>?,
    wordCount: UInt32,
    pollOK: Int32
) {
    guard let owner else { return }
    let controller = Unmanaged<SingleCBMoEController>.fromOpaque(owner).takeUnretainedValue()
    controller.resolveOnWorker(slotIndex: Int(slotIndex),
                               payloads: payloads,
                               wordCount: Int(wordCount),
                               pollOK: pollOK != 0)
}

private func singleCBWorkerAbortTrampoline(ctx: UnsafeMutableRawPointer?) -> Int32 {
    guard let ctx else { return 0 }
    let abortPtr = ctx.assumingMemoryBound(to: SingleCBAbortContext.self)
    guard let owner = abortPtr.pointee.controller else { return 0 }
    let controller = Unmanaged<SingleCBMoEController>.fromOpaque(owner).takeUnretainedValue()
    return controller.shouldAbortPoll(slotIndex: Int(abortPtr.pointee.slotIndex)) ? 1 : 0
}
