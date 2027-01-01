import Foundation
import Metal
import Testing
import StowawayKernelsC
@testable import Stowaway

@Suite("Phase 2 CausalProfiler and Single-CB Atomic Router")
struct Phase2CausalAndSingleCBTests {
    @Test("CausalProfiler fixed 24-byte layout, lock-free wrap-around, summary, and binary dump")
    func causalProfilerRingWrapSummaryAndDump() throws {
        #expect(CausalProfiler.eventByteSize == 24)
        #expect(MemoryLayout<stowaway_causal_event_t>.size == 24)

        guard let profiler = CausalProfiler(capacityPowerOf2: 6) else {
            Issue.record("CausalProfiler init failed")
            return
        }
        #expect(profiler.capacity == 64)

        // Wrap past capacity (200 > 64) and verify exact drop accounting and ordering.
        for i in 0..<200 {
            profiler.recordAt(machTicks: UInt64(1000 + i * 10),
                              kind: .routerPublishObserved,
                              layer: UInt32(i % 8),
                              aux0: UInt32(i),
                              aux1: 1)
        }
        #expect(profiler.cursor == 200)
        let (all, droppedAll) = profiler.copyEvents(sinceCursor: 0)
        #expect(all.count == 64)
        #expect(droppedAll == 136)
        #expect(all.first?.aux0 == 136)
        #expect(all.last?.aux0 == 199)

        let (tail, droppedTail) = profiler.copyEvents(sinceCursor: 150)
        #expect(tail.count == 50)
        #expect(droppedTail == 0)
        #expect(tail.first?.aux0 == 150)

        // Record synthetic decode timeline spans on a fresh cursor.
        profiler.reset()
        #expect(profiler.cursor == 0)
        profiler.recordAt(machTicks: 10_000, kind: .tokenStart,
                          layer: CausalProfiler.globalLayerSentinel, aux0: 0)
        // Layer 0: cache hit, pre-satisfied
        profiler.recordAt(machTicks: 10_100, kind: .routerPublishObserved, layer: 0, aux0: 0, aux1: 1)
        profiler.recordAt(machTicks: 10_110, kind: .slotResolveStart, layer: 0, aux0: 0)
        profiler.recordAt(machTicks: 10_210, kind: .slotResolveEnd, layer: 0, aux0: 0, aux1: 0)
        profiler.recordAt(machTicks: 10_250, kind: .sharedEventSignal, layer: 0,
                          aux0: CausalProfiler.packSignalAux(preSatisfied: true, missCount: 0, measured: true),
                          aux1: 1)
        // Layer 1: cold miss with NVMe pread, not pre-satisfied (stalled)
        profiler.recordAt(machTicks: 20_000, kind: .routerPublishObserved, layer: 1, aux0: 0, aux1: 2)
        profiler.recordAt(machTicks: 20_020, kind: .slotResolveStart, layer: 1, aux0: 0)
        profiler.recordAt(machTicks: 20_100, kind: .nvmePreadStart, layer: 1, aux0: 2, aux1: 3800)
        profiler.recordAt(machTicks: 25_100, kind: .nvmePreadEnd, layer: 1, aux0: 2, aux1: 3800)
        profiler.recordAt(machTicks: 25_200, kind: .slotResolveEnd, layer: 1, aux0: 0, aux1: 2)
        profiler.recordAt(machTicks: 25_250, kind: .sharedEventSignal, layer: 1,
                          aux0: CausalProfiler.packSignalAux(preSatisfied: false, missCount: 2, measured: true),
                          aux1: 2)
        profiler.recordAt(machTicks: 10_000, kind: .gpuCBStart, layer: 0,
                          aux0: CausalProfiler.GPUTimingRole.singleCBLayer.rawValue)
        profiler.recordAt(machTicks: 12_000, kind: .gpuCBEnd, layer: 0,
                          aux0: CausalProfiler.GPUTimingRole.singleCBLayer.rawValue)
        profiler.recordAt(machTicks: 30_000, kind: .tokenEnd,
                          layer: CausalProfiler.globalLayerSentinel, aux0: 0)

        let summary = profiler.summarize(sinceCursor: 0)
        #expect(summary.tokenCount == 1)
        #expect(summary.totalSignals == 2)
        #expect(summary.hitSignals == 1)
        #expect(summary.missSignals == 1)
        #expect(summary.preSatisfiedTotal == 1)
        #expect(summary.preSatisfiedHits == 1)
        #expect(summary.preSatisfiedMisses == 0)
        #expect(summary.nvmePreadCount == 1)
        #expect(summary.gpuStallCount == 1)
        #expect(summary.gpuCBSpanCount == 1)
        #expect(summary.perLayer.count == 2)

        let text = profiler.formatSummary(sinceCursor: 0)
        #expect(text.contains("Stowaway causal"))
        #expect(text.contains("presat_hit=100.0%"))

        let tmpPath = NSTemporaryDirectory() + "stowaway-causal-\(UUID().uuidString).bin"
        defer { try? FileManager.default.removeItem(atPath: tmpPath) }
        let written = try profiler.dumpBinary(to: tmpPath, sinceCursor: 0)
        #expect(written == 14)
        let bytes = try Data(contentsOf: URL(fileURLWithPath: tmpPath))
        #expect(bytes.count == CausalProfiler.binaryHeaderSize + written * CausalProfiler.eventByteSize)
        #expect(Array(bytes.prefix(8)) == CausalProfiler.binaryMagic)
    }

    @Test("CausalProfiler zero-alloc hot-path recording stays fast")
    func causalProfilerHotPathThroughput() {
        guard let profiler = CausalProfiler(capacityPowerOf2: 14) else {
            Issue.record("CausalProfiler init failed")
            return
        }
        let n = 10_000
        let t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        for i in 0..<n {
            profiler.record(.slotResolveStart, layer: UInt32(i & 39), aux0: UInt32(i))
        }
        let elapsedNanos = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0
        #expect(profiler.cursor == UInt64(n))
        // Even in debug builds, 10k lock-free records must finish well under 50 ms.
        #expect(elapsedNanos < 50_000_000)
    }

    @Test("TaggedRouterWord bit packing, FP32 half round-trip, and generation wrap-around")
    func taggedRouterWordPackingAndWrapAround() {
        var tag: UInt8 = 0
        var seenTags = Set<UInt8>()
        for _ in 0..<1024 {
            let next = TaggedRouterWord.nextTag(after: tag)
            #expect(next != 0)
            #expect(next != tag)
            seenTags.insert(next)
            tag = next
        }
        #expect(seenTags.count == 255)
        #expect(TaggedRouterWord.nextTag(after: 254) == 255)
        #expect(TaggedRouterWord.nextTag(after: 255) == 1)

        let payloads: [UInt32] = [0, 1, 7, 255, 511, 65_535, 0x00FF_FFFF]
        for t in [UInt8(1), 127, 254, 255] {
            for p in payloads {
                let word = TaggedRouterWord.pack(tag: t, payload: p)
                #expect(TaggedRouterWord.unpackTag(word) == t)
                #expect(TaggedRouterWord.unpackPayload(word) == p)
            }
        }

        let floats: [Float] = [0.0, -0.0, 1.0, -3.1415927, 1e-38, 1e30, -.infinity, .infinity]
        for value in floats {
            let (lo, hi) = TaggedRouterWord.packFloat32Halves(tag: 255, value: value)
            #expect(TaggedRouterWord.unpackTag(lo) == 255)
            #expect(TaggedRouterWord.unpackTag(hi) == 255)
            let unpacked = TaggedRouterWord.unpackFloat32Halves(
                loPayload: TaggedRouterWord.unpackPayload(lo),
                hiPayload: TaggedRouterWord.unpackPayload(hi))
            #expect(unpacked.bitPattern == value.bitPattern)
        }
    }

    @Test("Poll aborts cleanly when abort_check triggers")
    func pollAbortSafety() {
        var mailbox = [UInt32](repeating: 0, count: 8)
        var payloads = [UInt32](repeating: 0, count: 8)
        let ok = mailbox.withUnsafeBufferPointer { mb in
            payloads.withUnsafeMutableBufferPointer { out in
                stowaway_poll_tagged_router(mb.baseAddress, 8, 1, out.baseAddress,
                                            { _ in 1 }, nil)
            }
        }
        #expect(ok == 0)
    }

    @Test("Live Metal single-CB GPU->CPU tagged atomic publish + MTLSharedEvent wakeup across tag wrap")
    func liveMetalSingleCBAtomicHandshakeAndTagWrap() throws {
        let ctx = try MetalContext()
        let moe = try MoE(context: ctx, topKExperts: 8)
        guard let slotEvent = ctx.device.makeSharedEvent() else {
            Issue.record("makeSharedEvent failed")
            return
        }

        let k = 8
        let numExperts = 16
        let wordCount = TaggedRouterWord.wordCount(
            topK: k, numExperts: numExperts, publishPrediction: true, publishTempo: true)
        guard let idxBuf = ctx.device.makeBuffer(length: k * 4, options: .storageModeShared),
              let predBuf = ctx.device.makeBuffer(length: k * 4, options: .storageModeShared),
              let weightBuf = ctx.device.makeBuffer(length: k * 2, options: .storageModeShared),
              let logitsBuf = ctx.device.makeBuffer(length: numExperts * 4, options: .storageModeShared),
              let mailbox = ctx.device.makeBuffer(length: wordCount * 4, options: .storageModeShared),
              let waitReached = ctx.device.makeBuffer(length: 4, options: .storageModeShared) else {
            Issue.record("buffer allocation failed")
            return
        }
        memset(mailbox.contents(), 0, mailbox.length)
        waitReached.contents().storeBytes(of: UInt32(0), as: UInt32.self)

        final class HandshakeBox: @unchecked Sendable {
            // unchecked-invariant: written only by worker before drain, read only after drain.
            let event: MTLSharedEvent
            var waitValue: UInt64 = 0
            var received: [UInt32] = []
            var pollOK = false
            init(event: MTLSharedEvent) { self.event = event }
        }
        let box = HandshakeBox(event: slotEvent)
        let boxPtr = Unmanaged.passUnretained(box).toOpaque()
        guard let worker = stowaway_single_cb_worker_create(
            boxPtr,
            { owner, _, payloads, count, ok in
                guard let owner else { return }
                let b = Unmanaged<HandshakeBox>.fromOpaque(owner).takeUnretainedValue()
                b.pollOK = (ok != 0)
                if let payloads, ok != 0 {
                    b.received = Array(UnsafeBufferPointer(start: payloads, count: Int(count)))
                }
                b.event.signaledValue = b.waitValue
            },
            nil) else {
            Issue.record("worker creation failed")
            return
        }
        defer { stowaway_single_cb_worker_destroy(worker) }
        #expect(stowaway_single_cb_worker_qos_applied(worker) == 1)

        // Test generation wrap-around: 254 -> 255 -> 1 on the SAME mailbox buffer!
        let testTags: [UInt8] = [254, 255, 1]
        for (step, tag) in testTags.enumerated() {
            let expectedIdx: [UInt32] = (0..<k).map { UInt32(($0 + step * 3) % numExperts) }
            let expectedPred: [UInt32] = (0..<k).map { UInt32((numExperts - 1 - $0 + step) % numExperts) }
            let expectedWeights: [Float16] = (0..<k).map { Float16(0.1 + Double($0 + step) * 0.05) }
            let expectedLogits: [Float] = (0..<numExperts).map { Float($0) * -0.375 + Float(step) }

            let idxPtr = idxBuf.contents().assumingMemoryBound(to: UInt32.self)
            let predPtr = predBuf.contents().assumingMemoryBound(to: UInt32.self)
            let wPtr = weightBuf.contents().assumingMemoryBound(to: Float16.self)
            let lPtr = logitsBuf.contents().assumingMemoryBound(to: Float.self)
            for i in 0..<k {
                idxPtr[i] = expectedIdx[i]
                predPtr[i] = expectedPred[i]
                wPtr[i] = expectedWeights[i]
            }
            for e in 0..<numExperts { lPtr[e] = expectedLogits[e] }

            let waitVal = UInt64(step + 1)
            box.waitValue = waitVal
            box.received = []
            box.pollOK = false

            guard let cb = ctx.queue.makeCommandBuffer() else {
                Issue.record("makeCommandBuffer failed")
                return
            }
            try moe.encodeTaggedRouterPublish(
                commandBuffer: cb,
                topKIndices: idxBuf,
                topKWeights: weightBuf,
                routerLogits: logitsBuf,
                predictionIndices: predBuf,
                mailbox: mailbox,
                tag: tag,
                topK: UInt32(k),
                numExperts: UInt32(numExperts),
                publishPrediction: true,
                publishTempo: true)
            try moe.encodeMarkWaitReached(commandBuffer: cb,
                                          waitReachedBuffer: waitReached,
                                          sequence: UInt32(tag))
            // GPU blocks inside THIS SAME CB until the pthread worker sees the
            // tagged atomic mailbox and advances `slotEvent`!
            cb.encodeWaitForEvent(slotEvent, value: waitVal)

            let mbPtr = UnsafePointer<UInt32>(mailbox.contents().assumingMemoryBound(to: UInt32.self))
            let seq = stowaway_single_cb_worker_enqueue(
                worker, 0, mbPtr, UInt32(wordCount), tag, nil)
            #expect(seq > 0)
            cb.commit()

            stowaway_single_cb_worker_drain(worker)
            cb.waitUntilCompleted()
            #expect(cb.error == nil)
            #expect(box.pollOK == true)
            #expect(box.received.count == wordCount)
            #expect(Array(box.received[0..<k]) == expectedIdx)
            #expect(Array(box.received[k..<(2 * k)]) == expectedPred)
            for i in 0..<k {
                let gotW = Float16(bitPattern: UInt16(truncatingIfNeeded: box.received[2 * k + i]))
                #expect(gotW.bitPattern == expectedWeights[i].bitPattern)
            }
            let lBase = 3 * k
            for e in 0..<numExperts {
                let gotL = TaggedRouterWord.unpackFloat32Halves(
                    loPayload: box.received[lBase + 2 * e],
                    hiPayload: box.received[lBase + 2 * e + 1])
                #expect(gotL.bitPattern == expectedLogits[e].bitPattern)
            }
        }
    }

    @Test func singleCBPrivateWeightsBufferPreservesExactFP16BitsWithoutTouchingSharedOutWeights() throws {
        let ctx = try MetalContext()
        let k = 8
        let byteCount = k * MemoryLayout<UInt16>.stride
        let sharedOut = try #require(ctx.device.makeBuffer(length: byteCount, options: .storageModeShared))
        let slotWeights = try #require(ctx.device.makeBuffer(length: byteCount, options: .storageModeShared))
        let sharedPtr = sharedOut.contents().bindMemory(to: UInt16.self, capacity: k)
        for i in 0..<k { sharedPtr[i] = Float16(0.125).bitPattern }

        let mailboxBits: [UInt16] = (0..<k).map { Float16(Float($0 + 1) * 0.0625).bitPattern }
        SingleCBMoEController.writeFP16WeightBits(mailboxBits, into: slotWeights)

        let slotPtr = slotWeights.contents().bindMemory(to: UInt16.self, capacity: k)
        for i in 0..<k {
            #expect(slotPtr[i] == mailboxBits[i])
            #expect(sharedPtr[i] == Float16(0.125).bitPattern)
        }
    }
}
