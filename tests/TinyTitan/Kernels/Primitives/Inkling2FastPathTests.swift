import Metal
import Testing
@testable import TinyTitan

@Suite("Inkling2 Fast-Path & Batched Controller Bit-Identity")
struct Inkling2FastPathTests {
    private static func makeHalfBuffer(_ device: MTLDevice, _ values: [Float]) throws -> MTLBuffer {
        let halves = values.map { Float16($0) }
        guard let buf = device.makeBuffer(
            bytes: halves, length: halves.count * MemoryLayout<Float16>.stride,
            options: .storageModeShared) else {
            throw MetalError.bufferAllocationFailed("test half buffer")
        }
        return buf
    }

    private static func makeBF16Buffer(_ device: MTLDevice, _ values: [Float]) throws -> MTLBuffer {
        let bf16 = values.map { UInt16(truncatingIfNeeded: $0.bitPattern >> 16) }
        guard let buf = device.makeBuffer(
            bytes: bf16, length: bf16.count * MemoryLayout<UInt16>.stride,
            options: .storageModeShared) else {
            throw MetalError.bufferAllocationFailed("test bf16 buffer")
        }
        return buf
    }

    private static func readU16(_ buf: MTLBuffer, count: Int) -> [UInt16] {
        let p = buf.contents().bindMemory(to: UInt16.self, capacity: count)
        return (0..<count).map { p[$0] }
    }

    @Test("Batched 3-role controller + 3-way RMSNorm is bit-identical (sliding and full)")
    func batchedControllerMatchesReference() throws {
        let ctx = try MetalContext()
        let ctrl = try Inkling2Controller(context: ctx)
        let rms = try RMSNorm(context: ctx)
        let d = 256
        let dBytes = d * MemoryLayout<Float16>.stride

        func gen(_ n: Int, seed: UInt64) -> [Float] {
            var s = seed
            return (0..<n).map { _ in
                s = s &* 6364136223846793005 &+ 1442695040888963407
                return Float(Int64(bitPattern: s) >> 40) / Float(1 << 24)
            }
        }

        for isFull in [false, true] {
            let curData = gen(3 * d, seed: isFull ? 101 : 202)
            let msgData = gen(3 * d, seed: 303)
            let downBufs = try (0..<3).map { try Self.makeBF16Buffer(ctx.device, gen(64 * 2 * d, seed: UInt64(10 + $0))) }
            let gainBufs = try (0..<3).map { try Self.makeBF16Buffer(ctx.device, gen(d * 64, seed: UInt64(20 + $0))) }
            let forgetBufs = try (0..<3).map { try Self.makeBF16Buffer(ctx.device, gen(d * 64, seed: UInt64(30 + $0))) }
            let normBufs = try (0..<3).map { try Self.makeBF16Buffer(ctx.device, gen(d, seed: UInt64(40 + $0)).map { $0 + 1.0 }) }
            let msgBuf = try Self.makeHalfBuffer(ctx.device, msgData)

            // Reference path
            let refCur = try Self.makeHalfBuffer(ctx.device, curData)
            let refOuts = try (0..<3).map { _ in try Self.makeHalfBuffer(ctx.device, [Float](repeating: 0, count: d)) }
            let refGate = try Self.makeHalfBuffer(ctx.device, [Float](repeating: 0, count: 64))
            let refCB = try #require(ctx.queue.makeCommandBuffer())
            for r in 0..<3 {
                let msgOff = r * dBytes
                if isFull {
                    let curOff = r * dBytes
                    try ctrl.encodeFused(commandBuffer: refCB, cur: refCur, curOffset: curOff,
                                         message: msgBuf, messageOffset: msgOff,
                                         downWeight: downBufs[r], gainWeight: gainBufs[r],
                                         forgetWeight: forgetBufs[r], gateOut: refGate, d: UInt32(d))
                    try rms.encodeBF16W(commandBuffer: refCB, x: refCur, xOffset: curOff,
                                        weight: normBufs[r], out: refOuts[r], d: UInt32(d), eps: 1e-6)
                } else {
                    let blit = try #require(refCB.makeBlitCommandEncoder())
                    blit.copy(from: refCur, sourceOffset: 0, to: refOuts[r], destinationOffset: 0, size: dBytes)
                    blit.endEncoding()
                    try ctrl.encodeFused(commandBuffer: refCB, cur: refOuts[r], curOffset: 0,
                                         message: msgBuf, messageOffset: msgOff,
                                         downWeight: downBufs[r], gainWeight: gainBufs[r],
                                         forgetWeight: forgetBufs[r], gateOut: refGate, d: UInt32(d))
                    try rms.encodeBF16W(commandBuffer: refCB, x: refOuts[r],
                                        weight: normBufs[0], out: refOuts[r], d: UInt32(d), eps: 1e-6)
                }
            }
            refCB.commit()
            refCB.waitUntilCompleted()

            // Batched path
            let batCur = try Self.makeHalfBuffer(ctx.device, curData)
            let batOuts = try (0..<3).map { _ in try Self.makeHalfBuffer(ctx.device, [Float](repeating: 0, count: d)) }
            let batGate = try Self.makeHalfBuffer(ctx.device, [Float](repeating: 0, count: 3 * 64))
            let rmsScratch = try #require(ctx.device.makeBuffer(length: 6 * MemoryLayout<Float>.stride, options: .storageModeShared))
            let batCB = try #require(ctx.queue.makeCommandBuffer())
            let enc = try #require(batCB.makeComputeCommandEncoder())
            ctrl.encodeBatch3Into(
                encoder: enc, cur: batCur, message: msgBuf,
                down0: downBufs[0], down1: downBufs[1], down2: downBufs[2],
                gain0: gainBufs[0], gain1: gainBufs[1], gain2: gainBufs[2],
                forget0: forgetBufs[0], forget1: forgetBufs[1], forget2: forgetBufs[2],
                rmsScratch: rmsScratch, gateOut: batGate,
                out0: batOuts[0], out1: batOuts[1], out2: batOuts[2],
                d: UInt32(d), isFull: isFull)
            let w1 = isFull ? normBufs[1] : normBufs[0]
            let w2 = isFull ? normBufs[2] : normBufs[0]
            rms.encodeBF16W3(encoder: enc,
                             x0: batOuts[0], x1: batOuts[1], x2: batOuts[2],
                             w0: normBufs[0], w1: w1, w2: w2,
                             out0: batOuts[0], out1: batOuts[1], out2: batOuts[2],
                             d: UInt32(d), eps: 1e-6)
            enc.endEncoding()
            batCB.commit()
            batCB.waitUntilCompleted()

            for r in 0..<3 {
                #expect(Self.readU16(batOuts[r], count: d) == Self.readU16(refOuts[r], count: d),
                        "Mismatch on role \(r), isFull=\(isFull)")
            }
        }
    }

    @Test("Gated fused SConv+residualAdd matches separate kernels and skips cleanly on status=2")
    func gatedSConvAddMatchesReference() throws {
        let ctx = try MetalContext()
        let sconv = try Inkling2SConv(context: ctx)
        let elem = try Elementwise(context: ctx)
        let c = 256
        let xVals = (0..<c).map { Float($0 % 17 - 8) * 0.125 }
        let wVals = (0..<(c * 4)).map { Float(($0 * 7) % 19 - 9) * 0.05 }
        let hVals = (0..<c).map { Float($0 % 13 - 6) * 0.25 }
        let sVals = (0..<(3 * c)).map { Float($0 % 11 - 5) * 0.1 }

        let refX = try Self.makeHalfBuffer(ctx.device, xVals)
        let wBuf = try Self.makeBF16Buffer(ctx.device, wVals)
        let refH = try Self.makeHalfBuffer(ctx.device, hVals)
        let refS = try #require(ctx.device.makeBuffer(bytes: sVals, length: sVals.count * 4, options: .storageModeShared))
        let cb1 = try #require(ctx.queue.makeCommandBuffer())
        try sconv.encode(commandBuffer: cb1, x: refX, weight: wBuf, state: refS, channels: UInt32(c))
        try elem.encodeResidualAdd(commandBuffer: cb1, hidden: refH, delta: refX, count: c)
        cb1.commit()
        cb1.waitUntilCompleted()

        // Ready (status = 1) -> bit-identical
        let fastX = try Self.makeHalfBuffer(ctx.device, xVals)
        let fastH = try Self.makeHalfBuffer(ctx.device, hVals)
        let fastS = try #require(ctx.device.makeBuffer(bytes: sVals, length: sVals.count * 4, options: .storageModeShared))
        let statusBuf = try #require(ctx.device.makeBuffer(length: 4, options: .storageModeShared))
        statusBuf.contents().storeBytes(of: UInt32(1), as: UInt32.self)
        let cb2 = try #require(ctx.queue.makeCommandBuffer())
        try sconv.encodeStaticAddGated(commandBuffer: cb2, x: fastX, weight: wBuf,
                                       state: fastS, hidden: fastH, ioStatus: statusBuf, channels: UInt32(c))
        cb2.commit()
        cb2.waitUntilCompleted()
        #expect(Self.readU16(fastH, count: c) == Self.readU16(refH, count: c))
        let refSPtr = refS.contents().bindMemory(to: UInt32.self, capacity: 3 * c)
        let fastSPtr = fastS.contents().bindMemory(to: UInt32.self, capacity: 3 * c)
        #expect((0..<(3 * c)).allSatisfy { refSPtr[$0] == fastSPtr[$0] })

        // Skip (status = 2) -> untouched
        let skipH = try Self.makeHalfBuffer(ctx.device, hVals)
        let skipS = try #require(ctx.device.makeBuffer(bytes: sVals, length: sVals.count * 4, options: .storageModeShared))
        let origH = Self.readU16(skipH, count: c)
        statusBuf.contents().storeBytes(of: UInt32(2), as: UInt32.self)
        let cb3 = try #require(ctx.queue.makeCommandBuffer())
        try sconv.encodeStaticAddGated(commandBuffer: cb3, x: fastX, weight: wBuf,
                                       state: skipS, hidden: skipH, ioStatus: statusBuf, channels: UInt32(c))
        cb3.commit()
        cb3.waitUntilCompleted()
        #expect(Self.readU16(skipH, count: c) == origH)
        let skipSPtr = skipS.contents().bindMemory(to: Float.self, capacity: 3 * c)
        #expect((0..<(3 * c)).allSatisfy { skipSPtr[$0] == sVals[$0] })
    }

    @Test("moe_gpu_select_experts matches HotRodPlan and MTLArgumentEncoder GPU addresses")
    func gpuSelectMatchesHotRodPlanAndArgBuffer() throws {
        let ctx = try MetalContext()
        let moe = try MoE(context: ctx, eventGatedIO: true,
                          specializedD: 256, specializedF: 128,
                          specializedNumExperts: 128, topKExperts: 8)
        let n = 128
        let k = 8
        let slotCount = 16
        let slotBufs = try (0..<slotCount).map { _ in
            try #require(ctx.device.makeBuffer(length: 4096, options: .storageModeShared))
        }
        let slotAddrs = slotBufs.map(\.gpuAddress)
        let slotAddrBuf = try #require(ctx.device.makeBuffer(
            bytes: slotAddrs, length: slotCount * MemoryLayout<UInt64>.stride, options: .storageModeShared))

        var residency = [ExpertResidencyEntry](repeating: ExpertResidencyEntry(), count: n)
        let residentIDs = [0, 3, 5, 8, 12, 19, 25, 31, 42, 55, 63, 77, 88, 99, 110, 120]
        var residentMask = [Bool](repeating: false, count: n)
        for (slot, exp) in residentIDs.enumerated() {
            residency[exp] = ExpertResidencyEntry(slot: UInt32(slot), state: ExpertResidencyEntry.resident, generation: 1)
            residentMask[exp] = true
        }
        let resBuf = try #require(ctx.device.makeBuffer(
            bytes: residency, length: n * MemoryLayout<ExpertResidencyEntry>.stride, options: .storageModeShared))

        // Top-8 picks: rank 0 (3) resident, rank 1 (4) missing, rank 2 (8) resident, rank 3 (15) missing, rest resident
        let topK: [UInt32] = [3, 4, 8, 15, 25, 42, 77, 99]
        let weightsF: [Float] = [0.40, 0.18, 0.14, 0.10, 0.07, 0.05, 0.04, 0.02]
        let weightsH = weightsF.map { Float16($0) }
        let logits = (0..<n).map { Float($0 % 23 - 11) * 0.25 }
        let biases = (0..<n).map { Float(($0 * 5) % 17 - 12) * 0.04 }

        let idxBuf = try #require(ctx.device.makeBuffer(bytes: topK, length: k * 4, options: .storageModeShared))
        let wBuf = try #require(ctx.device.makeBuffer(bytes: weightsH, length: k * 2, options: .storageModeShared))
        let logitBuf = try #require(ctx.device.makeBuffer(bytes: logits, length: n * 4, options: .storageModeShared))
        let biasBuf = try #require(ctx.device.makeBuffer(bytes: biases, length: n * 4, options: .storageModeShared))
        let regretBuf = try #require(ctx.device.makeBuffer(length: n * 4, options: .storageModeShared))
        let argBuf = try #require(moe.makeEmptyRoutedArgumentBuffer(device: ctx.device))
        let statusBuf = try #require(ctx.device.makeBuffer(length: 4, options: .storageModeShared))
        let outBuf = try #require(ctx.device.makeBuffer(length: (k + 1) * 4, options: .storageModeShared))

        // 1. HotRod OFF with missing experts -> status == 2 (fallback)
        memset(regretBuf.contents(), 0, n * 4)
        let cbOff = try #require(ctx.queue.makeCommandBuffer())
        try moe.encodeGPUSelectExperts(
            commandBuffer: cbOff, topKIndices: idxBuf, topKWeights: wBuf,
            routerLogits: logitBuf, selectionBias: biasBuf,
            residencyTable: resBuf, slotAddresses: slotAddrBuf, ghostRegret: regretBuf,
            routedArgOut: argBuf, ioStatusOut: statusBuf, selectedOut: outBuf,
            params: MoE.GPUSelectParams(
                numExperts: UInt32(n), topK: UInt32(k), slotCount: UInt32(slotCount),
                minRank: 1, hotrodEnabled: 0, sigmoidBiasMode: 0,
                knapsackEnabled: 1, regretPromote: 1, budget: 2.0,
                cliffMultiplier: 1.35, layerCapMultiplier: 2.5, hardRegretMult: 4.0, regretDecay: 0.985))
        cbOff.commit()
        cbOff.waitUntilCompleted()
        #expect(statusBuf.contents().load(as: UInt32.self) == 2)

        // 2. HotRod ON with sigmoid_bias_mode = 2 (both), matching CPU HotRodPlan
        memset(regretBuf.contents(), 0, n * 4)
        let cpuDecision = HotRodPlan.applyStandInsKnapsack(
            experts: topK.map(Int.init),
            weight: { Float(weightsH[$0]) },
            logit: { logits[$0] },
            isAvailable: { residentMask[$0] },
            expertCount: n, minRank: 1, budget: 1.4,
            ghostRegret: [Float](repeating: 0, count: n),
            selectionBias: { biases[$0] }, costUsesSelectionBias: true)
        #expect(cpuDecision.keptMissExperts.isEmpty)

        let cbOn = try #require(ctx.queue.makeCommandBuffer())
        try moe.encodeGPUSelectExperts(
            commandBuffer: cbOn, topKIndices: idxBuf, topKWeights: wBuf,
            routerLogits: logitBuf, selectionBias: biasBuf,
            residencyTable: resBuf, slotAddresses: slotAddrBuf, ghostRegret: regretBuf,
            routedArgOut: argBuf, ioStatusOut: statusBuf, selectedOut: outBuf,
            params: MoE.GPUSelectParams(
                numExperts: UInt32(n), topK: UInt32(k), slotCount: UInt32(slotCount),
                minRank: 1, hotrodEnabled: 1, sigmoidBiasMode: 2,
                knapsackEnabled: 1, regretPromote: 1, budget: 1.4,
                cliffMultiplier: 1.35, layerCapMultiplier: 2.5, hardRegretMult: 4.0, regretDecay: 0.985))
        cbOn.commit()
        cbOn.waitUntilCompleted()

        #expect(statusBuf.contents().load(as: UInt32.self) == 1)
        let outPtr = outBuf.contents().bindMemory(to: UInt32.self, capacity: k + 1)
        let gpuSelected = (0..<k).map { Int(outPtr[$0]) }
        #expect(gpuSelected == cpuDecision.experts)
        #expect(Int(outPtr[k]) == cpuDecision.substitutions)

        // Verify routedArgOut bytes match MTLArgumentEncoder bit-for-bit!
        let refBlobs = cpuDecision.experts.map { slotBufs[Int(residency[$0].slot)] }
        let refArg = try #require(moe.makeRoutedArgumentBuffer(routedBlobs: refBlobs, topK: UInt32(k)))
        let gpuArgPtr = argBuf.contents().bindMemory(to: UInt64.self, capacity: k)
        let refArgPtr = refArg.contents().bindMemory(to: UInt64.self, capacity: k)
        for i in 0..<k {
            #expect(gpuArgPtr[i] == refArgPtr[i], "Arg buffer pointer mismatch at rank \(i)")
        }

        // 3. HotRod budget == 0 with regretPromote enabled must allow an exact zero-gap tie.
        // Set missing experts 4 and 15 to tie resident experts 0 and 5 on raw logit (mode 0).
        var tieLogits = [Float](repeating: -10.0, count: n)
        for e in residentIDs { tieLogits[e] = -5.0 }
        tieLogits[3] = 5.0
        tieLogits[4] = 4.0; tieLogits[0] = 4.0
        tieLogits[15] = 3.0; tieLogits[5] = 3.0
        let tieLogitBuf = try #require(ctx.device.makeBuffer(
            bytes: tieLogits, length: n * 4, options: .storageModeShared))
        memset(regretBuf.contents(), 0, n * 4)
        let cbZero = try #require(ctx.queue.makeCommandBuffer())
        try moe.encodeGPUSelectExperts(
            commandBuffer: cbZero, topKIndices: idxBuf, topKWeights: wBuf,
            routerLogits: tieLogitBuf, selectionBias: biasBuf,
            residencyTable: resBuf, slotAddresses: slotAddrBuf, ghostRegret: regretBuf,
            routedArgOut: argBuf, ioStatusOut: statusBuf, selectedOut: outBuf,
            params: MoE.GPUSelectParams(
                numExperts: UInt32(n), topK: UInt32(k), slotCount: UInt32(slotCount),
                minRank: 1, hotrodEnabled: 1, sigmoidBiasMode: 0,
                knapsackEnabled: 1, regretPromote: 1, budget: 0.0,
                cliffMultiplier: 1.35, layerCapMultiplier: 2.5, hardRegretMult: 4.0, regretDecay: 0.985))
        cbZero.commit()
        cbZero.waitUntilCompleted()
        #expect(statusBuf.contents().load(as: UInt32.self) == 1)
        #expect(Int(outPtr[k]) == 2)
    }
}
