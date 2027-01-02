import Foundation
import Metal
import Testing
import StowawayFormat
import StowawayValidationSupport

@testable import Stowaway
@testable import StowawayCLICore

@Suite("Tempo Phase 3B selective exact rollback", .serialized)
struct TempoRollbackTests {
    @Test func flagsDefaultOffAndParse() throws {
        let prod = RuntimeConfiguration.production
        #expect(!prod.tempoMode)
        #expect(!prod.tempoRollback)
        #expect(prod.tempoRollbackP == RuntimeConfiguration.defaultTempoRollbackP)

        let cliDefault = try Args.parse(["--model", "m.gturbo", "--prompt", "hi"])
        #expect(!cliDefault.tempo)
        #expect(!cliDefault.tempoRollback)
        #expect(cliDefault.tempoRollbackP == nil)

        let cliOn = try Args.parse([
            "--model", "m.gturbo", "--prompt", "hi", "--tempo-rollback",
        ])
        #expect(cliOn.tempo)
        #expect(cliOn.tempoRollback)
        #expect(cliOn.tempoRollbackP == nil)

        let cliP = try Args.parse([
            "--model", "m.gturbo", "--prompt", "hi", "--tempo-rollback-p", "0.72",
        ])
        #expect(cliP.tempo)
        #expect(cliP.tempoRollback)
        #expect(cliP.tempoRollbackP == 0.72)

        for bad in ["0", "-0.1", "1.01", "nan", "inf"] {
            #expect(throws: ArgsError.invalidValue(flag: "--tempo-rollback-p", value: bad)) {
                _ = try Args.parse(["--model", "m.gturbo", "--prompt", "hi", "--tempo-rollback-p", bad])
            }
        }
    }

    @Test func samplerAndSoftmaxReportAccurateTop1Prob() throws {
        let ctx = try MetalContext()
        let vocab = 1024
        guard let logits = ctx.device.makeBuffer(length: vocab * MemoryLayout<Float16>.stride,
                                                 options: .storageModeShared),
              let probs = ctx.device.makeBuffer(length: vocab * MemoryLayout<Float16>.stride,
                                                options: .storageModeShared),
              let outToken = ctx.device.makeBuffer(length: MemoryLayout<UInt32>.stride,
                                                   options: .storageModeShared) else {
            throw ModelError.residentBufferWrapFailed
        }
        let ptr = logits.contents().bindMemory(to: Float16.self, capacity: vocab)
        for i in 0..<vocab { ptr[i] = Float16(0.0) }
        ptr[42] = Float16(7.0)
        ptr[99] = Float16(6.5)

        // Compute exact reference p_top1 in FP64.
        var maxL = -Double.infinity
        for i in 0..<vocab { maxL = max(maxL, Double(ptr[i])) }
        var sumExp = 0.0
        for i in 0..<vocab { sumExp += exp(Double(ptr[i]) - maxL) }
        let expectedPTop1 = Float(1.0 / sumExp)

        // Test both single-threadgroup and tiled softmax front-ends directly.
        let single = try LogitSoftcapSoftmax(context: ctx)
        let tiled = try LogitSoftcapSoftmaxTiled(context: ctx, vocab: vocab)
        guard let cb1 = ctx.queue.makeCommandBuffer(),
              let cb2 = ctx.queue.makeCommandBuffer() else {
            throw ModelError.residentBufferWrapFailed
        }
        try single.encode(commandBuffer: cb1, logits: logits, probs: probs, v: UInt32(vocab), softcap: 0)
        cb1.commit(); cb1.waitUntilCompleted()
        #expect(abs(single.top1Prob - expectedPTop1) < 1e-3,
                "single top1Prob=\(single.top1Prob) expected=\(expectedPTop1)")

        try tiled.encode(commandBuffer: cb2, logits: logits, probs: probs, v: UInt32(vocab), softcap: 0)
        cb2.commit(); cb2.waitUntilCompleted()
        #expect(abs(tiled.top1Prob - expectedPTop1) < 1e-3,
                "tiled top1Prob=\(tiled.top1Prob) expected=\(expectedPTop1)")

        // Test through Sampler (greedy and sampled).
        let sampler = try Sampler(context: ctx, vocab: vocab, logitSoftcap: 0)
        for temp: Float in [0.0, 0.6] {
            guard let cb = ctx.queue.makeCommandBuffer() else {
                throw ModelError.residentBufferWrapFailed
            }
            let cfg = GenerationConfig(maxNewTokens: 4, temperature: temp, topK: 20, topP: 0.95, seed: 7)
            _ = try sampler.sample(commandBuffer: cb, logits: logits, probs: probs,
                                   history: [], config: cfg, position: 0, outToken: outToken)
            cb.commit(); cb.waitUntilCompleted()
            #expect(sampler.lastRowHadFiniteLogit)
            #expect(abs(sampler.lastTop1Prob - expectedPTop1) < 1e-3,
                    "temp=\(temp) lastTop1Prob=\(sampler.lastTop1Prob) expected=\(expectedPTop1)")
        }
    }

    /// Full synthetic Qwen4 (GDN + PLE + QSA + KV + SingleCBMoEController):
    /// running Tempo with `--tempo-rollback-p 1.0` triggers rollback on every
    /// substituted decode token and must leave logits bit-for-bit identical to
    /// exact decode across multiple consecutive steps, without double-counting
    /// `tempoGhostRegret` or `totalTempoSubstitutions`.
    @Test func forcedRollbackMatchesExactDecodeBitForBit() async throws {
        let shape = Qwen4ExpSyntheticModel.qwen4At35BRatios(indexerBudget: 8)
        let dir = try await Qwen4ExpEndToEndTests.install(shape, tag: "tempo-rollback")
        defer { try? FileManager.default.removeItem(atPath: dir.deletingLastPathComponent().path) }
        let arch = try ArchConfig.resolved(forFamily: .qwen38flash, directoryURL: dir)
        let ctx = try MetalContext()
        let prompt: [Int32] = (0..<21).map { Int32(($0 * 53 + 7) % 1000 + 1) }
        let decodeTokens: [Int32] = [17, 401, 233, 902, 65, 118]
        let logits = try #require(ctx.device.makeBuffer(length: arch.vocabSize * 2,
                                                        options: .storageModeShared))
        let probs = try #require(ctx.device.makeBuffer(length: arch.vocabSize * 2,
                                                       options: .storageModeShared))
        let outToken = try #require(ctx.device.makeBuffer(length: MemoryLayout<UInt32>.stride,
                                                          options: .storageModeShared))
        let sampler = try Sampler(context: ctx, vocab: arch.vocabSize,
                                  logitSoftcap: Float(arch.finalLogitSoftcap))

        // 1. Exact baseline (Tempo off).
        let exactModel = try Model.load(directoryURL: dir, device: ctx.device, expecting: arch,
                                        streamingMode: .pread(slotCount: 64))
        let exactRunner = try RealForwardRunner(
            model: exactModel, context: ctx, maxContext: 128, slots: 1,
            runtimeConfiguration: try RuntimeConfiguration(forceLogitsHead: true, tempoMode: false))
        exactRunner.predictivePrefetch = nil
        exactRunner.reset()
        _ = try await exactRunner.prefillChunked(
            tokens: prompt[...], startPosition: 0, outputMode: .logits,
            config: .production(chunkTokens: 16), into: logits, onProgress: { _ in })
        var exactLogits: [[UInt32]] = []
        for (i, tok) in decodeTokens.enumerated() {
            try await exactRunner.produce(token: tok, position: prompt.count + i, into: logits)
            exactLogits.append(Fp16Buffer.read(logits, count: arch.vocabSize).map(\.bitPattern))
        }

        // 2. Tempo ON + Rollback ON at p=1.0 (every substituted token rolls back).
        let rbModel = try Model.load(directoryURL: dir, device: ctx.device, expecting: arch,
                                     streamingMode: .pread(slotCount: 64))
        let rbRunner = try RealForwardRunner(
            model: rbModel, context: ctx, maxContext: 128, slots: 1,
            runtimeConfiguration: try RuntimeConfiguration(
                forceLogitsHead: true,
                tempoMode: true,
                tempoBudget: 1e30,
                tempoRollback: true,
                tempoRollbackP: 1.0))
        rbRunner.predictivePrefetch = nil
        #expect(rbRunner.isTempoRollbackActive)
        #expect(!rbRunner.usesFusedGreedyHead)

        rbRunner.reset()
        _ = try await rbRunner.prefillChunked(
            tokens: prompt[...], startPosition: 0, outputMode: .logits,
            config: .production(chunkTokens: 16), into: logits, onProgress: { _ in })

        func sampleSync(_ sampler: Sampler, logits: MTLBuffer, probs: MTLBuffer,
                        config: GenerationConfig, position: Int, outToken: MTLBuffer) throws -> Float {
            guard let cb = ctx.queue.makeCommandBuffer() else {
                throw ModelError.residentBufferWrapFailed
            }
            _ = try sampler.sample(commandBuffer: cb, logits: logits, probs: probs,
                                   history: [], config: config, position: position, outToken: outToken)
            cb.commit()
            cb.waitUntilCompleted()
            return sampler.lastTop1Prob
        }

        let sampleCfg = GenerationConfig(maxNewTokens: 8, temperature: 0, topK: 20, topP: 0.95)
        var rolledBackCount = 0
        for (i, tok) in decodeTokens.enumerated() {
            let pos = prompt.count + i
            try await rbRunner.produce(token: tok, position: pos, into: logits)
            let pTop1 = try sampleSync(sampler, logits: logits, probs: probs,
                                       config: sampleCfg, position: i, outToken: outToken)
            #expect(pTop1 > 0 && pTop1 < 1.0)
            if rbRunner.shouldRollbackLastTempoToken(top1Prob: pTop1) {
                #expect(rbRunner.lastTokenTempoSubstitutions > 0)
                #expect(rbRunner.lastTokenTempoTotalRegret >= 0)
                try await rbRunner.rollbackAndReproduceExact(
                    token: tok, position: pos, slot: 0, into: logits)
                rolledBackCount += 1
            }
            let got = Fp16Buffer.read(logits, count: arch.vocabSize).map(\.bitPattern)
            let differing = zip(got, exactLogits[i]).filter { $0 != $1 }.count
            #expect(differing == 0, "step \(i): rolled-back exact logits differ in \(differing) entries")
        }
        #expect(rolledBackCount > 0, "expected Tempo stand-ins to trigger rollback at p=1.0")
        #expect(rbRunner.totalTempoRollbacks == UInt64(rolledBackCount))
        #expect(rbRunner.totalTempoSubstitutions == 0,
                "rolled-back steps must revert committed stand-in counts")

        // 3. Very small threshold (1e-6) must NOT trigger rollback even when stand-ins occur.
        let lowPModel = try Model.load(directoryURL: dir, device: ctx.device, expecting: arch,
                                       streamingMode: .pread(slotCount: 64))
        let lowPRunner = try RealForwardRunner(
            model: lowPModel, context: ctx, maxContext: 128, slots: 1,
            runtimeConfiguration: try RuntimeConfiguration(
                forceLogitsHead: true,
                tempoMode: true,
                tempoBudget: 1e30,
                tempoRollback: true,
                tempoRollbackP: 1e-6))
        lowPRunner.predictivePrefetch = nil
        lowPRunner.reset()
        _ = try await lowPRunner.prefillChunked(
            tokens: prompt[...], startPosition: 0, outputMode: .logits,
            config: .production(chunkTokens: 16), into: logits, onProgress: { _ in })
        try await lowPRunner.produce(token: decodeTokens[0], position: prompt.count, into: logits)
        #expect(lowPRunner.lastTokenTempoSubstitutions > 0)
        #expect(!lowPRunner.shouldRollbackLastTempoToken(top1Prob: 0.5))
        #expect(lowPRunner.totalTempoRollbackCandidates == 1)
        #expect(lowPRunner.totalTempoRollbacks == 0)
    }
}
