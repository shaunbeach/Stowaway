import Foundation
import Testing

@testable import Stowaway
@testable import StowawayServerCore

/// `--ram-budget` names a target for the whole server. The parser only turns
/// away values no install can meet; each model's own floor (its weights plus
/// the smallest cache that holds one token's experts) is checked at load, and a
/// small target above it gives up the parts the user did not name first.
@Suite struct ServerRamTargetTests {
    @Test func refusesATargetNoInstallCanMeet() {
        for tiny in ["512M", "0.5G", "1000000"] {
            #expect(throws: ServerArgumentError.self) {
                try ServerArguments.parse(["--model", "/m", "--ram-budget", tiny],
                                          environment: [:])
            }
        }
    }

    @Test func acceptsSmallTargetsForTheModelToCheck() throws {
        for accepted in ["1G", "2G", "2.5G", "4G", "4GiB", "8G", "16G", "32G"] {
            let arguments = try ServerArguments.parse(
                ["--model", "/m", "--ram-budget", accepted], environment: [:])
            #expect(arguments.expertCacheBudgetBytes
                    == RuntimeConfiguration.parseBudgetBytes(accepted))
        }
    }

    /// The prompt cache's RAM tier may shrink under a target only when its size
    /// came from the target's default.
    @Test func onlyADefaultPromptCacheSizeIsAdjustable() throws {
        let target = try ServerArguments.parse(["--model", "/m", "--ram-budget", "3G"],
                                               environment: [:])
        #expect(target.promptCacheRAMIsAdjustable)
        let named = try ServerArguments.parse(
            ["--model", "/m", "--ram-budget", "3G", "--prompt-cache-memory-mib", "256"],
            environment: [:])
        #expect(!named.promptCacheRAMIsAdjustable)
        let plain = try ServerArguments.parse(["--model", "/m"], environment: [:])
        #expect(!plain.promptCacheRAMIsAdjustable)
    }

    /// Under a target the prompt cache's RAM tier is counted, so its default
    /// halves unless named; and the K/V the target plans for covers an explicit
    /// --max-context (else the session's 32k default).
    @Test func aTargetCountsThePromptCacheAndTheNamedContext() throws {
        let plain = try ServerArguments.parse(["--model", "/m"], environment: [:])
        #expect(plain.promptCacheMemoryMiB == ServerArguments.defaultPromptCacheMemoryMiB)
        #expect(plain.ramCoveredContext == nil)

        let target = try ServerArguments.parse(["--model", "/m", "--ram-budget", "7G"],
                                               environment: [:])
        #expect(target.promptCacheMemoryMiB == ServerArguments.ramTargetPromptCacheMemoryMiB)
        #expect(target.ramCoveredContext == nil)

        let named = try ServerArguments.parse(
            ["--model", "/m", "--ram-budget", "7G", "--prompt-cache-memory-mib", "1024",
             "--max-context", "131072"], environment: [:])
        #expect(named.promptCacheMemoryMiB == 1_024)
        #expect(named.ramCoveredContext == 131_072)
    }

    /// The vision weights a target sets aside: a named mmproj file's size, a
    /// Gemma pack directory's total, nothing without a source.
    @Test func plannedVisionBytesComeFromTheFiles() throws {
        let fileManager = FileManager.default
        let root = fileManager.temporaryDirectory.appendingPathComponent("vision-plan-\(UUID().uuidString)")
        try fileManager.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? fileManager.removeItem(at: root) }
        let mmproj = root.appendingPathComponent("m.gguf")
        try Data(count: 1_000).write(to: mmproj)
        let pack = root.appendingPathComponent("g.vision.gturbo")
        try fileManager.createDirectory(at: pack, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: pack.appendingPathComponent("manifest.json"))
        try Data(count: 3_000).write(to: pack.appendingPathComponent("weights.bin"))
        func planned(_ url: URL?) -> Int {
            ServerVision.plannedResidentBytes(
                options: url.map { ServerVisionOptions(source: .file($0)) },
                modelID: "m", install: root)
        }
        #expect(planned(mmproj) == 1_000)
        #expect(planned(pack) == 3_002)
        #expect(planned(nil) == 0)
    }

    // MARK: per-model floor

    private static let gib = 1 << 30
    private static let mib = 1 << 20

    /// Ornith-shaped numbers: 1.29 GiB weights + 0.5 GiB runtime, 8 slots of
    /// 67.5 MiB, and 10 KiB of K/V a token.
    private static func inputs(target: Int, promptCache: Int = 512 << 20,
                               adjustable: Bool = true, context: Int = 32_768,
                               explicitContext: Bool = false,
                               chunk: Int = 1_024, explicitChunk: Bool = false,
                               vision: Int = 0) -> RAMTargetPlan.Inputs {
        RAMTargetPlan.Inputs(
            targetBytes: target,
            residentFloorBytes: Int(1.79 * Double(gib)),
            visionBytes: vision,
            cachePerSlotBytes: 67.5 * Double(mib),
            minimumSlots: 8,
            coveredContextTokens: context,
            coveredContextIsExplicit: explicitContext,
            promptCacheRAMBytes: promptCache,
            promptCacheRAMIsAdjustable: adjustable,
            prefillChunkTokens: chunk,
            prefillChunkIsExplicit: explicitChunk,
            prefillScratchBytes: { $0 * 131_072 },
            kvBytes: { tokens, _ in tokens * 10_240 })
    }

    @Test func aRoomyTargetChangesNothing() throws {
        let plan = try #require(RAMTargetPlan.plan(Self.inputs(target: 8 * Self.gib)))
        #expect(plan.adjustments.isEmpty)
        #expect(plan.promptCacheRAMBytes == 512 << 20)
        #expect(plan.coveredContextTokens == 32_768)
        #expect(plan.cacheBytes == 8 * Self.gib - Int(1.79 * Double(Self.gib))
                - 1_024 * 131_072 - 32_768 * 10_240 - (512 << 20))
    }

    /// The prompt cache's RAM tier goes first, through 256 MiB to off.
    @Test func aSmallTargetGivesUpThePromptCacheFirst() throws {
        let mid = try #require(RAMTargetPlan.plan(Self.inputs(target: Int(3.1 * Double(Self.gib)))))
        #expect(mid.promptCacheRAMBytes == 256 << 20)
        #expect(mid.coveredContextTokens == 32_768)
        let low = try #require(RAMTargetPlan.plan(Self.inputs(target: Int(2.8 * Double(Self.gib)))))
        #expect(low.promptCacheRAMBytes == 0)
        #expect(low.coveredContextTokens == 32_768)
        #expect(low.cacheBytes >= 8 * Int(67.5 * Double(Self.mib)))
    }

    /// Then the conversation the K/V is planned for halves, down to 8,192.
    @Test func thenThePlannedContextShrinks() throws {
        let plan = try #require(RAMTargetPlan.plan(Self.inputs(target: Int(2.6 * Double(Self.gib)))))
        #expect(plan.promptCacheRAMBytes == 0)
        #expect(plan.coveredContextTokens < 32_768)
        #expect(plan.coveredContextTokens >= RAMTargetPlan.minimumCoveredContextTokens)
        #expect(plan.adjustments.count == 2)
        #expect(plan.cacheBytes >= 8 * Int(67.5 * Double(Self.mib)))
    }

    /// The prefill chunk steps down before the planned context does, and a
    /// chunk the user named stays.
    @Test func thePrefillChunkStepsDownBeforeTheContext() throws {
        let plan = try #require(RAMTargetPlan.plan(
            Self.inputs(target: 3 * Self.gib, chunk: 4_096)))
        #expect(plan.promptCacheRAMBytes == 0)
        #expect(plan.prefillChunkTokens == 2_048)
        #expect(plan.prefillScratchBytes == 2_048 * 131_072)
        #expect(plan.coveredContextTokens == 32_768)
        let named = try #require(RAMTargetPlan.plan(
            Self.inputs(target: 3 * Self.gib, chunk: 4_096, explicitChunk: true)))
        #expect(named.prefillChunkTokens == 4_096)
        #expect(named.coveredContextTokens < 32_768)
    }

    /// Below everything at its minimum the target is refused, with the floor.
    @Test func belowTheFloorIsRefused() {
        let tiny = Self.inputs(target: 2 * Self.gib)
        #expect(RAMTargetPlan.plan(tiny) == nil)
        let floor = RAMTargetPlan.floorBytes(tiny)
        #expect(floor == Int(1.79 * Double(Self.gib)) + 8 * Int(67.5 * Double(Self.mib))
                + 1_024 * 131_072 + 8_192 * 10_240)
        #expect(RAMTargetPlan.plan(Self.inputs(target: floor)) != nil)
        do {
            _ = try ServerModelSession.planRAMTarget(tiny, modelID: "ornith")
            Issue.record("2G should have been refused")
        } catch {
            let text = "\(error)"
            #expect(text.contains("ornith's floor of 2.52G"), "\(text)")
            #expect(text.contains("8-slot minimum cache"), "\(text)")
        }
    }

    /// Sizes the user named do not shrink, and they count toward the floor.
    @Test func namedSizesAreKept() {
        let named = Self.inputs(target: Int(2.8 * Double(Self.gib)), adjustable: false)
        #expect(RAMTargetPlan.plan(named) == nil)
        #expect(RAMTargetPlan.floorBytes(named) > RAMTargetPlan.floorBytes(Self.inputs(target: 0)))
        let context = Self.inputs(target: Int(2.6 * Double(Self.gib)), explicitContext: true)
        #expect(RAMTargetPlan.plan(context) == nil)
    }

    /// The smallest cache holds one token's experts: 4 slots for top-4 LFM2,
    /// 8 for top-8, 10 for Qwen3.8's top-10 (with step-1 rungs).
    @Test func theMinimumCacheFollowsTopK() {
        #expect(RuntimeConfiguration.minimumExpertCacheSlots(topK: 4) == 4)
        #expect(RuntimeConfiguration.minimumExpertCacheSlots(topK: 8) == 8)
        #expect(RuntimeConfiguration.minimumExpertCacheSlots(topK: 10) == 10)
        #expect(RuntimeConfiguration.expertCacheSlotsFitting(
            expertStrideBytes: 1 << 20, layers: 10, cacheBytes: 50 << 20, minimumSlots: 4) == 5)
        #expect(RuntimeConfiguration.expertCacheSlotsFitting(
            expertStrideBytes: 1 << 20, layers: 10, cacheBytes: 50 << 20, minimumSlots: 10) == 10)
        #expect(RuntimeConfiguration.expertCacheSlotsFitting(
            expertStrideBytes: 1 << 20, layers: 10, cacheBytes: 250 << 20, minimumSlots: 8) == 25)
    }
}
