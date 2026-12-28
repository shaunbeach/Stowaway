import Foundation
import Testing
@testable import TinyTitan

/// User-saved named slot layouts (`~/.tinytitan/slot-layouts/<name>.json`),
/// loaded via `--slot-layout <name>` or `TINYTITAN_SLOT_LAYOUT=<name>`.
@Suite struct NamedSlotLayoutTests {
    private func makeTempDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("NamedSlotLayoutTests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func write(_ layout: NamedSlotLayout, into dir: URL, filename: String? = nil) throws -> URL {
        let url = dir.appendingPathComponent(filename ?? "\(layout.name).json")
        let data = try JSONEncoder().encode(layout)
        try data.write(to: url)
        return url
    }

    @Test func loadsSavedLayoutByNameAndScalesWithinByteBudget() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let saved = NamedSlotLayout(
            name: "cpp-code",
            modelID: "qwen4-35b-a3b",
            numLayers: 4,
            referenceBase: 96,
            floorSlots: 48,
            slots: [128, 112, 80, 64])
        _ = try write(saved, into: dir)

        // Exact match at reference_base with matching model stem.
        let exact = try NamedSlotLayout.resolve(
            override: "cpp-code",
            environment: [:],
            modelID: "qwen4-35b-a3b-ud-q4_k_m",
            family: .qwen38flash,
            weightBits: 4,
            baseSlots: 96,
            slotBytes: [2, 2, 3, 3],
            minimumSlots: 8,
            maxPerLayer: 256,
            elasticSlots: false,
            layoutsDirectory: dir)
        #expect(exact.name == "cpp-code")
        #expect(exact.counts == [128, 112, 80, 64])

        // Scales proportionally when launched at a smaller RAM base (80), staying inside byte budget.
        let scaled = try NamedSlotLayout.resolve(
            override: "cpp-code",
            environment: [:],
            modelID: "qwen4-35b-a3b-ud-q4_k_m",
            family: .qwen38flash,
            weightBits: 4,
            baseSlots: 80,
            slotBytes: [2, 2, 3, 3],
            minimumSlots: 8,
            maxPerLayer: 256,
            elasticSlots: false,
            layoutsDirectory: dir)
        #expect(scaled.name == "cpp-code")
        let usedBytes: Int = zip(scaled.counts, [2, 2, 3, 3]).reduce(0) { acc, pair in acc + pair.0 * pair.1 }
        #expect(usedBytes <= 80 * (2 + 2 + 3 + 3))
        #expect(scaled.counts[0] > scaled.counts[3])
    }

    @Test func loadsByExplicitJsonPathAndHonorsPrecedence() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let saved = NamedSlotLayout(
            name: "cpp-code",
            modelID: "qwen4-35b-a3b",
            numLayers: 4,
            referenceBase: 96,
            floorSlots: 48,
            slots: [120, 104, 88, 72])
        let path = try write(saved, into: dir)

        // Explicit .json file path works even outside layoutsDirectory.
        let byPath = try NamedSlotLayout.resolve(
            override: path.path,
            environment: [:],
            modelID: "qwen4-35b-a3b-ud-q4_k_m",
            family: .qwen38flash,
            weightBits: 4,
            baseSlots: 96,
            slotBytes: [1, 1, 1, 1],
            minimumSlots: 8,
            maxPerLayer: 256,
            elasticSlots: false)
        #expect(byPath.name == "cpp-code")
        #expect(byPath.counts == [120, 104, 88, 72])

        // --slot-layout flag beats TINYTITAN_SLOT_LAYOUT env.
        let flagWins = try NamedSlotLayout.resolve(
            override: "uniform",
            environment: ["TINYTITAN_SLOT_LAYOUT": "cpp-code"],
            modelID: "qwen4-35b-a3b-ud-q4_k_m",
            family: .qwen38flash,
            weightBits: 4,
            baseSlots: 96,
            slotBytes: [1, 1, 1, 1],
            minimumSlots: 8,
            maxPerLayer: 256,
            elasticSlots: false,
            layoutsDirectory: dir)
        #expect(flagWins.name == "uniform")
        #expect(flagWins.counts == [96, 96, 96, 96])

        // TINYTITAN_LAYER_SLOTS beats --slot-layout.
        let rawWins = try NamedSlotLayout.resolve(
            override: "cpp-code",
            environment: ["TINYTITAN_LAYER_SLOTS": "88,104,96,96"],
            modelID: "qwen4-35b-a3b-ud-q4_k_m",
            family: .qwen38flash,
            weightBits: 4,
            baseSlots: 96,
            slotBytes: [1, 1, 1, 1],
            minimumSlots: 8,
            maxPerLayer: 256,
            elasticSlots: false,
            layoutsDirectory: dir)
        #expect(rawWins.name == "custom")
        #expect(rawWins.counts == [88, 104, 96, 96])
    }

    @Test func failsFastOnMismatchUnknownNamePathTraversalAndElasticSlots() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let qwen = NamedSlotLayout(
            name: "cpp-code",
            modelID: "qwen4-35b-a3b",
            numLayers: 4,
            referenceBase: 96,
            slots: [128, 112, 80, 64])
        _ = try write(qwen, into: dir)

        // Unknown layout name fails fast.
        #expect(throws: RuntimeConfigurationError.self) {
            _ = try NamedSlotLayout.resolve(
                override: "does-not-exist",
                environment: [:],
                modelID: "qwen4-35b-a3b-ud-q4_k_m",
                family: .qwen38flash,
                weightBits: 4,
                baseSlots: 96,
                slotBytes: [1, 1, 1, 1],
                minimumSlots: 8,
                maxPerLayer: 256,
                elasticSlots: false,
                layoutsDirectory: dir)
        }

        // Different model stem fails fast.
        #expect(throws: RuntimeConfigurationError.self) {
            _ = try NamedSlotLayout.resolve(
                override: "cpp-code",
                environment: [:],
                modelID: "inkling-2-mini",
                family: .inkling2,
                weightBits: 4,
                baseSlots: 96,
                slotBytes: [1, 1, 1, 1],
                minimumSlots: 8,
                maxPerLayer: 256,
                elasticSlots: false,
                layoutsDirectory: dir)
        }

        // Layer-count mismatch fails fast.
        #expect(throws: RuntimeConfigurationError.self) {
            _ = try NamedSlotLayout.resolve(
                override: "cpp-code",
                environment: [:],
                modelID: "qwen4-35b-a3b-ud-q4_k_m",
                family: .qwen38flash,
                weightBits: 4,
                baseSlots: 96,
                slotBytes: [1, 1, 1],
                minimumSlots: 8,
                maxPerLayer: 256,
                elasticSlots: false,
                layoutsDirectory: dir)
        }

        // Elastic slots refused for named layouts and explicit sensitivity built-ins.
        #expect(throws: RuntimeConfigurationError.self) {
            _ = try NamedSlotLayout.resolve(
                override: "cpp-code",
                environment: [:],
                modelID: "qwen4-35b-a3b-ud-q4_k_m",
                family: .qwen38flash,
                weightBits: 4,
                baseSlots: 96,
                slotBytes: [1, 1, 1, 1],
                minimumSlots: 8,
                maxPerLayer: 256,
                elasticSlots: true,
                layoutsDirectory: dir)
        }
        for builtin in ["qwen4-sensitivity", "inkling2-sensitivity"] {
            #expect(throws: RuntimeConfigurationError.self) {
                _ = try NamedSlotLayout.resolve(
                    override: builtin,
                    environment: [:],
                    modelID: "qwen4-35b-a3b-ud-q4_k_m",
                    family: .qwen38flash,
                    weightBits: 4,
                    baseSlots: 96,
                    slotBytes: [Int](repeating: 1, count: 40),
                    minimumSlots: 8,
                    maxPerLayer: 256,
                    elasticSlots: true,
                    layoutsDirectory: dir)
            }
        }
        // Without an explicit override, elastic slots still falls back to uniform cleanly.
        let elasticDefault = try NamedSlotLayout.resolve(
            override: nil,
            environment: [:],
            modelID: "qwen4-35b-a3b-ud-q4_k_m",
            family: .qwen38flash,
            weightBits: 4,
            baseSlots: 96,
            slotBytes: [Int](repeating: 1, count: 40),
            minimumSlots: 8,
            maxPerLayer: 256,
            elasticSlots: true,
            layoutsDirectory: dir)
        #expect(elasticDefault.name == "uniform")
        #expect(elasticDefault.counts == [Int](repeating: 96, count: 40))

        // Invalid layout name rejected.
        #expect(!NamedSlotLayout.isValidName(".."))
        #expect(!NamedSlotLayout.isValidName("a..b"))
        #expect(!NamedSlotLayout.isValidName("bad name"))
        #expect(NamedSlotLayout.isValidName("cpp-code_v1.2"))
    }

    @Test func mixedDenseAndMoELayoutPreservesZeroSlotsAndByteStrides() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        // Layers 0-1 are dense (0 bytes/slot); layers 2-3 are narrow MoE (2 MiB);
        // layers 4-5 are wider MoE (4 MiB). Exact budget at base 32: 32*(2+2+4+4) = 384.
        // Layout uses 0*0 + 0*0 + 48*2 + 48*2 + 24*4 + 24*4 = 384 (exploiting narrow/wide bytes).
        let slotBytes = [0, 0, 2, 2, 4, 4]
        let mixed = NamedSlotLayout(
            name: "lfm-mixed",
            modelID: "lfm2.5-8b",
            numLayers: 6,
            referenceBase: 32,
            floorSlots: 16,
            slots: [0, 0, 48, 48, 24, 24])
        _ = try write(mixed, into: dir)

        let exact = try NamedSlotLayout.resolve(
            override: "lfm-mixed",
            environment: [:],
            modelID: "lfm2.5-8b-4bit",
            family: .lfm2moe,
            weightBits: 4,
            baseSlots: 32,
            slotBytes: slotBytes,
            minimumSlots: 8,
            maxPerLayer: 64,
            elasticSlots: false,
            layoutsDirectory: dir)
        #expect(exact.counts == [0, 0, 48, 48, 24, 24])

        // Scaling to base 24 keeps dense layers at 0 and respects routed byte budget (24 * 12 = 288).
        let scaled = try NamedSlotLayout.resolve(
            override: "lfm-mixed",
            environment: [:],
            modelID: "lfm2.5-8b-4bit",
            family: .lfm2moe,
            weightBits: 4,
            baseSlots: 24,
            slotBytes: slotBytes,
            minimumSlots: 8,
            maxPerLayer: 64,
            elasticSlots: false,
            layoutsDirectory: dir)
        #expect(scaled.counts[0] == 0 && scaled.counts[1] == 0)
        #expect(scaled.counts[2] > scaled.counts[4])
        let used: Int = zip(scaled.counts, slotBytes).reduce(0) { acc, pair in acc + pair.0 * pair.1 }
        #expect(used <= 24 * slotBytes.reduce(0, +))

        // Non-zero slots on a dense layer must be rejected.
        let badDense = NamedSlotLayout(
            name: "bad-dense",
            modelID: "lfm2.5-8b",
            numLayers: 6,
            referenceBase: 32,
            slots: [16, 0, 32, 32, 32, 32])
        _ = try write(badDense, into: dir)
        #expect(throws: RuntimeConfigurationError.self) {
            _ = try NamedSlotLayout.resolve(
                override: "bad-dense",
                environment: [:],
                modelID: "lfm2.5-8b-4bit",
                family: .lfm2moe,
                weightBits: 4,
                baseSlots: 32,
                slotBytes: slotBytes,
                minimumSlots: 8,
                maxPerLayer: 64,
                elasticSlots: false,
                layoutsDirectory: dir)
        }
    }
}
