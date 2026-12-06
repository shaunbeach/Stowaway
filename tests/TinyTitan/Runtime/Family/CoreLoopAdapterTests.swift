import Foundation
import Testing

@testable import TinyTitan

/// Loop adapter settings, metadata checks and gate folding, on synthetic
/// sidecars (no model is loaded).
@Suite("Core loop adapter")
struct CoreLoopAdapterTests {
    static func qwen4() throws -> ArchConfig {
        try ArchConfig.qwen4Exp(manifest: ArchConfigQwen4ExpTests.manifest(ArchConfigQwen4ExpTests.leaked35B))
    }

    static var goodMeta: [String: Any] { [
        "num_passes": 3, "core_start": 12, "core_end": 28, "hc_count": 4, "hidden_size": 2048,
        "mixer_layers": [15, 19, 23, 27], "mixer_source": "core_exit", "s_hat_mode": "rms_match",
        "delta_rms_match": true, "coda_lora_layers": 0, "loop_cd_omega": 0.0,
        "has_dflash_bridges": false, "sushi_compat": false,
    ] }

    /// Writes `<dir>/adapter.safetensors` (+ .json): rank 2, every matrix
    /// value 0.5, norms 1, and per pass p the raw gates `0.1 * p` (with a
    /// `*_tanh` copy of 0.25 for gm when `tanhKeys`).
    static func writeAdapter(meta: [String: Any], tanhKeys: Bool) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("coreloop-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let width = 8192, rank = 2
        var tensors: [(String, String, [Int], Data)] = []
        func f32(_ name: String, _ value: Float) {
            tensors.append((name, "F32", [4, 2048],
                            [Float](repeating: value, count: width).withUnsafeBytes { Data($0) }))
        }
        func bf16(_ name: String, _ shape: [Int]) {
            let half: UInt16 = 0x3F00  // 0.5
            tensors.append((name, "BF16", shape,
                            [UInt16](repeating: half, count: shape.reduce(1, *)).withUnsafeBytes { Data($0) }))
        }
        bf16("workspace_entry.entry_a_t", [2 * width, rank])
        bf16("workspace_entry.entry_b_t", [rank, width])
        f32("workspace_entry.norm_s.weight", 1)
        f32("workspace_entry.norm_a.weight", 1)
        for layer in [15, 19, 23, 27] {
            bf16("mixer.\(layer).mix_a_t", [width, rank])
            bf16("mixer.\(layer).mix_b_t", [rank, width])
            f32("mixer.\(layer).norm.weight", 1)
        }
        for pass in 1..<(meta["num_passes"] as? Int ?? 3) {
            let raw = 0.1 * Float(pass)
            f32("pass.\(pass).workspace_entry.gs_tanh", raw)
            f32("pass.\(pass).workspace_entry.gm", raw)
            if tanhKeys { f32("pass.\(pass).workspace_entry.gm_tanh", 0.25) }
            for layer in [15, 19, 23, 27] {
                f32("pass.\(pass).mixer.\(layer).gamma", raw)
                f32("pass.\(pass).mixer.\(layer).one_plus_dkappa", 1 + raw)
            }
        }
        var header: [String: Any] = [:]
        var payload = Data()
        for (name, dtype, shape, data) in tensors {
            header[name] = ["dtype": dtype, "shape": shape,
                            "data_offsets": [payload.count, payload.count + data.count]]
            payload.append(data)
        }
        let json = try JSONSerialization.data(withJSONObject: header)
        var file = Data()
        withUnsafeBytes(of: UInt64(json.count).littleEndian) { file.append(contentsOf: $0) }
        file.append(json)
        file.append(payload)
        let url = dir.appendingPathComponent("adapter.safetensors")
        try file.write(to: url)
        try JSONSerialization.data(withJSONObject: meta)
            .write(to: dir.appendingPathComponent("adapter.json"))
        return url
    }

    @Test func settingsComeFromTheEnvironment() throws {
        #expect(try CoreLoopSettings.fromEnvironment([:]) == CoreLoopSettings(adapter: nil, passes: nil))
        #expect(try CoreLoopSettings.fromEnvironment(["TINYTITAN_LOOP_ADAPTER": "identity",
                                                      "TINYTITAN_LOOP_PASSES": "2"])
                == CoreLoopSettings(adapter: "identity", passes: 2))
        for bad in ["0", "9", "three"] {
            #expect(throws: CoreLoopError.self) {
                try CoreLoopSettings.fromEnvironment(["TINYTITAN_LOOP_PASSES": bad])
            }
        }
    }

    @Test func oneOrNoPassCountTurnsTheLoopOff() throws {
        let config = try Self.qwen4()
        #expect(try CoreLoopSettings(adapter: nil, passes: nil).loadAdapter(config: config) == nil)
        #expect(try CoreLoopSettings(adapter: "identity", passes: 1).loadAdapter(config: config) == nil)
        #expect(throws: CoreLoopError.self) {
            try CoreLoopSettings(adapter: nil, passes: 3).loadAdapter(config: config)
        }
    }

    @Test func identityGatesLeaveEveryPassEqualToTheFirst() throws {
        let adapter = try #require(try CoreLoopSettings(adapter: "identity", passes: 3)
            .loadAdapter(config: Self.qwen4()))
        #expect(adapter.passes == 3 && adapter.passGates.count == 2)
        #expect(adapter.mixerLayers == [15, 19, 23, 27])
        for gates in adapter.passGates {
            #expect(gates.stateGate.allSatisfy { $0 == 0 } && gates.mixGate.allSatisfy { $0 == 0 })
            #expect(gates.mixerGamma.values.allSatisfy { $0.allSatisfy { $0 == 0 } })
            #expect(gates.mixerScale.values.allSatisfy { $0.allSatisfy { $0 == 1 } })
        }
        #expect(adapter.entryA.count == 2 * 8192 * 128 && adapter.entryA.allSatisfy { $0 == 0 })
    }

    @Test func gatesAreFoldedOnceWhicheverWayTheExportStoresThem() throws {
        let config = try Self.qwen4()
        // Raw gates with tanh keys: the *_tanh copy wins; others get tanh here.
        let full = try CoreLoopAdapter.load(
            path: Self.writeAdapter(meta: Self.goodMeta, tanhKeys: true).path, config: config)
        #expect(full.passGates[0].mixGate.allSatisfy { $0 == 0.25 })
        #expect(full.passGates[1].mixerGamma[15]?.allSatisfy { abs($0 - tanh(0.2)) < 1e-7 } == true)
        #expect(full.passGates[1].mixerScale[27]?.allSatisfy { abs($0 - (1 + tanh(0.2))) < 1e-6 } == true)
        // gs is stored folded under its own name in every export.
        #expect(full.passGates[1].stateGate.allSatisfy { abs($0 - 0.2) < 1e-7 })
        #expect(full.entryA.allSatisfy { $0 == 0x3F00 } && full.rank == 2)
        // A sushi-compatible export already folded them under the plain names.
        var sushi = Self.goodMeta
        sushi["sushi_compat"] = true
        let folded = try CoreLoopAdapter.load(
            path: Self.writeAdapter(meta: sushi, tanhKeys: false).path, config: config)
        #expect(folded.passGates[0].mixGate.allSatisfy { abs($0 - 0.1) < 1e-7 })
        #expect(folded.passGates[0].mixerScale[19]?.allSatisfy { abs($0 - 1.1) < 1e-6 } == true)
    }

    @Test func unimplementedVariantsAreRefused() throws {
        let config = try Self.qwen4()
        let changes: [(String, Any)] = [
            ("mixer_source", "entry"), ("s_hat_mode", "raw"), ("delta_rms_match", false),
            ("coda_lora_layers", 8), ("loop_cd_omega", 0.15), ("has_dflash_bridges", true),
            ("hc_count", 2), ("core_end", 40),
        ]
        for (key, value) in changes {
            var meta = Self.goodMeta
            meta[key] = value
            let url = try Self.writeAdapter(meta: meta, tanhKeys: true)
            #expect(throws: CoreLoopError.self, "\(key)=\(value) was accepted") {
                try CoreLoopAdapter.load(path: url.path, config: config)
            }
        }
    }

    @Test func aSidecarRunsOnlyAtItsOwnPassCount() throws {
        let url = try Self.writeAdapter(meta: Self.goodMeta, tanhKeys: true)
        #expect(throws: CoreLoopError.self) {
            try CoreLoopSettings(adapter: url.path, passes: 2).loadAdapter(config: Self.qwen4())
        }
        #expect(try CoreLoopSettings(adapter: url.path, passes: nil)
            .loadAdapter(config: Self.qwen4())?.passes == 3)
    }
}
