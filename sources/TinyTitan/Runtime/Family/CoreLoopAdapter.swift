import Foundation

/// Looped-Qwen4: run Qwen4's core layers more than once per token.
///
/// The adapter (sliderforthewin/Looped-Qwen4-35B-A3B, `loop_adapter_mlx`)
/// adds no layers. Its core, layers 12..<28, runs `passes` times with its
/// own K/V, indexer and recurrent state each pass, and the coda (28..<40)
/// runs once on the last pass's output. Two small pieces join the passes,
/// both on the full four-stream hyper-connection residual (4 x 2048), in
/// float32, exactly as `vllm_looped_qwen38/layers.py` computes them
/// (`HCPreFoldedWorkspaceEntry`, `HCPreFoldedCrossPassMixer`):
///
/// - the entry, at the start of pass p >= 1, from the anchor A (the residual
///   entering the core on pass 0) and the previous pass's core exit M:
///   `ns = norm_s(M)`, `na = norm_a(A)`, `d = [ns, na] . entry_a_t . entry_b_t`,
///   `x = A + gs * (ns * rms(A) - A) + gm * d * rms(A) / rms(d)`;
/// - a mixer at the input of layers 15, 19, 23 and 27 on pass p >= 1:
///   `d = norm(M) . mix_a_t . mix_b_t`,
///   `x = opd * x + gamma * d * rms(x) / rms(d)`.
///
/// Every norm and rms is per stream (2048 wide) with eps 1e-6, and the norms
/// multiply by their stored weight directly (`GroupedStandardRMSNorm`). The
/// gates are per pass and already folded (tanh applied) for the adapter's
/// own pass count, which is why a sidecar runs only at its own `num_passes`.
/// The checkpoint's per-layer LoRAs are all zero and the sidecar omits them
/// (`coda_lora_layers` 0); LoopCD (`loop_cd_omega`) is off. Anything else is
/// refused rather than run approximately.
struct CoreLoopSettings: Equatable {
    /// `TINYTITAN_LOOP_ADAPTER`: the sidecar's `.safetensors` (its `.json`
    /// beside it), or `identity` for gates that leave every pass equal to
    /// pass 0 (a parity test: output must match the plain model's).
    var adapter: String?
    /// `TINYTITAN_LOOP_PASSES`: 1 turns the loop off; otherwise it must be
    /// the adapter's own pass count (the default when an adapter is set).
    var passes: Int?

    static func fromEnvironment(
        _ environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws -> CoreLoopSettings {
        let adapter = environment["TINYTITAN_LOOP_ADAPTER"].flatMap { $0.isEmpty ? nil : $0 }
        var passes: Int?
        if let raw = environment["TINYTITAN_LOOP_PASSES"], !raw.isEmpty {
            guard let value = Int(raw), value >= 1, value <= 8 else {
                throw CoreLoopError.invalid("TINYTITAN_LOOP_PASSES=\(raw) is not a pass count from 1 to 8")
            }
            passes = value
        }
        return CoreLoopSettings(adapter: adapter, passes: passes)
    }

    /// The adapter to run, or nil when the loop is off.
    func loadAdapter(config: ArchConfig) throws -> CoreLoopAdapter? {
        guard let adapter else {
            if let passes, passes > 1 {
                throw CoreLoopError.invalid("TINYTITAN_LOOP_PASSES=\(passes) needs TINYTITAN_LOOP_ADAPTER")
            }
            return nil
        }
        if passes == 1 { return nil }
        if adapter == "identity" {
            return try CoreLoopAdapter.identity(config: config, passes: passes ?? 3)
        }
        let loaded = try CoreLoopAdapter.load(path: adapter, config: config)
        if let passes, passes != loaded.passes {
            throw CoreLoopError.invalid(
                "the adapter's gates are folded for \(loaded.passes) passes, not \(passes); "
                    + "use the sidecar exported for \(passes)")
        }
        return loaded
    }
}

enum CoreLoopError: Error, CustomStringConvertible {
    case invalid(String)

    var description: String {
        switch self {
        case .invalid(let detail): return "core loop: \(detail)"
        }
    }
}

/// A loop adapter's weights, validated against the model, on the host.
struct CoreLoopAdapter {
    struct Mixer {
        let layer: Int
        /// bfloat16 bits, [width, rank] and [rank, width].
        let mixA: [UInt16]
        let mixB: [UInt16]
        let norm: [Float]
    }

    /// One extra pass's gates (pass 1 is index 0).
    struct PassGates {
        let stateGate: [Float]      // gs, tanh applied
        let mixGate: [Float]        // gm, tanh applied
        /// Per mixer layer: gamma (tanh applied) and 1 + tanh(delta_kappa).
        let mixerGamma: [Int: [Float]]
        let mixerScale: [Int: [Float]]
    }

    let source: String
    let coreStart: Int
    let coreEnd: Int
    let passes: Int
    let streams: Int
    let streamWidth: Int
    let rank: Int
    /// bfloat16 bits, [2 * width, rank] and [rank, width].
    let entryA: [UInt16]
    let entryB: [UInt16]
    let normS: [Float]
    let normA: [Float]
    let mixers: [Mixer]
    let passGates: [PassGates]

    var width: Int { streams * streamWidth }
    var mixerLayers: [Int] { mixers.map(\.layer) }

    var summary: String {
        "Stowaway loop passes=\(passes) core=\(coreStart)..<\(coreEnd) "
            + "mixers=\(mixerLayers.map(String.init).joined(separator: ",")) "
            + "rank=\(rank) adapter=\(source)\n"
    }

    /// Checks that the model is one the adapter can loop.
    static func validateModel(_ config: ArchConfig, coreStart: Int, coreEnd: Int,
                              streams: Int, streamWidth: Int) throws {
        guard config.family == .qwen38flash, config.hyperConnections.enabled else {
            throw CoreLoopError.invalid("only Qwen4 (a hyper-connection qwen38flash install) can loop")
        }
        guard config.hyperConnections.count == streams, config.hiddenSize == streamWidth else {
            throw CoreLoopError.invalid(
                "the adapter is for \(streams) x \(streamWidth) streams, the model has "
                    + "\(config.hyperConnections.count) x \(config.hiddenSize)")
        }
        guard coreStart > 0, coreEnd > coreStart + 1, coreEnd < config.numLayers else {
            throw CoreLoopError.invalid("core \(coreStart)..<\(coreEnd) does not fit \(config.numLayers) layers")
        }
        guard !config.ple.layerIndices.contains(where: { $0 >= coreStart && $0 < coreEnd }) else {
            throw CoreLoopError.invalid("the n-gram layer lies inside the core")
        }
    }

    /// Gates that make every extra pass reproduce pass 0 exactly: the entry
    /// hands back the anchor and every mixer its input. The matrices are
    /// zero, so the kernels still run end to end.
    static func identity(config: ArchConfig, passes: Int) throws -> CoreLoopAdapter {
        let streams = config.hyperConnections.count
        let streamWidth = config.hiddenSize
        let coreStart = 12, coreEnd = 28, rank = 128
        try validateModel(config, coreStart: coreStart, coreEnd: coreEnd,
                          streams: streams, streamWidth: streamWidth)
        let width = streams * streamWidth
        let layers = [15, 19, 23, 27]
        let zeros = [Float](repeating: 0, count: width)
        let ones = [Float](repeating: 1, count: width)
        let mixers = layers.map {
            Mixer(layer: $0, mixA: [UInt16](repeating: 0, count: width * rank),
                  mixB: [UInt16](repeating: 0, count: rank * width), norm: ones)
        }
        let gates = (1..<passes).map { _ in
            PassGates(stateGate: zeros, mixGate: zeros,
                      mixerGamma: Dictionary(uniqueKeysWithValues: layers.map { ($0, zeros) }),
                      mixerScale: Dictionary(uniqueKeysWithValues: layers.map { ($0, ones) }))
        }
        return CoreLoopAdapter(
            source: "identity", coreStart: coreStart, coreEnd: coreEnd, passes: passes,
            streams: streams, streamWidth: streamWidth, rank: rank,
            entryA: [UInt16](repeating: 0, count: 2 * width * rank),
            entryB: [UInt16](repeating: 0, count: rank * width),
            normS: ones, normA: ones, mixers: mixers, passGates: gates)
    }

    /// Reads `<name>.safetensors` and its `<name>.json`.
    static func load(path: String, config: ArchConfig) throws -> CoreLoopAdapter {
        let url = URL(fileURLWithPath: (path as NSString).expandingTildeInPath)
        let jsonURL = url.deletingPathExtension().appendingPathExtension("json")
        let meta = try CoreLoopMetadata.read(jsonURL)
        try validateModel(config, coreStart: meta.coreStart, coreEnd: meta.coreEnd,
                          streams: meta.streams, streamWidth: meta.streamWidth)
        let file = try SafeTensorsFile(url: url)
        let reader = CoreLoopTensorReader(file: file, width: meta.streams * meta.streamWidth,
                                          sushiCompat: meta.sushiCompat)
        let rank = try reader.entry("workspace_entry.entry_a_t").shape.last ?? 0
        guard rank > 0 else { throw CoreLoopError.invalid("entry_a_t has no rank") }
        let mixers = try meta.mixerLayers.map { layer -> Mixer in
            guard layer > meta.coreStart, layer < meta.coreEnd else {
                throw CoreLoopError.invalid("mixer layer \(layer) is outside the core")
            }
            return Mixer(layer: layer,
                         mixA: try reader.matrix("mixer.\(layer).mix_a_t", rows: reader.width, columns: rank),
                         mixB: try reader.matrix("mixer.\(layer).mix_b_t", rows: rank, columns: reader.width),
                         norm: try reader.vector("mixer.\(layer).norm.weight"))
        }
        let gates = try (1..<meta.passes).map { pass -> PassGates in
            let entry = "pass.\(pass).workspace_entry."
            var gamma: [Int: [Float]] = [:], scale: [Int: [Float]] = [:]
            for layer in meta.mixerLayers {
                let prefix = "pass.\(pass).mixer.\(layer)."
                gamma[layer] = try reader.gate(prefix + "gamma", fold: .tanh)
                scale[layer] = try reader.gate(prefix + "one_plus_dkappa", fold: .onePlusTanh)
            }
            return PassGates(stateGate: try reader.vector(entry + "gs_tanh"),
                             mixGate: try reader.gate(entry + "gm", fold: .tanh),
                             mixerGamma: gamma, mixerScale: scale)
        }
        return CoreLoopAdapter(
            source: url.path, coreStart: meta.coreStart, coreEnd: meta.coreEnd,
            passes: meta.passes, streams: meta.streams, streamWidth: meta.streamWidth, rank: rank,
            entryA: try reader.matrix("workspace_entry.entry_a_t", rows: 2 * reader.width, columns: rank),
            entryB: try reader.matrix("workspace_entry.entry_b_t", rows: rank, columns: reader.width),
            normS: try reader.vector("workspace_entry.norm_s.weight"),
            normA: try reader.vector("workspace_entry.norm_a.weight"),
            mixers: mixers, passGates: gates)
    }
}

/// The sidecar's JSON: the loop's shape and the variant of the math it was
/// trained with. Only the variant `HCPreFolded*` implements is accepted.
struct CoreLoopMetadata {
    let passes: Int
    let coreStart: Int
    let coreEnd: Int
    let streams: Int
    let streamWidth: Int
    let mixerLayers: [Int]
    let sushiCompat: Bool

    static func read(_ url: URL) throws -> CoreLoopMetadata {
        guard let object = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any] else {
            throw CoreLoopError.invalid("\(url.lastPathComponent) is not a JSON object")
        }
        func int(_ key: String) throws -> Int {
            guard let value = object[key] as? Int else {
                throw CoreLoopError.invalid("\(url.lastPathComponent) has no integer \(key)")
            }
            return value
        }
        func require(_ key: String, _ expected: String) throws {
            guard let value = object[key], "\(value)" == expected else {
                throw CoreLoopError.invalid(
                    "\(key) is \(object[key].map { "\($0)" } ?? "missing"); only \(expected) is implemented")
            }
        }
        try require("mixer_source", "core_exit")
        try require("s_hat_mode", "rms_match")
        try require("delta_rms_match", "1")
        try require("coda_lora_layers", "0")
        if let omega = object["loop_cd_omega"] as? Double, omega != 0 {
            throw CoreLoopError.invalid("loop_cd_omega is \(omega); LoopCD is not implemented")
        }
        if let bridges = object["has_dflash_bridges"] as? Bool, bridges {
            throw CoreLoopError.invalid("DFlash bridges are not implemented")
        }
        guard let layers = object["mixer_layers"] as? [Int] else {
            throw CoreLoopError.invalid("\(url.lastPathComponent) has no mixer_layers")
        }
        let passes = try int("num_passes")
        guard passes >= 2, passes <= 8 else {
            throw CoreLoopError.invalid("num_passes \(passes) is not from 2 to 8")
        }
        return CoreLoopMetadata(passes: passes, coreStart: try int("core_start"),
                                coreEnd: try int("core_end"), streams: try int("hc_count"),
                                streamWidth: try int("hidden_size"), mixerLayers: layers,
                                sushiCompat: object["sushi_compat"] as? Bool ?? false)
    }
}

/// Typed, shape-checked reads out of the sidecar.
struct CoreLoopTensorReader {
    enum Fold { case tanh, onePlusTanh }

    let file: SafeTensorsFile
    let width: Int
    /// A sushi-compatible export folds tanh into `gm`, `gamma` and
    /// `one_plus_dkappa` under their plain names; the full export keeps the
    /// raw values there and the folded ones under `*_tanh`.
    let sushiCompat: Bool

    func entry(_ name: String) throws -> SafeTensorsFile.Entry {
        guard let entry = file.entries[name] else {
            throw CoreLoopError.invalid("the adapter has no tensor \(name)")
        }
        return entry
    }

    func vector(_ name: String) throws -> [Float] {
        let entry = try entry(name)
        guard entry.count == width else {
            throw CoreLoopError.invalid("\(name) has \(entry.count) values, expected \(width)")
        }
        return try file.floats(name)
    }

    /// A gate with tanh folded in: the `*_tanh` tensor when there is one,
    /// the plain one from a sushi-compatible export, else folded here.
    func gate(_ name: String, fold: Fold) throws -> [Float] {
        if file.entries[name + "_tanh"] != nil { return try vector(name + "_tanh") }
        let raw = try vector(name)
        if sushiCompat { return raw }
        switch fold {
        case .tanh: return raw.map { Foundation.tanh($0) }
        case .onePlusTanh: return raw.map { 1 + Foundation.tanh($0 - 1) }
        }
    }

    /// A row-major matrix as bfloat16 bits (float32 is rounded to nearest even).
    func matrix(_ name: String, rows: Int, columns: Int) throws -> [UInt16] {
        let entry = try entry(name)
        guard entry.shape == [rows, columns] else {
            throw CoreLoopError.invalid("\(name) is \(entry.shape), expected [\(rows), \(columns)]")
        }
        let raw = try file.bytes(name)
        switch entry.dtype {
        case "BF16":
            return Array(raw.bindMemory(to: UInt16.self))
        case "F32":
            return raw.bindMemory(to: Float.self).map { value in
                let bits = value.bitPattern
                let rounded = bits &+ 0x7FFF &+ ((bits >> 16) & 1)
                return UInt16(truncatingIfNeeded: rounded >> 16)
            }
        default:
            throw CoreLoopError.invalid("\(name) is \(entry.dtype); expected BF16 or F32")
        }
    }
}
