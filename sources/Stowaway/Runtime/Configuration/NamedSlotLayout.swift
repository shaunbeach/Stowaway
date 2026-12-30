import Foundation

/// A user-saved per-layer expert-cache slot layout loaded from
/// `~/.tinytitan/slot-layouts/<name>.json` (or an explicit `.json` path).
///
/// Created by `tools/slot_layout_tool.py` (`stowaway-layouts`) and selected
/// with `--slot-layout <name>` or `TINYTITAN_SLOT_LAYOUT=<name>`. Stores the
/// reference base slot count alongside the per-layer counts so the layout
/// scales proportionally if the server is later launched at a different RAM
/// target, while staying within the uniform base's byte budget.
public struct NamedSlotLayout: Codable, Sendable, Equatable {
    public static let directoryEnvironmentKey = "TINYTITAN_SLOT_LAYOUTS_DIR"

    public let name: String
    public let modelID: String?
    public let numLayers: Int
    public let referenceBase: Int
    public let floorSlots: Int?
    public let slots: [Int]
    public let source: String?
    public let createdAt: String?
    public let notes: String?

    enum CodingKeys: String, CodingKey {
        case name
        case modelID = "model_id"
        case numLayers = "num_layers"
        case referenceBase = "reference_base"
        case floorSlots = "floor_slots"
        case slots
        case source
        case createdAt = "created_at"
        case notes
    }

    public init(name: String, modelID: String? = nil, numLayers: Int,
                referenceBase: Int, floorSlots: Int? = nil, slots: [Int],
                source: String? = nil, createdAt: String? = nil, notes: String? = nil) {
        self.name = name
        self.modelID = modelID
        self.numLayers = numLayers
        self.referenceBase = referenceBase
        self.floorSlots = floorSlots
        self.slots = slots
        self.source = source
        self.createdAt = createdAt
        self.notes = notes
    }

    public static func defaultDirectory(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> URL {
        if let override = environment[directoryEnvironmentKey], !override.isEmpty {
            return URL(fileURLWithPath: (override as NSString).expandingTildeInPath,
                       isDirectory: true)
        }
        return FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".tinytitan/slot-layouts", isDirectory: true)
    }

    /// Resolve a layout name (e.g. `cpp-code`) or explicit `.json` file path.
    public static func fileURL(
        for spec: String,
        directory: URL = defaultDirectory()
    ) throws -> URL {
        let trimmed = spec.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            throw RuntimeConfigurationError.invalidSlotLayout("layout name cannot be empty")
        }
        if trimmed.contains("/") || trimmed.hasSuffix(".json") {
            return URL(fileURLWithPath: (trimmed as NSString).expandingTildeInPath)
        }
        guard isValidName(trimmed) else {
            throw RuntimeConfigurationError.invalidSlotLayout(
                "'\(trimmed)' is not a valid layout name (use letters, digits, '.', '-', '_')")
        }
        return directory.appendingPathComponent("\(trimmed).json")
    }

    public static func isValidName(_ name: String) -> Bool {
        guard !name.isEmpty, name != ".", name != "..", !name.contains("..") else {
            return false
        }
        return name.unicodeScalars.allSatisfy { scalar in
            (scalar >= "a" && scalar <= "z")
                || (scalar >= "A" && scalar <= "Z")
                || (scalar >= "0" && scalar <= "9")
                || scalar == "-" || scalar == "_" || scalar == "."
        }
    }

    public static func load(
        spec: String,
        directory: URL = defaultDirectory()
    ) throws -> NamedSlotLayout {
        let url = try fileURL(for: spec, directory: directory)
        let data: Data
        do {
            data = try Data(contentsOf: url)
        } catch {
            let builtins = "uniform, early-heavy, qwen4-sensitivity, inkling2-sensitivity"
            throw RuntimeConfigurationError.invalidSlotLayout(
                "unknown layout '\(spec)' (built-ins: \(builtins); no saved layout at \(url.path))")
        }
        do {
            return try JSONDecoder().decode(NamedSlotLayout.self, from: data)
        } catch {
            throw RuntimeConfigurationError.invalidSlotLayout(
                "could not decode \(url.path): \(error.localizedDescription)")
        }
    }

    /// Validate against the loaded model and scale to `base` slots within the
    /// uniform base's exact byte budget.
    public func resolved(modelID targetModelID: String,
                         base: Int,
                         slotBytes: [Int],
                         minimum: Int,
                         maximum: Int,
                         elasticSlots: Bool) throws -> [Int] {
        guard !elasticSlots else {
            throw RuntimeConfigurationError.invalidSlotLayout(
                "'\(name)' cannot be combined with TINYTITAN_ELASTIC_SLOTS=1")
        }
        guard numLayers == slots.count else {
            throw RuntimeConfigurationError.invalidSlotLayout(
                "'\(name)' declares num_layers=\(numLayers) but has \(slots.count) slot counts")
        }
        guard slots.count == slotBytes.count else {
            throw RuntimeConfigurationError.invalidSlotLayout(
                "'\(name)' has \(slots.count) layers, but '\(targetModelID)' has \(slotBytes.count) layers")
        }
        if let expected = modelID, !expected.isEmpty {
            let expectedStem = ModelProfile.tableModelID(expected)
            let actualStem = ModelProfile.tableModelID(targetModelID)
            guard expectedStem == actualStem else {
                throw RuntimeConfigurationError.invalidSlotLayout(
                    "'\(name)' was built for '\(expected)', which does not match '\(targetModelID)'")
            }
        }
        guard referenceBase > 0 else {
            throw RuntimeConfigurationError.invalidSlotLayout(
                "'\(name)' has invalid reference_base \(referenceBase)")
        }
        let step = ExpertSlotLayout.granularity
        for (layer, count) in slots.enumerated() {
            if slotBytes[layer] == 0 {
                guard count == 0 else {
                    throw RuntimeConfigurationError.invalidSlotLayout(
                        "'\(name)' layer \(layer) is dense (0 bytes/slot) and must have 0 slots, got \(count)")
                }
                continue
            }
            guard count > 0, count % step == 0, count <= maximum else {
                throw RuntimeConfigurationError.invalidSlotLayout(
                    "'\(name)' layer \(layer) has \(count) slots; allowed: multiples of \(step) up to \(maximum)")
            }
        }
        let floorCap = max(minimum, floorSlots ?? minimum)
        let uniform = slotBytes.map { $0 > 0 ? min(base, maximum) : 0 }
        return ExpertSlotLayout.sensitivityCounts(
            reference: slots,
            referenceBase: referenceBase,
            minBase: 1,
            floorCap: floorCap,
            base: base,
            layers: slotBytes.count,
            maxPerLayer: maximum,
            slotBytes: slotBytes,
            uniform: uniform)
    }

    /// Resolve the active slot layout name and per-layer counts following the
    /// runtime precedence: `TINYTITAN_LAYER_SLOTS` > `--slot-layout` /
    /// `TINYTITAN_SLOT_LAYOUT` (built-in or saved JSON) > model profile default.
    static func resolve(
        override: String?,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        modelID: String,
        family: ModelFamily,
        weightBits: Int,
        baseSlots: Int,
        slotBytes: [Int],
        minimumSlots: Int,
        maxPerLayer: Int,
        elasticSlots: Bool,
        layoutsDirectory: URL? = nil
    ) throws -> (name: String, counts: [Int]) {
        if let explicit = try ExpertLayerSlots.fromEnvironment(environment) {
            let counts = try explicit.resolved(
                base: baseSlots,
                slotBytes: slotBytes,
                minimum: minimumSlots,
                maximum: maxPerLayer,
                elasticSlots: elasticSlots)
            return ("custom", counts)
        }
        let rawOverride = override?.trimmingCharacters(in: .whitespacesAndNewlines)
        let envOverride = environment["TINYTITAN_SLOT_LAYOUT"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let requested = (rawOverride?.isEmpty == false ? rawOverride : nil)
            ?? (envOverride?.isEmpty == false ? envOverride : nil)

        if let requested, ExpertSlotLayout(rawValue: requested) == nil {
            let dir = layoutsDirectory ?? defaultDirectory(environment: environment)
            let saved = try load(spec: requested, directory: dir)
            let counts = try saved.resolved(
                modelID: modelID,
                base: baseSlots,
                slotBytes: slotBytes,
                minimum: minimumSlots,
                maximum: maxPerLayer,
                elasticSlots: elasticSlots)
            return (saved.name, counts)
        }

        if let requested, let builtin = ExpertSlotLayout(rawValue: requested) {
            if elasticSlots, builtin == .qwen4Sensitivity || builtin == .inkling2Sensitivity {
                throw RuntimeConfigurationError.invalidSlotLayout(
                    "'\(builtin.rawValue)' cannot be combined with TINYTITAN_ELASTIC_SLOTS=1")
            }
            return (builtin.rawValue, builtin.slotCounts(
                base: baseSlots, layers: slotBytes.count,
                maxPerLayer: maxPerLayer, slotBytes: slotBytes))
        }

        let profileLayout = ModelProfile.resolve(
            modelID: modelID, family: family,
            weightBits: weightBits, environment: environment).slotLayout
        let layout: ExpertSlotLayout =
            elasticSlots
                && (profileLayout == .qwen4Sensitivity || profileLayout == .inkling2Sensitivity)
            ? .uniform : profileLayout
        return (layout.rawValue, layout.slotCounts(
            base: baseSlots, layers: slotBytes.count,
            maxPerLayer: maxPerLayer, slotBytes: slotBytes))
    }
}
