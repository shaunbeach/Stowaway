import CryptoKit
import Darwin
import Foundation
import MachO
import TinyTitan

/// Everything that decides how a run behaves, so two runs can be compared
/// knowing what differed. One `run` record per server start and loaded model:
/// the slots, the file and the quantization belong to the model.
struct RunFacts: Sendable {
    var arguments: [String]
    var environment: [String: String]

    init(arguments: [String], environment: [String: String]) {
        self.arguments = Self.cleaned(arguments)
        self.environment = Self.cleaned(environment)
    }

    /// Flags whose value is wording for the model, not a setting. Its length
    /// is kept: records never hold prompt text, whoever wrote it.
    private static let wordingFlags: Set<String> = ["--reasoning-budget-message"]

    static func cleaned(_ arguments: [String]) -> [String] {
        var result: [String] = []
        var hidesNext = false
        for argument in arguments {
            result.append(hidesNext ? "<\(argument.count) characters>" : homeless(argument))
            hidesNext = wordingFlags.contains(argument)
        }
        return result
    }

    /// The `TINYTITAN_*` settings, without anything that looks like a secret.
    static func cleaned(_ environment: [String: String]) -> [String: String] {
        let secret = ["TOKEN", "KEY", "SECRET", "PASSWORD", "CREDENTIAL"]
        return environment.filter { $0.key.hasPrefix("TINYTITAN_") }
            .reduce(into: [:]) { result, item in
                let parts = item.key.split(separator: "_").map(String.init)
                result[item.key] = parts.contains(where: secret.contains) ? "<hidden>" : homeless(item.value)
            }
    }

    /// The home folder as `~`, so a record shared later does not name its owner.
    private static func homeless(_ text: String) -> String {
        text.replacingOccurrences(of: NSHomeDirectory(), with: "~")
    }
}

/// What a loaded model adds to a run, taken once at load.
struct LoadedModelDetails: Sendable, Equatable {
    /// SHA-256 of `manifest.json`, the name the model history uses too.
    var manifestSHA256: String?
    var sourceSnapshotHash: String?
    var family: String
    /// Per layer, how the routed experts are stored.
    var expertFormats: [String]
    var kvBits: Int
    var promptCacheMode: String
    var thinking: String
    var reasoningEffort: String?
    var hotrod: Bool? = nil
    var hotrodMinRank: Int?
    var sequences: Int
    var slotLayout: String? = nil
    var baseExpertSlots: Int? = nil
    var hotrodFlags: RealForwardRunner.HotRodTelemetryFlags? = nil

    /// `iq4_xs+q5_k x40`, the most common format first.
    var quant: String {
        let counts = expertFormats.reduce(into: [String: Int]()) { $0[$1, default: 0] += 1 }
        return counts.sorted { ($1.value, $0.key) < ($0.value, $1.key) }
            .map { "\($0.key.replacingOccurrences(of: "gguf_", with: "")) x\($0.value)" }
            .joined(separator: ", ")
    }

    static func manifestDigest(modelDirectory: URL) -> String? {
        guard let data = try? Data(contentsOf: modelDirectory.appending(path: "manifest.json")) else {
            return nil
        }
        return SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }
}

/// The program itself.
enum BuildIdentity {
    /// The linker's id for this very build: it tells two builds of one commit
    /// apart, which matters when the sources were edited in between.
    static let uuid: String? = {
        guard let header = _dyld_get_image_header(0) else { return nil }
        var cursor = UnsafeRawPointer(header).advanced(by: MemoryLayout<mach_header_64>.size)
        for _ in 0..<header.pointee.ncmds {
            let command = cursor.loadUnaligned(as: load_command.self)
            if command.cmd == UInt32(LC_UUID) {
                return UUID(uuid: cursor.loadUnaligned(as: uuid_command.self).uuid).uuidString.lowercased()
            }
            cursor = cursor.advanced(by: Int(command.cmdsize))
        }
        return nil
    }()

    /// When the program was linked, which is when its file was written;
    /// `install_optimized.sh` keeps the time.
    static let builtAt: Date? = {
        guard let path = Bundle.main.executablePath else { return nil }
        return try? FileManager.default.attributesOfItem(atPath: path)[.modificationDate] as? Date
    }()
}

enum RunRecord {
    /// The record without its id and times: what makes one run differ from
    /// another in the same process.
    static func fields(facts: RunFacts, loaded: LoadedModelTelemetry?, modelID: String?) -> [String: Any] {
        let details = loaded?.details
        let config = loaded?.config
        var fields: [String: Any] = [
            "app_version": ServerVersion.current,
            "upstream_base": ServerVersion.upstreamBase,
            "git_sha": orNull(BuildStamp.gitSHA),
            "git_dirty": orNull(BuildStamp.gitDirty),
            "built_ts_ms": orNull(BuildIdentity.builtAt.map(milliseconds)),
            "build_uuid": orNull(BuildIdentity.uuid),
            "flags": facts.arguments,
            "env": facts.environment,
            "macos_version": orNull(HostIdentity.sysctl("kern.osproductversion")),
            "macos_build": orNull(HostIdentity.sysctl("kern.osversion")),
            "hardware_model": orNull(HostIdentity.sysctl("hw.model")),
            "chip": orNull(HostIdentity.sysctl("machdep.cpu.brand_string")),
            "ram_bytes": Int(ProcessInfo.processInfo.physicalMemory),
            "wired_limit_bytes": HostTelemetry.wiredLimitBytes(),
        ]
        fields.merge([
            "model_id": orNull(loaded?.model.name ?? modelID),
            "model_family": orNull(details?.family),
            "architecture": orNull(loaded?.model.architecture),
            "manifest_sha256": orNull(details?.manifestSHA256),
            "source_snapshot_hash": orNull(details?.sourceSnapshotHash),
            "quant": orNull(details?.quant),
            "expert_formats": orNull(details?.expertFormats),
            "num_layers": orNull(loaded?.model.numLayers),
            "num_experts": orNull(loaded?.model.numExperts),
            "active_experts": orNull(loaded?.model.activeExperts),
            "layer_types": orNull(loaded?.model.layerTypes),
            // The most any layer has; a dense layer has none.
            "expert_slots": orNull(config?.slotsPerLayer.max()),
            "base_expert_slots": orNull(details?.baseExpertSlots),
            "slot_layout": orNull(details?.slotLayout),
            "slots_per_layer": orNull(config?.slotsPerLayer),
            "elastic_slots": orNull(config?.elasticSlots),
            // Null with HotRod off, and `hotrod` says which null it is.
            "hotrod": orNull(details?.hotrod ?? config.map { $0.hotrodBudget != nil }),
            "hotrod_budget": orNull(config?.hotrodBudget),
            "hotrod_min_rank": orNull(details?.hotrodMinRank),
            "hotrod_knapsack": orNull(details?.hotrodFlags?.knapsack),
            "hotrod_regret_promote": orNull(details?.hotrodFlags?.regretPromote),
            "hotrod_ghost_lfu": orNull(details?.hotrodFlags?.ghostLFU),
            "hotrod_prefill_seed": orNull(details?.hotrodFlags?.prefillSeed),
            "hotrod_prefetch_gate_threshold": orNull(details?.hotrodFlags?.prefetchGateThreshold),
            "hotrod_byte_scale": orNull(details?.hotrodFlags?.byteScale),
            "ram_target_bytes": orNull(config?.ramCapBytes),
            "max_context": orNull(config?.maxContext),
            "kv_bits": orNull(details?.kvBits),
            "prompt_cache_mode": orNull(details?.promptCacheMode),
            "thinking": orNull(details?.thinking),
            "reasoning_effort": orNull(details?.reasoningEffort),
            "sequences": orNull(details?.sequences),
        ]) { $1 }
        return fields
    }

    static func milliseconds(_ date: Date) -> Int64 {
        Int64((date.timeIntervalSince1970 * 1000).rounded())
    }
}

/// `value`, or the JSON null an unknown field is written as.
func orNull<T>(_ value: T?) -> Any { value.map { $0 as Any } ?? NSNull() }
