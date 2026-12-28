import Foundation

/// Runs `tools/slot_layout_tool.py` (`stowaway-layouts`) on behalf of
/// `Stowaway.app` under `/layouts/<action>?...`.
///
/// Keeps `slot_layout_tool.py` as the single source of truth for telemetry
/// fitting, byte-budget verification, and `~/.tinytitan/slot-layouts/` file I/O.
public struct LayoutTool: Sendable {
    static let actions: [String: Set<String>] = [
        "list": [],
        "show": ["name"],
        "delete": ["name"],
        "preview": ["model", "day", "run_id", "prompt", "max_shift", "objective", "all_replies", "base", "floor"],
        "save": [
            "model", "name", "notes", "day", "run_id", "prompt",
            "max_shift", "objective", "all_replies", "base", "floor", "force",
        ],
    ]

    let runner: HistoryTool

    public init(script: URL,
                python: URL = URL(fileURLWithPath: "/usr/bin/python3"),
                maxOutputBytes: Int = HistoryTool.maxOutputBytes) {
        runner = HistoryTool(script: script, python: python, maxOutputBytes: maxOutputBytes)
    }

    /// Translate `/layouts/<action>?<option>=<value>` into `slot_layout_tool.py`
    /// CLI arguments, or `nil` for anything outside the allowlist.
    static func arguments(for url: URL) -> [String]? {
        let path = url.path.split(separator: "/", omittingEmptySubsequences: false)
        guard path.count == 3, path[0].isEmpty, path[1] == "layouts",
              let allowed = actions[String(path[2])] else { return nil }
        let action = String(path[2])
        var params: [String: String] = [:]
        for item in URLComponents(url: url, resolvingAgainstBaseURL: false)?.queryItems ?? [] {
            guard allowed.contains(item.name), let value = item.value, !value.utf8.contains(0) else {
                return nil
            }
            params[item.name] = value
        }

        switch action {
        case "list":
            return ["list", "--json"]
        case "show":
            guard let name = params["name"], isSafeName(name) else { return nil }
            return ["show", name, "--json"]
        case "delete":
            guard let name = params["name"], isSafeName(name) else { return nil }
            return ["delete", name, "--json"]
        case "preview", "save":
            guard let model = params["model"], !model.isEmpty else { return nil }
            var args = ["fit", "--model=\(model)", "--from-telemetry", "--json"]
            if action == "save" {
                guard let name = params["name"], isSafeName(name) else { return nil }
                args.append("--save=\(name)")
                if let notes = params["notes"], !notes.isEmpty { args.append("--notes=\(notes)") }
                if params["force"] == "1" { args.append("--force") }
            }
            if let day = params["day"], !day.isEmpty { args.append("--day=\(day)") }
            if let runID = params["run_id"], !runID.isEmpty { args.append("--run-id=\(runID)") }
            if let prompt = params["prompt"], !prompt.isEmpty { args.append("--prompt=\(prompt)") }
            if let maxShift = params["max_shift"], !maxShift.isEmpty { args.append("--max-shift=\(maxShift)") }
            if let objective = params["objective"], !objective.isEmpty { args.append("--objective=\(objective)") }
            if let base = params["base"], !base.isEmpty { args.append("--base=\(base)") }
            if let floor = params["floor"], !floor.isEmpty { args.append("--floor=\(floor)") }
            if params["all_replies"] == "1" { args.append("--all-replies") }
            return args
        default:
            return nil
        }
    }

    /// Names passed to `show`, `delete`, and `save` must be bare profile names
    /// (never paths, flags, or traversal segments).
    private static func isSafeName(_ name: String) -> Bool {
        guard !name.isEmpty, !name.hasPrefix("-"), !name.contains("/"), !name.contains("..") else {
            return false
        }
        return name.unicodeScalars.allSatisfy { scalar in
            (scalar >= "a" && scalar <= "z")
                || (scalar >= "A" && scalar <= "Z")
                || (scalar >= "0" && scalar <= "9")
                || scalar == "-" || scalar == "_" || scalar == "."
        }
    }

    func answer(_ arguments: [String]) async -> HistoryTool.Answer {
        await runner.answer(arguments)
    }
}
