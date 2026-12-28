import Foundation
import StowawayPage

/// Where the app finds the page and the program that reads the history.
///
/// An installed app carries both (`tools/build_app.sh`). Run from a checkout
/// (`swift run StowawayApp`) it uses the checkout's own.
public struct AppResources: Sendable {
    public let page: DashboardFiles
    public let historyScript: URL
    public let layoutScript: URL

    public init?(bundled: URL? = Bundle.main.resourceURL, executable: URL? = Bundle.main.executableURL) {
        if let bundled, let found = AppResources(page: bundled.appendingPathComponent("page"),
                                                 tools: bundled.appendingPathComponent("tools")) {
            self = found
            return
        }
        guard var folder = executable?.resolvingSymlinksInPath().deletingLastPathComponent() else { return nil }
        while folder.path != "/" {
            if FileManager.default.fileExists(atPath: folder.appendingPathComponent("Package.swift").path) {
                self.init(page: folder.appendingPathComponent("ui/dist"),
                          tools: folder.appendingPathComponent("tools"))
                return
            }
            folder.deleteLastPathComponent()
        }
        return nil
    }

    private init?(page: URL, tools: URL) {
        let script = tools.appendingPathComponent("stowaway_history.py")
        let layouts = tools.appendingPathComponent("slot_layout_tool.py")
        guard let files = DashboardFiles(directory: page),
              FileManager.default.fileExists(atPath: script.path),
              FileManager.default.fileExists(atPath: layouts.path) else { return nil }
        self.page = files
        historyScript = script
        layoutScript = layouts
    }
}
