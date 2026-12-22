import Foundation

/// The built page (`ui/dist`), which the server offers at `/` and the Stowaway
/// app shows in its window.
///
/// Files are read when asked for, so a page rebuilt while the server runs is
/// the one served. Only regular files inside the folder are ever returned.
public struct DashboardFiles: Sendable {
    /// Names the built dashboard's folder, for a server that is not run from
    /// its checkout. The launcher sets it.
    public static let environmentKey = "TINYTITAN_UI_DIR"

    /// The folder with every symbolic link resolved.
    public let root: URL

    /// Nil unless `directory` holds a built page.
    public init?(directory: URL) {
        let root = directory.resolvingSymlinksInPath().standardizedFileURL
        guard FileManager.default.fileExists(atPath: root.appendingPathComponent("index.html").path)
        else { return nil }
        self.root = root
    }

    /// The dashboard this server should offer: the folder the environment
    /// names, else the one in the checkout the program was built in.
    ///
    /// The working directory is not searched. `stowaway` is started from inside
    /// other projects, and one with a `ui/dist` of its own would be served.
    public static func locate(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        executable: URL? = Bundle.main.executableURL
    ) -> DashboardFiles? {
        if let named = environment[environmentKey], !named.isEmpty {
            return DashboardFiles(directory: URL(fileURLWithPath: named))
        }
        guard var folder = executable?.resolvingSymlinksInPath().deletingLastPathComponent() else {
            return nil
        }
        while folder.path != "/" {
            if FileManager.default.fileExists(atPath: folder.appendingPathComponent("Package.swift").path) {
                return DashboardFiles(directory: folder.appendingPathComponent("ui/dist"))
            }
            folder.deleteLastPathComponent()
        }
        return nil
    }

    public struct File: Equatable, Sendable {
        public var data: Data
        public var contentType: String
        public var cacheControl: String
    }

    /// The file a request path names, `/` being the page itself. Nil for
    /// anything that is not a plain file of a known type inside the folder.
    public func file(at path: String) -> File? {
        guard path.hasPrefix("/"), let decoded = path.removingPercentEncoding,
              !decoded.utf8.contains(0) else { return nil }
        let names = decoded == "/" ? ["index.html"] : decoded.dropFirst().components(separatedBy: "/")
        // A leading dot covers `..` as well as hidden files.
        guard names.allSatisfy({ !$0.isEmpty && !$0.hasPrefix(".") }) else { return nil }
        let url = names.reduce(root) { $0.appendingPathComponent($1) }
            .resolvingSymlinksInPath().standardizedFileURL
        guard url.path.hasPrefix(root.path + "/"),
              let contentType = Self.contentTypes[url.pathExtension.lowercased()],
              (try? url.resourceValues(forKeys: [.isRegularFileKey]))?.isRegularFile == true,
              let data = try? Data(contentsOf: url) else { return nil }
        // Vite puts a hash of the content in every name under `assets/`.
        return File(data: data, contentType: contentType,
                    cacheControl: names.count > 1 && names[0] == "assets"
                        ? "public, max-age=31536000, immutable" : "no-cache")
    }

    private static let contentTypes = [
        "html": "text/html; charset=utf-8",
        "js": "text/javascript; charset=utf-8",
        "css": "text/css; charset=utf-8",
        "json": "application/json",
        "svg": "image/svg+xml",
        "png": "image/png",
        "ico": "image/x-icon",
        "woff2": "font/woff2",
    ]
}
