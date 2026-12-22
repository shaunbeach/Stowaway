import Foundation
import PackagePlugin

/// Compiles the git commit into the server, so a telemetry record can name the
/// code that wrote it. Runs before every build; `tools/build_stamp.sh` rewrites
/// its file only when the commit or the state of the sources has changed, so an
/// unchanged tree compiles nothing again.
@main
struct BuildStamp: BuildToolPlugin {
    func createBuildCommands(context: PluginContext, target: Target) -> [Command] {
        let root = context.package.directoryURL
        let output = context.pluginWorkDirectoryURL.appending(path: "BuildStamp")
        return [.prebuildCommand(
            displayName: "Stamping the git commit",
            executable: URL(filePath: "/bin/sh"),
            arguments: [root.appending(path: "tools/build_stamp.sh").path, root.path, output.path],
            outputFilesDirectory: output)]
    }
}
