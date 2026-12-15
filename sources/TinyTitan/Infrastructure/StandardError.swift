import Foundation

/// Diagnostics on standard error that cannot end the process.
///
/// `FileHandle.write(_:)` raises an Objective-C exception when the write
/// fails, and Swift cannot catch one: a log on a full disk, a closed terminal
/// or a pipe whose reader has gone aborted the server before it saved its
/// prompt cache. A line that cannot be written is dropped instead. Writing to a
/// pipe without a reader also raises SIGPIPE, which the server ignores at
/// launch and a command-line tool leaves at its default.
public enum StandardError {
    public static func write(_ data: Data) {
        write(data, to: .standardError)
    }

    public static func write(_ data: Data, to handle: FileHandle) {
        try? handle.write(contentsOf: data)
    }
}
