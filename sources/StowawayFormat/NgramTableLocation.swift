import Foundation

/// Where an install's n-gram table (`ngram_table.bin`, Qwen4-Exp's PLE
/// embedding table) is.
///
/// The table is the largest file of such an install (102 GB fp16 for
/// Qwen3.8-Flash-Next) and the one that needs no bandwidth: a token gathers
/// about 4 KB of it, off the critical path. So it can live on a slow external
/// drive while the experts stay on the fast internal SSD. An install that keeps
/// it elsewhere has no `ngram_table.bin` of its own but a one-line sidecar,
/// `ngram_table.location`, naming the table's absolute path.
///
/// Not a symlink: installs are read with `O_NOFOLLOW` everywhere so a swapped
/// file cannot pass, and that stays true. The sidecar is an explicit,
/// non-link file; the table it names must be a regular file (opened with
/// `O_NOFOLLOW` too), and `--verify-install` hashes it against the manifest's
/// digest exactly as it does the install's own files.
package enum NgramTableLocation {
    package static let tableFile = "ngram_table.bin"
    package static let sidecarFile = "ngram_table.location"
    /// A path, not a document.
    package static let sidecarMaxBytes = 4_096

    package enum Failure: Error, CustomStringConvertible, Equatable {
        case unreadableSidecar(String)
        case notAnAbsolutePath(String)
        case notARegularFile(String)

        package var description: String {
            switch self {
            case .unreadableSidecar(let path):
                return "\(path) is not a readable one-line file of at most \(sidecarMaxBytes) bytes"
            case .notAnAbsolutePath(let value):
                return "ngram_table.location must name an absolute path without `..`, not \"\(value)\""
            case .notARegularFile(let path):
                return "ngram_table.location names \(path), which is not a regular file "
                    + "(missing, a directory or a symbolic link; is its drive connected?)"
            }
        }
    }

    /// The table's path: the install's own file when it has one; else the
    /// path its sidecar names, checked to be a regular file; else nil (the
    /// install has no table, which the caller reports in its own terms).
    package static func resolve(installDirectory: String) throws -> String? {
        let local = installDirectory + "/" + tableFile
        var info = stat()
        if lstat(local, &info) == 0 { return local }
        guard let path = try sidecarPath(installDirectory: installDirectory) else { return nil }
        guard lstat(path, &info) == 0, (info.st_mode & S_IFMT) == S_IFREG else {
            throw Failure.notARegularFile(path)
        }
        return path
    }

    /// The path the install's sidecar names, validated as a path but not
    /// checked on disk; nil when there is no sidecar.
    package static func sidecarPath(installDirectory: String) throws -> String? {
        let sidecar = installDirectory + "/" + sidecarFile
        var info = stat()
        guard lstat(sidecar, &info) == 0 else { return nil }
        guard (info.st_mode & S_IFMT) == S_IFREG, info.st_size <= sidecarMaxBytes,
              let data = FileManager.default.contents(atPath: sidecar),
              let text = String(data: data, encoding: .utf8) else {
            throw Failure.unreadableSidecar(sidecar)
        }
        let path = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard path.hasPrefix("/"), !path.contains("\n"),
              !path.split(separator: "/").contains("..") else {
            throw Failure.notAnAbsolutePath(path)
        }
        return path
    }
}
